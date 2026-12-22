"""Freeze balanced AU readers and calibrate a signed AU12 change without retraining."""
import argparse
from collections import defaultdict
import fcntl
import math
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import torch

from relief import project_root
from relief.core.basicvsr_backbone import load_basicvsr
from relief.core.shared_refinement import project
from relief.data.clips import AUS, rgb
from relief.datasets.disfa.activity_sampling import BALANCED_POLICY
from relief.datasets.disfa.balance_run import baseline_metadata, cohort_rows, load_pair, read
from relief.datasets.disfa.interval_study import A12, delta, evaluate, radius, reference_scores, signed_center
from relief.datasets.disfa.repair import KINDS, csv_out
from relief.datasets.disfa.stage2 import check_device
from relief.evaluation.experiment import digest
from relief.study.fit import checked_metadata, json_write
from relief.training.train import reader_data

LAGS = (4, 8)
ALPHAS = (.10, .20)
PRIMARY = (8, .10)
DIRECTION_TOL_GRADE = 1e-6


def slope_statistics(mu, y):
    """AU12 only, pooled within each clip, including zero-change pairs."""
    xx = xy = 0.
    count = 0
    for h in LAGS:
        x, d = delta(mu[:, A12], h), delta(y[:, A12], h)
        keep = np.isfinite(d)
        x, d = x[keep].astype('float64'), d[keep].astype('float64')
        if not np.isfinite(x).all():
            raise ValueError('nonfinite LR prediction')
        xx += float(x @ x)
        xy += float(x @ d)
        count += len(x)
    return xx, xy, count


def fit_slope(parts):
    xx, xy, n = map(sum, zip(*parts))
    if n == 0 or not np.isfinite([xx, xy]).all() or xx <= np.finfo(float).eps * n:
        raise ValueError('cannot identify a train-only slope: insufficient variation in predicted change')
    return max(0., xy / xx)


def copy_frozen(src, dst, sha):
    if not dst.is_file():
        with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as tmp:
            with src.open('rb') as f:
                shutil.copyfileobj(f, tmp)
        if digest(Path(tmp.name)) != sha:
            Path(tmp.name).unlink()
            raise ValueError(f'{src} changed while copying')
        os.replace(tmp.name, dst)
    if digest(dst) != sha:
        raise ValueError(f'frozen copy {dst} has changed')
    return {'path': str(dst), 'sha256': sha}


@torch.inference_mode()
def collect(rows, model, device, folder):
    """Small prediction arrays only. Segments are fed separately to preserve temporal padding."""
    group = rows[0]['split']
    if group not in ('train', 'dev', 'calibration') or any(r['split'] != group for r in rows):
        raise ValueError('calibration cannot open this split')
    by_person = defaultdict(list)
    for r in rows:
        by_person[r['subject']].append(r)
    records, parts = [], []
    for sid, windows in by_person.items():
        path = folder / f'{group}-{sid}.json'
        if not path.is_file():
            entries, sums = [], []
            for r in windows:
                lr, target = reader_data(r, 'lr-au', device)
                center, _ = model(lr)
                mu = center.cpu().numpy().astype('float64') * 5.
                y = np.rint(target.cpu().numpy().astype('float64') * 5.)
                if group == 'train':
                    sums.append(slope_statistics(mu, y))
                else:
                    if not np.isfinite(y).all() or not np.isfinite(mu).all():
                        raise ValueError(f'{sid}/{r["clip"]}: incomplete evaluation window')
                    entries.append(dict(subject=sid, clip=r['clip'], reference=r['reference_window']=='1',
                                        y=y.tolist(), mu=mu.tolist()))
            json_write(path, list(map(sum, zip(*sums))) if group=='train' else entries)
        if group=='train':
            parts.append(read(path))
        else:
            for entry in read(path):
                for key in ('mu','y'):
                    entry[key] = np.asarray(entry[key])
                records.append(entry)
        print(f'{group} {sid}: {len(windows)} windows', flush=True)
    return parts if group=='train' else records


def local_configs(cal, slope):
    configs = []
    for name, factor in [('identity', 1.), ('train_slope', slope)]:
        for h in LAGS:
            scores = reference_scores(cal, 'signed_delta', h, slope=factor)
            for alpha in ALPHAS:
                configs.append(dict(arm=name, slope=factor, h=h, alpha=alpha, scores=scores,
                                    rank=math.ceil((len(scores)+1)*(1-alpha)), q=float(radius(scores,alpha=alpha))))
    return configs


@torch.inference_mode()
def add_initial(records, rows, configs, base_loader, hr, device, folder):
    """Evaluate F(X0) exactly once for any window supported in at least one arm."""
    by_clip = {(r['subject'], r['clip']): r for r in rows}
    needed = 0
    for record in records:
        mu = record['mu']
        needed_here = any(np.any(np.abs(signed_center(mu, c['h'], c['slope'])) > c['q'] + DIRECTION_TOL_GRADE)
                          for c in configs)
        # Only sign*initial inside strict support is consulted by evaluate().
        initial = np.zeros_like(mu)
        if needed_here:
            needed += 1
            sid, clip = record['subject'], record['clip']
            path = folder / f'init-{sid}-{clip}.json'
            if not path.is_file():
                lr = torch.from_numpy(rgb(by_clip[sid,clip]['lr'])).to(device)
                base = base_loader()
                projected = project(base(lr[None])[0], lr, 'blockmean4')
                value = hr(projected).cpu().numpy().astype('float64') * 5.
                json_write(path, value.tolist())
            initial = np.asarray(read(path))
            if initial.shape != mu.shape or not np.isfinite(initial).all():
                raise ValueError(f'{path}: invalid F(X0)')
        record.update(z0=initial, s=np.ones_like(mu))
    return needed


def summarize(records, configs):
    rows, persons = [], []
    for c in configs:
        for split, group in records.items():
            windows = set()
            def count(pair):
                if pair['active']:
                    windows.add((pair['subject'], pair['clip']))
            metric, by_subj = evaluate(group, c['scores'], 'signed_delta', c['h'], alpha=c['alpha'],
                                       slope=c['slope'], pair_log=count, direction_tol=DIRECTION_TOL_GRADE)
            setting = {k:c[k] for k in ('arm','slope','h','alpha','rank')}
            setting.update(split=split, q_grade=c['q'])
            rows.append(dict(**setting, ref_hits=metric['ref_hits_delta12'], subjects=metric['subjects'],
                             delta_width_grade=metric['delta_width'], pair_coverage=metric['delta_pair_coverage'],
                             support_rate=metric['support_rate'], active_rate=metric['active_rate'],
                             active=metric['active'], pairs=metric['pairs'], correct=metric['true_active'],
                             active_subjects=len({sid for sid,_ in windows}), active_windows=len(windows)))
            for sid, v in by_subj.items():
                persons.append(dict(**setting, subject=sid, active=v['active'], pairs=v['pairs'],
                                    correct=v['true_active'],supported=v['supported'],reference_hit=v['hits']['delta12']))
    return rows, persons


def anchor_results(records, q):
    hits = []
    for r in records:
        if r['reference']:
            hits.append(np.all(np.abs(r['y'] - r['mu']) <= q + 1e-10))
    return [int(sum(hits)), len(hits)]


def table(rows, slope, anchor, elapsed):
    lines = ['# 双 AU 读出器冻结与 AU12 差值重标定','',
             f'仅在训练窗上合并 h=4/8 的全部有效端点对，含静态对，拟合非负过原点最小二乘斜率 {slope:.6g}。'
             '斜率不能保证留出受试者上的变化幅值无偏。先把校正中心截入物理变化范围，再重新计算每个参考窗的残差最大值和顺序统计量。','',
             f'全局联合绝对锚点 α=0.10，半宽为 {5*anchor["q"]:.4f} 级。'
             f'八 AU 整窗覆盖为开发 {anchor["dev_hits"][0]}/{anchor["dev_hits"][1]}、校准拟合 {anchor["fit_hits"][0]}/{anchor["fit_hits"][1]}。','',
             '| 路径 | 跨度 | α (秩) | split | 半宽（级） | 整窗覆盖 | 支持率 | 激活率 | 激活/总对 | 涉及人/窗 | 真向/激活 |',
             '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append('| {arm} | {h} | {alpha:.2f} ({rank}) | {split} | {q_grade:.4f} | {ref_hits}/{subjects} | '
                     '{support_rate:.2%} | {active_rate:.2%} | {active}/{pairs} | {active_subjects}/{active_windows} | '
                     '{correct}/{active} |'.format(**r))
    lines.extend(['','主训练固定使用 h=8、α=0.10 的训练集斜率分支。h=4 与 α=0.20 用于敏感性分析，'
                  '覆盖率和激活率不能跨方案挑优再解读成原有覆盖承诺；α=0.20 的名义目标为 80%。'
                  '校准覆盖是拟合窗读数，开发集为先前选模的三人。既往已在同一校准队列探索分数与跨度；名义覆盖依赖固定设计和受试者可交换性，不能据此认定外部覆盖已得到验证。',f'本次耗时 {elapsed:.1f} 秒。'])
    return '\n'.join(lines)+'\n'


def run(a):
    start = time.monotonic()
    check_device(a.device)
    out, source = a.out.resolve(), a.balanced.resolve()
    baseline = a.baseline.resolve()
    original = (a.original or Path(read(baseline/'design.json')['previous'])).resolve()
    if any(out == p or out in p.parents or p in out.parents for p in (source,baseline,original)):
        raise ValueError('freeze output must be separate from all input directories')
    roster, previous, _ = baseline_metadata(baseline, original)
    prior, design, lock = (read(source / name) for name in ('protocol.json','design.json','reader_lock.json'))
    if (digest(source/'design.json')!=lock['design'] or digest(source/'protocol.json') != design['protocol']
        or design['subjects'] != roster['train'] or prior['training_policy']!=BALANCED_POLICY
        or prior['baseline_design']!=digest(baseline/'design.json') or previous['base_sha256']!=digest(a.base)
        or design['base_sha256']!=previous['base_sha256']):
        raise ValueError('balanced protocol/weights/base do not match recorded Stage 2 run')
    out.mkdir(parents=True, exist_ok=True)
    with (out/'.lock').open('a') as process_lock:
        fcntl.flock(process_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        signed = {}
        for kind in KINDS:
            path = source/'candidates'/kind/'temporal_diff'/'best.pt'
            checksum = lock['weights'][kind]
            if digest(path)!=checksum:
                raise ValueError(f'{path}: selected balanced weights changed')
            signed[kind]=copy_frozen(path,out/(kind+'.pt'),checksum)
        checked_metadata(out/'reader_lock.json',dict(weights=signed, design=lock['design'], subjects=roster['train']))
        rows, stamps = {}, {}
        events = read(baseline/'training_events.json')
        for g in ('train','dev','calibration'):
            rows[g],stamps[g]=cohort_rows(baseline if g=='train' else original,g,roster,events)
        if stamps['train']!=design['train'] or any(stamps[g]!=prior['evaluation_rosters'][g] for g in ('dev','calibration')):
            raise ValueError('original training windows or development/calibration references changed')
        checked_metadata(out/'inputs.json',dict(weights=lock['weights'],source_design=lock['design'],
                         base_sha256=previous['base_sha256'],windows=stamps,au_list=list(AUS),
                         methods=['joint_absolute','signed_delta'],primary=list(PRIMARY),
                         lags=list(LAGS),alphas=list(ALPHAS),cache_format=1))
        lr_model,hr_model=load_pair(source,lock['weights'],roster,a.device)
        cache=out/'cache'
        cache.mkdir(exist_ok=True)
        stats=collect(rows['train'],lr_model,a.device,cache)
        slope=fit_slope(stats)
        records={g:collect(rows[g],lr_model,a.device,cache) for g in ('dev','calibration')}
        cal=records['calibration']
        scores=reference_scores(cal,'joint_absolute',1)
        q=float(radius(scores))
        anchor=dict(method='joint_absolute',alpha=.10,rank=9,q=q/5,dev_hits=anchor_results(records['dev'],q),
                    fit_hits=anchor_results(cal,q))
        configs=local_configs(cal,slope)
        base=None
        def base_loader():
            nonlocal base
            if base is None:
                base=load_basicvsr(a.base,device=a.device,backend='upstream').eval().requires_grad_(False)
            return base
        for g in records:
            add_initial(records[g],rows[g],configs,base_loader,hr_model,a.device,cache)
        summary,individual=summarize({'dev':records['dev'],'calibration_fit':cal},configs)
        csv_out(out/'local_comparison.csv',summary)
        csv_out(out/'local_by_subject.csv',individual)
        json_write(out/'reference_scores.json',dict(anchor=scores,configs=configs,
                    train_slope_stats=dict(zip(roster['train'],stats)),units='AU grades 0-5; sums [xx,xy,n]'))
        winner=next(c for c in configs if c['arm']=='train_slope' and (c['h'],c['alpha'])==PRIMARY)
        local=dict(method='signed_delta',h=winner['h'],alpha=winner['alpha'],rank=winner['rank'],
                   slope=slope,q=winner['q']/5,au_index=A12,center_clamp=[-1,1],strict_tol=DIRECTION_TOL_GRADE/5)
        text=table(summary,slope,anchor,time.monotonic()-start)
        (out/'calibration.md').write_text(text,encoding='utf-8')
        checked_metadata(out/'calibration_lock.json',dict(schema=1,weights=signed,anchor=anchor,local=local,
                        units='normalized AU intensity [0,1], signed change [-1,1]',aus=list(AUS),train_subjects=roster['train'],
                        inputs_sha256=digest(out/'inputs.json'),refs_sha256=digest(out/'reference_scores.json')))
        print(text,flush=True)
        print(out/'calibration_lock.json',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=project_root())
    for arg in ('baseline','original','balanced','base','out'):
        p.add_argument('--'+arg,type=Path)
    p.add_argument('--device',type=torch.device,default=torch.device('cuda:0'))
    a=p.parse_args()
    a.baseline=a.baseline or a.project/'runs/disfa_repair_20261208_1129'
    a.balanced=a.balanced or a.project/'runs/disfa_balance_20261208_1447'
    a.base=a.base or a.project/'weights/Blind-Setting-X4/BasicVSR/net_g_300000.pth'
    a.out=a.out or a.project/'runs/disfa_frozen_20261208_1543'
    run(a)


if __name__=='__main__':
    main()
