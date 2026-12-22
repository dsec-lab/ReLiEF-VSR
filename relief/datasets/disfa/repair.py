"""DISFA stage-2 repair. This entry point has no test or restoration-training operation."""
import argparse
import csv
import fcntl
import gc
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from relief import project_root
from relief.core.basicvsr_backbone import load_basicvsr
from relief.core.shared_refinement import project
from relief.datasets.disfa.interval_study import comparison, evaluate, radius, reference_scores
from relief.datasets.disfa.repair_data import fixed_eval_rows, full_training
from relief.datasets.disfa.stage2 import check_device, read, selection_key, train_arm
from relief.datasets.disfa.stage2_metrics import health
from relief.evaluation.experiment import digest, load_model
from relief.study.fit import checked_metadata, json_write
from relief.training.train import reader_data

FLOOR = .25 / 5
KINDS = ('lr-au','hr-au')
ORIGINAL_PREP = {
    'data/align_window.py':'590a071137adde25a33a111e0fe575b17f8ed215cce2094b49578aab743b314c',
    'datasets/disfa/prepare_disfa_train.py':'fb2b69860c78fe28836f6484a717b3c689c8047edfe2bf487ee91805a8573071',
    'datasets/disfa/stage2_data.py':'a21711757b8996410499daae196963ff5880031a54082e9b0c5cba0d2ad6f45f'}


def dev_key(kind, result):
    if kind=='hr-au':
        return selection_key(kind,result)
    rise,fall=result['rise_acc'],result['fall_acc']
    if rise is None or fall is None:
        raise ValueError('development lacks a rise or a fall; balanced-direction checkpoint selection is undefined')
    direction=(rise+fall)/2
    # Three prespecified unitless components; temporal_diff is fixed before fitting.
    loss=(result['mae_0_5']/5 + (1-direction) + result['q90_spread'])/3
    return loss,result['mae_0_5']


def sources_for(design, roster, groups, labels_root):
    if not set(groups)<=set(('train','dev','calibration')):
        raise ValueError('requested a sealed split')
    labels,videos={},{}
    for group in groups:
        for sid in roster[group]:
            video=Path(design['raw_paths'][sid])
            if labels_root is not None:
                folder=labels_root/sid
            else:
                folder=None
                for parent in list(video.parents)[:4]:
                    choices=[p/sid for p in parent.iterdir() if p.name.casefold()=='actionunit_labels']
                    if len(choices)==1:
                        folder=choices[0]
                        break
            if folder is None or not folder.is_dir() or not video.is_file():
                raise ValueError(f'{sid}: raw source missing; for a wrapped release pass --labels-root /path/to/ActionUnit_Labels')
            labels[sid],videos[sid]=folder,video
    return labels,videos


@torch.inference_mode()
def predictions(group, rows, readers, base, device):
    if group not in ('dev','calibration') or any(r['split']!=group for r in rows):
        raise ValueError('interval comparison only accepts development and calibration')
    records={name:[] for name in readers}
    def units(value):
        return value.detach().cpu().numpy().astype(np.float64)*5
    for row in rows:
        lr,y=reader_data(row,'lr-au',device)
        # Every reader sees the same initialization. Compute it once per window.
        initial=project(base(lr.unsqueeze(0))[0],lr,'blockmean4')
        for name,(lr_model,hr_model) in readers.items():
            mu,scale=lr_model(lr)
            if not torch.isfinite(scale).all() or (scale<=0).any():
                raise ValueError('invalid LR scale')
            if name=='repair' and (scale<FLOOR-1e-7).any():
                raise ValueError('deployed checkpoint lost its LR scale floor')
            records[name].append(dict(subject=row['subject'],clip=row['clip'],reference=row['reference_window']=='1',
                                y=np.rint(units(y)),mu=units(mu),s=units(scale),z0=units(hr_model(initial))))
    return records


def csv_out(path, rows):
    with tempfile.NamedTemporaryFile('w',dir=path.parent,newline='',encoding='utf-8',delete=False) as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(f.name,path)


def display(value):
    return '—' if value is None else f'{value:.4f}'


def render_report(out,events,readers,rows,quantiles):
    lines=['# DISFA 阶段 2 定向复测','',
           '| 训练受试者 | 原窗口 | 全量通过/计划 | 上升对（旧→新） | 回落对（旧→新） |',
           '|---|---:|---:|---:|---:|']
    for sid,res in events.items():
        old,new=res['previous'],res['full']
        lines.append(f"| {sid} | {old['windows']} | {new['windows']}/{res['planned']} | {old['rises']} → {new['rises']} | {old['falls']} → {new['falls']} |")
    for event,name in [('rises','上升'),('falls','回落')]:
        old=sum(r['previous'][event] for r in events.values())
        new=sum(r['full'][event] for r in events.values())
        lines+=['',f"{name}窗内相邻变化对数由 {old} 变为 {new}，倍数 {display(new/old if old else None)}。"]
    lines+=['','## 开发集读出器（同三人、同窗口）','',
            '| 模型 | 8-AU MAE（0–5） | 方向准确率 | 上升 | 回落 | 上升对 | 回落对 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for name,r in readers.items():
        vals=[display(r[k]) for k in ('mae_0_5','direction_acc','rise_acc','fall_acc')]
        lines+=['| '+' | '.join([name,*vals,str(r['rises']),str(r['falls'])])+' |']
    for kind in KINDS:
        old,new=readers[kind+'/2259-temporal_diff'],readers[kind+'/full-temporal_diff']
        deltas=[display(new[k]-old[k] if old[k] is not None and new[k] is not None else None)
                for k in ('mae_0_5','direction_acc','rise_acc','fall_acc')]
        lines+=['',kind+' 全量方案减旧时序＋差分方案，依次为 MAE、方向、上升、回落：'+' / '.join(deltas)+'。']
    lines+=['','## 九人校准得到的倍数和半宽','',
            '| 方法 | 帧距 | 第 9 顺序统计量（分 AU 显示 AU12） | 单位 |',
            '|---|---:|---:|---|']
    for key,entry in quantiles.items():
        method,span=key.split('/')
        if method!='signed_delta' and span!='h1':
            continue
        q=entry['q']
        if isinstance(q,list):
            from relief.data.clips import AUS
            q=q[AUS.index(12)]
        unit='无量纲倍数' if 'scaled' in method else 'AU 强度等级'
        lines.append(f'| {method} | {span[1:]} | {display(q)} | {unit} |')
    lines+=['','## 区间与规则','',
            '强度和变化宽度均以 AU 强度等级计，变化量取值范围为 [−5,5]。宽度、支持率和激活率先按人求均值。激活数的分母为所有该跨度的窗内帧对；激活要求方向与 F 在投影 BasicVSR 初值上的变化一致。',
            '覆盖以每人一个预定 16 帧参考窗为单位，列出覆盖人数/人数。每 AU 法只校准各 AU 的窗内覆盖，八 AU 同时命中为描述性读数。signed_delta 校准 AU12 在单个固定跨度内的全部变化；各跨度之间没有同时覆盖承诺。',
            'dev 已参与选模；calibration_fit 包含用于拟合倍数的参考窗；calibration_loo 每次剩 8 人，90% 秩仍为 9，回退到全范围。它们都是本轮设计诊断。','',
            '| 分组 | 分数 | 帧距 | 8-AU 平均强度宽度 | AU12 强度宽度 | AU12 变化宽度 | 强度覆盖 AU12 / 八 AU（人数） | 变化覆盖（人数） | 严格支持率 | 实际激活率 | 激活对/总对 |',
            '|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|']
    for r in rows:
        def coverage(k):
            return '—' if r[k] is None else f"{r[k]}/{r['subjects']}"
        items=[r['split'],r['method'],str(r['lag']),display(r['eight_au_width']),display(r['au12_width']),display(r['delta_width']),
               coverage('ref_hits_au12')+' / '+coverage('ref_hits_joint8'),coverage('ref_hits_delta12'),
               display(r['support_rate']),display(r['active_rate']),f"{r['active']}/{r['pairs']}"]
        lines+=['| '+' | '.join(items)+' |']
    lines+=['','intervals.csv 另列实际激活的上升和回落数、与真值方向一致数、支持下界及初值限制后的下界。'
             '一次跨多帧的净下降仅支持两端的净回落，不能证明中间逐帧单调。']
    with tempfile.NamedTemporaryFile('w',dir=out,encoding='utf-8',delete=False) as f:
        f.write('\n'.join(lines)+'\n')
    os.replace(f.name,out/'report.md')


def verified_model(root, record, kind, arch, subjects, device):
    path=root/'candidates'/kind/arch/'best.pt'
    if digest(path)!=record:
        raise ValueError(f'{path}: weight digest mismatch')
    model,seen=load_model(path,kind,device)
    if seen!=set(subjects):
        raise ValueError(f'{path}: incorrect training roster')
    return model.requires_grad_(False)


def run(a):
    check_device(a.device)
    old=a.previous.resolve()
    if old==a.out.resolve() or old in a.out.resolve().parents or a.out.resolve() in old.parents:
        raise ValueError('previous run and repair outputs must be separate sibling trees')
    roster=read(Path(__file__).with_name('stage2_split.json'))
    origin=read(old/'design.json')
    old_selected=read(old/'selected.json')
    if (read(old/'split.json')!=roster or origin['subject_split']!=digest(old/'split.json')
        or old_selected['design']!=digest(old/'design.json') or digest(a.base)!=origin['base_sha256']
        or any(origin['source_sha256'].get(k)!=v for k,v in ORIGINAL_PREP.items())):
        raise ValueError('expected matching 2259 split, preparation geometry and BasicVSR initializer')
    package=Path(__file__).resolve().parents[2]
    active={g:roster[g] for g in ('train','dev','calibration')}
    a.encoder=origin['encoder']
    a.rate=origin['rate']
    a.epochs=origin['epochs']
    checked_metadata(a.out/'design.json',dict(roster=active,previous=str(old),previous_design=digest(old/'design.json'),
            previous_selection=digest(old/'selected.json'),base_sha256=digest(a.base),
            sources={str(p.relative_to(package)):digest(p) for p in sorted(package.rglob('*.py'))},
            epochs=a.epochs,rate=a.rate,encoder=a.encoder,device=str(a.device),torch=str(torch.__version__),
            scale_floor_0_5=5*FLOOR,train='all eligible nonoverlapping 16-frame windows',
            lr_selection='equal mean of MAE/5, 1-(rise+fall)/2, and (max q90-min q90)/(1+max q90) across dev persons',
            signed_score='max absolute error of AU12 signed difference per subject reference and lag',
            calibration='9 subject references; 90% rank 9; per-AU coverage marginal; no test stage'))
    sources=sources_for(origin,active,['train','dev'],a.labels_root)
    train,events=full_training(old,a.out,active,sources,a.device)
    json_write(a.out/'training_events.json',events)
    dev=fixed_eval_rows(old,'dev',active,sources)
    readers,weights={},{}
    for kind in KINDS:
        arm='temporal_diff'
        rec=train_arm(a,kind,arm,train,dev,scale_floor=FLOOR if kind=='lr-au' else 1e-4,dev_selector=dev_key)
        weights[kind]=rec['checkpoint_sha256']
        readers[kind+'/full-temporal_diff']=rec['health']
        for arch in dict.fromkeys([arm,old_selected['winners'][kind]]):
            previous=verified_model(old,old_selected['weights'][kind+'/'+arch],kind,arch,active['train'],a.device)
            readers[kind+'/2259-'+arch]=health(previous,dev,kind,a.device)
            del previous
    checked_metadata(a.out/'reader_lock.json',dict(weights=weights,design=digest(a.out/'design.json')))
    json_write(a.out/'dev_readers.json',readers)
    if a.stage=='train':
        return
    cal_sources=sources_for(origin,active,['calibration'],a.labels_root)
    cal=fixed_eval_rows(old,'calibration',active,cal_sources)
    lr,hr=[verified_model(a.out,weights[k],k,'temporal_diff',active['train'],a.device) for k in KINDS]
    gc.collect()
    if a.device.type=='cuda':
        torch.cuda.empty_cache()
    base=load_basicvsr(a.base,device=a.device,backend='upstream').eval().requires_grad_(False)
    previous_pair=[]
    for kind in KINDS:
        arch=old_selected['winners'][kind]
        previous_pair.append(verified_model(old,old_selected['weights'][kind+'/'+arch],kind,arch,active['train'],a.device))
    pairs={'repair':(lr,hr),'2259':previous_pair}
    dev_pred=predictions('dev',dev,pairs,base,a.device)
    cal_pred=predictions('calibration',cal,pairs,base,a.device)
    pair_fields=('split','method','lag','subject','clip','window_offset','end_offset','direction',
                 'g_0_5','initial_delta','truth_delta','active','required_floor_0_5')
    pair_path=a.out/'supported_pairs.csv'
    with tempfile.NamedTemporaryFile('w',dir=a.out,newline='',encoding='utf-8',delete=False) as stream:
        pair_writer=csv.DictWriter(stream,fieldnames=pair_fields)
        pair_writer.writeheader()
        rows,people,quantiles=comparison(dev_pred['repair'],cal_pred['repair'],pair_log=pair_writer.writerow)
        scores=reference_scores(cal_pred['2259'],'joint_scaled',1)
        key='2259_joint_scaled/h1'
        quantiles[key]=dict(scores=scores,rank=9,q=float(radius(scores)),loo_rank=9,loo_full_range=True)
        for group,records,loo in [('dev',dev_pred['2259'],False),('calibration_fit',cal_pred['2259'],False),
                                  ('calibration_loo',cal_pred['2259'],True)]:
            summary,by_person=evaluate(records,scores,'joint_scaled',1,loo,pair_log=pair_writer.writerow,
                                       split=group,label='2259_joint_scaled')
            rows.append(dict(split=group,method='2259_joint_scaled',lag=1,**summary))
            people[group+'/'+key]=by_person
    os.replace(stream.name,pair_path)
    csv_out(a.out/'intervals.csv',rows)
    json_write(a.out/'interval_subjects.json',people)
    json_write(a.out/'quantiles.json',quantiles)
    render_report(a.out,events,readers,rows,quantiles)
    print(a.out/'report.md',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['train','all'],nargs='?',default='all')
    parser.add_argument('--project',type=Path,default=project_root())
    parser.add_argument('--previous',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--base',type=Path)
    parser.add_argument('--labels-root',type=Path,help='ActionUnit_Labels directory if stored separately')
    parser.add_argument('--device',default='cuda:0')
    a=parser.parse_args()
    a.device=torch.device(a.device)
    a.previous=a.previous or a.project/'runs/disfa_stage2_20261207_2259'
    a.out=a.out or a.project/'runs/disfa_repair_20261208_1129'
    a.base=a.base or a.project/'weights/Blind-Setting-X4/BasicVSR/net_g_300000.pth'
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'.run.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a)


if __name__=='__main__':
    main()
