"""Train and qualify DISFA action readers with a prospective, sealed six-person test."""
import argparse
import fcntl
import gc
import json
import os
from pathlib import Path
import random
import tempfile
import time

import torch
from relief import project_root
from relief.core.basicvsr_backbone import load_basicvsr
from relief.core.temporal_au import make_reader, reader_loss
from relief.datasets.disfa.activity_sampling import BALANCED_POLICY, TrainingActivity
from relief.datasets.disfa.stage2_data import WINDOWS, find_release, freeze_ids, prepare_split
from relief.datasets.disfa.stage2_metrics import boot, box_health, calibrate, compare_direction, health
from relief.evaluation.experiment import digest, load_model
from relief.study.fit import checked_metadata, json_write
from relief.training.basicvsr_run import safe_torch_save
from relief.training.train import reader_data, seed_all

ARMS = ('frame','temporal','temporal_diff')
KINDS = ('lr-au','hr-au')
SEED = 7401


def read(path):
    return json.loads(path.read_text())


def selection_key(kind, result):
    if kind=='lr-au':
        return (result['nll'],result['mae_0_5'])
    acc=result['direction_acc']
    return (-(acc if acc is not None else -1.),result['mae_0_5'])


def peak_start(device):
    if device.type=='cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def peak_read(device):
    if device.type!='cuda':
        return None
    torch.cuda.synchronize(device)
    return dict(allocated_MiB=torch.cuda.max_memory_allocated(device)/2**20,
                reserved_MiB=torch.cuda.max_memory_reserved(device)/2**20)


def train_arm(a,kind,arch,train,dev, *, scale_floor=1e-4, dev_selector=None, activity_balanced=False):
    root=a.out/'candidates'/kind/arch
    if set(r['split'] for r in train)!={'train'} or set(r['split'] for r in dev)!={'dev'}:
        raise ValueError('training accepts train and dev inputs only')
    if activity_balanced:
        roster = read(Path(__file__).with_name('stage2_split.json'))
        if arch != 'temporal_diff' or kind not in KINDS:
            raise ValueError('activity-balanced training is for the temporal_diff LR/HR readers')
        if ({r['subject'] for r in train} != set(roster['train'])
                or {r['subject'] for r in dev} != set(roster['dev'])):
            raise ValueError('activity-balanced training requires the frozen 9 train / 3 dev split')
    if root.exists():
        info=read(root/'dev.json')
        if info.get('training_policy') != (BALANCED_POLICY if activity_balanced else None):
            raise ValueError('cached reader uses a different training policy')
        if activity_balanced and info.get('design_sha256') != digest(a.out/'design.json'):
            raise ValueError('cached balanced reader belongs to a different design')
        if info['checkpoint_sha256']!=digest(root/'best.pt'):
            raise ValueError('candidate checkpoint was altered')
        return info
    sampler = TrainingActivity(train) if activity_balanced else None
    if sampler is not None:
        print(json.dumps(dict(kind=kind, training_population=sampler.pool,
                              training_policy=BALANCED_POLICY)), flush=True)
    loss_weights = ({key: BALANCED_POLICY[key] for key in ('positive_weight', 'change_weight')}
                    if activity_balanced else {})
    root.parent.mkdir(parents=True,exist_ok=True)
    gc.collect()
    if a.device.type=='cuda':
        torch.cuda.empty_cache()
    seed_all(SEED)
    model=make_reader(kind,arch,imagenet=a.encoder=='imagenet',scale_floor=scale_floor).to(a.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.rate)
    best=None
    log=[]
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        stage=Path(tmp)/'arm'
        stage.mkdir()
        for epoch in range(1,a.epochs+1):
            model.train()
            if sampler is None:
                order=list(train)
                random.Random(SEED+epoch).shuffle(order)
            else:
                order, draw = sampler.epoch(SEED + epoch)
            peak_start(a.device)
            started=time.monotonic()
            total=0.
            for row in order:
                frames,y=reader_data(row,kind,a.device)
                optimizer.zero_grad(set_to_none=True)
                loss=reader_loss(model(frames),y,arch=='temporal_diff',**loss_weights)
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite training objective')
                loss.backward()
                optimizer.step()
                total+=loss.item()
            peak=peak_read(a.device)
            elapsed=time.monotonic()-started
            result=health(model.eval(),dev,kind,a.device,dev_scale_stability=dev_selector is not None and kind=='lr-au')
            key=selection_key(kind,result) if dev_selector is None else dev_selector(kind,result)
            if best is None or key<best:
                best,chosen,epoch_best=key,result,epoch
                safe_torch_save(stage/'best.pt',dict(model=model.state_dict(),meta=dict(stage=kind,
                    architecture=arch,scale_floor=scale_floor,subjects=sorted({r['subject'] for r in train}),dataset='disfa',
                    epoch=epoch,seed=SEED,design_sha256=digest(a.out/'design.json'))))
            entry=dict(kind=kind,architecture=arch,epoch=epoch,train_loss=total/len(order),
                       train_seconds=elapsed,peak=peak,dev_mae=result['mae_0_5'],
                       dev_direction=result['direction_acc'],dev_nll=result['nll'])
            if sampler is not None:
                entry['training_draw'] = draw
            if dev_selector is not None:
                entry.update(selection_key=list(key), q90_by_subject=result.get('subject_window_q90'),
                             rise_acc=result['rise_acc'], fall_acc=result['fall_acc'])
            log.append(entry)
            print(json.dumps(entry),flush=True)
        peaks=[r['peak'] for r in log if r['peak'] is not None]
        info=dict(best_epoch=epoch_best,health=chosen,history=log,checkpoint_sha256=digest(stage/'best.pt'),
                  peak_train_MiB={k:max(p[k] for p in peaks) for k in peaks[0]} if peaks else None)
        if activity_balanced:
            info.update(training_policy=BALANCED_POLICY, training_population=sampler.pool,
                        design_sha256=digest(a.out/'design.json'))
        json_write(stage/'dev.json',info)
        stage.rename(root)
    return info


def select(a,train,dev):
    if (a.out/'selected.json').exists():
        return
    from relief.data.clips import AUS, labels
    import numpy as np
    counts={}
    for row in train:
        y=labels(row['au'],16)
        delta=np.diff(y[:,AUS.index(12)])
        person=counts.setdefault(row['subject'],dict(windows=0,active_windows=0,rises=0,falls=0,static=0))
        person['windows']+=1
        person['active_windows']+=int((y[:,AUS.index(12)]>0).any())
        for name,mask in [('rises',delta>0),('falls',delta<0),('static',delta==0)]:
            person[name]+=int(mask.sum())
    checked_metadata(a.out/'training_events.json',counts)
    chosen={}
    candidates={}
    for kind in KINDS:
        records={arch:train_arm(a,kind,arch,train,dev) for arch in ARMS}
        # The frame-only reader is a prespecified control. A deployment reader must use a time window.
        winner=min(('temporal','temporal_diff'),key=lambda arch:selection_key(kind,records[arch]['health']))
        for arch,record in records.items():
            record['paired_vs_frame']=compare_direction(record['health'],records['frame']['health'])
            candidates[f'{kind}/{arch}']=record
        chosen[kind]=winner
    json_write(a.out/'development.json',candidates)
    locked={name:digest(a.out/'candidates'/name/'best.pt') for name in candidates}
    json_write(a.out/'selected.json',dict(winners=chosen,weights=locked,
            design=digest(a.out/'design.json'),development=digest(a.out/'development.json')))


def selected(a):
    s=read(a.out/'selected.json')
    if s['design']!=digest(a.out/'design.json') or s['development']!=digest(a.out/'development.json'):
        raise ValueError('selected readers belong to a changed design or development report')
    for name,value in s['weights'].items():
        if value!=digest(a.out/'candidates'/name/'best.pt'):
            raise ValueError('selected/comparator weights changed')
    return s


def load(a,kind,arch):
    model,subjects=load_model(a.out/'candidates'/kind/arch/'best.pt',kind,a.device)
    if subjects!=set(read(a.out/'split.json')['train']):
        raise ValueError('reader trained on the wrong people')
    return model.requires_grad_(False)


def freeze(a, roster, sources):
    s=selected(a)
    if (a.out/'freeze.json').exists():
        verify_frozen(a)
        return
    rows=prepare_split('calibration',roster,sources,a.out,a.device)
    lr=load(a,'lr-au',s['winners']['lr-au'])
    cal=calibrate(lr,rows,a.device)
    cal['reader_sha256']=s['weights']['lr-au/'+s['winners']['lr-au']]
    checked_metadata(a.out/'calibration.json',cal)
    json_write(a.out/'freeze.json',{n:digest(a.out/n) for n in
        ('split.json','design.json','selected.json','calibration.json')})
    print('Frozen readers and calibration. Test is still sealed.',flush=True)


def verify_frozen(a):
    selected(a)
    f=read(a.out/'freeze.json')
    if set(f)!={'split.json','design.json','selected.json','calibration.json'} or any(
            digest(a.out/k)!=v for k,v in f.items()):
        raise ValueError('frozen bundle mismatch')


def fmt(x,digits=4):
    return '—' if x is None else f'{x:.{digits}f}'


def report(a):
    output=a.out/'report.md'
    records=read(a.out/'development.json')
    s=selected(a)
    lines=['# DISFA 双 AU 预测器体检','',
           '开发集受试者等权。方向准确率仅对标注变化的 AU12 相邻帧对计算，平预测记错。','',
           '| 读出器 | 架构 | 选中轮 | 8-AU MAE (0–5) | 上升正确率 | 回落正确率 | 方向正确率 | 上升/回落对数 | LR NLL | 单次训练峰值 allocated/reserved (MiB) |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,rec in records.items():
        kind,arch=name.split('/')
        h=rec['health']
        peak=rec['peak_train_MiB']
        pm='—' if peak is None else f"{peak['allocated_MiB']:.1f}/{peak['reserved_MiB']:.1f}"
        star='（选中）' if arch==s['winners'][kind] else ''
        lines.append(f"| {kind} | {arch}{star} | {rec['best_epoch']} | {fmt(h['mae_0_5'])} | {fmt(h['rise_acc'])} | {fmt(h['fall_acc'])} | {fmt(h['direction_acc'])} | {h['rises']}/{h['falls']} | {fmt(h['nll'])} | {pm} |")
    calfile=a.out/'calibration.json'
    event_file=a.out/'training_events.json'
    if event_file.exists():
        events=list(read(event_file).values())
        lines+=['', '训练集中原始 AU12 变化对：上升 {}，回落 {}，静态 {}。'.format(
            *[sum(r[k] for r in events) for k in ('rises','falls','static')])]
    if calfile.exists():
        cal=read(calfile)
        lines+=['','## 共形校准','',f"9 人，秩 {cal['rank']}，联合区间倍数 {cal['multiplier']:.6f}。留一后只有 8 人，90% 区间覆盖全范围。",'',
                '| 校准受试者 | 联合最大标准化残差 | 标准化残差中位数 | 平均尺度 (0–5) | 去掉此人后其余最大值（描述性） |','|---|---:|---:|---:|---:|']
        for row in cal['calibration']:
            lines.append('| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |'.format(row['subject'],row['score'],
                row['median_z'],row['mean_scale_0_5'],row['remaining_max_descriptive']))
    audit_rows = []
    roster = read(a.out/'split.json')
    for group, subjects in roster.items():
        if group == 'test' and not (a.out/'final.json').is_file():
            continue
        for sid in subjects:
            audit_file = a.out/'data'/group/sid/'alignment_audit.json'
            if audit_file.is_file():
                audit_rows.append(read(audit_file))
    if audit_rows:
        lines.extend(['', '## 窗口对齐与排除', '',
                      '指标针对可对齐窗口。各组使用同一几何与参考窗规则。', '',
                      '| 分组 | 受试者 | 计划窗口 | 通过 | 排除 | 仅轮廓放宽 | 重新定位裁剪 | 参考窗 |',
                      '|---|---|---:|---:|---:|---:|---:|---|'])
        for audit in audit_rows:
            lines.append('| {split} | {subject} | {windows_planned} | {windows_aligned} | '
                         '{windows_excluded} | {geometry_routes[contour_only]} | {geometry_routes[refit]} | {reference} |'.format(**audit))
    final=a.out/'final.json'
    if final.exists():
        res=read(final)
        lines+=['','## 封存测试（一次性）','',
                '| 读出器 | 8-AU MAE (0–5) | 上升正确率 | 回落正确率 | 方向正确率 | 有事件人数 | 上升/回落对数 |',
                '|---|---:|---:|---:|---:|---:|---:|']
        for name,h in res['readers'].items():
            lines.append(f"| {name} | {fmt(h['mae_0_5'])} | {fmt(h['rise_acc'])} | {fmt(h['fall_acc'])} | {fmt(h['direction_acc'])} | {h['direction_subjects']} | {h['rises']}/{h['falls']} |")
        box=res['intervals']
        paired=res['hr_paired_vs_frame']
        lines+=['',f"HR 相对单帧方向准确率差 {fmt(paired['delta'])}，受试者配对 Bootstrap 95% 区间 {paired['paired_subject_ci95']}。",
                f"HR 所选模型方向准确率达到 80% 的观测目标：{res['hr_80_percent_observed']}。受试者 Bootstrap 95% 区间 {res['hr_direction_subject_ci95']}。",
                f"相对单帧方向增益的配对 95% 区间下界大于零：{res['hr_gain_supported']}。仅 6 人时区间不确定性较大。",
                f"联合覆盖 {box['reference_hits']}/{box['subjects']}（每人一窗）。8-AU 平均区间宽度 {fmt(box['width_0_5'])}，AU12 宽度 {fmt(box['width12_0_5'])}（0–5）。",
                f"AU12 相邻帧严格分离比例 {fmt(box['separated_fraction'])}，与投影 BasicVSR 初值方向一致且规则激活的比例 {fmt(box['active_fraction'])}。两者均按受试者等权，分母含所有相邻对。",
                '6 名测试受试者只提供一个小样本覆盖读数。激活率报告实际分子、分母，尚无预设频率及格线。','',
                '| 受试者 | 参考窗覆盖 | 分离对/相邻对 | 激活对/相邻对 |','|---|---|---:|---:|']
        for sid,p in sorted(box['per_subject'].items()):
            lines.append(f"| {sid} | {p['reference_hit']} | {p['separated']}/{p['pairs']} | {p['active']}/{p['pairs']} |")
    else:
        lines+=['','测试集封存。']
    with tempfile.NamedTemporaryFile('w',dir=a.out,delete=False,encoding='utf-8') as stream:
        stream.write('\n'.join(lines)+'\n')
    os.replace(stream.name,output)
    print(output,flush=True)


def final_once(a,roster,sources):
    verify_frozen(a)
    if (a.out/'final.json').exists():
        if read(a.out/'final.json')['freeze_sha256']!=digest(a.out/'freeze.json'):
            raise ValueError('final result belongs to a different freeze')
        return
    if (a.out/'test.started').exists():
        raise RuntimeError('Final scoring already started; partial run remains sealed. Inspect its log.')
    s=selected(a)
    rows=prepare_split('test',roster,sources,a.out,a.device)
    gc.collect()
    if a.device.type=='cuda':
        torch.cuda.empty_cache()
    lr=load(a,'lr-au',s['winners']['lr-au'])
    hr=load(a,'hr-au',s['winners']['hr-au'])
    frame=hr if s['winners']['hr-au']=='frame' else load(a,'hr-au','frame')
    base=load_basicvsr(a.base,device=a.device,backend='upstream').requires_grad_(False)
    with (a.out/'test.started').open('x') as stream:
        stream.write(digest(a.out/'freeze.json')+'\n')
    hr_health=health(hr,rows,'hr-au',a.device)
    frame_health=hr_health if frame is hr else health(frame,rows,'hr-au',a.device)
    acc=hr_health['direction_acc']
    gain=compare_direction(hr_health,frame_health)
    confidence=gain['paired_subject_ci95']
    values=dict(readers=dict(LR=health(lr,rows,'lr-au',a.device),HR=hr_health,HR_frame=frame_health),
                hr_80_percent_observed=(acc>=.80) if acc is not None else None,
                hr_direction_subject_ci95=boot([p['direction_acc'] for p in hr_health['per_subject']]),
                hr_paired_vs_frame=gain,hr_gain_supported=confidence[0]>0 if confidence is not None else None,
                intervals=box_health(lr,hr,base,rows,read(a.out/'calibration.json')['multiplier'],a.device),
                freeze_sha256=digest(a.out/'freeze.json'))
    json_write(a.out/'final.json',values)


def check_device(device):
    if device.type == 'cuda' and (not torch.cuda.is_available() or torch.cuda.device_count() != 1
                                 or os.environ.get('CUDA_VISIBLE_DEVICES') != '0'
                                 or device.index not in (0, None)):
        raise ValueError('use CUDA_VISIBLE_DEVICES=0 and --device cuda:0 for a GPU-0-only run')


def preparation_options(a):
    previous = getattr(a, 'from_run', None)
    if previous is None and not getattr(a, 'fresh_frames', False):
        candidate = a.project / 'runs/disfa_stage2_20261207_2210'
        previous = candidate if candidate.is_dir() else None
    if previous is not None:
        if previous.resolve() == a.out.resolve():
            raise ValueError('new and previous output directories must differ')
        if not previous.is_dir():
            raise ValueError(f'previous run directory does not exist: {previous}')
        return {'previous_run': previous}
    return {}


def run(a):
    labels,videos=find_release(a.project,a.raw)
    roster=freeze_ids(list(labels))
    committed=read(Path(__file__).with_name('stage2_split.json'))
    if roster!=committed:
        raise ValueError('local inventory differs from the frozen DISFA identities; check the release before proceeding')
    checked_metadata(a.out/'split.json',roster)
    if a.stage=='split':
        print(a.out/'split.json'); return
    package=Path(__file__).resolve().parents[2]
    # Bind code, preprocessing, baseline weights and training settings before comparing architectures.
    src={str(p.relative_to(package)):digest(p) for p in sorted(package.rglob('*.py'))}
    check_device(a.device)
    # The geometry and split must match between a training-subject preflight and the full run.
    if (a.out/'design.json').exists() and not (a.out/'preparation_design.json').exists():
        raise ValueError('older study directory; use the new default output and --from-run for cache reuse')
    preparation = dict(source_sha256=src, split_sha256=digest(a.out/'split.json'),
                       window_counts=WINDOWS, alignment='strict-then-in-frame-similarity-v1')
    checked_metadata(a.out/'preparation_design.json', preparation)
    if a.stage == 'prepare-subject':
        if a.subject not in roster['train']:
            raise ValueError('prepare-subject may only open a frozen training subject')
        if (a.out/'selected.json').exists():
            raise ValueError('training selection is already frozen; use the existing audit')
        prepare_split('train', roster, (labels,videos), a.out, a.device,
                      only_subject=a.subject, **preparation_options(a))
        print(a.out/'data'/'train'/a.subject/'alignment_audit.json', flush=True)
        return
    if not a.base.is_file():
        raise ValueError(f'activation audit needs the frozen BasicVSR weights: {a.base}')
    checked_metadata(a.out/'design.json',dict(subject_split=digest(a.out/'split.json'),source_sha256=src,
        preparation_sha256=digest(a.out/'preparation_design.json'),
        base_sha256=digest(a.base),raw_paths={s:str(v.resolve()) for s,v in videos.items()},
        window_counts=WINDOWS,window_length=16,alpha=.10,epochs=a.epochs,rate=a.rate,seed=SEED,
        device=str(a.device),gpu=torch.cuda.get_device_name(0) if a.device.type=='cuda' else None,
        device_visibility=os.environ.get('CUDA_VISIBLE_DEVICES') if a.device.type=='cuda' else None,
        encoder=a.encoder,torch=str(torch.__version__),arms=list(ARMS),delta_weight=.5,
        nonzero_delta_weight=4.,selection='Deploy temporal or temporal_diff; single-frame comparator only. LR: dev subject-balanced NLL; HR: dev subject-balanced AU12 changing-pair accuracy; tiebreak MAE, earlier epoch/arm',
        reference='first eligible aligned window in the subject-specific label-blind draw',
        augmentation='one fixed similarity transform per window, no flips, no temporal reordering'))
    if a.stage=='report':
        report(a); return
    if a.stage in ('all','train') and not (a.out/'selected.json').exists():
        # Validate required software/weights before the expensive video preparation.
        if a.encoder=='imagenet':
            from torchvision.models import ResNet18_Weights
            ResNet18_Weights.DEFAULT.get_state_dict(progress=True,check_hash=True)
        load_basicvsr(a.base,device='cpu',backend='upstream')
        options = preparation_options(a)
        sets=[prepare_split(g,roster,(labels,videos),a.out,a.device,**options) for g in ('train','dev')]
        select(a,*sets)
    if a.stage in ('all','calibrate'):
        freeze(a,roster,(labels,videos))
        report(a)
    if a.stage in ('all','test'):
        final_once(a,roster,(labels,videos))
    report(a)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['split','prepare-subject','train','calibrate','test','report','all'],default='all',nargs='?')
    p.add_argument('--project',type=Path,default=project_root())
    p.add_argument('--raw',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--subject', help='one frozen training identity, only for prepare-subject')
    cache = p.add_mutually_exclusive_group()
    cache.add_argument('--from-run', type=Path, help='previous 2210 run for matching strict-pass train/dev clips')
    cache.add_argument('--fresh-frames', action='store_true', help='prepare every window from raw frames')
    p.add_argument('--base',type=Path)
    p.add_argument('--encoder',choices=['imagenet','random'],default='imagenet')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--rate',type=float,default=0.0001)
    a=p.parse_args()
    if (a.stage=='prepare-subject') != bool(a.subject):
        p.error('--subject is required only for prepare-subject')
    if a.epochs<1 or not 0<a.rate<1:
        p.error('invalid training configuration')
    a.device=torch.device(a.device)
    a.base=a.base or a.project/'weights/Blind-Setting-X4/BasicVSR/net_g_300000.pth'
    a.out=a.out or a.project/'runs/disfa_stage2_20261207_2259'
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'.run.lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a)


if __name__=='__main__':
    main()
