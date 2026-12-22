"""Capacity measurement and training of a common three-domain restorer on GPU 0."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from relief import project_root
from relief.core.relief_vsr_core import RefinementConfig
from relief.datasets.disfa.stage2 import check_device
from relief.evaluation.experiment import digest
from relief.study.data import balanced_epoch
from relief.study.fit import checked_metadata, json_write
from relief.training.basicvsr_run import safe_torch_save
from relief.training.train import seed_all

VERSION = '20261208_1543'
DOMAINS = ('disfa', 'dfew', 'vfhq')
GIB = 1024**3


def read(path):
    return json.loads(path.read_text())


def sizes(clips):
    counts = {d: Counter(c.split for c in clips if c.domain == d) for d in DOMAINS}
    if any(set(x) != {'train', 'dev'} or min(x.values()) < 1 for x in counts.values()):
        raise ValueError('expected nonempty train/dev rosters in each domain')
    return counts


def schedule(a, clips):
    counts = sizes(clips)
    per_domain = a.steps or math.ceil(a.passes * max(v['train'] for v in counts.values()) / a.epochs)
    return per_domain


def train_windows(a, clips, epoch):
    rng = random.Random(a.seed + epoch)
    for c in balanced_epoch(clips, schedule(a, clips), epoch, a.seed):
        n = min(c.length, a.frames)
        yield c, rng.randrange(c.length - n + 1), n


def dev_windows(a, clips):
    for d in DOMAINS:
        pool = sorted((c for c in clips if c.split == 'dev' and c.domain == d),
                      key=lambda c: (c.group, c.name))
        random.Random(f'{a.seed}/dev/{d}').shuffle(pool)
        for c in pool[:a.dev_clips or None]:
            n = min(c.length, a.frames)
            yield c, (c.length - n)//2, n


def profile_windows(a, clips):
    """Exercise the actual largest training T,H,W in each domain, and all incomparable shapes."""
    from relief.study.stage3_data import stage3_shape
    for d in DOMAINS:
        reps = {}
        for c in sorted((c for c in clips if c.domain == d and c.split == 'train'),
                        key=lambda c: (c.group, c.name)):
            shape = (min(a.frames, c.length), *stage3_shape(c))
            reps.setdefault(shape, c)
        for shape, c in sorted(reps.items()):
            if any(other != shape and all(o >= s for o, s in zip(other, shape)) for other in reps):
                continue
            yield c, (c.length - shape[0])//2, shape[0]


def prepare_keep(a, clips):
    from relief.baselines.keep_bridge import prepare_keep_window
    from relief.study.stage3_data import stage3_shape
    cli = { (c.domain,c.group,c.name): c for c in clips }
    def key(item):
        c, start, n = item
        return c.domain, c.group, c.name, start, n
    keys = set(map(key, dev_windows(a, clips)))
    if not a.dev_only:
        keys.update(map(key, profile_windows(a, clips)))
        for epoch in range(1, a.epochs + 1):
            keys.update(map(key, train_windows(a, clips, epoch)))
    estimate = sum(48 * n * math.prod(stage3_shape(cli[d,g,i])) for d,g,i,s,n in keys)
    print(f'KEEP matched windows={len(keys)}; uncompressed RGB8 payload approximately {estimate/GIB:.1f} GiB before reuse.', flush=True)
    if a.estimate_only:
        return
    for i,(d,g,name,start,n) in enumerate(sorted(keys),1):
        prepare_keep_window(cli[d,g,name],start,n,a.keep_cache,a.keep_checkout,a.keep_python)
        if i == len(keys) or i % 25 == 0:
            print(f'KEEP prepared {i}/{len(keys)}', flush=True)


def design(a, paths, clips):
    lock = read(a.lock)
    inputs = a.lock.parent/'inputs.json'
    if (lock['inputs_sha256'] != digest(inputs) or read(inputs)['base_sha256']!=digest(a.base)
        or lock['refs_sha256'] != digest(a.lock.parent/'reference_scores.json')
        or (lock['anchor']['method'],lock['anchor']['alpha'],lock['local']['h'],lock['local']['alpha']) != ('joint_absolute',.1,8,.1)):
        raise ValueError('inconsistent calibration lock, frozen reference scores or BasicVSR/SPyNet weights')
    package = Path(__file__).resolve().parents[2]
    sha = hashlib.sha256()
    for top in ('relief', 'third_party/BasicSR/basicsr/archs', 'basicsr_integration'):
        for p in sorted((package/top).rglob('*.py')):
            sha.update(str(p.relative_to(package)).encode()+bytes.fromhex(digest(p)))
    archive = {'schema':1,'release':VERSION,'source_sha256':sha.hexdigest(),
               'fold':a.fold,'manifests':{d:digest(p) for d,p in paths.items()},
               'lock_sha256':digest(a.lock),'base_sha256':digest(a.base),'backbone':a.backbone,
               'seed':a.seed,'frames':a.frames,'epochs':a.epochs,'steps_per_domain':schedule(a,clips),
               'dev_clips':a.dev_clips,'counts':sizes(clips),'lr':a.lr,'config':asdict(a.cfg),
               'torch':str(torch.__version__),'dev_selection':'lowest equal-domain mean log(group-balanced MSE / projected initializer MSE) among trained epochs'}
    if a.backbone == 'keep':
        from relief.baselines.keep_bridge import keep_cache_identity
        archive['keep_identity'] = keep_cache_identity(a.keep_cache)
    return archive


def update(system, opt, item, stress=False):
    opt.zero_grad(set_to_none=True)
    loss, trace = system.step(*item, stress=stress)
    if loss.ndim != 0 or not bool(torch.isfinite(loss).detach()):
        raise FloatingPointError('training objective is not a finite scalar')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(system.model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return loss.detach().item(), trace, float(norm)


def rank_width(results):
    ok = [r['width'] for r in results if r['status'] == 'ok' and r['peak_reserved'] <= r['limit']]
    return max(ok) if ok else None


def measure(a, clips):
    from relief.study.fit import Stage3System
    seed_all(a.seed)
    free, total = torch.cuda.mem_get_info()
    info = dict(width=a.width, device=torch.cuda.get_device_name(0), free_before=free,total=total,
                limit=int(free-max(2*GIB, .10*total)), trials=[])
    torch.cuda.reset_peak_memory_stats()
    try:
        system = Stage3System(a, clips)
        info['lpips_sha256']=system.lpips_sha256
        opt = torch.optim.AdamW(system.model.parameters(),lr=a.lr)
        for item in profile_windows(a,clips):
            c,start,n = item
            torch.cuda.synchronize()
            tick=perf_counter()
            _,trace,_ = update(system,opt,item,stress=True)
            torch.cuda.synchronize()
            stress_sec=perf_counter()-tick
            if len([r for r in trace if 'loss' in r]) != 3:
                raise RuntimeError('memory probe did not execute three replay losses')
            tick=perf_counter()
            _,trace,_=update(system,opt,item)
            torch.cuda.synchronize()
            train_sec=perf_counter()-tick
            system.model.eval()
            tick=perf_counter()
            with torch.no_grad():
                system.profile_evaluation(*item)
            torch.cuda.synchronize()
            dev_sec=perf_counter()-tick
            system.model.train()
            info['trials'].append(dict(domain=c.domain,group=c.group,clip=c.name,start=start,frames=n,
                stress_seconds=stress_sec,train_seconds=train_sec,dev_seconds=dev_sec,
                train_rounds=sum('loss' in r for r in trace), allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved()))
        info['status']='ok'
    except torch.OutOfMemoryError as exc:
        info.update(status='oom',error=str(exc))
    info.update(peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
    json_write(a.out/'capacity'/f'w{a.width}.json',info)
    print(f"width={a.width} status={info['status']} allocated={info['peak_allocated']/GIB:.2f} GiB reserved={info['peak_reserved']/GIB:.2f} GiB safety-limit={info['limit']/GIB:.2f} GiB",flush=True)


def estimate(a,clips,measurement):
    steps=schedule(a,clips)
    dev_counts=Counter(c.domain for c,_,_ in dev_windows(a,clips))
    seconds=0
    for d in DOMAINS:
        trials=[v for v in measurement['trials'] if v['domain']==d]
        seconds+=steps*max(v['train_seconds'] for v in trials)
        seconds+=dev_counts[d]*max(v['dev_seconds'] for v in trials)
    return dict(planned_updates=3*steps*a.epochs,validation_windows_per_epoch=dict(dev_counts),
                estimated_training_hours=seconds*a.epochs/3600,
                basis='Observed normal updates and validation after stress warmup, at the sampled largest training shapes. Excludes cache preparation, checkpoints and contention.')


def profile(a,clips,stamp):
    results=[]
    # Separate processes release the full caching allocator, weights and CUDA context between widths.
    # Conflicts in files/configuration are not OOMs and must propagate.
    for width in (64,96):
        args=[sys.executable,'-m','relief.study.stage3','measure',*sys.argv[2:],'--width',str(width)]
        subprocess.run(args,check=True)
        results.append(read(a.out/'capacity'/f'w{width}.json'))
    chosen=rank_width(results)
    info=dict(design_sha256=stamp,selected_width=chosen,trials=results)
    if chosen:
        info.update(estimate(a,clips,next(r for r in results if r['width']==chosen)))
    json_write(a.out/'capacity.json',info)
    if not chosen:
        raise RuntimeError(f'Neither width has the required free-memory margin; see {a.out}/capacity.json')
    print(f"Selected width {chosen}. {info['planned_updates']} updates. Estimated GPU time {info['estimated_training_hours']:.2f} hours for this fold/backbone. See {a.out}/capacity.json",flush=True)


@torch.no_grad()
def evaluate(a,sysmodel,clips):
    sysmodel.model.eval()
    groups={d:defaultdict(list) for d in DOMAINS}
    for c,start,n in dev_windows(a,clips):
        vals=tuple(map(float,sysmodel.validation(c,start,n)))
        if len(vals)!=2 or not all(math.isfinite(v) and v>=0 for v in vals):
            raise FloatingPointError(f'invalid development error for {c.domain}/{c.name}')
        groups[c.domain][c.group].append(vals)
    domains={}
    for d,by_group in groups.items():
        mse,initial=np.mean([np.mean(rows,axis=0) for rows in by_group.values()],axis=0)
        domains[d]=dict(mse=float(mse),initial_mse=float(initial),groups=len(by_group))
    score=float(np.mean([math.log(max(x['mse'],1e-15)/max(x['initial_mse'],1e-15)) for x in domains.values()]))
    return score,domains


def checkpoint_model(model):
    return {key:value.detach().cpu().clone() for key,value in model.state_dict().items()}


def fit(a,clips,stamp):
    from relief.study.fit import Stage3System
    report=read(a.out/'capacity.json')
    if report.get('design_sha256')!=stamp or report.get('selected_width') not in (64,96):
        raise ValueError('run profile with the identical configuration before training')
    a.width=report['selected_width']
    trial=next(r for r in report['trials'] if r['width']==a.width)
    free,total=torch.cuda.mem_get_info()
    if total!=trial['total'] or torch.cuda.get_device_name(0)!=trial['device'] or free<trial['peak_reserved']+max(2*GIB,.10*total):
        raise RuntimeError('GPU or available memory differs from the successful profile; free GPU 0 or reprofile')
    seed_all(a.seed)
    system=Stage3System(a,clips)
    if system.lpips_sha256!=trial['lpips_sha256']:
        raise ValueError('perceptual metric weights changed since width profiling')
    opt=torch.optim.AdamW(system.model.parameters(),lr=a.lr)
    last=a.out/'last.pt'
    run_spec=dict(design=stamp,width=a.width,lpips_sha256=system.lpips_sha256)
    first,skip,running,best_score,best_epoch,best_model=1,0,0.,None,None,None
    if last.is_file():
        snap=torch.load(last,map_location='cpu',weights_only=True)
        if snap['spec']!=run_spec:
            raise ValueError('incompatible main training checkpoint')
        system.model.load_state_dict(snap['model'])
        opt.load_state_dict(snap['optim'])
        first,skip,running=snap['epoch'],snap['completed'],snap['running_loss']
        best_score,best_epoch,best_model=snap['best_score'],snap['best_epoch'],snap['best_model']
        del snap
    def save(epoch,done,loss_sum):
        safe_torch_save(last,dict(spec=run_spec,model=system.model.state_dict(),optim=opt.state_dict(),
                                  best_score=best_score,best_epoch=best_epoch,best_model=best_model,
                                  epoch=epoch,completed=done,running_loss=loss_sum))
    for epoch in range(first,a.epochs+1):
        seed_all(a.seed+epoch)
        system.model.train()
        count=3*schedule(a,clips)
        t0=perf_counter()
        resumed=skip
        for i,item in enumerate(train_windows(a,clips,epoch),1):
            if i<=skip:
                continue
            loss,trace,grad=update(system,opt,item)
            running+=loss
            if i%25==0 or i==count:
                print(f'epoch={epoch}/{a.epochs} step={i}/{count} loss={running/i:.6g} grad={grad:.4g} replay_rounds={len(trace)}',flush=True)
            if i%128==0:
                save(epoch,i,running)
        val,domains=evaluate(a,system,clips)
        if best_score is None or val<best_score:
            best_score,best_epoch,best_model=val,epoch,checkpoint_model(system.model)
        json_write(a.out/'history'/f'{epoch:03d}.json',dict(epoch=epoch,train_loss=running/count,dev=domains,
                   dev_log_mse_ratio=val,best_epoch=best_epoch,updates=count,updates_this_invocation=count-resumed,
                   wall_seconds_this_invocation=perf_counter()-t0))
        save(epoch+1,0,0.)
        skip,running=0,0.
        print(f'epoch={epoch} dev_log_mse_ratio={val:.6g} best_epoch={best_epoch}',flush=True)
    safe_torch_save(a.out/'best.pt',dict(spec=run_spec,width=a.width,model=best_model,epoch=best_epoch,
                    best_dev_log_ratio=best_score,network='motion-phase',backbone=a.backbone))
    json_write(a.out/'complete.json',dict(**run_spec,best_epoch=best_epoch,
               best_dev_log_ratio=best_score,best_sha256=digest(a.out/'best.pt')))
    print(f"Finished {a.out/'best.pt'}; best epoch {best_epoch}, dev log MSE ratio {best_score:.6g}",flush=True)


def transfer(a,paths,clips):
    from relief.study.fit import Stage3System
    if a.checkpoint is None:
        raise ValueError('transfer requires --checkpoint from the completed main training run')
    stat=read(a.checkpoint.parent/'complete.json')
    prior=read(a.checkpoint.parent/'design.json')
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if (stat['best_sha256']!=digest(a.checkpoint) or stat['design']!=digest(a.checkpoint.parent/'design.json')
        or state['spec']!={k:stat[k] for k in ('design','width','lpips_sha256')} or
        prior['lock_sha256']!=digest(a.lock) or prior['fold']!=a.fold or prior['base_sha256']!=digest(a.base)
        or prior['source_sha256']!=design(a,paths,clips)['source_sha256']
        or prior['frames']!=a.frames or prior['seed']!=a.seed or prior['config']!=asdict(a.cfg)
        or prior['manifests']!={d:digest(p) for d,p in paths.items()}):
        raise ValueError('mismatched checkpoint, evidence, evaluation protocol or fold')
    a.width=state['width']
    system=Stage3System(a,clips)
    system.model.load_state_dict(state['model'],strict=True)
    val,domains=evaluate(a,system,clips)
    json_write(a.out/'transfer_dev.json',dict(checkpoint=digest(a.checkpoint),width=a.width,
              trained_initializer=state['backbone'],evaluated_initializer=a.backbone,
              dev_clips=a.dev_clips,log_mse_ratio=val,domains=domains))
    print(a.out/'transfer_dev.json',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['profile','train','measure','keep-cache','transfer'])
    p.add_argument('--project',type=Path,default=project_root())
    for k in ('manifest-dir','lock','base','out','keep-cache','keep-checkout','keep-python','checkpoint'):
        p.add_argument('--'+k,type=Path)
    p.add_argument('--fold',type=int,choices=range(1,6),default=1)
    p.add_argument('--backbone',choices=['basicvsr','keep'],default='basicvsr')
    p.add_argument('--width',type=int,choices=[64,96],help=argparse.SUPPRESS)
    p.add_argument('--epochs',type=int,default=24)
    budget=p.add_mutually_exclusive_group()
    budget.add_argument('--passes',type=int,default=4,help='passes over largest training roster, spread across all epochs')
    budget.add_argument('--steps',type=int,default=0,help='fixed windows per domain per epoch')
    p.add_argument('--dev-clips',type=int,default=0,help='per domain; 0 evaluates all development clips')
    p.add_argument('--estimate-only',action='store_true',help='count the matched offline KEEP windows before writing any frames')
    p.add_argument('--dev-only',action='store_true',help='KEEP cache for transfer evaluation only')
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--seed',type=int,default=17)
    a=p.parse_args()
    if a.epochs<1 or a.passes<1 or a.steps<0 or a.dev_clips<0 or not 0<a.lr<1:
        p.error('invalid epoch, step, dev budget or learning rate')
    if (a.width is not None)!=(a.action=='measure'):
        p.error('width is selected by profile')
    if (a.dev_only or a.estimate_only) and a.action!='keep-cache':
        p.error('--estimate-only and --dev-only apply to offline KEEP cache creation')
    from relief.study.stage3_data import stage3_clips
    a.project=a.project.resolve()
    root=a.project/'runs'
    a.manifest_dir=a.manifest_dir or root/f'stage3_manifests_{VERSION}'
    a.lock=a.lock or root/f'disfa_frozen_{VERSION}/calibration_lock.json'
    a.base=a.base or a.project/'weights/Blind-Setting-X4/BasicVSR/net_g_300000.pth'
    a.out=(a.out or root/f'phase_{VERSION}'/f'fold_{a.fold}'/a.backbone).resolve()
    a.out.mkdir(parents=True,exist_ok=True)
    a.keep_cache=a.keep_cache or root/f'phase_{VERSION}'/'keep_windows'
    a.keep_checkout=a.keep_checkout or Path(os.environ.get('KEEP_REPO',a.project/'external/KEEP'))
    a.keep_python=a.keep_python or Path(os.environ.get('KEEP_PYTHON',a.project/'external/keep-env/bin/python'))
    a.device='cuda:0'
    a.frames=16
    a.cfg=RefinementConfig(horizon=3)
    paths,clips=stage3_clips(a.manifest_dir,a.fold)
    if a.action=='keep-cache':
        prepare_keep(a,clips)
        return
    check_device(torch.device(a.device))
    if a.action=='measure':
        measure(a,clips)
        return
    with (a.out/'.run.lock').open('a') as op:
        fcntl.flock(op,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.action=='transfer':
            transfer(a,paths,clips)
            return
        checked_metadata(a.out/'design.json',design(a,paths,clips))
        stamp=digest(a.out/'design.json')
        if a.action=='profile':
            profile(a,clips,stamp)
        else:
            fit(a,clips,stamp)


if __name__=='__main__':
    main()
