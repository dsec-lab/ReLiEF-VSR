"""Reader health metrics. Sample variation is measured across people, never frames."""
from collections import defaultdict
import math
import numpy as np
import torch

from relief.core.relief_vsr_core import _local_rule
from relief.data.clips import AUS, one_per_subject
from relief.training.train import reader_data

A12 = AUS.index(12)


def ratio(n, d):
    return n / d if d else None


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


@torch.inference_mode()
def health(model, rows, kind, device, *, dev_scale_stability=False):
    counts = {}
    window_scores = defaultdict(list)
    for row in rows:
        sid = row['subject']
        c = counts.setdefault(sid, dict(error=np.zeros(8), observed=np.zeros(8, dtype=int),
                rises=0, falls=0, correct_rises=0, correct_falls=0, nll_sum=0., clips=0))
        frames, target = reader_data(row,kind,device)
        output = model(frames)
        y = target.cpu().numpy()
        known = np.isfinite(y)
        if kind == 'lr-au':
            prediction, scale = output
            s = scale.cpu().numpy()
        else:
            prediction = output
        mu = prediction.cpu().numpy()
        if not np.isfinite(mu).all() or (kind=='lr-au' and (not np.isfinite(s).all() or (s<=0).any())):
            raise ValueError('reader returned a nonfinite prediction or invalid scale')
        err = np.abs(mu-y)
        c['error'] += 5*np.nansum(err,axis=0)
        c['observed'] += known.sum(0)
        if kind == 'lr-au':
            if dev_scale_stability:
                if row['split'] != 'dev':
                    raise ValueError('selection proxy is development-only')
                window_scores[sid].append(float(np.nanmax(err/s)))
            c['nll_sum'] += float(np.nansum(err/s + np.log(2*s)))
        truth, pred = np.diff(y[:,A12]), np.diff(mu[:,A12])
        for side, sign in [('rises',1),('falls',-1)]:
            mask = sign*truth > 0
            c[side] += int(mask.sum())
            c['correct_'+side] += int((sign*pred[mask]>0).sum())
        c['clips'] += 1
    people = []
    for sid,c in sorted(counts.items()):
        mae = [ratio(float(e),int(n)) for e,n in zip(c['error'],c['observed'])]
        item = dict(subject=sid,clips=c['clips'],mae_0_5=mean(mae),per_au_mae_0_5=dict(zip(map(str,AUS),mae)),
                    rises=c['rises'],falls=c['falls'],correct_rises=c['correct_rises'],correct_falls=c['correct_falls'],
                    rise_acc=ratio(c['correct_rises'],c['rises']),fall_acc=ratio(c['correct_falls'],c['falls']),
                    direction_acc=ratio(c['correct_rises']+c['correct_falls'],c['rises']+c['falls']),
                    nll=ratio(c['nll_sum'],int(sum(c['observed']))) if kind=='lr-au' else None)
        people.append(item)
    result={k:mean([person[k] for person in people]) for k in ('mae_0_5','direction_acc','rise_acc','fall_acc','nll')}
    result.update(per_subject=people, rises=sum(p['rises'] for p in people), falls=sum(p['falls'] for p in people),
                  direction_subjects=sum(p['direction_acc'] is not None for p in people))
    if dev_scale_stability:
        quantiles = {sid:float(np.quantile(values, .90)) for sid,values in window_scores.items()}
        if not quantiles:
            raise ValueError('missing development LR scores')
        low, high = min(quantiles.values()), max(quantiles.values())
        result.update(subject_window_q90=quantiles, q90_spread=(high-low)/(1+high))
    return result


def boot(values):
    values=np.asarray([v for v in values if v is not None],dtype=float)
    if len(values)<2:
        return None
    indices=np.random.default_rng(7401).integers(len(values),size=(10000,len(values)))
    return np.quantile(values[indices].mean(1),[.025,.975]).tolist()


def compare_direction(current, baseline):
    ref={p['subject']:p for p in baseline['per_subject']}
    diffs=[p['direction_acc']-ref[p['subject']]['direction_acc'] for p in current['per_subject']
           if p['direction_acc'] is not None and ref[p['subject']]['direction_acc'] is not None]
    return dict(delta=mean(diffs),paired_subjects=len(diffs),paired_subject_ci95=boot(diffs))


def conformal_rule(scores, alpha=.10):
    if not scores or any(not math.isfinite(s) or s < 0 for s in scores):
        raise ValueError('require finite nonnegative subject scores')
    rank=math.ceil((len(scores)+1)*(1-alpha))
    return rank, sorted(scores)[rank-1] if rank<=len(scores) else None


@torch.inference_mode()
def calibrate(model, rows, device):
    records=[]
    for row in one_per_subject(rows):
        lr,y=reader_data(row,'lr-au',device)
        mu,s=model(lr)
        if not torch.isfinite(y).all() or not torch.isfinite(s).all() or (s<=0).any():
            raise ValueError('incomplete reference window or invalid scales')
        z=(mu-y).abs()/s
        records.append(dict(subject=row['subject'],clip=row['clip'],score=z.max().item(),
                mean_z=z.mean().item(),median_z=z.median().item(),mean_scale_0_5=(5*s.mean()).item()))
    scores=[r['score'] for r in records]
    if len(records)!=9:
        raise ValueError('calibration requires exactly 9 independent subject references')
    rank,q=conformal_rule(scores)
    for i,r in enumerate(records):
        others=scores[:i]+scores[i+1:]
        _,leave_q=conformal_rule(others)
        r.update(loo_q=leave_q,loo_full_range=leave_q is None,remaining_max_descriptive=max(others))
    return dict(alpha=.1,rank=rank,multiplier=q,calibration=records,calibration_lengths=[16],
                dataset='disfa',protocol='blockmean4')


@torch.inference_mode()
def box_health(lr_model,hr_model,base,rows,q,device):
    from relief.core.shared_refinement import project
    people=defaultdict(lambda:dict(clips=0,pairs=0,separated=0,active=0,width_sum=0.,
                                  width12_sum=0.,entries=0,frames=0,reference_hit=None))
    references={(r['subject'],r['clip']) for r in one_per_subject(rows)}
    for row in rows:
        lr,y=reader_data(row,'lr-au',device)
        mu,s=lr_model(lr)
        lo,hi=(mu-q*s).clamp(0,1),(mu+q*s).clamp(0,1)
        if not torch.isfinite(lo).all() or not torch.isfinite(hi).all():
            raise ValueError('nonfinite prediction intervals')
        width=5*(hi-lo)
        init=project(base(lr.unsqueeze(0))[0],lr,'blockmean4')
        z=hr_model(init).cpu().numpy()
        if not np.isfinite(z).all():
            raise ValueError('nonfinite initial actions')
        active,sign,_=_local_rule(z,lo.cpu().numpy(),hi.cpu().numpy(),A12)
        p=people[row['subject']]
        p['clips']+=1; p['pairs']+=len(active)
        p['separated']+=int((sign!=0).sum()); p['active']+=int(active.sum())
        p['width_sum']+=width.sum().item(); p['entries']+=width.numel()
        p['width12_sum']+=width[:,A12].sum().item(); p['frames']+=len(lr)
        if (row['subject'],row['clip']) in references:
            if not torch.isfinite(y).all():
                raise ValueError('coverage target missing')
            p['reference_hit']=bool(((lo<=y)&(y<=hi)).all())
    for p in people.values():
        p.update(width_0_5=p['width_sum']/p['entries'],width12_0_5=p['width12_sum']/p['frames'],
                 separated_fraction=p['separated']/p['pairs'],active_fraction=p['active']/p['pairs'])
    result={k:mean([p[k] for p in people.values()]) for k in
            ('width_0_5','width12_0_5','separated_fraction','active_fraction','reference_hit')}
    result.update(reference_hits=sum(p['reference_hit'] for p in people.values()),subjects=len(people),
                  per_subject=dict(people))
    return result
