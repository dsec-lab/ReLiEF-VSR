"""Subject-calibrated intensity and signed AU12 change intervals on 16-frame windows."""
from collections import defaultdict
import math
import numpy as np

from relief.data.clips import AUS

A12 = AUS.index(12)
LAGS = (1, 2, 4, 8)
METHODS = ('joint_scaled', 'joint_absolute', 'per_au_scaled', 'per_au_absolute', 'signed_delta')
GROUPS = ('dev', 'calibration')


def delta(x, lag):
    return x[lag:] - x[:-lag]


def signed_center(mu, lag, slope):
    # A signed difference of two intensities on the 0--5 scale lies in [-5,5].
    return np.clip(slope * delta(mu[:, A12], lag), -5., 5.)


def reference_scores(records, method, lag, *, slope=1.):
    """One exchangeable unit per person, maximum over time within their prespecified window."""
    by_subject = {}
    for record in records:
        if not record['reference']:
            continue
        sid = record['subject']
        if sid in by_subject:
            raise ValueError('duplicate reference subject')
        y, mu = record['y'], record['mu']
        if method == 'signed_delta':
            score = np.abs(delta(y[:, A12], lag) - signed_center(mu, lag, slope)).max()
        else:
            residual = np.abs(y-mu)
            if method.endswith('_scaled'):
                residual = residual / record['s']
            score = residual.max(axis=0) if method.startswith('per_au') else residual.max()
        if not np.isfinite(score).all():
            raise ValueError('invalid reference score')
        by_subject[sid] = score
    if set(by_subject) != {r['subject'] for r in records}:
        raise ValueError('need one reference for every subject')
    return by_subject


def radius(scores, omit=None, *, alpha=.10):
    retained = [v for sid,v in scores.items() if sid != omit]
    rank = math.ceil((len(retained)+1)*(1-alpha))
    return np.sort(np.stack(retained), axis=0)[rank-1] if rank <= len(retained) else None


def bands(record, method, lag, q, *, slope=1.):
    mu = record['mu']
    dm = signed_center(mu, lag, slope)
    if method == 'signed_delta':
        if q is None:
            return None, None, np.full_like(dm,-5.), np.full_like(dm,5.)
        return None, None, np.maximum(-5.,dm-q), np.minimum(5.,dm+q)
    if q is None:
        lo, hi = np.zeros_like(mu), np.full_like(mu,5.)
    else:
        half = q*record['s'] if method.endswith('_scaled') else q
        lo, hi = np.maximum(0.,mu-half), np.minimum(5.,mu+half)
    return lo, hi, lo[lag:,A12]-hi[:-lag,A12], hi[lag:,A12]-lo[:-lag,A12]


def mean(items):
    vals=[v for v in items if v is not None]
    return float(np.mean(vals)) if vals else None


def fraction(a,b):
    return float(a/b) if b else None


def evaluate(records, scores, method, lag, loo=False, *, pair_log=None, split=None, label=None, alpha=.10, slope=1., direction_tol=1e-12):
    """All windows enter descriptive rates. Reference coverage uses exactly one window per person."""
    people=defaultdict(lambda:dict(pairs=0,frames=0,supported=0,active=0,active_rise=0,active_fall=0,
                                 true_active=0,delta_hits=0,g_sum=0.,floor_sum=0.,dw=0.,iw=0.,iw8=0.,hits={}))
    for r in records:
        p=people[r['subject']]
        q=radius(scores,r['subject'] if loo else None,alpha=alpha)
        lo,hi,dlo,dhi=bands(r,method,lag,q,slope=slope)
        truth=delta(r['y'][:,A12],lag)
        initial=delta(r['z0'][:,A12],lag)
        sign=(dlo>direction_tol).astype(int)-(dhi< -direction_tol).astype(int)
        support=sign!=0
        active=support & (sign*initial>0)
        gap=np.maximum(dlo,-dhi)
        hit=(truth>=dlo-1e-10)&(truth<=dhi+1e-10)
        if pair_log is not None:
            for i in np.flatnonzero(support):
                pair_log(dict(split=split,method=label or method,lag=lag,subject=r['subject'],clip=r['clip'],
                              window_offset=int(i),end_offset=int(i+lag),direction=int(sign[i]),
                              g_0_5=float(gap[i]),initial_delta=float(initial[i]),truth_delta=float(truth[i]),
                              active=bool(active[i]),required_floor_0_5=float(min(gap[i],abs(initial[i]))) if active[i] else None))
        p['pairs']+=len(truth)
        p['frames']+=len(r['y'])
        p['supported']+=int(support.sum())
        p['active']+=int(active.sum())
        p['active_rise']+=int((active & (sign>0)).sum())
        p['active_fall']+=int((active & (sign<0)).sum())
        p['true_active']+=int((active & (sign*truth>0)).sum())
        p['g_sum']+=float(gap[support].sum())
        p['floor_sum']+=float(np.minimum(gap[active],np.abs(initial[active])).sum())
        p['delta_hits']+=int(hit.sum())
        p['dw']+=float((dhi-dlo).sum())
        if lo is not None:
            p['iw']+=float((hi[:,A12]-lo[:,A12]).sum())
            p['iw8']+=float((hi-lo).mean(axis=1).sum())
        if r['reference']:
            if p['hits']:
                raise ValueError('duplicate reference')
            p['hits']['delta12']=int(hit.all())
            if lo is not None:
                inside=(r['y']>=lo-1e-10)&(r['y']<=hi+1e-10)
                p['hits'].update(au12=int(inside[:,A12].all()),joint8=int(inside.all()))
    if not people or any(not p['hits'] for p in people.values()):
        raise ValueError('missing reference coverage denominator')
    subjects=list(people.values())
    totals={k:sum(p[k] for p in subjects) for k in ('pairs','active','supported','active_rise','active_fall','true_active')}
    def rate(key,den):
        return mean(fraction(p[key],p[den]) for p in subjects)
    out=dict(subjects=len(people), **totals, support_rate=rate('supported','pairs'),active_rate=rate('active','pairs'),
             eight_au_width=rate('iw8','frames') if method!='signed_delta' else None,
             au12_width=rate('iw','frames') if method!='signed_delta' else None,
             delta_width=rate('dw','pairs'), delta_pair_coverage=rate('delta_hits','pairs'),
             supported_gap=rate('g_sum','supported'), active_floor=rate('floor_sum','active'),
             direction_precision_pooled=fraction(totals['true_active'],totals['active']))
    for key in ('joint8','au12','delta12'):
        out['ref_hits_'+key]=sum(p['hits'][key] for p in subjects) if key in subjects[0]['hits'] else None
    return out,dict(people)


def comparison(dev,cal,*,pair_log=None):
    if len({r['subject'] for r in dev})!=3 or len({r['subject'] for r in cal})!=9:
        raise ValueError('comparison requires three dev and nine calibration subjects')
    if {r['subject'] for r in dev} & {r['subject'] for r in cal}:
        raise ValueError('subject leakage between calibration and development')
    for r in dev+cal:
        for name in ('y','mu','s','z0'):
            v=r[name]
            if v.shape!=(16,8) or not np.isfinite(v).all():
                raise ValueError('expected finite 16x8 predictions and aligned labels')
            if name=='s' and np.any(v<=0):
                raise ValueError('scale must be positive')
            if name!='s' and (v.min()<0 or v.max()>5):
                raise ValueError('expected intensity on [0,5]')
    rows, strata, quantiles = [], {}, {}
    for method in METHODS:
        for lag in LAGS:
            scores=reference_scores(cal,method,lag)
            key=f'{method}/h{lag}'
            quantiles[key]=dict(scores={sid:np.asarray(v).tolist() for sid,v in scores.items()},
                                rank=9,q=np.asarray(radius(scores)).tolist(),loo_rank=9,loo_full_range=True)
            for name,records,loo in [('dev',dev,False),('calibration_fit',cal,False),('calibration_loo',cal,True)]:
                summary,person=evaluate(records,scores,method,lag,loo,pair_log=pair_log,split=name)
                rows.append(dict(split=name,method=method,lag=lag,**summary))
                strata[f'{name}/{key}']=person
    return rows,strata,quantiles
