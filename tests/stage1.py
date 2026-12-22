"""Run the locked Stage 1 texture experiment. Train both arms before opening any evaluation clip."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import torch

from relief.core.motion_detail import PhaseProposer
from relief.core.relief_vsr_core import RefinementConfig
from relief.core.shared_refinement import FULL, POLICIES, ROUND_WEIGHTS, MONOTONICITY_WEIGHT, project, rollout
from tests.verify_network import example


PROTOCOL = Path(__file__).with_name('stage1_protocol.json')
LOCK = 'ee231cdb77f7933b50b78a37821a4fe6e03e360f3b79934e2f9f66212e2c0cbe'
ARMS = dict(motion_grid=POLICIES['grid_only'], full=FULL)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_out(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def csv_out(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def files():
    root = Path(__file__).resolve().parents[1]
    return {p: digest(root/p) for p in ('relief/core/shared_refinement.py','relief/core/relief_vsr_core.py',
            'relief/core/models.py','relief/core/motion_detail.py','tests/verify_network.py','tests/stage1.py')}


def network(p):
    torch.manual_seed(p['model_seed'])
    net = PhaseProposer(p['width'])
    torch.nn.init.zeros_(net.out.bias)
    torch.nn.init.zeros_(net.out.weight)
    return net


def call(net, policy, sample, cfg, train=False, rounds=None, gates=None):
    low, target, start, motion = sample
    bounds = (low.new_zeros(len(low),8),low.new_ones(len(low),8))
    hook = None
    if gates is not None:
        def observe_gate(module, args, logit):
            gates.append(logit.detach().sigmoid().item())
        hook = net.gate.register_forward_hook(observe_gate)
    try:
        return rollout(start,low,bounds,lambda x: x.new_full((len(x),8),.5),
                       net,(None,None),'blockmean4',cfg,policy,target=target if train else None,
                       rounds=rounds,motion=motion)
    finally:
        if hook is not None:
            hook.remove()


def train(p, cfg, out):
    out.mkdir(parents=True, exist_ok=False)
    training = [example(i,'cpu') for i in range(p['train_first'],p['train_first']+p['train_count'])]
    events, weights = [], {}
    for arm, policy in ARMS.items():
        net = network(p).train()
        optimizer = torch.optim.AdamW(net.parameters(),lr=p['learning_rate'])
        for i, sample in enumerate(training):
            optimizer.zero_grad(set_to_none=True)
            gates = []
            _, trace, loss = call(net,policy,sample,cfg,True,gates=gates)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            for rec in trace:
                events.append(dict(arm=arm, sample=p['train_first']+i, round=rec['round']+1,
                                   cap=rec['pixel_cap'],event=rec['event'],loss=rec.get('loss'),
                                   budget_trials=rec['budget_trials'],selected=int(rec['selected_budget']),
                                   gamma=rec['gamma'],peak=rec['pixel_step'],state_loss=rec.get('state_loss'),
                                   gate=gates[rec['round']] if rec['round'] < len(gates) else None,
                                   objective=loss.detach().item()))
        f = out/(arm+'.pt')
        torch.save(net.state_dict(),f)
        weights[arm] = digest(f)
    csv_out(out/'train.csv',events)
    json_out(out/'frozen.json',dict(protocol=LOCK,weights=weights,sources=files(),device='cpu',threads=1,
                                    torch=torch.__version__,numpy=np.__version__,platform=platform.platform()))


def psnr(mse):
    return -10*np.log10(mse)


def err(x, y):
    return (x.detach().double()-y.detach().double()).square().mean().item()


@torch.inference_mode()
def evaluate(p, cfg, out):
    frozen = json.loads((out/'frozen.json').read_text())
    if frozen['sources'] != files() or frozen['protocol'] != LOCK:
        raise ValueError('the frozen experiment or protocol has changed')
    models = {}
    for arm, sha in frozen['weights'].items():
        f = out/(arm+'.pt')
        if digest(f)!=sha:
            raise ValueError('checkpoint changed')
        models[arm] = network(p).eval()
        models[arm].load_state_dict(torch.load(f,weights_only=True),strict=True)
    save = out/'evaluation'
    save.mkdir(exist_ok=False)
    result = {}
    group = 'test'
    rows = []
    for seed in range(p[group+'_first'],p[group+'_first']+p[group+'_count']):
        sample = example(seed,'cpu')
        low, hr, start, _ = sample
        initial = project(start,low,'blockmean4')
        row = dict(seed=seed,initial_mse=err(initial,hr))
        for arm, model in models.items():
            policy = ARMS[arm]
            prev, _, _ = call(model,policy,sample,cfg,rounds=2)
            gates = []
            final, trace, _ = call(model,policy,sample,cfg,gates=gates)
            row[arm+'_mse'] = err(final,hr)
            row[arm+'_round2_mse'] = err(prev,hr)
            row[arm+'_block_rounds'] = sum(r['selected_budget'] for r in trace)
            row[arm+'_round3_block'] = int(len(trace)==3 and trace[-1]['selected_budget'])
            row[arm+'_hold_rounds'] = sum(r['event']=='hold' for r in trace)
            row[arm+'_round3_update_rms'] = (final-prev).square().mean().sqrt().item()
            for k in range(3):
                row[f'{arm}_gate_{k+1}'] = gates[k] if k<len(gates) else None
        # Identical frozen full weights, candidate pool toggled for the entire rollout.
        counter,_,_ = call(models['full'],ARMS['motion_grid'],sample,cfg)
        row['full_weights_grid_mse'] = err(counter,hr)
        rows.append(row)
    csv_out(save/(group+'_clips.csv'),rows)
    col = lambda key: np.array([r[key] for r in rows])
    g, f = col('motion_grid_mse'),col('full_mse')
    idx = np.random.default_rng(p['bootstrap_seed']).integers(0,len(rows),(p['resamples'],len(rows)))
    draws = psnr(f[idx].mean(1))-psnr(g[idx].mean(1))
    lo, hi = np.quantile(draws,p['quantiles'])
    group_stats = dict(count=len(rows),initial_psnr=psnr(col('initial_mse').mean()),
                       grid_psnr=psnr(g.mean()),full_psnr=psnr(f.mean()),
                       delta_db=psnr(f.mean())-psnr(g.mean()),low=float(lo),high=float(hi),
                       lower_above_margin=bool(lo>p['margin_db']),wins=int((f<g).sum()),
                       ties=int((f==g).sum()),losses=int((f>g).sum()),
                       fixed_weight_inference_delta=psnr(f.mean())-psnr(col('full_weights_grid_mse').mean()))
    for arm in ARMS:
        second = col(arm+'_round2_mse')
        last = col(arm+'_mse')
        later_draws = psnr(last[idx].mean(1))-psnr(second[idx].mean(1))
        later_lo, later_hi = np.quantile(later_draws,p['quantiles'])
        group_stats[arm+'_third_vs_second_ci'] = [float(later_lo),float(later_hi)]
        group_stats[arm+'_mean_gates'] = [np.mean([r[k] for r in rows if r[k] is not None])
                                           if any(r[k] is not None for r in rows) else None
                                           for k in [f'{arm}_gate_{j}' for j in (1,2,3)]]
        group_stats[arm+'_mean_round3_update_rms'] = float(col(arm+'_round3_update_rms').mean())
        group_stats[arm+'_third_vs_second_db'] = psnr(last.mean())-psnr(second.mean())
        group_stats[arm+'_third_worse_clips'] = int((last>second).sum())
        group_stats[arm+'_block_selections'] = int(col(arm+'_block_rounds').sum())
        group_stats[arm+'_third_block_selections'] = int(col(arm+'_round3_block').sum())
    group_stats['no_significant_round3_decline'] = bool(group_stats['full_third_vs_second_ci'][1]>=0)
    group_stats['endpoints_pass'] = bool(group_stats['lower_above_margin'] and group_stats['no_significant_round3_decline'])
    result[group]=group_stats
    json_out(save/'result.json',result)
    print(json.dumps(result,indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['train','confirm'])
    ap.add_argument('--out',required=True,type=Path)
    a=ap.parse_args()
    if digest(PROTOCOL)!=LOCK:
        raise ValueError('Stage 1 protocol digest differs from preregistration')
    p=json.loads(PROTOCOL.read_text())
    if tuple(p['round_weights']) != ROUND_WEIGHTS or p['mono_lambda'] != MONOTONICITY_WEIGHT:
        raise ValueError('training objective differs from locked design')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg=RefinementConfig(horizon=p['rounds'],pixel_budget=p['pixel_budget'],decay=p['decay'],
                         tau_pixel=0,tau_loss=0,scales=p['scales'])
    (train if a.stage=='train' else evaluate)(p,cfg,a.out)


if __name__=='__main__':
    main()
