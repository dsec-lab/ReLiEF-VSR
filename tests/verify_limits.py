"""Independent numerical checks for the timestamped ReLiEF-VSR implementation.

Usage: python -m tests.verify_limits [--device cuda]
All clips are constructed. No external weights or datasets are read.
"""
import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F


def endpoints(z, z0, lo, hi, weight):
    """Separable over AUs; enumerate every temporal vertex for each AU."""
    t, q = z.shape
    bits = np.asarray(list(product((False, True), repeat=t)))[:, :, None]
    box = np.where(bits, hi, lo)

    def loss(x):
        delta = x - box
        return (np.mean(delta ** 2, axis=1) +
                weight * np.mean(np.diff(delta, axis=1) ** 2, axis=1)) / q

    values = loss(z)
    excess = values - loss(z0)
    return (float(excess.max(axis=0).sum()), float(np.sqrt(values.max(axis=0).sum())),
            float(max(excess.max(axis=0).sum(), -excess.min(axis=0).sum())))


def formulas(core):
    rng = np.random.default_rng(394)
    errors = np.zeros(2)
    for trial in range(60):
        shape = (2 + trial % 5, 8)
        a, b, z, z0 = rng.random((4, *shape))
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        weight = (0., .2, 1., 2.5)[trial % 4]
        excess, radius, _ = endpoints(z, z0, lo, hi, weight)
        errors = np.maximum(errors, np.abs([excess - core.worst_excess(z, z0, lo, hi, weight),
                                            radius - core.box_radius(z, lo, hi, weight)]))
    assert max(errors) < 1e-12
    return dict(boxes=60, worst_excess_max_abs_error=errors[0], radius_max_abs_error=errors[1])


def stripe(x):
    left = torch.arange(x.shape[-1], device=x.device).remainder(4) < 2
    return (2 * left.to(x) - 1).expand_as(x)


def edit(low, state, lo, hi):
    return .08 * stripe(state)


def read(x):
    return x[:, :, :, ::4].mean((1, 2, 3))[:, None].expand(-1, 8)


def pixel_size(x):
    return F.avg_pool2d(x.square(), 4).max().sqrt().item()


def trajectories(sr, core, device):
    counts = dict(paths=0, prefix_endpoint_pairs=0, nonzero_steps=0, positive_action_steps=0)
    max_ratios = dict(pixel=0., action=0., loss=0.)
    for seed in (11, 12):
        torch.manual_seed(seed)
        low = (.38 + .24 * torch.rand(3, 3, 2, 3, device=device))
        raw = low.repeat_interleave(4, 2).repeat_interleave(4, 3) + .04 * torch.rand(3, 3, 8, 12, device=device)
        bounds = (low.new_full((3, 8), .2), low.new_full((3, 8), .8))
        cfg = core.RefinementConfig(horizon=6, scales=8, pixel_budget=.11, action_budget=.065, beta=.1)
        for protocol in ('blockmean4', 'mean4-rgb8', 'blind4'):
            for name in ('fixed_depth', 'equal_budget_fixed'):
                counts['paths'] += 1
                policy = sr.POLICIES[name]
                history = [sr.project(raw, low, protocol)]
                for n in range(1, cfg.horizon + 1):
                    value, trace = sr.restore(raw, low, bounds, read, edit, (None, None), protocol,
                                              cfg, policy, rounds=n)
                    history.append(value)
                    counts['nonzero_steps'] += int(pixel_size(value - history[-2]) > 1e-8)
                    counts['positive_action_steps'] += int((read(value.float()) -
                                                             read(history[-2].float())).abs().max() > 1e-8)
                # Closed finite geometric sum or equal allocation of that same total.
                for k, x in enumerate(history[:-1]):
                    z_k = read(x.float()).double().cpu().numpy()
                    lo, hi = (v.double().cpu().numpy() for v in bounds)
                    _, radius, _ = endpoints(z_k, z_k, lo, hi, cfg.lambda_change)
                    for m in range(k + 1, len(history)):
                        counts['prefix_endpoint_pairs'] += 1
                        factor = (cfg.decay**k - cfg.decay**m if name == 'fixed_depth' else
                                  (m - k) * (1 - cfg.decay**cfg.horizon) / cfg.horizon)
                        p, r = cfg.pixel_budget * factor, cfg.action_budget * factor
                        z_m = read(history[m].float()).double().cpu().numpy()
                        delta = z_m - z_k
                        action = np.sqrt(np.mean(delta**2) + cfg.lambda_change * np.mean(np.diff(delta, axis=0)**2))
                        _, _, loss = endpoints(z_m, z_k, lo, hi, cfg.lambda_change)
                        ratios = dict(pixel=pixel_size(history[m] - x) / p,
                                      action=action / r, loss=loss / (2 * radius * r + r*r))
                        for key in ratios:
                            max_ratios[key] = max(max_ratios[key], float(ratios[key]))
                        assert max(ratios.values()) <= 1 + 1e-7, (protocol, name, k, m, ratios)
    assert counts['positive_action_steps'] > 0 and counts['nonzero_steps'] > 0
    return dict(**counts, max_measured_over_bound=max_ratios)


def counterexamples(sr, core, device):
    x = torch.full((2, 3, 8, 8), .5, device=device)
    low = F.avg_pool2d(x, 4)
    fixed = x.new_full((2, 8), .5)
    cfg = core.RefinementConfig(horizon=6)

    def run(config, policy):
        return sr.restore(x, low, (fixed, fixed), lambda v: fixed, edit, (None, None),
                          'blockmean4', config, policy)

    stopped, trace = run(cfg, sr.FULL)
    continued, _ = run(cfg, sr.POLICIES['fixed_depth'])
    assert trace[-1]['event'] == 'tail'
    distance = pixel_size(stopped - continued)
    assert 0 < distance <= trace[-1]['pixel_tail']
    mse = {}
    for direction in (1, -1):
        truth = x + direction * .06 * stripe(x)
        torch.testing.assert_close(F.avg_pool2d(truth, 4), low, atol=1e-7, rtol=0)
        mse[str(direction)] = [(image - truth).square().mean().item() for image in (x, stopped)]
    assert mse['1'][1] < mse['1'][0] and mse['-1'][1] > mse['-1'][0]
    flags = replace(cfg, early_stop=False, schedule='constant', tau_pixel=2., tau_loss=2.)
    _, default_trace = run(flags, sr.FULL)
    _, explicit_trace = run(flags, sr.POLICIES['equal_budget_fixed'])
    assert default_trace[0]['event'] != 'tail'
    assert default_trace[0]['pixel_cap'] == explicit_trace[0]['pixel_cap']
    qlr = torch.full((2, 3, 1, 1), 128 / 255., dtype=torch.float64, device=device)
    codes = torch.full((2, 3, 4, 4), 128.51, dtype=torch.float64, device=device)
    codes[:, :, 0, 0] = 127.70
    pre = 255 * sr.project(codes / 255, qlr, 'mean4-rgb8')
    a, b = pre.mean().item(), pre.round().mean().item()
    assert abs(a - 128) <= .5 and abs(b - 128) > .5
    return dict(same_observation_mse_initial_final=mse, stop_after_accepted=trace[-1]['round'],
                certified_pixel_tail=trace[-1]['pixel_tail'], actual_continuation=distance,
                rgb8_cell_mean_before=a, rgb8_cell_mean_after=b,
                cfg_early_stop_false_default_policy=default_trace[0]['event'],
                cfg_constant_default_first_cap=default_trace[0]['pixel_cap'],
                explicit_constant_fixed_first_cap=explicit_trace[0]['pixel_cap'])


def gradients(sr, core, device):
    from relief.core.motion_detail import PhaseProposer, motion_evidence
    torch.manual_seed(1234)
    model = PhaseProposer().to(device)
    torch.nn.init.zeros_(model.out.weight)
    torch.nn.init.zeros_(model.out.bias)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    raw = torch.rand(3, 3, 16, 16, device=device) * .6 + .2
    low = F.avg_pool2d(raw, 4)
    flow = low.new_zeros(len(low)-1, 2, *low.shape[-2:])
    context = motion_evidence(low, sr.project(raw, low, 'blockmean4'), flow, flow)
    hr = (raw + .06 * stripe(raw)).clamp(0, 1)
    bounds = (low.new_zeros(3, 8), low.new_ones(3, 8))
    results = []
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        _, trace = sr.restore(raw, low, bounds, read, model, (None, None), 'blockmean4',
                              core.RefinementConfig(horizon=2), target=hr, rounds=1, motion=context)
        head = model.out.weight.grad.norm().item()
        trunk = model.blocks[0].time.weight.grad.norm().item()
        results.append(dict(step=step+1, head_grad=head, first_temporal_grad=trunk, event=trace[0]['event']))
        optimizer.step()
    assert results[0]['head_grad'] > 0 and results[0]['first_temporal_grad'] == 0
    assert results[1]['head_grad'] > 0 and results[1]['first_temporal_grad'] > 0
    with torch.no_grad():
        original = model(low, raw, *bounds, motion=context)
        perturbed = low.clone()
        perturbed[0] += .1
        other = model(perturbed, raw, *bounds, motion=context)
        neighbor_effect = (other[1] - original[1]).abs().max().item()
    assert neighbor_effect > 0
    return dict(proposer_parameters=sum(p.numel() for p in model.parameters()), steps=results,
                max_change_frame_1_when_only_lr_frame_0_changes=neighbor_effect)


def direction_switch(sr, core, device):
    # Two active regions. The full proposal removes too much of an observed rise.
    x = torch.full((2, 3, 8, 8), .4, device=device)
    x[1, :, :, :4] = .6
    low = F.avg_pool2d(x, 4)
    mouth = torch.zeros_like(x[:, :1])
    mouth[:, :, :, :4] = 1
    bounds = x.new_tensor([.4, .55])[:, None].expand(-1, 8)
    def local_reader(v):
        return v[:, :, :, :4].mean((1, 2, 3))[:, None].expand(-1, 8)
    def proposal(lr, v, lower, upper):
        change = .1 * (1 - mouth).expand_as(v).clone()
        change[1, :, :, :4] = -.08
        return change
    cfg = core.RefinementConfig(horizon=1, pixel_budget=4, action_budget=4, beta=1,
                                tau_pixel=0, tau_loss=0)
    def result(config, policy):
        value, log = sr.restore(x, low, (bounds, bounds), local_reader, proposal,
                                (mouth, torch.zeros_like(mouth)), 'blind4', config, policy)
        values = local_reader(value.float())[:, 5]
        return dict(selected=log[0]['selected'], predicted_rise=(values[1]-values[0]).item(),
                    retained_other_region_edit=(value-x)[..., 4:].mean().item())
    full = result(cfg, sr.FULL)
    off = result(cfg, sr.POLICIES['no_AU12'])
    cfg_only = result(replace(cfg, use_au12=False), sr.FULL)
    assert full['selected'] == 'mouth' and off['selected'] == 'uniform'
    assert off == cfg_only
    return dict(full=full, explicit_no_AU12=off, config_only_no_AU12=cfg_only)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    args = parser.parse_args()
    sys.path.insert(0, str(args.project.resolve(strict=True)))
    from relief.core import relief_vsr_core as core, shared_refinement as sr
    torch.set_num_threads(1)
    output = dict(device=args.device, torch=str(torch.__version__), formulas=formulas(core),
                  trajectories=trajectories(sr, core, args.device),
                  counterexamples=counterexamples(sr, core, args.device),
                  gradients=gradients(sr, core, args.device),
                  direction_switch=direction_switch(sr, core, args.device))
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
