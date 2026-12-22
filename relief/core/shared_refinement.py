"""FP32 regional search and differentiable replay of accepted video updates."""
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch
from torch.nn import functional as F

from relief.core.relief_vsr_core import (
    RefinementConfig,
    _action_norm,
    _local_rule,
    _scales,
    box_radius,
    worst_excess,
)


def cells(x):
    t, c, h, w = x.shape
    return x.reshape(t, c, h // 4, 4, w // 4, 4).permute(0, 1, 2, 4, 3, 5).reshape(-1, 16)


def image(c, shape):
    t, ch, h, w = shape
    return c.reshape(t, ch, h // 4, w // 4, 4, 4).permute(0, 1, 2, 4, 3, 5).reshape(shape)


class CellProjection(torch.autograd.Function):
    """Box + cell-mean slab. Backpropagate on the active face of the projection."""

    @staticmethod
    def forward(ctx, x, lr, half):
        c = cells(x)
        clipped = c.clamp(0, 1)
        y = lr.to(c.dtype).reshape(-1, 1)
        mean = clipped.mean(1, keepdim=True)
        target = torch.maximum(y - half, torch.minimum(y + half, mean)).clamp(0, 1)
        constrained = (mean != target) | (half == 0)
        # The unconstrained shift is exact whenever it stays in the RGB cube.
        shifted = c + (target - c.mean(1, keepdim=True))
        out = torch.where(constrained, shifted, clipped)
        boundary = (target <= 0) | (target >= 1)
        out = torch.where(boundary, target, out)
        hard = ((out.amin(1) < 0) | (out.amax(1) > 1)) & ~boundary[:, 0]
        if hard.any():
            v, goal = c[hard], target[hard]
            lo, hi = -v.amax(1, keepdim=True), 1 - v.amin(1, keepdim=True)
            for _ in range(48 if c.dtype == torch.float64 else 28):
                mid = (lo + hi) * 0.5
                below = ((v + mid).clamp(0, 1) - goal).sum(1, keepdim=True) < 0
                lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
            bounded = (v + (lo + hi) * 0.5).clamp(0, 1)
            # Correct the remaining mean residual on the free coordinates.
            # A nearly saturated block can have only one such coordinate.
            free = (bounded > 0) & (bounded < 1)
            balance = (goal - bounded).sum(1, keepdim=True) / free.sum(1, keepdim=True).clamp_min(1)
            out[hard] = (bounded + free * balance).clamp(0, 1)
        ctx.save_for_backward((out > 0) & (out < 1), constrained)
        return image(out, x.shape)

    @staticmethod
    def backward(ctx, grad):
        free, constrained = ctx.saved_tensors
        g = cells(grad) * free
        avg = g.sum(1, keepdim=True) / free.sum(1, keepdim=True).clamp_min(1)
        return image(g - free * constrained * avg, grad.shape), None, None


def project(x, low, protocol):
    # Explicit double inputs are for numerical reference/gradcheck. Production uses FP32.
    if x.dtype != torch.float64:
        x = x.float()
    if protocol == 'blind4':
        return x.clamp(0, 1)
    if protocol not in ('blockmean4', 'mean4-rgb8'):
        raise ValueError(f'unknown observation protocol: {protocol}')
    return CellProjection.apply(x, low, 0. if protocol == 'blockmean4' else .5 / 255)


def budget_candidate(state, feasible, cap):
    """Nearest point to feasible in the product of x4-cell RMS balls about state.

    The same scalar multiplies all 16 coordinates of a cell, so interpolation of
    two observation-feasible states stays feasible for each supported protocol.
    """
    delta = cells(feasible - state)
    rms = torch.linalg.vector_norm(delta, dim=1, keepdim=True) / 4
    over = rms > cap
    # Allow for rounding both the relative scale and the addition to the
    # current RGB level. If the cap is sub-ULP, a clipped block may hold.
    eps = torch.finfo(delta.dtype).eps
    base = cells(state)
    safe = (cap * (1 - 8 * eps) - eps * base.abs().amax(1, keepdim=True)).clamp_min(0)
    clipped = base + delta * (safe / torch.where(over, rms, 1.))
    return image(torch.where(over, clipped, cells(feasible)), state.shape), over


def projected_direction(state, residual, weight, scale, low, protocol, full):
    if isinstance(weight, float) and weight == 1 and scale == 1:
        return full
    return project(state + (weight * scale) * residual, low, protocol)


def damp(state, bounded, gamma):
    return bounded if gamma == 1 else state + gamma * (bounded - state)


def candidates(state, residual, low, protocol, full, weights, grid, cap, offer_blocks):
    for name, weight in weights:
        for scale in grid:
            value = projected_direction(state, residual, weight, float(scale), low, protocol, full)
            yield name, weight, float(scale), None, 0, value
    if offer_blocks:
        for name, weight in weights:
            projected = projected_direction(state, residual, weight, 1., low, protocol, full)
            bounded, limited = budget_candidate(state, projected, cap)
            count = int(limited.sum())
            if count:
                for gamma in (1., .5, .25):
                    yield name, weight, 1., gamma, count, damp(state, bounded, gamma)




@dataclass(frozen=True)
class Policy:
    region: str = 'regional'
    anchor: bool = True
    direction: bool = True
    caps: bool = True
    pixel_cap: bool = True
    action_cap: bool = True
    stop: bool = True
    schedule: str = 'geometric'
    cell_candidate: bool = True
    motion_evidence: bool = True


FULL = Policy()
POLICIES = {
    'full': FULL,
    'grid_only': replace(FULL, cell_candidate=False),
    'without_motion': replace(FULL, motion_evidence=False),
    'uniform': replace(FULL, region='uniform'),
    'dense_uniform': replace(FULL, region='dense_uniform'),
    'no_AU12': replace(FULL, direction=False),
    'no_pixel_fixed': replace(FULL, pixel_cap=False, stop=False),
    'no_action_fixed': replace(FULL, action_cap=False, stop=False),
    'no_anchor': replace(FULL, anchor=False),
    'fixed_depth': replace(FULL, stop=False),
    'equal_budget_fixed': replace(FULL, stop=False, schedule='constant'),
    'uncapped_fixed': replace(FULL, caps=False, stop=False)
}


def effective_policy(cfg, policy=FULL):
    """Apply named interventions to the base experiment; disabling a check is monotone."""
    if policy.schedule not in ('constant', 'geometric') or policy.region not in ('regional', 'uniform', 'dense_uniform'):
        raise ValueError('invalid refinement policy')
    return replace(policy, stop=(cfg.early_stop and policy.stop and policy.caps and
                                 policy.pixel_cap and policy.action_cap),
                   cell_candidate=policy.cell_candidate and policy.caps and policy.pixel_cap,
                   direction=cfg.use_au12 and policy.direction,
                   schedule='constant' if policy.schedule == 'constant' else cfg.schedule)


def penalties(pred, target):
    return F.mse_loss(pred, target) + 0.25 * F.l1_loss(pred.diff(dim=0), target.diff(dim=0))


ROUND_WEIGHTS = (.2, .3, .5)
MONOTONICITY_WEIGHT = .1


def training_objective(round_losses, state_losses):
    """Renormalize visited weights; penalize worsening of the actual reconstructed state."""
    mixed = torch.stack(round_losses)
    actual = torch.stack(state_losses)
    weights = mixed.new_tensor([ROUND_WEIGHTS[min(k, len(ROUND_WEIGHTS)-1)]
                                for k in range(len(mixed))])
    monotonicity = actual.diff().relu().sum()
    return (weights * mixed).sum() / weights.sum() + MONOTONICITY_WEIGHT * monotonicity


def rgb8_codes(x):
    v = x.clamp(0, 1)
    if v.dtype == torch.float64:
        return (v * 255).round().to(torch.uint8)
    v = v.float()
    scaled = v * 255
    rounded = scaled.round()
    # FP32 multiplication can manufacture a half-integer tie. At a tie,
    # 256*v - scaled is an exact subtraction of nearby binary numbers.
    half = scaled - scaled.floor() == .5
    error = (256 * v - scaled) - v
    rounded = torch.where(half & (error > 0), scaled.ceil(), rounded)
    rounded = torch.where(half & (error < 0), scaled.floor(), rounded)
    return rounded.to(torch.uint8)


def rollout(raw, low, bounds, reader, proposer, masks, protocol, cfg, policy=FULL, target=None, rounds=None,
            audit_continuation=False, audit_rgb8=False, discard=0, motion=None, unroll=True,
            local_band=None, criterion=penalties, profile_stress=False, train_full_depth=False):
    """Return the selected state, detached telemetry and the weighted trajectory loss.

    The discrete search never builds a graph. During training each accepted
    branch is recomputed with the same operators and carried into the next round.
    """
    low, raw = low.float(), raw.float()
    if target is not None:
        target = target.float()
    losses = []
    state_losses = []
    policy = effective_policy(cfg, policy)
    if audit_continuation and (policy.stop or not (policy.caps and policy.pixel_cap and policy.action_cap)):
        raise ValueError('continuation audit requires fixed depth and both step budgets')
    if not 0 <= discard < len(low):
        raise ValueError('invalid discarded prefix')
    if cfg.scale != 4 or len(low) < 2 or raw.shape != (*low.shape[:2], 4 * low.shape[2], 4 * low.shape[3]):
        raise ValueError('inconsistent x4 video geometry')
    if not torch.isfinite(raw).all() or not torch.isfinite(low).all() or low.min() < 0 or low.max() > 1:
        raise ValueError('invalid input')
    lo, hi = bounds
    if lo.shape != (len(low),
                    8) or hi.shape != lo.shape or not (torch.isfinite(lo).all() and torch.isfinite(hi).all()
                                                       and
                                                       (lo <= hi).all() and lo.min() >= 0 and hi.max() <= 1):
        raise ValueError('invalid fixed AU intervals')
    if target is not None and (target.shape != raw.shape or not torch.isfinite(target).all()
                               or target.min() < 0 or target.max() > 1):
        raise ValueError('invalid HR supervision')
    if (masks[0] is None) != (masks[1] is None):
        raise ValueError('both regional masks are required together')
    weights = [('uniform', 1.)]
    if masks[0] is not None and policy.region == 'regional':
        for name, m in zip(('mouth', 'brow'), masks):
            if m.shape != (len(low), 1,
                           *raw.shape[-2:]) or not torch.isfinite(m).all() or m.min() < 0 or m.max() > 1:
                raise ValueError('invalid regional mask')
            weights.append((name, 1. - m.float() / 2))
    grid = _scales(cfg.scales, policy.region, cfg.dense_scales)
    lower, upper = (v.detach().float().cpu().numpy() for v in bounds)
    proposal_args = {}
    if getattr(proposer, 'uses_motion', False):
        if motion is None or motion.shape != (len(low), 49, *low.shape[-2:]):
            raise ValueError('missing or mismatched window motion evidence')
        proposal_args['motion'] = motion if policy.motion_evidence else torch.zeros_like(motion)

    @torch.no_grad()
    def actions(x):
        z = reader(x.float()).float().cpu().numpy()
        if z.shape != lower.shape or not np.isfinite(z).all() or z.min() < 0 or z.max() > 1:
            raise ValueError('invalid frozen AU prediction')
        return z

    state = project(raw.detach(), low, protocol)
    z = z0 = actions(state)
    if (profile_stress or train_full_depth) and target is None:
        raise ValueError('stress replay is a training-memory probe only')
    span = 1
    if local_band is None:
        active, sign, floor = _local_rule(z0, lower, upper, cfg.au12_index)
    else:
        span, delta_lo, delta_hi, *options = local_band
        strict_tol = float(options[0]) if options else 0.
        if len(options) > 1 or not np.isfinite(strict_tol) or strict_tol < 0:
            raise ValueError('invalid signed AU12 strict-support tolerance')
        if not isinstance(span, int) or span < 1:
            raise ValueError('invalid AU12 local span')
        endpoints = [v.detach().float().cpu().numpy() for v in (delta_lo, delta_hi)]
        dlo, dhi = endpoints
        if any(v.shape != (max(0,len(low)-span),) or not np.isfinite(v).all() for v in endpoints) or (dlo>dhi).any():
            raise ValueError('invalid fixed signed AU12 band')
        sign = (dlo > strict_tol).astype(int) - (dhi < -strict_tol).astype(int)
        initial = sign * (z0[span:,cfg.au12_index] - z0[:-span,cfg.au12_index])
        active = initial > 0
        floor = np.minimum(np.maximum(dlo, -dhi), initial)
    trace = []
    continuation_start = None
    limit = cfg.horizon if rounds is None else rounds
    if not 1 <= limit <= cfg.horizon:
        raise ValueError('invalid rollout length')
    for k in range(limit):
        if policy.schedule == 'constant':
            step = (1 - cfg.decay**cfg.horizon) / cfg.horizon
            remainder = step * (cfg.horizon - k)
        else:
            step = (1 - cfg.decay) * cfg.decay**k
            remainder = cfg.decay**k - cfg.decay**cfg.horizon
        px, az = cfg.pixel_budget * step, cfg.action_budget * step
        tail = cfg.action_budget * remainder
        log = dict(round=k,
                   active_pairs=int(active.sum()), local_span=span,
                   fallback=masks[0] is None,
                   candidates=0,
                   rejected_pixel=0,
                   rejected_action=0,
                   rejected_anchor=0,
                   rejected_direction=0,
                   budget_trials=0,
                   selected_budget=False, gamma=None, budget_offered={'1.0': 0, '0.5': 0, '0.25': 0},
                   limited_cells=0,
                   selected='hold',
                   scale=0.,
                   pixel_step=0.,
                   action_step=0.,
                   pixel_cap=px if policy.caps and policy.pixel_cap else None,
                   action_cap=az if policy.caps and policy.action_cap else None,
                   pixel_tail=cfg.pixel_budget * remainder if policy.caps and policy.pixel_cap else None,
                   loss_tail=(2 * box_radius(z, lower, upper, cfg.lambda_change) * tail +
                              tail**2) if policy.caps and policy.action_cap else None)
        trace.append(log)
        if k == 0:
            log['policy'] = asdict(policy)
            if 'motion' in proposal_args:
                support = proposal_args['motion'][:, -1]
                log['mean_motion_support'] = support.mean().item()
                log['zero_motion_fraction'] = (support == 0).float().mean().item()
        tail_small = (log['pixel_tail'] is not None and log['loss_tail'] is not None and
                      log['pixel_tail'] <= cfg.tau_pixel and log['loss_tail'] <= cfg.tau_loss)
        if policy.stop and tail_small and not (profile_stress or train_full_depth):
            log['event'] = 'tail'
            log['termination'] = 'tail_bound'
            break
        if audit_continuation and tail_small and continuation_start is None:
            continuation_start = (state, z, k)
        with torch.set_grad_enabled(target is not None):
            if getattr(proposer, 'uses_budget', False):
                proposal_args.update(budget_fraction=step if cfg.pixel_budget else 0., pixel_step=px)
            residual = proposer(low, state, lo.float(), hi.float(), **proposal_args).float()
        if residual.shape != state.shape or not torch.isfinite(residual).all():
            raise ValueError('invalid learned correction')
        with torch.no_grad():
            moving = bool(residual.any())
            full = project(state + residual, low, protocol) if moving else state
            distance = (state - full).square().sum().item()
            off_distance = distance
            off_choice = None
            feasible_nonzero = False
            selected, next_z, winner = state, z, None
            pool = candidates(state, residual, low, protocol, full, weights, grid, px, policy.cell_candidate)
            for name, w, scale, gamma, count, candidate in (pool if moving else ()):
                if gamma is not None:
                    log['budget_trials'] += 1
                    log['budget_offered'][str(gamma)] += 1
                dist = (candidate - full).square().sum().item()
                if (dist > distance and feasible_nonzero) or (winner is not None and dist == distance):
                    continue
                delta = candidate - state
                peak = cells(delta).square().mean(1).max().sqrt().item()
                if peak == 0:
                    continue
                log['candidates'] += 1
                if policy.caps and policy.pixel_cap and peak > px:
                    log['rejected_pixel'] += 1
                    continue
                zz = actions(candidate)
                movement = _action_norm(zz - z, cfg.lambda_change)
                if policy.caps and policy.action_cap and movement > az:
                    log['rejected_action'] += 1
                    continue
                if policy.anchor and worst_excess(zz, z0, lower, upper, cfg.lambda_change) > cfg.beta:
                    log['rejected_anchor'] += 1
                    continue
                # The admissible set without AU12 includes the original set, so pruning by
                # the original winner cannot remove a better counterfactual candidate.
                if policy.direction and active.any() and (dist < off_distance or
                                                           (off_choice is None and dist == off_distance)):
                    off_choice, off_distance = candidate, dist
                if policy.direction and ((sign * (zz[span:, cfg.au12_index] - zz[:-span, cfg.au12_index]))[active]
                                         < floor[active]).any():
                    log['rejected_direction'] += 1
                    continue
                feasible_nonzero = True
                if dist > distance:
                    continue
                selected, next_z, winner, distance = candidate, zz, (w, scale, gamma), dist
                log.update(selected=name, scale=float(scale), pixel_step=peak, action_step=movement,
                           selected_budget=gamma is not None, gamma=gamma, limited_cells=count)
                if distance == 0:
                    break
            log['direction_decision_changed'] = off_choice is not None and not torch.equal(off_choice, selected)
            log['feasible_nonzero'] = feasible_nonzero
        if target is not None:
            full_train = project(state + residual, low, protocol)
            if profile_stress:
                # Memory only: force a distinct regional, capped and damped branch
                # through all rounds, even if a zero head would normally select hold.
                weight = (1. - masks[0].float()/2) if masks[0] is not None else .5
                winner = weight, 1., .5
                log['profile_stress'] = True
            loss = criterion(full_train, target)
            if winner is not None:
                weight, scale, gamma = winner
                branch = projected_direction(state, residual, weight, scale, low, protocol, full_train)
                if gamma is not None:
                    bounded, _ = budget_candidate(state, branch, px)
                    branch = damp(state, bounded, gamma)
                state_loss = loss if branch is full_train else criterion(branch, target)
                loss = (loss + state_loss) / 2
                selected = branch if unroll else branch.detach()
            else:
                state_loss = criterion(state, target)
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite training loss')
            losses.append(loss)
            state_losses.append(state_loss)
            log['loss'] = loss.detach().item()
            log['state_loss'] = state_loss.detach().item()
        log['event'] = 'hold' if winner is None else 'accepted'
        state, z = selected, next_z
        if winner is None and not train_full_depth:
            if not moving:
                log['termination'] = 'zero_proposal'
            elif feasible_nonzero:
                log['termination'] = 'hold_preferred_to_feasible_change'
            elif torch.equal(full, state):
                log['termination'] = 'full_projection_unchanged_no_feasible_change'
            else:
                log['termination'] = 'no_feasible_nonzero_candidate'
            break
    trace[-1].setdefault('termination', 'horizon' if limit == cfg.horizon else 'truncated_rollout')
    if audit_rgb8:
        exported_z = actions(rgb8_codes(state).float().div(255))
        au = cfg.au12_index
        pair_mask = active[discard:]
        direction = sign[discard:][pair_mask]
        minimum = floor[discard:][pair_mask]
        before = (z[discard+span:, au] - z[discard:-span, au])[pair_mask]
        after = (exported_z[discard+span:, au] - exported_z[discard:-span, au])[pair_mask]
        float_excess = worst_excess(z, z0, lower, upper, cfg.lambda_change)
        export_excess = worst_excess(exported_z, z0, lower, upper, cfg.lambda_change)
        trace[-1]['rgb8_audit'] = dict(
            active_pairs=int(pair_mask.sum()),
            float_direction_failures=int(np.sum(direction * before < minimum)),
            rgb8_direction_failures=int(np.sum(direction * after < minimum)),
            direction_sign_changes=int(np.sum(np.sign(before) != np.sign(after))),
            float_anchor_fail=int(float_excess > cfg.beta), rgb8_anchor_fail=int(export_excess > cfg.beta))
    if continuation_start is not None:
        before, z_before, k = continuation_start
        loss_shift = max(worst_excess(z, z_before, lower, upper, cfg.lambda_change),
                         worst_excess(z_before, z, lower, upper, cfg.lambda_change))
        trace[k]['continuation'] = dict(
            additional_proposals=len(trace) - k,
            pixel_change=cells(state - before).square().mean(1).max().sqrt().item(),
            worst_absolute_loss_change=loss_shift)
    return state, trace, training_objective(losses, state_losses) if losses else None


def restore(*args, **kwargs):
    """Compatibility entry point. Training callers historically average the summed gradients."""
    state, trace, objective = rollout(*args, **kwargs)
    if objective is not None:
        (objective * sum('loss' in step for step in trace)).backward()
    return state.detach(), trace
