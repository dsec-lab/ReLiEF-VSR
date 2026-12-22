"""Uniform, pixel-only ReLiEF update for blind x4 observations."""
import math

import torch


@torch.no_grad()
def _uniform_scale(state, residual, cap):
    """Find the largest feasible dyadic scale independently for each clip."""
    batch, time, channels, height, width = state.shape
    # The reference selector uses 12 dyadic scales plus a final hold.
    scales = state.new_tensor([2.0 ** -i for i in range(12)] + [0.0])
    lower = torch.full((batch,), -1, device=state.device, dtype=torch.long)
    upper = torch.full_like(lower, 12)
    check_dtype = torch.float32 if state.device.type == "mps" else torch.float64
    origin = state.to(check_dtype)
    for _ in range(4):
        index = ((lower + upper) // 2).clamp_min(0)
        scale = scales[index].view(batch, 1, 1, 1, 1)
        candidate = (state + scale * residual).clamp(0, 1)
        delta = candidate.to(check_dtype) - origin
        blocks = delta.reshape(batch, time, channels, height // 4, 4, width // 4, 4)
        max_rms = blocks.square().mean(dim=(4, 6)).flatten(1).amax(1).sqrt()
        feasible = max_rms <= cap
        upper = torch.where(feasible, index, upper)
        lower = torch.where(feasible, lower, index)
    return scales[upper]


def pixel_step(model, x, y, cap, *, return_scale=False, return_proposal=False):
    """Update in-range RGB state x using original LR y, both shaped B,T,C,H,W.

    The proposer receives the uninformative [0,1] interval for every AU.
    For blind4, projection clips to [0,1]. At increasing positive scales,
    every projected pixel moves monotonically toward the full proposal. Thus
    the largest admissible uniform candidate is also the closest to it. The
    cap bounds each channel's spatial 4x4 RMS in every frame. If no scale
    fits, hold the state. None selects the full projected proposal.
    With return_scale=True, also return a length-B tensor of the chosen
    multipliers (1 for the full proposal and 0 for a hold).
    With return_proposal=True, append the full projected proposal from the
    same forward pass. Its gradient is independent of the selected scale.

    Gradients flow through the selected projected update. The discrete
    choice of scale is held fixed during differentiation.
    """
    if x.ndim != 5 or y.ndim != 5 or min(x.shape) < 1 or x.shape[2] != 3:
        raise ValueError("expected nonempty B,T,3,H,W clips")
    if x.shape[:3] != y.shape[:3] or x.shape[-2:] != (4 * y.shape[-2], 4 * y.shape[-1]):
        raise ValueError("state must be aligned with the original x4 LR observation")
    if cap is not None and (not math.isfinite(cap) or cap < 0):
        raise ValueError("cap must be nonnegative and finite, or None")

    lower = x.new_zeros((x.shape[1], 8))
    upper = torch.ones_like(lower)
    # Proposer processes one whole T,C,H,W clip per invocation.
    residual = torch.stack([model(lr, state, lower, upper) for lr, state in zip(y, x)])
    if residual.shape != x.shape:
        raise ValueError("proposer residual must match the state")
    if not torch.isfinite(residual).all():
        raise FloatingPointError("nonfinite proposer residual")
    if cap is None:
        scale = x.new_ones(x.shape[0])
    elif cap == 0:
        scale = x.new_zeros(x.shape[0])
    else:
        scale = _uniform_scale(x, residual, cap)
    state = (x + scale.view(-1, 1, 1, 1, 1) * residual).clamp(0, 1)
    if return_proposal:
        full = state if cap is None else (x + residual).clamp(0, 1)
        return (state, scale, full) if return_scale else (state, full)
    return (state, scale) if return_scale else state
