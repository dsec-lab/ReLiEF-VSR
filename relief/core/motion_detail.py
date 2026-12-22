"""Neighbour evidence on the target grid and a phase-resolved x4 correction head."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from relief.core.models import ResidualBlock


def sample_grid(flow):
    """Backward sampling map: output at p reads source at p + flow[p], in pixel units."""
    h, w = flow.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=flow.device, dtype=flow.dtype),
                          torch.arange(w, device=flow.device, dtype=flow.dtype), indexing='ij')
    sx, sy = x + flow[:, 0], y + flow[:, 1]
    valid = ((sx >= 0) & (sx <= w-1) & (sy >= 0) & (sy <= h-1)).unsqueeze(1)
    grid = torch.stack(((sx + .5) * (2/w) - 1, (sy + .5) * (2/h) - 1), -1)
    return grid, valid


def warp(source, grid):
    return F.grid_sample(source, grid, mode='bilinear', padding_mode='border', align_corners=False)


@torch.no_grad()
def motion_evidence(low, initial, to_previous, to_next):
    """Frozen, window-local evidence. Array i of either flow refers to the pair (i,i+1).

    to_next samples i+1 on i's grid; to_previous samples i on i+1's grid.
    Each valid neighbour votes for a correction to the initializer, with a unit self vote.
    """
    t, ch, h, w = low.shape
    if (t < 2 or ch != 3 or initial.shape != (t, 3, h*4, w*4) or
            any(f.shape != (t-1, 2, h, w) for f in (to_previous, to_next))):
        raise ValueError('inconsistent x4 video and motion geometry')
    if not all(torch.isfinite(f).all() for f in (to_previous, to_next)):
        raise ValueError('nonfinite optical flow')
    initial = initial.float()
    diff = torch.zeros_like(initial)
    support = torch.zeros_like(initial[:, :1])
    pairs = ((slice(None, -1), slice(1, None), to_next, to_previous),
             (slice(1, None), slice(None, -1), to_previous, to_next))
    for target, source, flow, reverse in pairs:
        grid, valid = sample_grid(flow)
        photo = (warp(low[source], grid) - low[target]).abs().mean(1, keepdim=True)
        cycle = (flow + warp(reverse, grid)).square().sum(1, keepdim=True)
        # 0.10 is an RGB difference on [0,1]; 1.0 is the LR cycle-error scale in pixels.
        confidence = valid * torch.exp(-photo/.10 - cycle/2.)
        hr_flow = 4 * F.interpolate(flow, scale_factor=4, mode='bilinear', align_corners=False)
        hr_grid, inside = sample_grid(hr_flow)
        weight = inside * F.interpolate(confidence, scale_factor=4, mode='bilinear', align_corners=False)
        diff[target] += weight * (warp(initial[source], hr_grid) - initial[target])
        support[target] += weight
    diff = diff / (1 + support)
    return torch.cat((F.pixel_unshuffle(diff, 4), F.avg_pool2d(support / 2, 4)), 1)


class PhaseProposer(nn.Module):
    """Learn a cell mean and sixteen subpixel details per colour on the native LR grid."""
    uses_budget = True
    def __init__(self, width=64, uses_motion=True, checkpoint_blocks=False):
        super().__init__()
        self.uses_motion = uses_motion
        self.checkpoint_blocks = checkpoint_blocks
        # RGB, HR phases, AU evidence, aligned neighbours and normalized round budget.
        self.stem = nn.Conv2d(117, width, 3, padding=1)
        self.blocks = nn.Sequential(*(ResidualBlock(width) for _ in range(6)))
        self.out = nn.Conv2d(width, 3 + 48, 3, padding=1)
        self.gate = nn.Linear(width + 1, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, math.log(2.))

    def forward(self, low, state, lower, upper, *, motion=None, budget_fraction=1., pixel_step=.025):
        if motion is None:
            if self.uses_motion:
                raise ValueError('motion-phase proposer needs the aligned window evidence')
            motion = low.new_zeros(len(low), 49, *low.shape[-2:])
        au = torch.cat(((lower + upper)/2, (upper - lower)/2), 1)
        budget = low.new_full((len(low), 1, *low.shape[-2:]), budget_fraction)
        x = torch.cat((low, F.pixel_unshuffle(state, 4),
                       au[:, :, None, None].expand(-1, -1, *low.shape[-2:]), motion, budget), 1)
        hidden = F.relu(self.stem(x)).transpose(0, 1).unsqueeze(0)
        if self.checkpoint_blocks and self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint_sequential
            hidden = checkpoint_sequential(self.blocks, 3, hidden, use_reentrant=False, preserve_rng_state=False)
        else:
            hidden = self.blocks(hidden)
        encoded = hidden.squeeze(0).transpose(0, 1)
        pooled = encoded.mean(dim=(0, 2, 3))
        gate_input = torch.cat((pooled, pooled.new_tensor([budget_fraction])))
        gain = self.gate(gate_input).sigmoid()
        dc, phases = self.out(encoded).tanh().split((3, 48), dim=1)
        phases = phases.reshape(len(low), 3, 16, *low.shape[-2:])
        detail = phases - phases.mean(2, keepdim=True)
        # A dimensionless proposal can exceed its nominal radius. The selector
        # still measures and constrains the actual projected block RMS.
        # One gain for the whole window keeps each colour's subpixel detail zero-mean.
        correction = (2 * pixel_step) * gain * (dc.unsqueeze(2) + detail)
        return F.pixel_shuffle(correction.flatten(1, 2), 4)
