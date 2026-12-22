"""Train and apply the ReLiEF-VSR residual on a frozen BasicVSR result.

All video arrays are RGB in T,C,H,W order. Inference accepts no HR target or
annotation. The caller loads BasicVSR once and passes its detached x4 result,
so every candidate policy can reuse exactly the same initialization.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from relief.core.relief_vsr_core import RefinementConfig, project_observation, refine


def observation_for(protocol, requested='auto'):
    """Use exact per-cell observations only for the declared controlled operator."""
    if not isinstance(protocol, str) or not protocol.strip():
        raise ValueError('a degradation protocol is required')
    if requested == 'auto':
        return 'block_mean' if protocol == 'blockmean4' else 'pixel_box'
    if requested not in ('block_mean', 'pixel_box'):
        raise ValueError('observation model must be auto, block_mean or pixel_box')
    if requested == 'block_mean' and protocol != 'blockmean4':
        raise ValueError('block_mean projection requires a blockmean4 observation')
    return requested


def _tensor(value, device):
    if isinstance(value, np.ndarray) and not value.flags.writeable:
        value = value.copy()
    return torch.as_tensor(value, device=device, dtype=torch.float32)


def _context(raw, lr, box, device):
    raw, lr, box = map(np.asarray, (raw, lr, box))
    if (lr.ndim != 4 or lr.shape[0] < 2 or lr.shape[1] != 3 or min(lr.shape[-2:]) < 1
            or raw.shape != (*lr.shape[:2], 4 * lr.shape[2], 4 * lr.shape[3])):
        raise ValueError('expected LR T,3,h,w with at least two frames and a matching x4 RGB result')
    if (not np.isfinite(lr).all() or lr.min() < 0 or lr.max() > 1
            or not np.isfinite(raw).all()):
        raise ValueError('invalid LR measurements or BasicVSR output')
    if (box.shape != (2, len(lr), 8) or not np.isfinite(box).all() or box.min() < 0
            or box.max() > 1 or (box[0] > box[1]).any()):
        raise ValueError('expected ordered normalized AU bounds (2,T,8)')
    t_lo, t_hi = _tensor(box, device)
    return _tensor(lr, device), t_lo, t_hi


def _action_callback(reader, device):
    reader.eval()

    @torch.no_grad()
    def evaluate(candidate):
        return reader(_tensor(candidate, device)).cpu().numpy()

    return evaluate


@torch.inference_mode()
def restore_clip(raw, lr, box, reader, proposer, *, protocol, observation_model='auto',
                 device='cpu', config=None, mode='regional', mouth_mask=None, brow_mask=None):
    """Return final frames and the per-round acceptance trace on one LR track."""
    observation = observation_for(protocol, observation_model)
    cfg = config or RefinementConfig()
    if cfg.scale != 4:
        raise ValueError('BasicVSR restoration requires scale=4')
    t_lr, t_lo, t_hi = _context(raw, lr, box, device)
    proposer.eval()

    def residual(current, _round):
        return proposer(t_lr, _tensor(current, device), t_lo, t_hi).cpu().numpy()

    return refine(raw, lr, box[0], box[1], _action_callback(reader, device), residual,
                  mouth_mask, brow_mask, mode, cfg, observation_model=observation)


class _VGGFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16
        self.features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16]
        self.register_buffer('mean', torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer('std', torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, clip):
        frames = F.interpolate(clip, size=(224, 224), mode='bilinear', align_corners=False, antialias=True)
        return self.features((frames - self.mean) / self.std)


def make_perceptual(device):
    """Frozen ImageNet VGG16 features with the same preprocessing as train.py."""
    return _VGGFeatures().to(device).eval().requires_grad_(False)


def train_proposal_step(raw, lr, hr, box, reader, proposer, optimizer, *,
                        protocol, observation_model='auto', device='cpu', config=None,
                        mode='regional', mouth_mask=None, brow_mask=None, train_rounds=1,
                        change_weight=1.0, perceptual=None, feature_weight=0.0):
    """Take one optimizer step on held-out-subject training boxes and paired HR.

    With train_rounds=1, supervise the clipped unprojected correction at X0.
    Longer runs accumulate gradients only at actual proposal-generating states
    visited by the fixed selector. The AU reader and discrete selection stay
    outside autograd, and all states are generated with the same weight values.
    """
    cfg = config or RefinementConfig()
    if type(train_rounds) is not int or not 1 <= train_rounds <= cfg.horizon or cfg.scale != 4:
        raise ValueError('train_rounds must be in [1,horizon] on the x4 grid')
    if train_rounds > 1 and reader is None:
        raise ValueError('multi-round training requires a frozen HR-side AU predictor')
    if any(not math.isfinite(w) or w < 0 for w in (change_weight, feature_weight)):
        raise ValueError('loss weights must be finite and nonnegative')
    if feature_weight and perceptual is None:
        raise ValueError('provide frozen perceptual features or use feature_weight=0')
    observation = observation_for(protocol, observation_model)
    t_lr, t_lo, t_hi = _context(raw, lr, box, device)
    hr = np.asarray(hr)
    if hr.shape != raw.shape or not np.isfinite(hr).all() or hr.min() < 0 or hr.max() > 1:
        raise ValueError('expected a finite normalized reference on the output grid')
    if protocol == 'blockmean4':
        t, c, h, w = lr.shape
        means = hr.reshape(t, c, h, 4, w, 4).mean(axis=(3, 5))
        if not np.allclose(means, lr, rtol=0, atol=2e-6):
            raise ValueError('the supplied HR/LR pair does not satisfy blockmean4')
    target = _tensor(hr, device).detach()
    target_change = target.diff(dim=0)
    if feature_weight:
        perceptual.eval().requires_grad_(False)
        with torch.no_grad():
            target_features = perceptual(target)
    totals = dict(loss=0.0, pixel_l1=0.0, change_l1=0.0, feature_l1=0.0)
    count = 0

    def supervised_residual(current, _round):
        nonlocal count
        state = _tensor(current, device).detach()
        update = proposer(t_lr, state, t_lo, t_hi)
        pred = (state + update).clamp(0, 1)
        pixel = F.l1_loss(pred, target)
        change = F.l1_loss(pred.diff(dim=0), target_change)
        loss = pixel + change_weight * change
        if feature_weight:
            feature = F.l1_loss(perceptual(pred), target_features)
            loss = loss + feature_weight * feature
            totals['feature_l1'] += feature.item()
        if not torch.isfinite(loss):
            raise ValueError('nonfinite proposal loss')
        loss.backward()
        totals['loss'] += loss.item()
        totals['pixel_l1'] += pixel.item()
        totals['change_l1'] += change.item()
        count += 1
        return update.detach().cpu().numpy()

    # The proposer contains convolutions and ReLUs only. Evaluation mode also
    # preserves fixed buffers during candidate selection if this is extended.
    original_mode = proposer.training
    proposer.eval()
    optimizer.zero_grad(set_to_none=True)
    result = None
    try:
        if train_rounds > 1:
            result = refine(raw, lr, box[0], box[1], _action_callback(reader, device),
                            supervised_residual, mouth_mask, brow_mask, mode, cfg,
                            observation_model=observation, max_rounds=train_rounds)
        if count == 0:
            supervised_residual(project_observation(raw, lr, 4, observation), 0)
        for parameter in proposer.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(count)
        optimizer.step()
    except BaseException:
        optimizer.zero_grad(set_to_none=True)
        raise
    finally:
        proposer.train(original_mode)
    stats = {name: value / count for name, value in totals.items()}
    return dict(stats, train_states=count, accepted_steps=(sum(
        step['event'] == 'accepted' for step in result.history) if result is not None else 0),
        rollout_stop=result.stop_reason if result is not None else 'warmup')
