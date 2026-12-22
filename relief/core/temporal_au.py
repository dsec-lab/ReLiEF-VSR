"""AU readers for consecutive frames from one subject on one fixed face track."""
import torch
from torch import nn
from torch.nn import functional as F
from relief.core.models import ActionReader


class TemporalActionReader(ActionReader):
    def __init__(self, estimate_scale=False, imagenet=False, scale_floor=1e-4):
        super().__init__(estimate_scale, imagenet)
        if not 0 < scale_floor <= 1:
            raise ValueError("scale_floor must be in normalized AU units (0,1]")
        self.scale_floor = float(scale_floor)
        self.head = self.encoder.fc
        self.encoder.fc = nn.Identity()
        self.context = nn.Sequential(
            nn.Conv1d(512, 64, 3, padding=1, padding_mode='replicate'), nn.ReLU(),
            nn.Conv1d(64, 512, 3, padding=1, padding_mode='replicate'))
        # Starts at exactly the matched single-frame head.
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)

    def features(self, clip):
        """Contextual pre-head features on the original time axis (T,512)."""
        frames = F.interpolate(clip, (224, 224), mode='bilinear', align_corners=False, antialias=True)
        features = self.encoder((frames - self.rgb_mean) / self.rgb_std)
        contextual = self.context(features.T.unsqueeze(0))[0].T
        return features + contextual

    def forward(self, clip):
        logits = self.head(self.features(clip))
        mu = logits[:, :8].sigmoid()
        if self.estimate_scale:
            return mu, F.softplus(logits[:, 8:]) + self.scale_floor
        return mu


def make_reader(kind, architecture, imagenet=False, *, scale_floor=1e-4):
    if kind not in ('lr-au', 'hr-au') or architecture not in ('frame', 'temporal', 'temporal_diff'):
        raise ValueError('unknown AU reader or architecture')
    if architecture == 'frame':
        if scale_floor != 1e-4:
            raise ValueError('custom scale floor requires a temporal reader')
        return ActionReader(kind == 'lr-au', imagenet)
    return TemporalActionReader(kind == 'lr-au', imagenet, scale_floor=scale_floor)


def reader_loss(output, target, use_difference, *, positive_weight=1., change_weight=4.):
    """AU intensity in [0,1]. LR scale is in the same units as its center."""
    observed = torch.isfinite(target)
    if not observed.any():
        raise ValueError('no observed AU target')
    if isinstance(output, tuple):
        prediction, scale = output
        intensity = ((prediction[observed] - target[observed]).abs() / scale[observed]
                     + torch.log(2 * scale[observed]))
    else:
        prediction = output
        intensity = (prediction[observed] - target[observed]).abs()
    if positive_weight == 1.:
        loss = intensity.mean()
    else:
        weight = 1. + (positive_weight - 1.) * (target[observed] > 0).to(intensity.dtype)
        loss = (weight * intensity).sum() / weight.sum()
    if use_difference:
        pairs = observed[:-1] & observed[1:]
        if pairs.any():
            change = target.diff(dim=0)[pairs]
            weight = 1.0 + (change_weight - 1.) * (change != 0).to(change.dtype)
            error = (prediction.diff(dim=0)[pairs] - change).abs()
            loss = loss + 0.5 * (weight * error).sum() / weight.sum()
    return loss
