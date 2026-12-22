"""Trainable components for a fixed-track RGB clip. The time index is axis 0."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


class ActionReader(nn.Module):
    """Shared frame encoder architecture; the LR and restoration readers have separate weights."""

    def __init__(self, estimate_scale=False, imagenet=False):
        super().__init__()
        self.estimate_scale = estimate_scale
        self.encoder = resnet18(weights=ResNet18_Weights.DEFAULT if imagenet else None)
        self.encoder.fc = nn.Linear(self.encoder.fc.in_features, 16 if estimate_scale else 8)
        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, clip):
        frames = F.interpolate(clip, size=(224, 224), mode='bilinear', align_corners=False, antialias=True)
        logits = self.encoder((frames - self.rgb_mean) / self.rgb_std)
        center = logits[:, :8].sigmoid()
        if self.estimate_scale:
            return center, F.softplus(logits[:, 8:]) + 1e-4
        return center


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.time = nn.Conv3d(width, width, (3, 1, 1), padding=(1, 0, 0), padding_mode='replicate')
        self.space = nn.Conv3d(width, width, (1, 3, 3), padding=(0, 1, 1))

    def forward(self, x):
        return x + self.space(F.relu(self.time(x)))


class Proposer(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv3d(22, width // 2, (1, 3, 3), (1, 2, 2), (0, 1, 1)), nn.ReLU(),
            nn.Conv3d(width // 2, width, (1, 3, 3), (1, 2, 2), (0, 1, 1)), nn.ReLU(),
        )
        self.blocks = nn.Sequential(*(ResidualBlock(width) for _ in range(6)))
        self.out = nn.Conv2d(width, 3, 3, padding=1)

    def forward(self, lr, state, lower, upper):
        size = state.shape[-2:]
        enlarged = F.interpolate(lr, size=size, mode='bilinear', align_corners=False)
        au = torch.cat(((lower + upper) / 2, (upper - lower) / 2), dim=1)
        fields = au[:, :, None, None].expand(-1, -1, *size)
        clip = torch.cat((enlarged, state, fields), dim=1)
        features = self.blocks(self.down(clip.transpose(0, 1).unsqueeze(0)))
        features = features.squeeze(0).transpose(0, 1)
        return 0.1 * self.out(F.interpolate(features, size=size, mode='bilinear', align_corners=False)).tanh()
