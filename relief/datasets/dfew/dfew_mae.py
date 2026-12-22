"""Matched-image evaluation with the authors' fold-specific MAE-DFER classifier."""
import argparse
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from relief.datasets.dfew.dfew_expression import load_manifest, score_frozen
from third_party.mae_dfer.modeling_finetune import vit_base_dim512_no_depth_patch16_160


class MAEReader(nn.Module):
    """One common 16-frame view of all restoration conditions, in official class order."""
    def __init__(self):
        super().__init__()
        self.encoder = vit_base_dim512_no_depth_patch16_160(
            depth=16, num_classes=7, all_frames=16, tubelet_size=2, use_mean_pooling=True,
            attn_type='local_global', lg_region_size=(2, 5, 10), lg_classify_token_type='region')
        self.register_buffer('mean', torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer('std', torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, video):
        batch, time, c, h, w = video.shape
        x = F.interpolate(video.reshape(-1, c, h, w), size=(160, 160), mode='bilinear',
                          align_corners=False, antialias=True)
        x = ((x-self.mean)/self.std).reshape(batch, time, c, 160, 160)
        return self.encoder(x.transpose(1, 2).contiguous())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('manifest', 'checkpoint', 'restored', 'out'):
        p.add_argument(key, type=Path)
    p.add_argument('--checkpoint-fold', type=int, choices=range(1, 6), required=True,
                   help='fold named by the authors for this downloaded checkpoint')
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--condition', action='append', default=[], metavar='NAME=DIR')
    a = p.parse_args()
    fold = load_manifest(a.manifest)[0].fold
    if fold != a.checkpoint_fold:
        p.error('checkpoint fold and manifest fold differ')
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    if 'args' in checkpoint:
        options = checkpoint['args']
        data = options.get('data_path', '') if isinstance(options, dict) else getattr(options, 'data_path', '')
        stamp = re.findall(r'(?:split|fold)[_-]?0*([1-5])(?:\D|$)', str(data), re.I)
        if stamp and {int(x) for x in stamp} != {fold}:
            p.error('stored MAE-DFER training data_path identifies a different fold')
    state = checkpoint.get('model', checkpoint.get('module', checkpoint))
    if all(key.startswith('module.') for key in state):
        state = {key[7:]: v for key, v in state.items()}
    net = MAEReader()
    net.encoder.load_state_dict(state, strict=True)
    del checkpoint, state
    meta = dict(method='MAE-DFER', source='sunlicai/MAE-DFER', fold=fold,
                architecture='dim512_depth16_lg2510_region', evaluation='16 temporal-bin centers, 160px; one view')
    score_frozen(a, net, frames=16, method='MAE-DFER', training_meta=meta)


if __name__ == '__main__':
    main()
