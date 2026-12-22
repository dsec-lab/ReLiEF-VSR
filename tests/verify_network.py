"""A CPU-sized controlled x4 reconstruction experiment with known subpixel translations.

No face dataset, external checkpoint or expression label is used. All four arms see
the same synthetic training clips and are evaluated once on disjoint generator seeds.
"""
import argparse
import json
import math

import torch
from torch.nn import functional as F

from relief.core.models import Proposer
from relief.core.motion_detail import PhaseProposer, motion_evidence
from relief.core.relief_vsr_core import RefinementConfig
from relief.core.shared_refinement import FULL, POLICIES, project, restore


def example(seed, device):
    rng = torch.Generator().manual_seed(seed)
    params = torch.rand(9, generator=rng).tolist()
    y, x = torch.meshgrid(torch.arange(48), torch.arange(48), indexing='ij')
    angle = 2*math.pi*params[0]
    u = x*math.cos(angle) + y*math.sin(angle)
    v = y*math.cos(angle) - x*math.sin(angle)
    phase = 2*math.pi*(u/(5+6*params[1]) + params[2])
    bands = (.22*torch.tanh(2.5*torch.sin(phase)) +
             .10*torch.cos(2*math.pi*(v/(12+5*params[3])+params[4])))
    colour = torch.tensor(params[5:8]).view(3, 1, 1)
    texture = .5 + (.6+.4*colour)*bands
    shift = 1 + int(params[8]*3)
    hr = torch.stack([texture.roll(t*shift, dims=-1) for t in (-1, 0, 1)]).to(device)
    lr = F.avg_pool2d(hr, 4)
    start = F.interpolate(lr, scale_factor=4, mode='bilinear', align_corners=False)
    initial = project(start, lr, 'blockmean4')
    flow = lr.new_zeros(2, 2, 12, 12)
    flow[:, 0] = shift/4
    motion = motion_evidence(lr, initial, -flow, flow)
    return lr, hr, start, motion


def run(steps=96, device='cpu'):
    torch.set_num_threads(1)
    cfg = RefinementConfig(horizon=3, pixel_budget=.3, tau_pixel=0, tau_loss=0, scales=6)
    training = [example(i, device) for i in range(steps)]
    testing = [example(12000+i, device) for i in range(32)]
    def forward(model, policy, data, train):
        lr, hr, start, motion = data
        box = (lr.new_zeros(3, 8), lr.new_ones(3, 8))
        def constant_reader(x):
            return x.new_full((len(x), 8), .5)
        return restore(start, lr, box, constant_reader, model, (None, None), 'blockmean4',
                       cfg, policy, target=hr if train else None, rounds=2 if train else None,
                       motion=motion)
    scores = {}
    ref_errors = [(project(s,l,'blockmean4')-h).square().mean().item() for l,h,s,_ in testing]
    scores['initializer'] = dict(psnr=-10*math.log10(sum(ref_errors)/len(ref_errors)))
    for name in ('legacy_grid','phase_grid','motion_grid','full'):
        torch.manual_seed(3481)
        model = (Proposer(16) if name=='legacy_grid' else
                 PhaseProposer(16, uses_motion=name in ('motion_grid','full'))).to(device)
        torch.nn.init.zeros_(model.out.weight)
        torch.nn.init.zeros_(model.out.bias)
        opt = torch.optim.AdamW(model.parameters(), lr=.001)
        policy = FULL if name=='full' else POLICIES['grid_only']
        for sample in training:
            opt.zero_grad(set_to_none=True)
            _, trace = forward(model, policy, sample, True)
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.div_(len(trace))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        errors = []
        limited = 0
        model.eval()
        with torch.inference_mode():
            for sample in testing:
                value, trace = forward(model, policy, sample, False)
                errors.append((value-sample[1]).square().mean().item())
                limited += sum(s['selected_budget'] for s in trace)
        scores[name] = dict(psnr=-10*math.log10(sum(errors)/len(errors)),
                            improved_vs_initializer=sum(a<b for a,b in zip(errors,ref_errors)),
                            selected_budget_rounds=limited, parameters=sum(p.numel() for p in model.parameters()))
    return dict(task='synthetic translated textures, known flow, no active AU or face benchmark',
                train_steps=steps, held_out_clips=len(testing), width=16, seed=3481, device=device, scores=scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu', choices=['cpu','cuda'])
    args = parser.parse_args()
    print(json.dumps(run(device=args.device), indent=2, allow_nan=False))
