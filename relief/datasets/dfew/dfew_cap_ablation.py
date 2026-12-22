"""Compare capped and unrestricted DFEW inference with one trained checkpoint."""
import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch

from relief import project_root
from relief.core.basicvsr_backbone import load_basicvsr
from relief.training.basicvsr_run import table, windows
from relief.datasets.dfew.dfew_sr import STAGE, clip_frames, load_rows, q8, select, summary, tensors
from relief.evaluation.experiment import digest
from relief.core.models import Proposer
from relief.evaluation.rgb_ssim import compare_hwc, local_moments
from relief.datasets.vfhq.vfhq_external_score import new_directory
from relief.datasets.vfhq.vfhq_pixel_run import Settings, base_state, write_json
from relief.core.vfhq_pixel_step import pixel_step


@torch.inference_mode()
def score_clip(row, cfg, base, proposer, device):
    paths = clip_frames(row)
    modes = ('capped', 'uncapped')
    totals = {mode: dict(sse=0., ssim=0., cap_attempts=0, cap_binding=0, cap_holds=0) for mode in modes}
    pixels = frames = 0
    for start, n, skip in windows(len(paths), cfg.frames):
        low, ref = tensors(paths[start:start+n], device)
        initial = base_state(base, low)
        outputs = {}
        for mode in modes:
            state = initial
            stats = totals[mode]
            for cap in cfg.caps(mode):
                state, scale = pixel_step(proposer, state, low, cap, return_scale=True)
                if cap is not None:
                    factor = scale.item()
                    stats['cap_attempts'] += 1
                    stats['cap_binding'] += int(factor < 1)
                    stats['cap_holds'] += int(factor == 0)
            outputs[mode] = q8(state[0, skip:]).permute(0, 2, 3, 1).cpu().numpy()
        refs = q8(ref[skip:]).permute(0, 2, 3, 1).cpu().numpy()
        for i, frame in enumerate(refs):
            reference = np.ascontiguousarray(frame, dtype=np.float64)
            moments = local_moments(reference)
            for mode in modes:
                pred = np.ascontiguousarray(outputs[mode][i], dtype=np.float64)
                totals[mode]['sse'] += np.square(pred - reference).sum()
                totals[mode]['ssim'] += compare_hwc(pred, reference, moments, 255.)
        frames += len(refs)
        pixels += refs.size
    if frames != len(paths):
        raise ValueError(f"{row['clip_id']}: scored {frames}/{len(paths)} frames")
    result = []
    for mode in modes:
        stats = totals[mode]
        result.append(dict(clip_id=row['clip_id'], method=mode, frames=frames,
                           mse_rgb=stats['sse'] / (pixels * 255**2), ssim_rgb=stats['ssim']/frames,
                           cap_attempts=stats['cap_attempts'], cap_binding=stats['cap_binding'],
                           cap_holds=stats['cap_holds']))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', type=int, choices=range(1, 6), default=1)
    parser.add_argument('--split', choices=('dev', 'test'), default='dev')
    parser.add_argument('--device', default=os.environ.get('RELIEF_DEVICE', 'cuda'))
    parser.add_argument('--out', type=Path, help='new output directory (default: FOLD_RUN/cap_ablation_SPLIT)')
    args = parser.parse_args()
    project = project_root()
    fold = f'fold_{args.fold}'
    run = Path(os.environ.get('DFEW_RUN', project/'runs/dfew_mean4')) / fold
    manifest = Path(os.environ.get('DFEW_PREPARED', project/'data/dfew_prepared_mean4')) / fold / 'manifest.csv'
    weights = Path(os.environ.get('DFEW_BASE', project/'weights/Blind-Setting-X4/BasicVSR/net_g_300000.pth'))
    checkpoint = run / 'sr/best.pt'
    out = args.out or run / ('cap_ablation_' + args.split)
    payload = torch.load(checkpoint, weights_only=True, map_location='cpu')
    meta = payload['meta']
    manifest_sha, base_sha = digest(manifest), digest(weights)
    if (meta['stage'], str(meta['fold']), meta['manifest_sha256'], meta['base_sha256']) != (
            STAGE, str(args.fold), manifest_sha, base_sha):
        raise ValueError('checkpoint, manifest, fold or BasicVSR weights do not match')
    cfg = Settings(**meta['settings'])
    if cfg.schedule != 'capped':
        raise ValueError('expected a refiner trained with capped updates')
    rows = select(load_rows(manifest), args.split)
    with new_directory(out) as ready:
        proposer = Proposer(cfg.width).to(args.device).eval()
        proposer.load_state_dict(payload['model'], strict=True)
        base = load_basicvsr(weights, device=args.device, backend='upstream').eval()
        scores = []
        for i, row in enumerate(rows, 1):
            scores.extend(score_clip(row, cfg, base, proposer, args.device))
            if i % 50 == 0:
                print(f'{i}/{len(rows)} {args.split} clips', flush=True)
        totals = summary(scores)
        for record in totals:
            items = [s for s in scores if s['method'] == record['method']]
            record['clip_balanced_ssim_rgb'] = math.fsum(s['ssim_rgb'] for s in items) / len(items)
            record['cap_holds'] = sum(s['cap_holds'] for s in items)
        table(ready/'per_clip.csv', scores)
        table(ready/'summary.csv', totals)
        write_json(ready/'run.json', dict(meta, split=args.split, epoch=payload['epoch'],
                   checkpoint_sha256=digest(checkpoint), device=args.device, test_schedules=['capped','uncapped'],
                   pixel_precision='rgb8', metric='clip-balanced MSE, PSNR of that MSE and clip-balanced RGB SSIM'))
    print((out / 'summary.csv').read_text().rstrip())


if __name__ == '__main__':
    main()
