"""Inspect a previously trained pixel-only checkpoint on its own validation videos."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
from statistics import median

import torch

from relief import project_root
from relief.training.basicvsr_run import to_tensor, windows
from relief.evaluation.experiment import digest
from relief.datasets.vfhq.vfhq_pixel_run import base_state, frozen_backbone, load_fit, split_rows
from relief.core.vfhq_pixel_step import pixel_step
from relief.data.video_data import read_sample


def max_block_rms(before, after):
    diff = after.double() - before.double()
    batch, time, channels, height, width = diff.shape
    cells = diff.reshape(batch, time, channels, height // 4, 4, width // 4, 4)
    return cells.square().mean(dim=(4, 6)).max().sqrt().item()


def compare_context(base, measurement, full_state, target, skip, patch):
    # Probe the same central HR pixels with and without surrounding LR context.
    height, width = measurement.shape[-2:]
    if not patch or patch > min(height, width):
        return None
    top, left = (height - patch) // 2, (width - patch) // 2
    local = measurement[..., top:top + patch, left:left + patch].contiguous()
    ys, xs = slice(4*top, 4*(top + patch)), slice(4*left, 4*(left + patch))
    cropped_base = base_state(base, local)[0, skip:].double()
    full_base = full_state[0, skip:, :, ys, xs].double()
    reference = target[:, :, ys, xs]
    return (reference.numel(), (cropped_base - full_base).square().sum().item(),
            (cropped_base - reference).square().sum().item(), (full_base - reference).square().sum().item())


@torch.inference_mode()
def audit(manifest, checkpoint, weights, device):
    splits = split_rows(manifest)
    model, cfg, fit = load_fit(checkpoint, digest(manifest), digest(weights), splits, device)
    if cfg.schedule != 'capped':
        raise ValueError('Supply the capped training checkpoint (fit/best.pt).')
    caps = cfg.caps('capped')
    base = frozen_backbone(weights, device, splits['dev'])
    observations = [[] for _ in caps]
    clips_by_source = defaultdict(list)
    context_results = []
    for row in splits['dev']:
        total_error = 0.
        initial_error_sum = 0.
        alignment_sum = 0.
        correction_energy_sum = 0.
        pixels = 0
        for start, length, skip in windows(row.length, cfg.frames):
            lr, hr, _ = read_sample(row, need_hr=True, start=start, length=length)
            measurement = to_tensor(lr, device).unsqueeze(0)
            target = to_tensor(hr[skip:], device).double()
            state = base_state(base, measurement)
            context = compare_context(base, measurement, state, target, skip, cfg.patch)
            if context is not None:
                context_results.append(context)

            def error(image):
                return (image[0, skip:].double() - target).square().mean().item()

            initial = state[0, skip:].double()
            desired = target - initial
            current_error = desired.square().mean().item()
            initial_error_sum += current_error * target.numel()
            for k, cap in enumerate(caps):
                accepted, scale, full = pixel_step(model, state, measurement, cap,
                                                   return_scale=True, return_proposal=True)
                factor = scale.item()
                peak = max_block_rms(state, full)
                accepted_peak = max_block_rms(state, accepted)
                if accepted_peak > cap + 1e-9 or (factor == 1 and not torch.equal(full, accepted)):
                    raise RuntimeError(f'{row.clip} window {start}, round {k+1}: inconsistent selection')
                if cap > 0 and abs(peak - cap) > 1e-9 and ((factor < 1) != (peak > cap)):
                    raise RuntimeError(f'{row.clip} window {start}, round {k+1}: unexpected scale')
                full_error, accepted_error = error(full), error(accepted)
                observations[k].append((peak, factor < 1, full_error - current_error,
                                        accepted_error - full_error))
                state, current_error = accepted, accepted_error
            # For the final released correction u and desired correction r,
            # MSE(initial) - MSE(final) = mean(2*r*u) - mean(u*u).
            correction = state[0, skip:].double() - initial
            alignment_sum += 2 * (desired * correction).sum().item()
            correction_energy_sum += correction.square().sum().item()
            total_error += current_error * target.numel()
            pixels += target.numel()
        clips_by_source[row.group].append((total_error / pixels, initial_error_sum / pixels,
                                           alignment_sum / pixels, correction_energy_sum / pixels))

    group_means = [tuple(math.fsum(values) / len(clips) for values in zip(*clips))
                   for clips in clips_by_source.values()]
    replay, initial_mse, alignment, energy = (math.fsum(values) / len(group_means)
                                              for values in zip(*group_means))
    gain = initial_mse - replay
    if not math.isclose(gain, alignment - energy, rel_tol=1e-9, abs_tol=1e-12):
        raise RuntimeError('group-balanced residual decomposition differs from the direct MSE gain')
    saved = fit['dev_group_balanced_mse_rgb']
    print(f"epoch={fit['best_epoch']} dev_groups={len(group_means)} "
          f"saved_dev_mse={saved:.12g} replay_dev_mse={replay:.12g} "
          f"difference={replay-saved:+.3g} width={cfg.width} base_context={cfg.base_context}")
    print(f"dev_base_minus_final_mse={gain:+.9g} twice_residual_alignment={alignment:+.9g} "
          f"correction_energy={energy:.9g} correction_rms={math.sqrt(energy):.9g} "
          f"desired_correction_rms={math.sqrt(initial_mse):.9g}")
    if context_results:
        pixels, difference, patch_error, full_error = map(math.fsum, zip(*context_results))
        print(f"center_crop_LR={cfg.patch} base_crop_vs_full_rms={math.sqrt(difference/pixels):.6g} "
              f"base_crop_mse={patch_error/pixels:.9g} base_full_same_area_mse={full_error/pixels:.9g}")
    print('round cap median_peak max_peak windows capped full_worse_than_hold cap_better_than_full '
          'cap_worse_than_full mean_window_full_minus_hold_mse mean_window_cap_minus_full_mse')
    for k, records in enumerate(observations):
        peaks = [r[0] for r in records]
        print(k+1, f'{caps[k]:.6g}', f'{median(peaks):.6g}', f'{max(peaks):.6g}', len(records),
              sum(r[1] for r in records), sum(r[2] > 0 for r in records),
              sum(r[1] and r[3] < 0 for r in records), sum(r[1] and r[3] > 0 for r in records),
              f'{math.fsum(r[2] for r in records)/len(records):+.5g}',
              f'{math.fsum(r[3] for r in records)/len(records):+.5g}')


if __name__ == '__main__':
    project = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=project/'runs/vfhq_blind4_source_holdout')
    parser.add_argument('--checkpoint', type=Path, help='capped checkpoint from the same split (default: RUN/fit/best.pt)')
    parser.add_argument('--base', type=Path, default=project/'weights/Blind-Setting-X4/BasicVSR/net_g_300000.pth')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    audit(args.run/'split/manifest.csv', args.checkpoint or args.run/'fit/best.pt', args.base, args.device)
