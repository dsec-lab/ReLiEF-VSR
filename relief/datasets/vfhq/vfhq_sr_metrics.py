"""Replay the existing RGB8 VFHQ/DicFace comparison and add full-reference RGB SSIM."""
import argparse
from collections import defaultdict
from hashlib import sha256
import math
from pathlib import Path

import numpy as np
import torch

from relief.training.basicvsr_run import table, to_tensor, windows
from relief.evaluation.compare import measure, psnr
from relief.evaluation.experiment import digest
from relief.datasets.vfhq.vfhq_external_score import (check_reference, check_tree, filename, load_json, native_scores,
                                 new_directory, png, staged_inputs, test_metadata)
from relief.datasets.vfhq.vfhq_pixel_run import BASE, base_state, frozen_backbone, load_fit, method_label, split_rows, write_json
from relief.core.vfhq_pixel_step import pixel_step
from relief.evaluation.rgb_ssim import ssim_rgb
from relief.data.video_data import read_sample


def rgb8(state, skip):
    return state[0, skip:].detach().cpu().mul(255).round().clamp(0, 255).div(255).numpy()


def record_window(sums, label, gt, pred):
    mse = measure(gt, pred, None)['mse_rgb']
    sums[label][0] += mse * gt.size
    sums[label][1] += math.fsum(ssim_rgb(x, y) for x, y in zip(gt, pred))


def cached_frames(row, ids, predictions, hashes):
    result = []
    for idx in ids:
        key = Path(row.clip) / filename(idx)
        data = (predictions / key).read_bytes()
        result.append(png(key, data, decode=True))
        prefix = key.as_posix().encode() + b'\0'
        hashes['predictions'].update(prefix + sha256(data).digest())
        hashes['gt'].update(prefix + bytes.fromhex(digest(row.hr_files[idx])))
    return np.stack(result)


def summarize(clips):
    groups = defaultdict(list)
    for clip in clips:
        groups[clip['method'], clip['source']].append(clip)
    methods = defaultdict(list)
    group_rows = []
    for (method, source), items in groups.items():
        n = len(items)
        record = dict(method=method, source=source, clips=n, frames=sum(c['frames'] for c in items),
                      mse_rgb=math.fsum(c['mse_rgb'] for c in items)/n,
                      ssim_rgb=math.fsum(c['ssim_rgb'] for c in items)/n)
        record['psnr_of_mean_mse_db'] = psnr(record['mse_rgb'])
        group_rows.append(record)
        methods[method].append(record)
    summary = []
    for method, items in methods.items():
        n = len(items)
        mse = math.fsum(g['mse_rgb'] for g in items)/n
        ssim = math.fsum(g['ssim_rgb'] for g in items)/n
        summary.append(dict(method=method, groups=n, clips=sum(g['clips'] for g in items),
                            frames=sum(g['frames'] for g in items), group_balanced_mse_rgb=mse,
                            psnr_of_group_balanced_mse_db=psnr(mse), group_balanced_ssim_rgb=ssim))
    return group_rows, summary


@torch.inference_mode()
def run(args):
    comparison = args.comparison or args.arm / 'dicface_iccv2025' / 'comparison'
    out = args.out or comparison.parent / 'psnr_ssim'
    if out.exists():
        raise FileExistsError(out)
    meta = load_json(comparison / 'run.json')
    manifest_hash = digest(args.manifest)
    native = test_metadata(args.arm / 'test', manifest_hash)
    reference = meta['rgb8_reference_metadata']
    check_reference(native, reference)
    if (meta['manifest_sha256'] != manifest_hash or meta['method'] != 'DicFace'
            or meta['native_test_metadata_sha256'] != digest(args.arm / 'test' / 'run.json')):
        raise ValueError(f'{comparison}: comparison belongs to a different VFHQ run')
    split = split_rows(args.manifest)
    tests = split['test']
    ref_rows, ref_methods = native_scores(comparison, tests)
    canonical = {(r['clip'], r['method']): r['mse_rgb'] for r in ref_rows}
    pred_dir = Path(meta['predictions'])
    staged_inputs(pred_dir.parent, tests, native)
    check_tree(pred_dir, tests)
    base_path = args.weights_dir / 'BasicVSR' / 'net_g_300000.pth'
    gan_path = args.weights_dir / 'BasicVSR-GAN' / 'net_g_400000.pth'
    if digest(base_path) != reference['base_sha256'] or digest(gan_path) != reference['gan_sha256']:
        raise ValueError('selected weight files differ from the scored BasicVSR or GAN checkpoint')
    base = frozen_backbone(base_path, args.device, tests)
    gan = frozen_backbone(gan_path, args.device, tests)
    fits = reference['fits']
    refiners = {}
    for i, (folder, training, schedules) in enumerate((
        ('fit', 'capped', ('capped', 'uncapped')), ('control', 'uncapped', ('uncapped',)),
    )):
        path = args.arm / folder / 'best.pt'
        model, cfg, info = load_fit(path, manifest_hash, reference['base_sha256'], split, args.device)
        if (info['sha256'] != fits[i]['sha256'] or cfg.schedule != training
                or cfg.frames != reference['frames_per_window']):
            raise ValueError(f'{path}: checkpoint or schedule mismatch')
        for schedule in schedules:
            refiners[method_label(training, schedule)] = (model, cfg.caps(schedule))
    if ref_methods != {BASE, 'BasicVSR-GAN', 'DicFace', *refiners}:
        raise ValueError(f'{comparison}: method roster differs')
    hashes = {key: sha256() for key in ('gt', 'predictions')}
    records = []
    for row in tests:
        sums = defaultdict(lambda: [0., 0.])
        frame_count = pixels = 0
        if row.hr_files is None:
            raise ValueError(f'{row.clip}: expected one GT PNG per native LR frame')
        for start, length, skip in windows(row.length, reference['frames_per_window']):
            low, high, ids = read_sample(row, need_hr=True, start=start, length=length)
            gt = high[skip:]
            lr = to_tensor(low, args.device).unsqueeze(0)
            x0 = base_state(base, lr)
            record_window(sums, BASE, gt, rgb8(x0, skip))
            for method, (model, caps) in refiners.items():
                state = x0
                for cap in caps:
                    state = pixel_step(model, state, lr, cap)
                record_window(sums, method, gt, rgb8(state, skip))
            record_window(sums, 'BasicVSR-GAN', gt, rgb8(base_state(gan, lr), skip))
            record_window(sums, 'DicFace', gt, cached_frames(row, ids[skip:], pred_dir, hashes))
            frame_count += len(gt)
            pixels += gt.size
        if frame_count != row.length:
            raise ValueError(f'{row.clip}: evaluation omitted or duplicated frames')
        for method, (squared_error, structural_score) in sums.items():
            mse = squared_error/pixels
            ssim = structural_score/frame_count
            expected = canonical[row.clip, method]
            if not math.isfinite(ssim) or not math.isclose(mse, expected, rel_tol=1e-5, abs_tol=1e-10):
                raise ValueError(f'{row.clip}/{method}: SSIM={ssim}, replay MSE {mse} vs reference {expected}')
            records.append(dict(method=method, source=row.source, source_video=row.source_row['source_video'],
                                clip=row.clip, frames=frame_count, mse_rgb=mse, psnr_rgb_db=psnr(mse),
                                ssim_rgb=ssim))
        print(f'{row.clip}: {frame_count} frames scored', flush=True)
    if {k: v.hexdigest() for k, v in hashes.items()} != meta['content_sha256']:
        raise ValueError('DicFace PNGs or GT inputs have changed since the RGB8 comparison')
    group_rows, summary = summarize(records)
    with new_directory(out) as ready:
        table(ready / 'clips.csv', records)
        table(ready / 'groups.csv', group_rows)
        table(ready / 'summary.csv', summary)
        write_json(ready / 'run.json', dict(comparison=str(comparison.resolve()),
                   comparison_metadata_sha256=digest(comparison / 'run.json'),
                   comparison_clips_sha256=digest(comparison / 'clips.csv'), manifest_sha256=manifest_hash,
                   device=args.device, pixel_precision='rgb8', psnr=reference['metric'],
                   ssim='RGB [0,1], single scale, no border shave, Gaussian 11x11 sigma 1.5 valid centers, '
                        'population moments, K1=.01 K2=.03, mean over channels, frames, clips, then sources.'))
    print(out / 'summary.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'arm', 'weights-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--comparison', type=Path, help='existing run_vfhq_dicface.sh comparison directory')
    parser.add_argument('--out', type=Path, help='new results directory (default: sibling psnr_ssim)')
    parser.add_argument('--device', default='cuda')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
