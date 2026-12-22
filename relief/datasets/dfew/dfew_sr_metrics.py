"""Score the held-out DFEW RGB8 exports from run_dfew.sh test and dicface."""
import argparse
import csv
import math
from pathlib import Path
import re

import numpy as np

from relief.training.basicvsr_run import table
from relief.datasets.dfew.dfew_sr import CONDITIONS, STAGE, summary
from relief.evaluation.experiment import digest
from relief.evaluation.rgb_ssim import compare_hwc, local_moments
from relief.datasets.vfhq.vfhq_external_score import load_json, new_directory, png
from relief.datasets.vfhq.vfhq_pixel_run import write_json


def rgb8(path):
    chw = png(path, path.read_bytes(), decode=True)
    if chw.shape != (3, 224, 224):
        raise ValueError(f'{path}: expected 224x224 RGB8')
    return np.ascontiguousarray(np.rint(chw.transpose(1, 2, 0) * 255), dtype=np.float64)


def evaluate(fold_dir, out):
    native = fold_dir / 'export'
    combined = fold_dir / 'sr_vs_dicface'
    info = load_json(native / 'run.json')
    comparison = load_json(combined / 'run.json')
    if (info['stage'] != STAGE or info['split'] != 'test' or not info['saved_pngs']
            or info['evaluation_limit'] != 0 or comparison['external'] != 'DicFace'
            or comparison['native_metadata_sha256'] != digest(native / 'run.json')
            or comparison['external_provenance_sha256'] != digest(fold_dir / 'dicface.run.json')):
        raise ValueError('expected the matching full held-out test export and scored DicFace output')
    lengths = info['clip_lengths']
    if not lengths or any(not re.fullmatch(r'[0-9]{5}', k) or int(n) < 2 for k, n in lengths.items()):
        raise ValueError('invalid DFEW clip roster')
    roots = {method: native / method for method in CONDITIONS}
    roots['DicFace'] = fold_dir / 'dicface'
    trees = [native / 'ref', *roots.values()]
    for tree in trees:
        if {p.name for p in tree.iterdir()} != set(lengths):
            raise ValueError(f'{tree}: clip roster mismatch')
    with (combined / 'per_clip.csv').open(newline='') as stream:
        records = list(csv.DictReader(stream))
    scores = {(r['clip_id'], r['method']): r for r in records}
    if len(scores) != len(records) or set(scores) != {(clip, m) for clip in lengths for m in roots}:
        raise ValueError('combined per-clip score table does not match the exports')

    with new_directory(out) as ready:
        for i, (clip, n) in enumerate(sorted(lengths.items()), 1):
            names = [f'{j:08d}.png' for j in range(n)]
            for tree in trees:
                if {p.name for p in (tree / clip).iterdir()} != set(names):
                    raise ValueError(f'{tree / clip}: frame roster mismatch')
            per_frame = {m: [] for m in roots}
            for name in names:
                ref = rgb8(native / 'ref' / clip / name)
                ref_moments = local_moments(ref)
                for method, tree in roots.items():
                    pred = rgb8(tree / clip / name)
                    mse = np.mean(np.square(pred - ref)) / 255**2
                    per_frame[method].append((mse, compare_hwc(pred, ref, ref_moments, 255.)))
            for method, frame_scores in per_frame.items():
                mse, structural = zip(*frame_scores)
                row = scores[clip, method]
                if int(row['frames']) != n or not math.isclose(
                        math.fsum(mse) / n, float(row['mse_rgb']), rel_tol=1e-10, abs_tol=1e-15):
                    raise ValueError(f'{clip}/{method}: saved pixels differ from the previous MSE score')
                row['mean_frame_psnr_db'] = math.fsum(-10 * math.log10(x) if x else math.inf for x in mse) / n
                row['mean_frame_ssim_rgb'] = math.fsum(structural) / n
            if i % 50 == 0:
                print(f'{i}/{len(lengths)} clips scored', flush=True)

        results = summary(records)
        for r in results:
            clips = [s for s in records if s['method'] == r['method']]
            r['clip_balanced_mean_frame_psnr_db'] = math.fsum(s['mean_frame_psnr_db'] for s in clips) / len(clips)
            r['clip_balanced_ssim_rgb'] = math.fsum(s['mean_frame_ssim_rgb'] for s in clips) / len(clips)
        table(ready / 'per_clip.csv', records)
        table(ready / 'summary.csv', results)
        write_json(ready / 'run.json', dict(
            fold=info['fold'], native_metadata_sha256=comparison['native_metadata_sha256'],
            comparison_scores_sha256=digest(combined / 'per_clip.csv'), external='DicFace',
            protocol='mean4-rgb8. Full RGB frames. SSIM uses a valid 11x11 Gaussian (sigma 1.5), '
                     'population covariance, data range 255, and channel, frame, then clip averages. '
                     'PSNR of clip-balanced MSE and clip-balanced mean frame PSNR are reported separately.'))
    print(out / 'summary.csv')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('fold_dir', type=Path, help='run folder containing export, dicface and sr_vs_dicface')
    p.add_argument('--out', type=Path, help='default: FOLD_DIR/sr_metrics')
    a = p.parse_args()
    evaluate(a.fold_dir, a.out or a.fold_dir / 'sr_metrics')


if __name__ == '__main__':
    main()
