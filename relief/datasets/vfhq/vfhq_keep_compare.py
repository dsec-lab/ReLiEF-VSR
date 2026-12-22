"""Add a frozen external restorer to the VFHQ blind4 RGB8 PSNR/SSIM comparison."""
import argparse
from collections import defaultdict
from hashlib import sha256
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from relief import project_root
from relief.training.basicvsr_run import table
from relief.evaluation.compare import psnr
from relief.evaluation.experiment import digest
from relief.baselines.keep_bridge import restore
from relief.datasets.vfhq.vfhq_external_score import (DEFAULT_RUN, check_reference, filename, load_json, native_run,
                                 native_scores, new_directory, png, staged_inputs)
from relief.datasets.vfhq.vfhq_pixel_run import write_json
from relief.datasets.vfhq.vfhq_sr_metrics import record_window, summarize
from relief.data.video_data import csv_rows


def reference_rows(metrics, comparison, rows, methods):
    reference, scored = native_scores(comparison, rows)
    records, available = native_scores(metrics, rows)
    if available != scored or scored != methods | {'DicFace'}:
        raise ValueError('Reference tables must contain the complete native and DicFace method roster')
    expected = {(r['clip'], r['method']): r['mse_rgb'] for r in reference}
    for record, raw in zip(records, csv_rows(metrics / 'clips.csv')):
        key = record['clip'], record['method']
        ssim = float(raw['ssim_rgb'])
        if not math.isfinite(ssim) or not math.isclose(record['mse_rgb'], expected[key],
                                                       rel_tol=1e-5, abs_tol=1e-10):
            raise ValueError(f'{metrics}: invalid SSIM or RGB8 reference MSE for {key}')
        record['ssim_rgb'] = ssim
    # Ensure the reused clip-level SSIMs also reproduce the existing reported table.
    _, computed = summarize(records)
    saved = csv_rows(metrics / 'summary.csv')
    by_method = {r['method']: r for r in saved}
    if len(saved) != len(available) or set(by_method) != available:
        raise ValueError(f'{metrics}: summary method roster mismatch')
    for item in computed:
        for key, value in item.items():
            if key != 'method' and not math.isclose(value, float(by_method[item['method']][key]),
                                                    rel_tol=1e-11, abs_tol=1e-13):
                raise ValueError(f'{metrics}: existing {item["method"]} summary differs at {key}')
    return records


def compare(method, manifest, arm, out, infer, provenance):
    """infer(row, lr_dir, ordered source PNG names, output_dir) writes one RGB8 x4 PNG per input."""
    manifest, arm, out = map(Path, (manifest, arm, out))
    if out.exists() or out.is_symlink():
        raise FileExistsError(f'{out}: choose a new output directory')
    rows, native, methods = native_run(arm, manifest)
    if not method.strip() or method != method.strip() or method in methods | {'DicFace'}:
        raise ValueError(f'Invalid external method label {method!r}')
    comparison = arm / 'dicface_iccv2025' / 'comparison'
    metrics = comparison.parent / 'psnr_ssim'
    scored = load_json(comparison / 'run.json')
    previous = load_json(metrics / 'run.json')
    check_reference(native, scored['rgb8_reference_metadata'])
    stamp = native['manifest_sha256']
    if (scored.get('method') != 'DicFace' or scored.get('manifest_sha256') != stamp
            or scored.get('pixel_precision') != 'rgb8' or previous.get('pixel_precision') != 'rgb8'
            or previous.get('manifest_sha256') != stamp
            or scored.get('native_test_metadata_sha256') != digest(arm / 'test' / 'run.json')
            or previous.get('comparison_clips_sha256') != digest(comparison / 'clips.csv')
            or previous.get('comparison_metadata_sha256') != digest(comparison / 'run.json')):
        raise ValueError('VFHQ reference tables were not generated from the same held-out RGB8 run')
    stage = Path(scored['predictions']).parent
    clips = staged_inputs(stage, rows, native)
    if scored.get('lr_roster_sha256') != digest(stage / 'inputs.json'):
        raise ValueError(f'{stage}: original LR roster digest mismatch')
    records = reference_rows(metrics, comparison, rows, methods)
    hashes = {k: sha256() for k in ('gt', 'predictions')}
    with new_directory(out) as dest:
        for n, row in enumerate(rows, 1):
            names = [filename(i) for i in row.frame_ids]
            folder = dest / 'predictions' / row.clip
            folder.mkdir(parents=True)
            infer(row, stage / 'lr' / row.clip, names, folder)
            if {p.name for p in folder.iterdir()} != set(names):
                raise ValueError(f'{row.clip}: restored frame IDs do not match the held-out input')
            width, height = clips[row.clip]['lr_size']
            expected = (3, height * 4, width * 4)
            sums = defaultdict(lambda: [0., 0.])
            for idx, name in zip(row.frame_ids, names):
                if row.hr_files is None:
                    raise ValueError(f'{row.clip}: missing GT PNGs')
                pair = []
                for key, path in [('gt', row.hr_files[idx]), ('predictions', folder / name)]:
                    data = path.read_bytes()
                    frame = png(path, data, allow_gray=key == 'gt', decode=True)
                    if frame.shape != expected:
                        raise ValueError(f'{path}: expected x4 RGB shape {expected}, got {frame.shape}')
                    prefix = f'{row.clip}/{name}'.encode() + b'\0'
                    hashes[key].update(prefix + sha256(data).digest())
                    pair.append(frame[None])
                record_window(sums, method, *pair)
            error, similarity = sums[method]
            mse = error / (len(names) * math.prod(expected))
            records.append(dict(source=row.source, source_video=row.source_row['source_video'],
                                clip=row.clip, frames=len(names), method=method, mse_rgb=mse,
                                psnr_rgb_db=psnr(mse), ssim_rgb=similarity / len(names)))
            print(f'{n}/{len(rows)} {row.clip}: {len(names)} frames scored', flush=True)
        if hashes['gt'].hexdigest() != scored['content_sha256']['gt']:
            raise ValueError('GT PNGs have changed since the DicFace RGB8 evaluation')
        groups, summary = summarize(records)
        table(dest / 'clips.csv', records)
        table(dest / 'groups.csv', groups)
        table(dest / 'summary.csv', summary)
        write_json(dest / 'run.json', dict(
            dataset=native['dataset'], protocol=native['protocol'], split='test', method=method,
            manifest_sha256=stamp, lr_roster_sha256=scored['lr_roster_sha256'],
            reference=str(metrics.resolve()), reference_metadata_sha256=digest(metrics / 'run.json'),
            reference_clips_sha256=digest(metrics / 'clips.csv'),
            external_method=provenance(), predictions=str((out / 'predictions').resolve()),
            pixel_precision='rgb8', psnr=previous['psnr'], ssim=previous['ssim'],
            content_sha256={k: v.hexdigest() for k, v in hashes.items()}))
    print(out / 'summary.csv')


def keep_clip(lr_dir, names, output, checkout, interpreter, max_length):
    with TemporaryDirectory(dir=output.parent) as temp:
        temp = Path(temp)
        frames = [png(lr_dir / name, (lr_dir / name).read_bytes(), allow_gray=True, decode=True)
                  for name in names]
        np.save(temp / 'lr.npy', np.stack(frames))
        restore(temp / 'lr.npy', temp / 'sr.npy', checkout, interpreter, max_length)
        result = np.load(temp / 'sr.npy', mmap_mode='r', allow_pickle=False)
        for name, frame in zip(names, result):
            pixels = np.rint(frame.transpose(1, 2, 0) * 255).astype(np.uint8)
            Image.fromarray(pixels).save(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', type=Path, default=DEFAULT_RUN / 'full_accepted')
    parser.add_argument('--manifest', type=Path, help='default: sibling split/manifest.csv of ARM')
    parser.add_argument('--out', type=Path, help='default: ARM/keep_eccv2024')
    parser.add_argument('--keep', type=Path, default=project_root() / 'external/KEEP')
    parser.add_argument('--keep-python', default=sys.executable, help='Python executable in the official KEEP environment')
    parser.add_argument('--max-length', type=int, default=16, help='upstream inference frames per chunk')
    args = parser.parse_args()
    checkout = args.keep.resolve()
    script = checkout / 'inference_keep.py'
    if not script.is_file() or args.max_length < 2:
        parser.error('supply an official KEEP checkout and a temporal chunk length of at least 2')
    git = subprocess.run(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True,
                         capture_output=True, check=False)
    def provenance():
        weights = checkout / 'weights' / 'KEEP' / 'KEEP-b76feb75.pth'
        return dict(checkout=str(checkout), commit=git.stdout.strip() if git.returncode == 0 else None,
                    entrypoint_sha256=digest(script), checkpoint=str(weights),
                    checkpoint_sha256=digest(weights), aligned=True, model='KEEP',
                    max_length=args.max_length, python=str(args.keep_python))

    def infer(row, lr_dir, names, output):
        keep_clip(lr_dir, names, output, checkout, args.keep_python, args.max_length)

    compare('KEEP', args.manifest or args.arm.parent / 'split' / 'manifest.csv', args.arm,
            args.out or args.arm / 'keep_eccv2024', infer, provenance)


if __name__ == '__main__':
    main()
