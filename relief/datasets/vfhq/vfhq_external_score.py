"""Stage the paired VFHQ blind-x4 test LR and score an external method's RGB8 PNGs."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from relief import project_root
from relief.training.basicvsr_run import table, windows
from relief.evaluation.compare import measure, psnr
from relief.evaluation.experiment import digest
from relief.datasets.vfhq.vfhq_pixel_run import BASE, aggregate, cap_stats, split_rows, write_json
from relief.data.video_data import csv_rows


DEFAULT_RUN = project_root() / 'runs/vfhq_blind4_source_holdout'


@contextmanager
def new_directory(path):
    """Publish only complete trees and leave previously written experiments alone."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(f'{path}: choose a new output directory')
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        ready = Path(temp) / 'report'
        ready.mkdir()
        yield ready
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        ready.rename(path)


def load_json(path):
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'{path}: expected a JSON object')
    return value


def test_metadata(folder, manifest_hash):
    data = load_json(folder / 'run.json')
    if (data.get('dataset'), data.get('protocol'), data.get('split'),
            data.get('manifest_sha256')) != ('vfhq-custom', 'blind4', 'test', manifest_hash):
        raise ValueError(f'{folder}: test protocol or manifest digest mismatch')
    return data


def native_scores(folder, rows, with_caps=False):
    """Validate a complete paired method-by-clip grid against the original manifest."""
    roster = {r.clip: (r.source, r.source_row['source_video'], r.length) for r in rows}
    seen = defaultdict(set)
    result = []
    for item in csv_rows(folder / 'clips.csv'):
        clip, method = item['clip'], item['method']
        metadata = item['source'], item['source_video'], int(item['frames'])
        if not method or roster.get(clip) != metadata or clip in seen[method]:
            raise ValueError(f'{folder}: missing, duplicate or mismatched entry for {clip}/{method}')
        seen[method].add(clip)
        mse = float(item['mse_rgb'])
        if not 0 <= mse <= 1:
            raise ValueError(f'{folder}: invalid RGB MSE for {clip}/{method}')
        record = dict(source=metadata[0], source_video=metadata[1], clip=clip, frames=metadata[2],
                      method=method, mse_rgb=mse, psnr_rgb_db=psnr(mse))
        if with_caps:
            counts = [int(item[key]) for key in ('cap_attempts', 'cap_attenuated', 'cap_holds')]
            if min(counts) < 0 or sum(counts[1:]) > counts[0]:
                raise ValueError(f'{folder}: inconsistent cap counts for {clip}/{method}')
            record.update(cap_stats(*counts))
        result.append(record)
    if BASE not in seen or any(clips != roster.keys() for clips in seen.values()):
        raise ValueError(f'{folder}: incomplete held-out method/clip roster')
    return result, set(seen)


def native_run(run, manifest=None):
    manifest = manifest or run / 'split' / 'manifest.csv'
    stamp = digest(manifest)
    meta = test_metadata(run / 'test', stamp)
    rows = split_rows(manifest)['test']
    _, methods = native_scores(run / 'test', rows)
    return rows, meta, methods


def png(path, data, allow_gray=False, decode=False):
    # Pillow can silently decode a 16-bit truecolor PNG into mode RGB (8 bits).
    # Inspect the original IHDR before interpreting any decoded pixels.
    if (len(data) < 33 or data[:16] != b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR'
            or data[24] != 8 or data[25] not in ((0, 2) if allow_gray else (2,))):
        raise ValueError(f'{path}: expected an 8-bit {"RGB or grayscale" if allow_gray else "RGB"} PNG')
    with Image.open(BytesIO(data)) as im:
        if im.n_frames != 1 or 'transparency' in im.info:
            raise ValueError(f'{path}: expected one opaque PNG frame')
        if decode:
            # Match the native reader on grayscale GT and unit-range float32 RGB.
            pixels = np.asarray(im if im.mode == 'RGB' else im.convert('RGB'))
            return np.ascontiguousarray(pixels.transpose(2, 0, 1), dtype=np.float32) / 255
        size = im.size
        im.verify()
        return size


def filename(idx):
    return f'{idx:08d}.png'


def check_tree(root, rows):
    if {p.name for p in root.iterdir()} != {row.clip for row in rows}:
        raise ValueError(f'{root}: directory must contain exactly the held-out clip folders')
    for row in rows:
        folder = root / row.clip
        if not folder.is_dir() or {p.name for p in folder.iterdir()} != {filename(i) for i in row.frame_ids}:
            raise ValueError(f'{folder}: expected exactly one zero-padded PNG for every source frame ID')


def prepare(args):
    rows, meta, _ = native_run(args.run, getattr(args, 'manifest', None))
    clips = {}
    with new_directory(args.work) as ready:
        for row in rows:
            if row.lr_files is None:
                raise ValueError(f'{row.clip}: native LR PNG folders are required')
            dest = ready / 'lr' / row.clip
            dest.mkdir(parents=True)
            hashes = {}
            clip_size = None
            for idx, path in row.lr_files.items():
                data = path.read_bytes()
                size = png(path, data, allow_gray=True)
                if clip_size and size != clip_size:
                    raise ValueError(f'{path}: LR dimensions changed within the clip')
                clip_size = size
                name = filename(idx)
                (dest / name).write_bytes(data)
                hashes[name] = sha256(data).hexdigest()
            clips[row.clip] = dict(source=row.source, source_video=row.source_row['source_video'],
                                   lr_size=list(clip_size), frames_sha256=hashes)
        write_json(ready / 'inputs.json', dict(dataset=meta['dataset'], protocol=meta['protocol'],
                   split='test', manifest_sha256=meta['manifest_sha256'], clips=clips))
    print(f"Prepared {len(rows)} test clips and {sum(r.length for r in rows)} LR frames in {args.work / 'lr'}")


def staged_inputs(work, rows, meta):
    inputs = load_json(work / 'inputs.json')
    if any(inputs.get(k) != meta[k] for k in ('dataset', 'protocol', 'split', 'manifest_sha256')):
        raise ValueError(f'{work}: input roster belongs to another test run')
    clips = inputs['clips']
    if set(clips) != {r.clip for r in rows}:
        raise ValueError(f'{work}: held-out input clip roster has changed')
    check_tree(work / 'lr', rows)
    for row in rows:
        clip = clips[row.clip]
        hashes = clip['frames_sha256']
        if (clip['source'] != row.source or clip['source_video'] != row.source_row['source_video']
                or set(hashes) != {filename(i) for i in row.frame_ids} or row.lr_files is None):
            raise ValueError(f'{row.clip}: staged inputs do not match the source manifest')
        for idx, path in row.lr_files.items():
            name = filename(idx)
            stage = work / 'lr' / row.clip / name
            original = path.read_bytes()
            if (sha256(original).hexdigest() != hashes[name] or digest(stage) != hashes[name]
                    or list(png(path, original, allow_gray=True)) != clip['lr_size']):
                raise ValueError(f'{stage}: staged LR differs from the source frame')
    return clips


def check_reference(original, reference):
    # Older fitted checkpoint settings do not explicitly record newer default options.
    # Their checkpoint SHA-256 identifies the exact trained models across both replays.
    if reference.get('pixel_precision') != 'rgb8':
        raise ValueError('PNG comparison requires a native test --rgb8 replay. Pass its directory with --reference.')
    keys = ('base_sha256', 'gan_sha256', 'backend', 'frames_per_window', 'selection', 'metric')
    if (any(reference[key] != original[key] for key in keys)
            or [r['sha256'] for r in original['fits']] != [r['sha256'] for r in reference['fits']]):
        raise ValueError('RGB8 reference must use the original test checkpoints and evaluation settings')


def score_clip(row, root, label, lr_size, window_size, content_hashes):
    if row.hr_files is None:
        raise ValueError(f'{row.clip}: native GT PNG folders are required')
    expected_shape = (3, lr_size[1] * 4, lr_size[0] * 4)
    pixels, square_sum = 0, 0.
    for start, count, skip in windows(row.length, window_size):
        targets, predictions = [], []
        for idx in row.frame_ids[start + skip:start + count]:
            key = Path(row.clip) / filename(idx)
            pred_path = root / key
            gt_path = row.hr_files[idx]
            for kind, path, batch in [('predictions', pred_path, predictions), ('gt', gt_path, targets)]:
                data = path.read_bytes()
                frame = png(path, data, allow_gray=kind == 'gt', decode=True)
                if frame.shape != expected_shape:
                    raise ValueError(f'{path}: expected x4 RGB shape {expected_shape}, got {frame.shape}')
                batch.append(frame)
                content_hashes[kind].update(key.as_posix().encode() + b'\0' + sha256(data).digest())
        target = np.stack(targets)
        mse = measure(target, np.stack(predictions), None)['mse_rgb']
        square_sum += mse * target.size
        pixels += target.size
    mse = square_sum / pixels
    return dict(source=row.source, source_video=row.source_row['source_video'], clip=row.clip,
                frames=row.length, method=label, mse_rgb=mse, psnr_rgb_db=psnr(mse), **cap_stats(0, 0, 0))


def score(args):
    rows, original, methods = native_run(args.run, getattr(args, 'manifest', None))
    ref_dir = args.reference or args.run / 'test'
    reference = test_metadata(ref_dir, original['manifest_sha256'])
    check_reference(original, reference)
    records, ref_methods = native_scores(ref_dir, rows, with_caps=True)
    if methods != ref_methods:
        raise ValueError(f'{ref_dir}: native method labels differ from the original test')
    if not args.name.strip() or args.name in methods or args.name != args.name.strip():
        raise ValueError('supply a unique nonempty external method name with no surrounding whitespace')
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(f'{args.out}: choose a new output directory')
    model_info = load_json(args.provenance) if args.provenance else None
    clips = staged_inputs(args.work, rows, original)
    roster_hash = digest(args.work / 'inputs.json')
    if model_info and 'lr_roster_sha256' in model_info and model_info['lr_roster_sha256'] != roster_hash:
        raise ValueError('Prediction provenance refers to a different staged LR input')
    check_tree(args.predictions, rows)
    hashes = {kind: sha256() for kind in ('gt', 'predictions')}
    for row in rows:
        records.append(score_clip(row, args.predictions, args.name, clips[row.clip]['lr_size'],
                                  reference['frames_per_window'], hashes))
    groups, summary = aggregate(records)
    provenance = dict(dataset=original['dataset'], protocol=original['protocol'], split='test',
                      manifest_sha256=original['manifest_sha256'], method=args.name,
                      predictions=str(args.predictions.resolve()), external_method=model_info,
                      lr_roster_sha256=roster_hash,
                      content_sha256={k: v.hexdigest() for k, v in hashes.items()},
                      content_hash_order='Manifest test clip order, increasing source frame IDs. '
                                         'Each entry is UTF8 clip/filename, NUL, original PNG SHA-256 bytes.',
                      native_test=str((args.run / 'test').resolve()),
                      native_test_metadata_sha256=digest(args.run / 'test' / 'run.json'),
                      rgb8_reference=str(ref_dir.resolve()), rgb8_reference_metadata=reference,
                      rgb8_reference_clips_sha256=digest(ref_dir / 'clips.csv'),
                      metric=reference['metric'], pixel_precision='rgb8',
                      quantization='Native model predictions rounded to RGB8 before scoring. '
                                   'External PNG values decoded directly. Original floating-point test '
                                   'metrics can differ from this matched RGB8 comparison.')
    with new_directory(args.out) as ready:
        table(ready / 'clips.csv', records)
        table(ready / 'groups.csv', groups)
        table(ready / 'summary.csv', list(summary.values()))
        write_json(ready / 'run.json', provenance)
    item = summary[args.name]
    print(f"{args.name}: {item['psnr_of_group_balanced_mse_db']:.6f} dB "
          f"({item['delta_psnr_db_vs_basicvsr']:+.6f} vs BasicVSR). Full table: {args.out / 'summary.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='command', required=True)
    prep = actions.add_parser('prepare', help='copy native held-out LR frames into a new work directory')
    evaluate = actions.add_parser('score', help='compare one external x4 RGB PNG method to native RGB8 results')
    for option in (prep, evaluate):
        option.add_argument('--run', type=Path, default=DEFAULT_RUN,
                            help='experiment arm containing test/')
        option.add_argument('--manifest', type=Path, help='shared source split (default RUN/split/manifest.csv)')
        option.add_argument('--work', type=Path, required=True, help='work directory for staged LR inputs')
    evaluate.add_argument('--reference', type=Path, help='native test --rgb8 output (default RUN/test)')
    evaluate.add_argument('--predictions', type=Path, required=True, help='clip/00000000.png tree matching WORK/lr')
    evaluate.add_argument('--name', required=True, help='external method label')
    evaluate.add_argument('--provenance', type=Path, help='optional JSON object of adapter, weights and inference details')
    evaluate.add_argument('--out', type=Path, required=True, help='new directory for the complete comparison')
    args = parser.parse_args()
    try:
        (prepare if args.command == 'prepare' else score)(args)
    except (ValueError, OSError, KeyError) as error:
        sys.exit(f'{args.command} failed: {error}')


if __name__ == '__main__':
    main()
