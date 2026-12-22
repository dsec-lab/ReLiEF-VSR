"""Pair saved BasicVSR runs by source and original frame IDs; stream HR metrics.

Example: python run.py basicvsr_compare clips.csv results --run Base runs/base
         --run Regional runs/regional --frames disfa blockmean4 SN001 w0041 41,48,56
Use the optional manifest column 'brow' for a common boolean T,h,w block mask.
"""
import argparse
import csv
import hashlib
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from relief.evaluation.compare import measure, paired_plot, psnr, summarize, write_table
from relief.data.video_data import load_samples, read_sample


FIELDS = ('dataset', 'protocol', 'split', 'fold', 'subject', 'source', 'clip')


def row_key(record):
    return tuple(record[k] for k in FIELDS)


def load_run(folder, stamp):
    run = json.loads((folder / 'run.json').read_text())
    if run['manifest_sha256'] != stamp:
        raise ValueError(f'{folder}: supply the original manifests in their original order')
    with (folder / 'index.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    entries = {row_key(r): r for r in rows}
    if not entries or len(entries) != len(rows):
        raise ValueError(f'{folder}: empty run or duplicate source/clip')
    return entries


def checked_result(folder, item, sample):
    trace = json.loads((folder / item['trace']).read_text())
    if row_key(trace) != row_key(item) or tuple(trace['frame_ids']) != sample.frame_ids:
        raise ValueError(f'{folder}/{sample.clip}: trace differs from source identity or frame IDs')
    frames = np.load(folder / item['output'], mmap_mode='r', allow_pickle=False)
    if frames.ndim != 4 or frames.shape[:2] != (sample.length, 3) or frames.dtype.kind != 'f':
        raise ValueError(f'{folder}/{sample.clip}: invalid restored RGB video')
    return frames


def scores(sample, outputs):
    # Sum squared error by pixel; average brow error over eligible frames,
    # as compare.measure does for an entire window.
    totals = {name: dict(squares=0., brow_sum=0., pixels=0, cells=0, eligible=0) for name in outputs}
    mask_path = sample.source_row.get('brow')
    mask = np.load(sample.base_dir / mask_path, mmap_mode='r', allow_pickle=False) if mask_path else None
    if mask is not None and (mask.ndim != 3 or len(mask) != sample.length or mask.dtype != np.bool_):
        raise ValueError(f'{sample.clip}: expected common boolean T,h,w brow cells')
    for start in range(0, sample.length, 8):
        length = min(8, sample.length - start)
        _, hr, _ = read_sample(sample, need_hr=True, start=start, length=length)
        brow = mask[start:start+length] if mask is not None else None
        for name, video in outputs.items():
            predicted = video[start:start+length]
            if (predicted.shape != hr.shape or not np.isfinite(predicted).all()
                    or predicted.min() < 0 or predicted.max() > 1):
                raise ValueError(f'{sample.clip}/{name}: invalid shape, range or RGB values')
            metrics = measure(hr, predicted, brow)
            acc = totals[name]
            acc['squares'] += metrics['mse_rgb'] * hr.size
            acc['pixels'] += hr.size
            acc['brow_sum'] += (metrics['brow_error'] or 0.0) * metrics['brow_frames']
            acc['eligible'] += metrics['brow_frames']
            acc['cells'] += metrics['brow_cells']
    for name, acc in totals.items():
        mse = acc['squares'] / acc['pixels']
        yield dict(method=name, frames=sample.length, mse_rgb=mse, psnr_rgb_db=psnr(mse),
                   brow_error=acc['brow_sum']/acc['eligible'] if acc['eligible'] else None,
                   brow_frames=acc['eligible'], brow_cells=acc['cells'])


def frame_grid(sample, outputs, frame_spec, path):
    from matplotlib.figure import Figure

    requested = [int(i) for i in frame_spec.split(',')]
    positions = {frame: i for i, frame in enumerate(sample.frame_ids)}
    if (not requested or len(set(requested)) != len(requested) or
            any(frame not in positions for frame in requested)):
        raise ValueError(f'{sample.clip}: use distinct original source frame IDs')
    fig = Figure(figsize=(2.3*(len(outputs)+1), 2.3*len(requested)), layout='constrained')
    axes = fig.subplots(len(requested), len(outputs)+1, squeeze=False)
    for line, frame in enumerate(requested):
        position = positions[frame]
        _, hr, _ = read_sample(sample, need_hr=True, start=position, length=1)
        images = [('HR', hr[0])] + [(name, output[position]) for name, output in outputs.items()]
        for axis, (label, image) in zip(axes[line], images):
            axis.imshow(image.transpose(1, 2, 0), interpolation='nearest')
            axis.set_title(f'{label} | frame {frame}')
            axis.set_axis_off()
    fig.savefig(path, dpi=160)


def compare_runs(manifests, runs, out, frames=None, tables_only=False):
    """Compare identical evaluated sample sets; keep each protocol and fold separate."""
    if out.exists():
        raise FileExistsError(out)
    if tables_only and frames:
        raise ValueError('frame figures require plotting enabled')
    names = [name for name, _ in runs]
    if len(names) < 2 or any(not name.strip() for name in names) or len(set(names)) != len(names):
        raise ValueError('supply at least two distinct nonempty run labels')
    if len({Path(path).resolve() for _, path in runs}) != len(runs):
        raise ValueError('a saved run directory was supplied more than once')

    stamp = hashlib.sha256()
    samples = {}
    for path in manifests:
        stamp.update(hashlib.sha256(path.read_bytes()).digest())
        for sample in load_samples(path):
            key = tuple(getattr(sample, k) for k in FIELDS)
            if key in samples:
                raise ValueError(f'duplicate manifest sample: {key}')
            samples[key] = sample
    entries = {name: load_run(folder, stamp.hexdigest()) for name, folder in runs}
    keys = entries[names[0]].keys()
    if any(table.keys() != keys for table in entries.values()):
        raise ValueError('runs cover different samples; select identical source clips')
    if not set(keys) <= samples.keys():
        raise ValueError('a run entry is missing from its source manifest')

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        target = Path(scratch)/'report'
        target.mkdir()
        by_domain = defaultdict(list)
        excluded = []
        pictured = 0
        for key in sorted(keys):
            sample = samples[key]
            identity = dict(zip(FIELDS, key))
            outputs = {name: checked_result(folder, entries[name][key], sample) for name, folder in runs}
            if sample.hr is None:
                excluded.append(dict(identity, frames=sample.length, reason='no_paired_hr'))
                continue
            rows = by_domain[key[:4]]
            rows.extend(dict(identity, group=sample.group, **m) for m in scores(sample, outputs))
            if frames and tuple(frames[:4]) == (sample.dataset, sample.protocol, sample.group, sample.clip):
                pictured += 1
                if pictured > 1:
                    raise ValueError('frame request matches more than one split/fold')
                frame_grid(sample, outputs, frames[4], target/'frames.pdf')
        if frames and not pictured:
            raise ValueError('requested source has no paired HR in both runs')
        clips, groups, summaries = [], [], []
        for plot_id, (domain, rows) in enumerate(by_domain.items(), start=1):
            clips.extend(rows)
            pooled, overall = summarize([dict(r, subject=r['group']) for r in rows])
            context = dict(zip(FIELDS[:4], domain))
            if all(r['subject'] for r in rows):
                unit = 'subject'
            elif not any(r['subject'] for r in rows):
                unit = 'source'
            else:
                unit = 'group'
            groups.extend(dict(context, group=r['subject'], method=r['method'], clips=r['clips'],
                               brow_clips=r['brow_clips'], mse_rgb=r['mse_rgb'],
                               psnr_of_mean_mse_db=r['psnr_of_mean_mse_db'], brow_error=r['brow_error'])
                          for r in pooled)
            figure = None
            if not tables_only:
                figure = f'paired-{plot_id}.pdf'
                paired_plot(pooled, names, target/figure, unit=unit)
            summaries.extend(dict(context, method=r['method'], groups=r['subjects'], unit=unit,
                                  brow_groups=r['brow_subjects'], mse_rgb=r['mse_rgb'],
                                  psnr_of_mean_mse_db=r['psnr_of_mean_mse_db'],
                                  brow_error=r['brow_error'], figure=figure)
                             for r in overall)
        if clips:
            write_table(target/'clips.csv', clips)
            write_table(target/'groups.csv', groups)
            write_table(target/'summary.csv', summaries)
        if excluded:
            write_table(target/'unpaired.csv', excluded)
        (target/'report.json').write_text(json.dumps(dict(
            manifest_sha256=stamp.hexdigest(), runs={name: str(folder.resolve()) for name, folder in runs},
            paired_source_clips=len(keys)-len(excluded), unpaired_source_clips=len(excluded)), indent=2))
        target.rename(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--add-manifest', type=Path, action='append', default=[])
    p.add_argument('--run', nargs=2, action='append', required=True, metavar=('LABEL','RUN_DIR'))
    p.add_argument('--frames', nargs=5, metavar=('DATASET','PROTOCOL','GROUP','CLIP','SOURCE_IDS'))
    p.add_argument('--tables-only', action='store_true')
    a = p.parse_args()
    compare_runs([a.manifest, *a.add_manifest], [(n, Path(path)) for n, path in a.run],
                 a.out, a.frames, a.tables_only)
