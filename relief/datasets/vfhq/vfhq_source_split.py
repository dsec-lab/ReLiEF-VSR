"""Create a source-video-disjoint internal research split of prepared VFHQ-Test blind4 pairs."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from relief.data.video_data import SAFE_ID, csv_rows, load_samples, parse_rows, read_sample


CLIP_ID = re.compile(r'Clip\+([A-Za-z0-9_-]+)\+P\d+\+C\d+\+F(\d+)-(\d+)')
PATH_COLUMNS = ('lr', 'hr', 'mouth', 'brow_mask', 'landmarks', 'brow', 'au', 'x0', 'raw',
                'frames_csv')


def source_video(clip):
    match = CLIP_ID.fullmatch(clip)
    if not match or int(match[2]) > int(match[3]):
        raise ValueError(f'{clip}: expected Clip+VIDEO_ID+P<number>+C<number>+F<first>-<last>')
    return match[1]


def training_groups(source_by_clip, groups_path):
    """Optional clip/group rows coalesce whole source videos. Unlisted sources retain their ID."""
    by_video = {}
    if groups_path is not None:
        seen = set()
        rows = csv_rows(groups_path)
        if not rows or not {'clip', 'group'} <= rows[0].keys():
            raise ValueError(f'{groups_path}: expected clip,group rows')
        for row in rows:
            clip, group = row['clip'], row['group']
            if clip not in source_by_clip or clip in seen:
                raise ValueError(f'{groups_path}: unknown or repeated clip {clip!r}')
            if not group or not SAFE_ID.fullmatch(group) or group in {'.', '..'}:
                raise ValueError(f'{clip}: invalid group ID {group!r}')
            seen.add(clip)
            video = source_by_clip[clip]
            # Source video IDs cannot contain a dot, so manual groups cannot collide.
            manual_id = 'merged.' + group
            if by_video.setdefault(video, manual_id) != manual_id:
                raise ValueError(f'{video}: clips from one source were assigned different groups')
    return {clip: by_video.get(video, video) for clip, video in source_by_clip.items()}


def split_groups(groups, seed):
    # A stable hash order is independent of CSV order and Python hash randomization.
    ordered = sorted(set(groups), key=lambda g: (hashlib.sha256(f'{seed}:{g}'.encode()).digest(), g))
    if len(ordered) < 3:
        raise ValueError('at least three independent groups are required for train, dev and test')
    n_holdout = max(1, (len(ordered) + 2) // 5)
    split = (['train'] * (len(ordered) - 2 * n_holdout) + ['dev'] * n_holdout +
             ['test'] * n_holdout)
    return dict(zip(ordered, split))


def write_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_split(manifest, out, seed=42, groups_csv=None):
    manifest = Path(manifest).resolve(strict=True)
    out = Path(out).absolute()
    if os.path.lexists(out):
        raise FileExistsError(f'{out}: choose a new output directory')
    out = out.resolve()
    original_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    samples = sorted(load_samples(manifest), key=lambda sample: sample.clip)
    for sample in samples:
        if ((sample.dataset, sample.protocol, sample.split) != ('vfhq-test', 'blind4', 'test')
                or sample.subject or sample.hr is None):
            raise ValueError(f'{sample.clip}: expected a prepared paired VFHQ-Test blind4 row '
                             'with no subject annotation')
    source_by_clip = {s.clip: source_video(s.clip) for s in samples}
    group_by_clip = training_groups(source_by_clip, groups_csv)
    assignment = split_groups(group_by_clip.values(), seed)
    rows, split_rows = [], []
    frames = Counter()
    for sample in samples:
        group = group_by_clip[sample.clip]
        split = assignment[group]
        row = dict(sample.source_row, dataset='vfhq-custom', source=group, subject='', split=split,
                   source_video=source_by_clip[sample.clip])
        for key in PATH_COLUMNS:
            if row.get(key):
                path = (sample.base_dir / row[key]).resolve(strict=True)
                row[key] = os.path.relpath(path, out)
        rows.append(row)
        split_rows.append(dict(clip=sample.clip, source_video=row['source_video'], group=group,
                               split=split))
        frames[split] += sample.length
    # Reuse the normal loader's split, pairing and x4 checks before publishing the manifest.
    # One decoded pair per clip verifies geometry; hr_files checks the full frame-ID roster.
    for sample in parse_rows(rows, out):
        read_sample(sample, need_hr=True, length=1)
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != original_sha:
        raise ValueError(f'{manifest}: source manifest changed during split creation')
    metadata = {
        'dataset': 'vfhq-custom', 'source_dataset': 'vfhq-test', 'protocol': 'blind4',
        'source_manifest': os.path.relpath(manifest, out), 'source_manifest_sha256': original_sha,
        'seed': seed, 'target_group_fractions': {'train': 0.6, 'dev': 0.2, 'test': 0.2},
        'policy': 'sha256(seed:group) order; round N/5 groups each for dev and test (minimum 1)',
        'groups_csv': os.path.relpath(Path(groups_csv).resolve(), out) if groups_csv else None,
        'group_counts': dict(Counter(assignment.values())),
        'clip_counts': dict(Counter(row['split'] for row in rows)), 'frame_counts': dict(frames),
        'source_video_count': len(set(source_by_clip.values())),
        'scope': 'Internal split of the official test release. Source videos are disjoint; '
                 'speaker/face identity across different videos is not verified.',
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        ready = Path(tmp) / 'ready'
        ready.mkdir()
        write_csv(ready / 'manifest.csv', rows)
        write_csv(ready / 'split.csv', split_rows)
        (ready / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
        if os.path.lexists(out):
            raise FileExistsError(f'{out}: choose a new output directory')
        ready.rename(out)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True, help='prepared blind4 test manifest')
    parser.add_argument('--out', type=Path, required=True, help='new internal split directory')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--groups-csv', type=Path, help='optional clip,group CSV; matching labels '
                        'merge whole source videos, e.g. a person identified across videos')
    args = parser.parse_args()
    counts = make_split(args.manifest, args.out, args.seed, args.groups_csv)
    for split in ('train', 'dev', 'test'):
        print(f"{split}: {counts['group_counts'][split]} groups, "
              f"{counts['clip_counts'][split]} clips, {counts['frame_counts'][split]} frames")
    print(f'Custom internal VFHQ manifest: {(args.out / "manifest.csv").resolve()}')


if __name__ == '__main__':
    main()
