"""Prepare controlled DISFA windows and write the manifest used by ReLiEF training."""
import argparse
from collections import Counter, deque
import csv
import errno
import json
import os
import shutil
from importlib.metadata import version
from itertools import groupby
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from relief.data.align_window import TrackError, align
from relief.data.clips import AUS, SPLITS, labels, one_per_subject
from relief.data.prepare_clip import prepare


WINDOW = 16
PLAN_FIELDS = ('subject', 'clip', 'split', 'video', 'annotations', 'first',
               'video_zero_annotation_id', 'reference_window')
MANIFEST_FIELDS = ('dataset', 'protocol', 'subject', 'source', 'clip', 'split',
                   'reference_window', 'lr', 'hr', 'au', 'landmarks')


def load_plan(path):
    path = Path(path).resolve()
    rows = []
    people, source_owners, clips, windows = {}, {}, set(), set()
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not set(PLAN_FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError('window plan requires columns ' + ','.join(PLAN_FIELDS))
        for line, raw in enumerate(reader, 2):
            row = {key: (raw[key] or '').strip() for key in PLAN_FIELDS}
            subject, clip, split = (row[k] for k in ('subject', 'clip', 'split'))
            try:
                if not all(re.fullmatch(r'[A-Za-z0-9_-]+', s) for s in (subject, clip)):
                    raise ValueError('subject and clip must be simple identifiers')
                if split not in SPLITS or people.setdefault(subject, split) != split:
                    raise ValueError('invalid split or subject assigned to multiple splits')
                if row['reference_window'] not in ('0', '1'):
                    raise ValueError('reference_window must be 0 or 1')
                for name in ('video', 'annotations'):
                    if not row[name]:
                        raise ValueError(f'missing {name} path')
                    row[name] = (path.parent / Path(row[name]).expanduser()).resolve()
                video, ann = row['video'], row['annotations']
                if not video.is_file() or not ann.is_dir():
                    raise ValueError(f'expected a video file and annotation directory: {video}, {ann}')
                if not any((ann / f'{subject}_au{au}.txt').is_file() for au in AUS):
                    raise ValueError(f'no expected {subject}_auN.txt label files in {ann}')
                first, zero = (int(row[k]) for k in ('first', 'video_zero_annotation_id'))
                if first < 0 or first < zero:
                    raise ValueError('first must be a nonnegative annotation ID on or after decoded frame zero')
                if source_owners.setdefault(video, (subject, zero)) != (subject, zero):
                    raise ValueError('one video must use a consistent subject and annotation offset')
                count = int(raw.get('count') or 1)
                stride = int(raw.get('stride') or WINDOW)
                if count < 1 or stride < 1:
                    raise ValueError('count and stride must be positive integers')
                for i in range(count):
                    start = first + i * stride
                    name = clip if i == 0 else f'{clip}_{start}'
                    if (subject, name) in clips or (video, start) in windows:
                        raise ValueError(f'duplicate clip {name} or repeated source start {start}')
                    clips.add((subject, name))
                    windows.add((video, start))
                    rows.append(dict(row, first=start, clip=name, video_zero_annotation_id=zero,
                                     reference_window=row['reference_window'] if i == 0 else '0'))
            except ValueError as exc:
                raise ValueError(f'{path}, row {line}: {exc}') from exc
    if not rows:
        raise ValueError('window plan is empty')
    for split in ('train', 'calibration'):
        selected = [row for row in rows if row['split'] == split]
        if selected:
            one_per_subject(selected)
    return rows


def decoded_windows(video, rows):
    """Decode the planned ranges in source order, reusing overlapping frames."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f'could not open {video}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or abs(fps - 20) > .01:
            raise ValueError(f'{video}: expected 20 fps, found {fps}')
        recent = deque(maxlen=WINDOW)
        cursor = 0
        for row in rows:
            start = row['first'] - row['video_zero_annotation_id']
            while cursor < start:
                if not cap.grab():
                    raise ValueError(f'{video}: end of video before decoded frame {start}')
                cursor += 1
            while cursor < start + WINDOW:
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise ValueError(f'{video}: missing decoded frame {cursor} for {row["clip"]}')
                recent.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                cursor += 1
            yield row, list(recent), fps
    finally:
        cap.release()


def _clip_entry(row, folder, dest):
    entry = dict(dataset='disfa', protocol='blockmean4', source=row['subject'])
    entry.update({key: row[key] for key in ('subject', 'clip', 'split', 'reference_window')})
    entry.update({key: (folder / (key + '.npy')).as_posix() for key in ('lr', 'hr', 'au')})
    if (dest / folder / 'hr_u8.npy').is_file():
        entry['hr'] = (folder / 'hr_u8.npy').as_posix()
    landmark_file = folder / 'landmarks.npz'
    entry['landmarks'] = landmark_file.as_posix() if (dest / landmark_file).is_file() else ''
    return entry


def _reuse_verified_clip(source, target):
    """Stage only the read-only files used by a verified 2210 manifest entry."""
    target.mkdir(parents=True)
    names = ['frames.json', 'alignment.json', 'lr.npy', 'hr.npy', 'au.npy']
    if (source / 'landmarks.npz').exists():
        names.append('landmarks.npz')
    for name in names:
        src = source / name
        dst = target / name
        if src.is_symlink() or not src.is_file():
            raise ValueError(f'expected a regular cached clip file: {src}')
        try:
            os.link(src, dst)
        except OSError as exc:
            if exc.errno not in (errno.EXDEV, errno.EMLINK, errno.EACCES, errno.EPERM, errno.ENOTSUP):
                raise
            shutil.copy2(src, dst)


def _write_alignment_report(path, planned, reused, accepted, excluded, routes):
    # Preserve the full reason (including its frame index) in the individual records.
    reason_counts = Counter(re.sub(r'^Frame [0-9]+: ', '', r['reason']) for r in excluded)
    data = dict(planned=planned, reused=reused, freshly_aligned=accepted - reused,
                excluded=len(excluded), reason_counts=dict(reason_counts),
                route_counts=dict(routes), excluded_windows=excluded)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        stage = Path(temp) / 'alignment.json'
        stage.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        os.replace(stage, path)


def prepare_dataset(rows, out, detector, detector_name, *, log_alignment_exclusions=False,
                    stage2_geometry=False, cached_clips=None, failure_report=None, compact_hr=False):
    """Align with LR observations. Optionally import previously verified strict-pass clips."""
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    if failure_report is None and stage2_geometry:
        failure_report = out.parent / 'alignment_attempt.json'
    if failure_report is not None:
        failure_report = Path(failure_report).resolve()
        if failure_report == out or out in failure_report.parents:
            raise ValueError('alignment report must be outside the unpublished prepared directory')
    out.parent.mkdir(parents=True, exist_ok=True)
    cached_clips = cached_clips or {}
    if cached_clips and not (stage2_geometry and log_alignment_exclusions):
        raise ValueError('cached clips require the Stage 2 alignment and exclusion policies')
    keys = {(r['subject'], r['clip']) for r in rows}
    if cached_clips.keys() - keys:
        raise ValueError('cached clips do not belong to the supplied plan')
    with TemporaryDirectory(dir=out.parent) as temp:
        dest = Path(temp) / 'prepared'
        dest.mkdir()
        entries = []
        excluded = []
        routes = Counter()
        ordered = sorted(rows, key=lambda row: (row['video'], row['first']))
        uncached = []
        align_options = {'stage2_geometry': True} if stage2_geometry else {}
        for row in ordered:
            key = (row['subject'], row['clip'])
            if key in cached_clips:
                folder = Path('clips', *key)
                _reuse_verified_clip(Path(cached_clips[key]), dest / folder)
                entries.append(_clip_entry(row, folder, dest))
                meta = json.loads((dest / folder / 'alignment.json').read_text())
                routes[meta.get('stage2_geometry', {}).get('route', 'legacy')] += 1
            else:
                uncached.append(row)
        if cached_clips:
            print(f'Reused {len(cached_clips)} verified aligned windows; '
                  f'{len(uncached)} windows require alignment', flush=True)
        for video, group in groupby(uncached, key=lambda row: row['video']):
            for row, images, fps in decoded_windows(video, group):
                subject, clip, first = (row[k] for k in ('subject', 'clip', 'first'))
                ids = list(range(first, first + WINDOW))
                start = first - row['video_zero_annotation_id']
                folder = Path('clips') / subject / clip
                target = dest / folder
                try:
                    with TemporaryDirectory(dir=temp) as work:
                        aligned = Path(work) / 'aligned'
                        try:
                            align(images, ids, detector, aligned, dict(video=str(video), fps=fps,
                                  decoded_indices=list(range(start, start + WINDOW)), detector=detector_name,
                                  video_zero_annotation_id=row['video_zero_annotation_id']),
                                  **align_options)
                        except TrackError as exc:
                            if not log_alignment_exclusions:
                                raise
                            excluded.append(dict(subject=subject, clip=clip, split=row['split'],
                                                 first=first, reason=str(exc)))
                            print(f'Skipping {subject}/{clip}: {exc}', flush=True)
                            continue
                        prepare(aligned / 'frames', row['annotations'], subject, first, target, WINDOW)
                        if compact_hr:
                            # prepare() normalized an RGB8 PNG. Restore its exact codes for lossless storage.
                            floats = target / 'hr.npy'
                            image = np.load(floats, allow_pickle=False)
                            codes = np.rint(image * 255).astype(np.uint8)
                            if not np.array_equal(codes.astype(np.float32)/255, image):
                                raise ValueError('cannot losslessly encode the aligned HR reference')
                            np.save(target/'hr_u8.npy', codes)
                            floats.unlink()
                        annotated = labels(target / 'au.npy', WINDOW)
                        if row['reference_window'] == '1' and row['split'] in ('train', 'calibration'):
                            if not np.isfinite(annotated).all():
                                raise ValueError('reference window is missing one or more AU intensities')
                        (aligned / 'alignment.json').rename(target / 'alignment.json')
                        if stage2_geometry:
                            alignment_meta = json.loads((target / 'alignment.json').read_text())
                            routes[alignment_meta['stage2_geometry']['route']] += 1
                        landmarks = aligned / 'landmarks_lr.npy'
                        if landmarks.is_file():
                            landmark_name = (folder / 'landmarks.npz').as_posix()
                            np.savez_compressed(dest / landmark_name, points=np.load(landmarks, allow_pickle=False),
                                                frame_ids=ids, lr_hw=[128, 128], dataset='disfa',
                                                source=subject, clip=clip, protocol='blockmean4')
                        else:
                            print(f'{subject}/{clip}: incomplete LR track; uniform candidates only', flush=True)
                except (OSError, KeyError, ValueError) as exc:
                    raise ValueError(f'{subject}/{clip}, annotation frames {ids[0]}..{ids[-1]}: {exc}') from exc
                entries.append(_clip_entry(row, folder, dest))
                print(f'Prepared {len(entries)}/{len(rows)}  {subject}/{clip}', flush=True)
        if cached_clips:
            # A cache hit must not change training order or the reference chosen from the draw.
            source_order = {(row['subject'], row['clip']): i for i, row in enumerate(ordered)}
            entries.sort(key=lambda entry: source_order[entry['subject'], entry['clip']])
        if failure_report is not None:
            _write_alignment_report(failure_report, len(rows), len(cached_clips),
                                    len(entries), excluded, routes)
        if log_alignment_exclusions:
            with (dest / 'alignment_exclusions.csv').open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=('subject','clip','split','first','reason'))
                writer.writeheader()
                writer.writerows(excluded)
            # The input order is the prespecified label-blind draw order, before sorting to decode.
            rank = {(r['subject'],r['clip']): i for i,r in enumerate(rows)}
            for subject, group in groupby(sorted(entries, key=lambda r: r['subject']), key=lambda r: r['subject']):
                available = list(group)
                first = min(available, key=lambda r: rank[(subject,r['clip'])])
                for entry in available:
                    entry['reference_window'] = '1' if entry is first else '0'
            if not entries:
                details = str(failure_report) if failure_report is not None else 'the reported reasons'
                raise ValueError(f'all planned windows failed alignment; inspect {details}')
        with (dest / 'manifest.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(entries)
        if out.exists():
            raise FileExistsError(out)
        dest.rename(out)
    return out / 'manifest.csv'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Example plan (video and label paths are relative to the plan CSV):
subject,clip,split,video,annotations,first,video_zero_annotation_id,reference_window,count,stride
SN001,w0041,train,Video_LeftCamera/LeftVideoSN001_comp.avi,ActionUnit_Labels/SN001,41,1,1,4,32

Use the actual paths in your release. The annotation directory must directly contain
SN001_auN.txt files. The example offset 1 applies only when you have verified that
the FIRST decoded video frame is annotation frame 1. Each window uses 16 consecutive
frames. Optional count/stride (defaults 1/16) select successive starts: this example
produces w0041, w0041_73, w0041_105, w0041_137. Only its first window is marked as
the reference. Keep each subject in one split and preselect one fully labeled
reference per train and calibration subject. Use train/dev/calibration/test.
Raw video preparation requires opencv-python, face-alignment and its FAN/SFD weights.
The first run may download detector weights. Each window stores about 51 MiB of RGB
arrays. The destination is published after the whole plan succeeds.""")
    parser.add_argument('plan', nargs='?', type=Path, help='CSV plan of subject-separated, source-indexed windows')
    parser.add_argument('out', nargs='?', type=Path, help='new output directory; writes manifest.csv and paired clips')
    parser.add_argument('--write-example', type=Path, metavar='CSV', help='write a new editable training-only plan template')
    parser.add_argument('--device', default='cpu', help='FAN device, e.g. cuda or cpu')
    args = parser.parse_args()
    if args.write_example:
        if args.plan or args.out:
            parser.error('use --write-example CSV alone')
        with args.write_example.open('x', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow((*PLAN_FIELDS, 'count', 'stride'))
            for subject in ('SN001', 'SN002', 'SN003'):
                writer.writerow((subject, 'w0041', 'train', f'Video_LeftCamera/LeftVideo{subject}_comp.avi',
                                 f'ActionUnit_Labels/{subject}', 41, 'VERIFY_OFFSET', 1, 4, 32))
        print('Edit the paths, subject splits, chosen windows, and VERIFY_OFFSET before preparing videos.')
        parser.exit()
    if args.plan is None or args.out is None:
        parser.error('provide both the window plan and a new output directory')
    if args.out.exists():
        parser.error(f'output directory already exists: {args.out}')
    rows = load_plan(args.plan)
    import face_alignment
    detector = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, face_detector='sfd',
                                            device=args.device, flip_input=False)
    print(prepare_dataset(rows, args.out, detector.get_landmarks_from_image,
                          f'FAN-2D + SFD (face-alignment {version("face-alignment")})'))
