#!/usr/bin/env python3
"""Prepare a small actor-disjoint ×4 SR pilot from extracted RAVDESS video-only speech MP4s.

Each selected recording contributes one consecutive window. A fixed center square is
resized to a reference RGB image; exact 4x4 block means form the LR input. This is
a framing rule for pipeline development, with no face tracking or AU supervision.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np


SPEECH = re.compile(r'02-01-0[1-8]-0[12]-0[12]-0[12]-(0[1-9]|1[0-9]|2[0-4])')


def actor_list(value):
    try:
        actors = [int(part) for part in value.split(',')]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('use comma-separated actor IDs, for example 01,02') from exc
    if len(actors) != len(set(actors)) or not all(1 <= n <= 24 for n in actors):
        raise argparse.ArgumentTypeError('actor IDs must be unique integers from 1 to 24')
    return actors


def window(path, start, length, lr_size):
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f'{path}: video decoder could not open the file')
        for _ in range(start):
            if not cap.grab():
                raise ValueError(f'{path}: start frame {start} exceeds the available video')
        pixels = np.empty((length, 3, 4*lr_size, 4*lr_size), np.float32)
        for index in range(length):
            ok, frame = cap.read()
            if not ok or frame is None:
                raise ValueError(f'{path}: cannot decode frame {start+index}; select a shorter window')
            if index == 0:
                height, width = frame.shape[:2]
                side = min(height, width)
                if side < 4*lr_size:
                    raise ValueError(f'{path}: center crop {side}px is smaller than the requested reference')
                left, top = (width-side)//2, (height-side)//2
            elif frame.shape[:2] != (height, width):
                raise ValueError(f'{path}: resolution changed inside the window')
            square = frame[top:top+side, left:left+side]
            bgr = cv2.resize(square, (4*lr_size, 4*lr_size), interpolation=cv2.INTER_AREA)
            pixels[index] = bgr[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255
        return pixels, (left, top, side)
    finally:
        cap.release()


def prepare(args):
    root, out = args.root.resolve(), args.out.resolve()
    if not root.is_dir():
        raise ValueError('the input must be a directory of extracted RAVDESS videos')
    if out.exists():
        raise FileExistsError(f'{out}: use a new output directory')
    if args.lr_size <= 32 or args.frames < 2 or args.start_frame < 0 or args.clips_per_actor < 1:
        raise ValueError('use LR size >32, at least 2 frames, a nonnegative start and at least 1 clip per actor')
    roster = {}
    for split in ('train', 'dev', 'test'):
        for actor in getattr(args, split + '_actors'):
            if actor in roster:
                raise ValueError(f'actor {actor:02d} appears in multiple splits')
            roster[actor] = split
    recordings = {n:{} for n in roster}
    for path in root.rglob('*'):
        if path.suffix.lower() != '.mp4' or not path.is_file():
            continue
        match = SPEECH.fullmatch(path.stem)
        if match and int(match[1]) in roster:
            files = recordings[int(match[1])]
            if path.stem in files:
                raise ValueError(f'duplicate recording {path.stem}: {files[path.stem]} and {path}')
            files[path.stem] = path
    for actor, files in recordings.items():
        if not files:
            raise ValueError(f'no video-only speech MP4s (02-01-...) found for actor {actor:02d}')
    out.parent.mkdir(parents=True, exist_ok=True)
    ids = list(range(args.start_frame, args.start_frame + args.frames))
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        dest = Path(scratch)/'data'
        dest.mkdir()
        rows = []
        for actor, split in sorted(roster.items()):
            # A reproducible filename ranking avoids bias toward early emotion codes.
            def rank(stem):
                return hashlib.sha256(f'{args.seed}:{stem}'.encode()).digest()
            files = recordings[actor]
            for stem in sorted(files, key=rank)[:args.clips_per_actor]:
                hr, crop = window(files[stem], args.start_frame, args.frames, args.lr_size)
                lr = hr.reshape(args.frames, 3, args.lr_size, 4, args.lr_size, 4).mean(axis=(3,5))
                folder = dest/stem
                folder.mkdir()
                np.save(folder/'lr.npy', lr)
                np.save(folder/'hr.npy', hr)
                rows.append(dict(dataset='ravdess-speech', subject=f'Actor_{actor:02d}', source=stem,
                    clip=stem, split=split, protocol='blockmean4', lr=f'{stem}/lr.npy',
                    hr=f'{stem}/hr.npy', frame_ids=json.dumps(ids), source_file=files[stem].relative_to(root).as_posix(),
                    crop_left=crop[0], crop_top=crop[1], crop_side=crop[2], selection_seed=args.seed))
        with (dest/'manifest.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        dest.rename(out)
    print(f'{out}/manifest.csv: {len(rows)} windows from {len(roster)} actors')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='directory containing extracted Video_Speech_Actor_XX packages')
    parser.add_argument('out', type=Path, help='new directory for per-clip HR/LR arrays and manifest.csv')
    parser.add_argument('--train-actors', type=actor_list, required=True, help='comma-separated IDs, e.g. 01,02')
    parser.add_argument('--dev-actors', type=actor_list, default=[])
    parser.add_argument('--test-actors', type=actor_list, default=[])
    parser.add_argument('--clips-per-actor', type=int, default=8, help='at most this many clips per selected actor')
    parser.add_argument('--frames', type=int, default=16, help='number of consecutive frames per clip')
    parser.add_argument('--start-frame', type=int, default=16, help='first decoded frame index, counting from zero')
    parser.add_argument('--lr-size', type=int, default=64, help='square LR side; reference side is four times larger')
    parser.add_argument('--seed', type=int, default=17, help='reproducible within-actor clip selection')
    try:
        prepare(parser.parse_args())
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
