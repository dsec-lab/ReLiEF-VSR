"""Prepare a controlled clip from an already aligned, LR-track-derived face crop sequence."""
import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from relief.data.clips import AUS


def prepare(frames, annotations, subject, first, out, length=16):
    if out.exists():
        raise FileExistsError(out)
    ids = list(range(first, first + length))
    if length < 2:
        raise ValueError('a video needs at least two frames')
    files = {}
    for file in frames.glob('*.png'):
        if file.stem.isdecimal():
            idx = int(file.stem)
            if idx in files:
                raise ValueError(f'duplicate frame id {idx}')
            files[idx] = file
    stack = []
    for idx in ids:
        with Image.open(files[idx]) as im:
            if im.size != (512, 512) or im.mode != 'RGB':
                raise ValueError(f'{files[idx]}: expected 512 x 512 RGB on the fixed evaluation grid')
            stack.append(np.asarray(im).transpose(2, 0, 1))
    hr = np.stack(stack).astype(np.float32) / 255
    lr = hr.reshape(length, 3, 128, 4, 128, 4).mean(axis=(3, 5))
    au = np.full((length, len(AUS)), np.nan, dtype=np.float32)
    for col, code in enumerate(AUS):
        label_file = annotations / f'{subject}_au{code}.txt'
        if not label_file.exists():
            continue
        with label_file.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.reader(stream):
                if not row:
                    continue
                frame, value = map(int, row)
                if first <= frame < first + length:
                    pos = frame - first
                    if not np.isnan(au[pos, col]) or not 0 <= value <= 5:
                        raise ValueError(f'{label_file}: duplicate or invalid label for frame {frame}')
                    au[pos, col] = value
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        dest = Path(temp) / 'clip'
        dest.mkdir()
        for name, array in [('hr', hr), ('lr', lr), ('au', au)]:
            np.save(dest / name, array)
        (dest / 'frames.json').write_text(json.dumps({'subject': subject, 'frame_ids': ids,
            'fps': 20, 'au_order': AUS, 'degradation': 'nonoverlapping 4x4 arithmetic mean'}))
        dest.rename(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frames', type=Path, required=True, help='512px RGB PNGs named with source annotation frame IDs')
    p.add_argument('--annotations', type=Path, required=True, help='directory containing SNxxx_auN.txt')
    p.add_argument('--subject', required=True)
    p.add_argument('--first', type=int, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    prepare(a.frames, a.annotations, a.subject, a.first, a.out)
