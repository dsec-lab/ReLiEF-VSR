"""Manifest and tensor conventions for the controlled x4 experiment."""
import csv
import re
from pathlib import Path

import numpy as np

AUS = (1, 2, 4, 6, 9, 12, 25, 26)
SPLITS = {'train', 'dev', 'calibration', 'test'}


def manifest(path):
    path = Path(path).resolve()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'subject', 'clip', 'split', 'lr'} <= set(reader.fieldnames or []):
            raise ValueError('manifest needs subject,clip,split,lr')
        rows = list(reader)
    seen, people = set(), {}
    for row in rows:
        subject, clip, split = (row[key] for key in ('subject', 'clip', 'split'))
        if not all(re.fullmatch(r'[a-zA-Z0-9_-]+', key or '') for key in (subject, clip)):
            raise ValueError('subject and clip must be simple IDs')
        if (subject, clip) in seen or split not in SPLITS or people.setdefault(subject, split) != split:
            raise ValueError(f'duplicate clip, invalid split, or subject leakage: {subject}/{clip}')
        seen.add((subject, clip))
        for key in ('lr', 'hr', 'au', 'raw', 'x0', 'mouth', 'brow_mask'):
            if row.get(key):
                row[key] = path.parent / row[key]
    if not rows:
        raise ValueError('empty manifest')
    return rows


def rgb(path):
    clip = np.load(path, allow_pickle=False)
    if (clip.ndim != 4 or clip.shape[1] != 3 or clip.shape[0] < 2 or
            not np.issubdtype(clip.dtype, np.floating) or
            not np.isfinite(clip).all() or clip.min() < 0 or clip.max() > 1):
        raise ValueError(f'{path}: expected floating RGB (T,3,H,W) in [0,1]')
    return clip.astype(np.float32, copy=False)


def labels(path, frames):
    levels = np.load(path, allow_pickle=False).astype(np.float32)
    known = ~np.isnan(levels)
    if (levels.shape != (frames, len(AUS)) or not known.any() or
            not np.isin(levels[known], np.arange(6)).all()):
        raise ValueError(f'{path}: expected raw T x 8 intensities, 0..5, NaN for missing')
    return levels / 5


def one_per_subject(rows):
    keys = {r['subject'] for r in rows}
    picked = [r for r in rows if r.get('reference_window') == '1']
    if len(picked) != len(keys) or {r['subject'] for r in picked} != keys or not keys:
        raise ValueError('mark exactly one prespecified reference_window=1 per subject')
    return picked
