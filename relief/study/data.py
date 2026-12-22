"""Split-preserving adapters for the three previously prepared server manifests."""
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from pathlib import Path
import random

import numpy as np
from PIL import Image

from relief.data.align_window import TrackError, get_points
from relief.data.video_data import load_samples, read_masks, read_sample
from relief.core.masks import DegenerateFeature, build_masks
from relief.datasets.dfew.dfew_sr import load_rows, clip_frames
from relief.datasets.dfew.prepare_dfew import load_pair
from relief.datasets.vfhq.vfhq_pixel_run import split_rows


@dataclass
class Clip:
    domain: str
    group: str
    name: str
    split: str
    protocol: str
    row: object

    @cached_property
    def paths(self):
        return clip_frames(self.row)

    @property
    def length(self):
        return int(self.row['n_frames']) if self.domain == 'dfew' else self.row.length

    def pair(self, start, length):
        if self.domain == 'dfew':
            low, reference = load_pair(self.paths[start:start + length])
            return np.rint(low * 255).astype(np.float32) / 255, reference
        low, reference, _ = read_sample(self.row, True, start, length)
        return low, reference


def rosters(paths, fold):
    result = []
    disfa = load_samples(paths['disfa'])
    if any(s.dataset != 'disfa' or s.protocol != 'blockmean4' or not s.au or not s.hr for s in disfa):
        raise ValueError('DISFA needs prepared labeled blockmean4 pairs')
    marked = [s.group for s in disfa if s.split == 'test' and s.source_row.get('reference_window') == '1']
    if len(set(marked)) != len(marked):
        raise ValueError('multiple prespecified DISFA test clips for one subject')
    result.extend(Clip('disfa', s.group, s.clip, s.split, s.protocol, s) for s in disfa)
    for split, samples in split_rows(paths['vfhq']).items():
        result.extend(Clip('vfhq', s.group, s.clip, split, s.protocol, s) for s in samples)
    for row in load_rows(paths['dfew']):
        if int(row['fold']) != fold or int(row['label']) not in range(7) or int(row['n_frames']) < 2:
            raise ValueError('invalid DFEW fold, frame count or label')
        result.append(Clip('dfew', row['clip_id'], row['clip_id'], row['split'], 'mean4-rgb8', row))
    groups, files = {}, {}
    for clip in result:
        if groups.setdefault((clip.domain, clip.group), clip.split) != clip.split:
            raise ValueError('group leakage between splits')
        resources = [clip.row['frames_dir']] if clip.domain == 'dfew' else [clip.row.lr, clip.row.hr]
        for path in resources:
            if files.setdefault(Path(path).resolve(), clip.split) != clip.split:
                raise ValueError('image path occurs in multiple splits')
    for domain in paths:
        for split in ('train', 'dev', 'test'):
            if not any(c.domain == domain and c.split == split for c in result):
                raise ValueError(f'{domain}: empty {split} split')
    return result


def balanced_epoch(clips, steps, epoch, seed):
    """Cycle shuffled rosters across epochs without always returning to a small prefix."""
    by_domain = {}
    for d in ('disfa', 'dfew', 'vfhq'):
        roster = sorted((c for c in clips if c.split == 'train' and c.domain == d),
                        key=lambda c: (c.group, c.name))
        selected = []
        cycle = None
        for n in range((epoch - 1) * steps, epoch * steps):
            cyc, idx = divmod(n, len(roster))
            if cyc != cycle:
                order = roster.copy()
                random.Random(f'{seed}/{d}/{cyc}').shuffle(order)
                cycle = cyc
            selected.append(order[idx])
        by_domain[d] = selected
    batches = []
    rng = random.Random(f'{seed}/mix/{epoch}')
    for triple in zip(*by_domain.values()):
        triple = list(triple)
        rng.shuffle(triple)
        batches.extend(triple)
    return batches


class Tracks:
    """Detect on the observed crop only; cache compact geometry by actual LR bytes."""

    def __init__(self, folder, device):
        self.folder, self.device, self.detector = folder, device, None

    def get(self, clip, start, low):
        if clip.domain == 'disfa':
            try:
                return read_masks(clip.row, start, len(low))
            except DegenerateFeature:
                # Keep the uniform and block candidates for a geometrically unusable track.
                return None, None
        from importlib.metadata import version
        tag = 'fan2d-sfd-256-' + version('face-alignment')
        data = np.rint(low * 255).astype(np.uint8)
        key = sha256(tag.encode() + str(data.shape).encode() + data.tobytes()).hexdigest()
        path = self.folder / key[:2] / (key + '.npy')
        if path.is_file():
            points = np.load(path, allow_pickle=False)
        else:
            if self.detector is None:
                import face_alignment as fa
                self.detector = fa.FaceAlignment(fa.LandmarksType.TWO_D,
                                                 face_detector='sfd',
                                                 device=self.device,
                                                 flip_input=False).get_landmarks_from_image
            points = []
            for frame in data:
                h, w = frame.shape[-2:]
                rgb = Image.fromarray(frame.transpose(1, 2, 0)).resize((256, 256), Image.Resampling.BILINEAR)
                try:
                    xy = get_points(self.detector, np.asarray(rgb), start + len(points), 'upsampled LR')
                    xy = (xy + .5) * np.array([w, h]) / 256 - .5
                    if (xy < 0).any() or (xy > np.array([w - 1, h - 1])).any():
                        raise TrackError('landmarks cross crop boundary')
                    points.append(xy.astype(np.float32))
                except TrackError:
                    points = []
                    break
            points = np.asarray(points, dtype=np.float32)
            path.parent.mkdir(parents=True, exist_ok=True)
            import tempfile, os
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                np.save(f, points)
            os.replace(f.name, path)
        if not points.size:
            return None, None
        try:
            return build_masks(points, *low.shape[-2:])[:2]
        except ValueError:
            return None, None
