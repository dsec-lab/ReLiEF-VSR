"""Frame-indexed data for x4 BasicVSR. Supports RGB image folders and floating TCHW arrays.

Default manifests produced here store actual source frame IDs as JSON arrays.
Legacy DISFA .npy rows also support a sibling frames.json written by prepare_clip.py.
Optional mapping columns mouth and brow_mask name paired T,1,4H,4W soft-mask
arrays. Alternatively, landmarks names a compact .npz with points (T,68,2)
and frame_ids, plus optional per-frame valid booleans. All coordinates are
zero-based pixel centers on the native LR crop. read_masks rasterizes the
requested window only. track_video.py can produce this track from LR pixels.
Auxiliary files are resolved relative to the mapping CSV and remain reachable
when the generated manifest is saved in a different directory.
"""
import argparse
import csv
from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Optional

import numpy as np
from PIL import Image


IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
SPLITS = {'train', 'dev', 'calibration', 'test'}
SAFE_ID = re.compile(r'[\w.+-]+', re.ASCII)


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f'{path}: invalid CSV header')
        return list(reader)


def checked_ids(value, context):
    if (not isinstance(value, list) or not value or
            any(type(x) is not int or x < 0 for x in value) or
            any(b <= a for a, b in zip(value, value[1:]))):
        raise ValueError(f'{context}: expected strictly increasing integer frame IDs')
    return tuple(value)


def image_files(folder):
    files = {}
    for item in folder.iterdir():
        if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES:
            match = re.search(r'(\d+)$', item.stem)
            if not match:
                raise ValueError(f'{item}: expected a numeric frame ID at end of file stem')
            idx = int(match.group())
            if idx in files:
                raise ValueError(f'{folder}: duplicate frame ID {idx}')
            files[idx] = item
    if len(files) < 2:
        raise ValueError(f'{folder}: a video requires at least two frames')
    return dict(sorted(files.items()))


def array_frames(path, allow_uint8=False):
    arr = np.load(path, allow_pickle=False, mmap_mode='r')
    if (not isinstance(arr, np.ndarray) or arr.ndim != 4 or arr.shape[0] < 2 or
            arr.shape[1] != 3 or min(arr.shape[-2:]) == 0 or not (arr.dtype.kind == 'f' or (allow_uint8 and arr.dtype == np.uint8))):
        raise ValueError(f'{path}: expected supported RGB T,3,H,W array')
    return arr


@dataclass
class VideoSample:
    dataset: str
    subject: str
    source: str
    clip: str
    split: str
    protocol: str
    fold: str
    lr: Path
    hr: Optional[Path]
    au: Optional[Path]
    source_row: dict
    base_dir: Path

    @property
    def group(self):
        return self.subject or self.source

    @cached_property
    def lr_files(self):
        return image_files(self.lr) if self.lr.is_dir() else None

    @cached_property
    def frame_ids(self):
        actual = tuple(self.lr_files) if self.lr_files is not None else None
        length = len(actual) if actual is not None else len(array_frames(self.lr))
        declared = self.source_row.get('frame_ids', '')
        if declared:
            ids = checked_ids(json.loads(declared), self.clip)
        elif actual is not None:
            ids = actual
        elif (self.lr.parent / 'frames.json').is_file():
            meta = json.loads((self.lr.parent / 'frames.json').read_text())
            if self.subject and meta.get('subject', self.subject) != self.subject:
                raise ValueError(f'{self.clip}: inconsistent subject in frames.json')
            ids = checked_ids(meta['frame_ids'], self.clip)
        else:
            # Arrays without externally supplied IDs are indexed by sequence position.
            ids = tuple(range(length))
        if len(ids) != length or (actual is not None and actual != ids):
            raise ValueError(f'{self.clip}: LR frames differ from manifest frame IDs')
        return ids

    @property
    def length(self):
        return len(self.frame_ids)

    @cached_property
    def hr_files(self):
        if self.hr is None:
            raise ValueError(f'{self.clip}: missing HR reference for paired reading')
        if self.hr.is_dir():
            files = image_files(self.hr)
            if tuple(files) != self.frame_ids:
                raise ValueError(f'{self.clip}: LR and HR frame IDs differ')
            return files
        if len(array_frames(self.hr, allow_uint8=True)) != self.length:
            raise ValueError(f'{self.clip}: LR and HR frame counts differ')
        return None


def parse_rows(rows, base):
    result = []
    splits = {}
    folds = set()
    clips = set()
    for row in rows:
        if not {'clip', 'split', 'lr'} <= row.keys() or not row.get('lr'):
            raise ValueError('manifest needs clip,split,lr')
        dataset = (row.get('dataset') or 'disfa').lower()
        subject = row.get('subject', '') or ''
        clip = row['clip']
        source = row.get('source') or clip
        split = row['split']
        fold = row.get('fold') or ''
        protocol = row.get('protocol') or ('blockmean4' if dataset == 'disfa' else '')
        if (not all(SAFE_ID.fullmatch(v) and v not in {'.','..'} for v in (dataset,clip,source,protocol)) or
                (subject and (not SAFE_ID.fullmatch(subject) or subject in {'.','..'})) or split not in SPLITS):
            raise ValueError(f'{dataset}/{clip}: invalid ID, protocol or split')
        if dataset == 'disfa' and not subject:
            raise ValueError('DISFA requires the source subject')
        if dataset in {'vfhq-test', 'vfhq_test'} and split != 'test':
            raise ValueError('VFHQ-Test is evaluation-only')
        if dataset == 'dfew':
            if fold not in {'1','2','3','4','5'}:
                raise ValueError('DFEW requires official fold 1..5')
            folds.add(fold)
        key = (dataset, subject, clip, protocol)
        if key in clips:
            raise ValueError(f'{key}: duplicate clip/protocol')
        clips.add(key)
        # Legacy subject-specific DISFA windows may share names such as w0041 across subjects.
        # Explicit source (or a global clip ID without subject) also groups multiple views/variants.
        groups = [('subject', subject)] if subject else []
        if row.get('source') or not subject:
            groups.append(('source', source))
        lr = (base / row['lr']).resolve()
        hr = (base / row['hr']).resolve() if row.get('hr') else None
        groups.append(('lr', str(lr)))
        if hr is not None:
            groups.append(('hr', str(hr)))
        for kind, value in groups:
            if splits.setdefault((dataset,kind,value), split) != split:
                raise ValueError(f'{dataset}/{clip}: {kind} appears in multiple splits')
        result.append(VideoSample(dataset,subject,source,clip,split,protocol,fold,lr,hr,
                                  (base/row['au']).resolve() if row.get('au') else None, row, base))
    if len(folds) > 1:
        raise ValueError('create a separate manifest for each DFEW fold')
    if not result:
        raise ValueError('empty video manifest')
    return result


def load_samples(manifest_path):
    path = Path(manifest_path).resolve()
    return parse_rows(csv_rows(path), path.parent)


def read_window(path, files, ids, start, end, *, allow_uint8=False):
    if files is None:
        data = array_frames(path, allow_uint8=allow_uint8)[start:end]
        if data.dtype == np.uint8:
            return data.astype(np.float32) / 255
        if not np.isfinite(data).all() or data.min() < 0 or data.max() > 1:
            raise ValueError(f'{path}: expected finite RGB in [0,1]')
        return np.array(data, dtype=np.float32, copy=True, order='C')
    pixels = []
    for idx in ids:
        with Image.open(files[idx]) as image:
            if image.mode not in {'RGB', 'L'}:
                raise ValueError(f'{files[idx]}: expected RGB or grayscale 8-bit frame')
            pixels.append(np.asarray(image.convert('RGB')).transpose(2,0,1))
    return np.ascontiguousarray(np.stack(pixels), dtype=np.float32) / 255


def read_sample(sample, need_hr=False, start=0, length=None):
    """Read only requested frames, and open HR only when requested. Preserve LR source order."""
    length = sample.length - start if length is None else length
    if start < 0 or length < 1 or start+length > sample.length:
        raise ValueError(f'{sample.clip}: invalid window start/length')
    ids = list(sample.frame_ids[start:start+length])
    lr = read_window(sample.lr, sample.lr_files, ids, start, start+length)
    hr = None
    if need_hr:
        hr = read_window(sample.hr, sample.hr_files, ids, start, start+length, allow_uint8=True)
        t,c,h,w = lr.shape
        if hr.shape != (t,c,h*4,w*4):
            raise ValueError(f'{sample.clip}: inconsistent paired x4 geometry {lr.shape} vs {hr.shape}')
        if sample.protocol == 'blockmean4':
            observed = hr.reshape(t,c,h,4,w,4).mean(axis=(3,5))
            if not np.allclose(observed, lr, atol=2e-6, rtol=0):
                raise ValueError(f'{sample.clip}: declared blockmean4 disagrees with exact float LR')
    return lr, hr, ids


def read_masks(sample, start, length):
    """Load two existing soft masks or rasterize a window of an LR iBUG track."""
    from relief.core.masks import build_masks
    if length < 1 or start < 0 or start + length > sample.length:
        raise ValueError('invalid mask window')
    stop = start + length
    row = sample.source_row
    pair = [row.get('mouth'), row.get('brow_mask')]
    if any(pair):
        if not all(pair) or row.get('landmarks'):
            raise ValueError('supply paired mouth,brow_mask or landmarks, not both')
        lr, _, _ = read_sample(sample, start=start, length=1)
        h, w = lr.shape[-2:]
        maps = []
        for name in pair:
            mask = np.load(sample.base_dir / name, mmap_mode='r', allow_pickle=False)
            if mask.shape != (sample.length,1,4*h,4*w):
                raise ValueError(f'{name}: mask shape differs from the selected video grid')
            maps.append(mask[start:stop])
        return tuple(maps)
    if not row.get('landmarks'):
        return None, None
    with np.load(sample.base_dir / row['landmarks'], allow_pickle=False) as track:
        if not np.array_equal(track['frame_ids'], sample.frame_ids):
            raise ValueError(f'{sample.clip}: landmark source frame IDs differ from LR')
        for key in ('dataset','source','clip','protocol'):
            if key in track and track[key].item() != getattr(sample,key):
                raise ValueError(f'{sample.clip}: landmark {key} differs from manifest')
        points = track['points']
        if points.shape != (sample.length,68,2):
            raise ValueError('landmarks.npz requires points with shape T,68,2')
        if 'valid' in track:
            valid = track['valid']
            if valid.dtype != np.bool_ or valid.shape != (sample.length,):
                raise ValueError('landmark validity mask requires T booleans')
            if not valid[start:stop].all():
                return None, None
        lr, _, _ = read_sample(sample, start=start, length=1)
        h, w = lr.shape[-2:]
        if 'lr_hw' in track and not np.array_equal(track['lr_hw'], (h,w)):
            raise ValueError('LR landmarks were estimated on a different pixel grid')
        mouth, brow, _ = build_masks(points[start:stop], h, w)
        return mouth, brow


def discovered_clips(root):
    """Directories with immediate image children, relative to an official protocol root."""
    found = set()
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith('.'))
        if any(Path(name).suffix.lower() in IMAGE_SUFFIXES for name in files):
            rel = Path(folder).relative_to(root).as_posix()
            found.add(rel)
    return found


def official_dfew_mapping(split_root, fold):
    records = []
    for split in ('train', 'test'):
        path = split_root / (split + '(single-labeled)') / ('set_' + fold + '.csv')
        for row in csv_rows(path):
            if not {'video_name','label'} <= row.keys():
                raise ValueError(f'{path}: expected official video_name,label columns')
            video_id = int(row['video_name'])
            label = int(row['label'])
            if video_id < 0 or not 1 <= label <= 7:
                raise ValueError(f'{path}: invalid DFEW video ID or expression label')
            clip = f'{video_id:05d}'
            records.append(dict(clip=clip,split=split,source=clip,fold=fold,label=str(label)))
    return records


def cache_blockmeans(frames_dir, cache_dir):
    """Publish one simulated acquisition from the observed-size source images."""
    files = image_files(frames_dir)
    digest = hashlib.sha256()
    for idx, path in files.items():
        digest.update(str(idx).encode() + b':' + hashlib.sha256(path.read_bytes()).digest())
    identity = {'frame_ids': list(files), 'source_sha256': digest.hexdigest(),
                'operator': 'nonoverlapping_4x4_RGB8_unit_mean_float32_v1'}
    if cache_dir.exists():
        meta = json.loads((cache_dir/'frames.json').read_text())
        if meta != identity or not (cache_dir/'lr.npy').is_file():
            raise ValueError(f'{cache_dir}: cached inputs differ; select a new cache directory')
        return cache_dir/'lr.npy'
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache_dir.parent) as temp:
        ready = Path(temp)/'clip'
        ready.mkdir()
        cache = None
        for pos, path in enumerate(files.values()):
            with Image.open(path) as frame:
                if frame.mode not in {'RGB','L'}:
                    raise ValueError(f'{path}: expected 8-bit RGB or grayscale source')
                image = np.asarray(frame.convert('RGB'), dtype=np.float32).transpose(2,0,1) / 255
            c,h,w = image.shape
            if h % 4 or w % 4:
                raise ValueError(f'{path}: source size must be divisible by four')
            if cache is None:
                cache = np.lib.format.open_memmap(ready/'lr.npy', mode='w+', dtype=np.float32,
                                                  shape=(len(files), c, h//4, w//4))
            elif cache.shape[1:] != (c,h//4,w//4):
                raise ValueError(f'{path}: source dimensions vary within the clip')
            cache[pos] = image.reshape(c,h//4,4,w//4,4).mean(axis=(2,4))
        cache.flush()
        del cache
        (ready/'frames.json').write_text(json.dumps(identity))
        ready.rename(cache_dir)
    return cache_dir/'lr.npy'


def create_manifest(kind, lr_root, out, protocol, mapping=None, hr_root=None,
                    dataset=None, dfew_split_root=None, fold=None, blockmean_cache=None):
    """Create a relocatable manifest. Frame IDs come from numeric suffixes in image names."""
    out = Path(out).resolve()
    lr_root = Path(lr_root).resolve()
    hr_root = Path(hr_root).resolve() if hr_root is not None else None
    if out.exists():
        raise FileExistsError(out)
    if not lr_root.is_dir() or (hr_root is not None and not hr_root.is_dir()):
        raise ValueError('LR and provided HR roots must be existing directories')
    if kind not in {'vfhq','dfew','paired'}:
        raise ValueError(f'unknown adapter {kind}')
    if kind in {'vfhq','paired'} and hr_root is None:
        raise ValueError(f'{kind} requires --hr-root')
    if blockmean_cache is not None and (kind != 'dfew' or protocol != 'blockmean4'):
        raise ValueError('--blockmean-cache applies to DFEW blockmean4 preparation')
    if kind == 'dfew':
        expected = 'blockmean4' if blockmean_cache is not None else 'native_lr'
        if hr_root is not None or protocol != expected:
            raise ValueError('use the DFEW frame tree with native_lr, or blockmean4 and --blockmean-cache')
    if kind == 'vfhq' and protocol not in {'blind4','bicubic4'}:
        raise ValueError('specify the distributed VFHQ-Test x4 condition blind4 or bicubic4')
    if kind == 'paired' and not protocol:
        raise ValueError('specify the degradation protocol for paired data')
    dataset = dataset or {'vfhq':'vfhq-test','dfew':'dfew','paired':'paired'}[kind]
    if dfew_split_root is not None or fold is not None:
        if kind != 'dfew' or mapping is not None or dfew_split_root is None or str(fold) not in {'1','2','3','4','5'}:
            raise ValueError('supply --dfew-split-root and --fold 1..5 together without --mapping')
        records = official_dfew_mapping(Path(dfew_split_root), str(fold))
    elif mapping is not None:
        records = csv_rows(mapping)
    elif kind == 'vfhq':
        low, high = discovered_clips(lr_root), discovered_clips(hr_root)
        if not low or low != high:
            raise ValueError('unmatched VFHQ clip trees; use an explicit source-to-directory mapping')
        if any('/' in folder or folder == '.' for folder in low):
            raise ValueError('nested clip directories require --mapping with explicit clip IDs')
        records = [dict(clip=name, split='test', source=name) for name in sorted(low)]
    else:
        raise ValueError(f'{kind} requires --mapping or an official DFEW split file pair')
    generated = []
    for row in records:
        clip = row.get('clip', '')
        if not clip or not row.get('split'):
            raise ValueError('mapping requires clip,split')
        if kind == 'vfhq' and row['split'] != 'test':
            raise ValueError('VFHQ-Test windows must stay in the test split')
        low = lr_root / (row.get('lr_dir') or clip)
        high = hr_root / (row.get('hr_dir') or clip) if hr_root else None
        if blockmean_cache is not None:
            # The DFEW frame tree contains the source-size reference in this condition.
            if not SAFE_ID.fullmatch(clip) or clip in {'.','..'}:
                raise ValueError('DFEW clip ID must be a simple identifier')
            high = low
            low = Path(blockmean_cache).resolve() / clip / 'lr.npy'
        entry = dict(dataset=dataset, split=row['split'], subject=row.get('subject') or '',
                     source=row.get('source') or (row['subject']+'_'+clip if row.get('subject') else clip),
                     clip=clip, protocol=protocol, fold=row.get('fold') or '',
                     label=row.get('label') or '', lr=os.path.relpath(low, out.parent),
                     hr=os.path.relpath(high, out.parent) if high is not None else '')
        for k in ('mouth', 'brow_mask', 'landmarks', 'brow', 'au'):
            aux = row.get(k)
            entry[k] = os.path.relpath(Path(mapping).resolve().parent / aux, out.parent) if aux else ''
        if bool(entry['mouth']) != bool(entry['brow_mask']) or (entry['mouth'] and entry['landmarks']):
            raise ValueError('supply both soft masks or a single landmarks track')
        generated.append(entry)
    samples = parse_rows(generated, out.parent)
    for row, sample in zip(generated, samples):
        if blockmean_cache is not None:
            cache_blockmeans(sample.hr, sample.lr.parent)
        elif not sample.lr.is_dir() or (sample.hr is not None and not sample.hr.is_dir()):
            raise ValueError(f'{sample.clip}: each mapping must resolve to a clip directory')
        # Check both ordered ID sets, and sample the geometry; read_sample checks each window on use.
        read_sample(sample, need_hr=sample.hr is not None, length=1)
        row['frame_ids'] = json.dumps(sample.frame_ids, separators=(',',':'))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        tmp = Path(work)/'manifest.csv'
        with tmp.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(generated[0]))
            writer.writeheader()
            writer.writerows(generated)
        os.link(tmp, out)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind', choices=['vfhq','dfew','paired'])
    p.add_argument('--lr-root', required=True, type=Path)
    p.add_argument('--hr-root', type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--mapping', type=Path,
                   help='clip,split[,subject,source,fold,label,lr_dir,hr_dir,mouth,brow_mask,landmarks,brow,au] CSV; auxiliary paths relative to this file')
    p.add_argument('--protocol', help='blind4 or bicubic4 for VFHQ-Test; native_lr for DFEW')
    p.add_argument('--dataset', help='custom dataset ID for generic paired-tree adapter')
    p.add_argument('--dfew-split-root', type=Path, help='official EmoLabel_DataSplit directory')
    p.add_argument('--fold', type=int, help='DFEW official fold 1..5')
    p.add_argument('--blockmean-cache', type=Path,
                   help='DFEW controlled x4 only: write/reuse floating LR .npy per selected source clip')
    a = p.parse_args()
    if a.kind != 'paired' and a.dataset is not None:
        p.error('--dataset is reserved for the paired-tree adapter')
    create_manifest(a.kind, a.lr_root, a.out, a.protocol or ('native_lr' if a.kind=='dfew' else None),
                    a.mapping, a.hr_root, a.dataset, a.dfew_split_root, a.fold, a.blockmean_cache)


if __name__ == '__main__':
    main()
