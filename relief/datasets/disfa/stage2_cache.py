"""Read-only reuse of complete strict-alignment training/development windows from 2210."""
import csv
import hashlib
import json
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np

from relief.data.clips import AUS

# SHA-256 as recorded under source_sha256 in the original 2210 design.json.
# Training/optimizer files do not determine the contents of a prepared window.
PREPARATION_SOURCE = {
    'data/align_window.py': 'e7a80dcadaca21d78faea0bd042b0a961168f724e059bc5b7c41569775fdf02e',
    'data/clips.py': '9e9a8dbf1a248b7f9192faed37f7c41f7ec3ebc878b81d6bc398a50ef63e59ea',
    'data/prepare_clip.py': '6126cd858a2024758ad6ffda48c7fb9e72cfe90d3e0fd46a44e67589920585a4',
    'datasets/disfa/prepare_disfa_train.py': '96c70dc510a682a5e2d1f57f6b06e76814230ac0e59abb55ebeeb5fbd60c9928',
    'datasets/disfa/run_disfa_study.py': 'd64666ddf4340da792b3ed7a235c5b3962b374eb390329d239c5eb78d4b86353',
    'datasets/disfa/stage2.py': 'a0dc6fe1aed28d1c46e1075c951ef302aead378362c93c40ffe2ca23d330bf3e',
    'datasets/disfa/stage2_data.py': 'a7321f30e068eb0fc9fd4ac62bd1e0e68fcacc1f338a3b3c9c71537e34864091',
}


def below(root, *parts):
    """All components are generated locally, including validated, frozen clip IDs."""
    entry = root
    for part in parts:
        entry = entry / part
        if entry.is_symlink():
            raise ValueError(f'symbolic link in old cache: {entry}')
    return entry


def check_window(folder, row, sid, source_plan, first):
    clip = row['clip']
    relative = f'clips/{sid}/{clip}/'
    files = {'lr.npy', 'hr.npy', 'au.npy', 'frames.json', 'alignment.json'}
    for role in ('lr', 'hr', 'au'):
        if row[role] != relative + role + '.npy':
            raise ValueError(f'{clip}: noncanonical {role} path')
    if row['landmarks']:
        if row['landmarks'] != relative + 'landmarks.npz':
            raise ValueError(f'{clip}: noncanonical landmark path')
        files.add('landmarks.npz')
    entries = list(folder.iterdir())
    if {p.name for p in entries} != files or any(p.is_symlink() or not p.is_file() for p in entries):
        raise ValueError(f'{clip}: unexpected or missing window files')
    ids = list(range(first,first+16))
    zero = source_plan['zero']
    frames = json.loads((folder/'frames.json').read_text())
    align = json.loads((folder/'alignment.json').read_text())
    if (frames['subject'] != sid or frames['frame_ids'] != ids or frames['au_order'] != list(AUS)
            or frames['fps'] != 20 or frames['degradation'] != 'nonoverlapping 4x4 arithmetic mean'
            or align['frame_ids'] != ids or align['decoded_indices'] != [i-zero for i in ids]
            or align['video_zero_annotation_id'] != zero or align['video'] != source_plan['source']['video']
            or align['detector'] != 'FAN-2D/SFD' or abs(align['fps']-20) > .01
            or align['mask_track_complete'] != bool(row['landmarks'])):
        raise ValueError(f'{clip}: provenance or decoded frame IDs disagree')
    corners = np.asarray(align['crop_corners_in_source'], dtype=np.float64)
    h, w, c = align['source_rgb_shape']
    if (c != 3 or corners.shape != (4,2) or not np.isfinite(corners).all()
            or np.any(corners < -1e-6) or np.any(corners > np.array([w-1,h-1])+1e-6)):
        raise ValueError(f'{clip}: legacy strict crop was not in bounds')
    hr, lr, au = [np.load(folder/name, mmap_mode='r', allow_pickle=False) for name in ('hr.npy','lr.npy','au.npy')]
    if (hr.shape != (16,3,512,512) or lr.shape != (16,3,128,128) or au.shape != (16,len(AUS))
            or any(a.dtype != np.float32 for a in (hr,lr,au)) or not np.isin(au,np.arange(6)).all()):
        raise ValueError(f'{clip}: invalid prepared tensor or AU intensities')
    # Validate the degradation and RGB range with only one HR frame resident at a time.
    for ref, low in zip(hr,lr):
        if not (0 <= ref.min() and ref.max() <= 1):
            raise ValueError(f'{clip}: invalid HR range')
        expected = ref.reshape(3,128,4,128,4).mean(axis=(2,4))
        if not np.allclose(low,expected,atol=2e-6,rtol=0):
            raise ValueError(f'{clip}: LR disagrees with blockmean4')
    if row['landmarks']:
        with np.load(folder/'landmarks.npz',allow_pickle=False) as z:
            points = z['points']
            if (z['dataset'].item() != 'disfa' or z['protocol'].item() != 'blockmean4'
                    or z['source'].item() != sid or z['clip'].item() != clip
                    or not np.array_equal(z['frame_ids'],ids) or not np.array_equal(z['lr_hw'],[128,128])
                    or points.shape != (16,68,2) or not np.all((points>=0)&(points<=127))):
                raise ValueError(f'{clip}: invalid LR landmark archive')


def _validated(root, group, sid, roster, source_plan):
    subject_root = below(root,'data',group,sid)
    prepared = below(subject_root,'prepared')
    index = below(prepared,'manifest.csv')
    if not index.is_file():
        return {}
    old_split = below(root,'split.json').read_bytes()
    design = json.loads(below(root,'design.json').read_text())
    if (json.loads(old_split) != roster or design['subject_split'] != hashlib.sha256(old_split).hexdigest()
            or any(design['source_sha256'].get(k) != v for k,v in PREPARATION_SOURCE.items())
            or design['window_length'] != 16 or design['window_counts'][group] != len(source_plan['ranked_frame_starts'])
            or design['raw_paths'].get(sid) != source_plan['source']['video']
            or json.loads(below(subject_root,'source.json').read_text()) != source_plan):
        raise ValueError('2210 preprocessing code, roster, raw source, offset or original window draw differs')
    starts = {f'w{n:06d}':n for n in source_plan['ranked_frame_starts']}
    result = {}
    with index.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            clip = row['clip']
            if (clip not in starts or row['subject'] != sid or row['source'] != sid or row['split'] != group
                    or row['protocol'] != 'blockmean4' or row['dataset'] != 'disfa' or (sid,clip) in result):
                raise ValueError('unexpected legacy manifest window')
            folder = below(prepared,'clips',sid,clip)
            check_window(folder,row,sid,source_plan,starts[clip])
            result[sid,clip] = folder
    return result


def legacy_windows(previous_run, group, sid, roster, source_plan):
    """Return validated legacy strict successes only. Every other planned window is newly prepared."""
    if group not in ('train','dev') or previous_run is None:
        return {}
    if not re.fullmatch(r'SN\d{3}',sid) or sid not in roster[group]:
        raise ValueError('subject not in the active frozen split')
    try:
        return _validated(Path(previous_run).resolve(),group,sid,roster,source_plan)
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile, csv.Error) as exc:
        print(f'{group}/{sid}: old cache unavailable for reuse ({exc}); preparing from raw video.',flush=True)
        return {}
