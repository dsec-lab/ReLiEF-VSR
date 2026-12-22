"""Prepare train/dev-only PhaseProposer rosters from the original source splits."""
import argparse
import csv
from collections import Counter
from hashlib import sha256
from io import StringIO
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from relief import project_root
from relief.data.video_data import array_frames, csv_rows, load_samples, read_sample
from relief.datasets.dfew.prepare_dfew import (
    archive_tables, check_source_frame, clip_folder, frame_source, index_source, split_key,
)
from relief.datasets.disfa.balance_run import baseline_metadata, cohort_rows
from relief.datasets.disfa.stage2_cache import below
from relief.datasets.vfhq.vfhq_pixel_run import split_rows
from relief.evaluation.experiment import digest
from relief.study.data import Clip


DFEW_FIELDS = ('clip_id', 'frames_dir', 'n_frames', 'fold', 'split', 'lr_height', 'lr_width')
VERSION = '20261208_1543'


def projected_ids(data):
    """Project only video_name. Other CSV fields have no meaning in restoration."""
    reader = csv.reader(StringIO(data.decode('utf-8-sig'), newline=''))
    names = next(reader, [])
    if names.count('video_name') != 1:
        raise ValueError('official split requires one video_name column')
    i = names.index('video_name')
    ids = set()
    for row in reader:
        if i >= len(row) or not re.fullmatch(r'[0-9]{1,5}', row[i]) or int(row[i]) == 0:
            raise ValueError(f'invalid official video_name on line {reader.line_num}')
        clip = row[i].zfill(5)
        if clip in ids:
            raise ValueError(f'duplicate official DFEW clip {clip}')
        ids.add(clip)
    if not ids:
        raise ValueError('empty official split')
    return ids


def official_ids(root, fold):
    """Read official roster metadata, including held-out IDs for overlap checking only."""
    wanted = {(fold, 'train'), (fold, 'test')}
    tables = {}

    def add(path, data):
        k = split_key(path)
        current = projected_ids(data)
        if k in tables and current != tables[k]:
            raise ValueError(f'conflicting official DFEW ID tables for {k}')
        tables[k] = current

    for path in sorted(root.rglob('*')) if root.is_dir() else [root]:
        rel = path.relative_to(root if root.is_dir() else root.parent)
        if not path.is_file() or any(s.startswith('.') or s == '__MACOSX' for s in rel.parts):
            continue
        if path.suffix.lower() == '.csv' and split_key(rel) in wanted:
            add(rel, path.read_bytes())
        elif path.suffix.lower() == '.zip':
            with ZipFile(path) as z:
                for name, data in archive_tables(z, rel.with_suffix(''), wanted):
                    add(name, data)
    if tables.keys() != wanted:
        raise ValueError(f'missing official fold {fold} ID tables under {root}')
    train, test = tables[fold, 'train'], tables[fold, 'test']
    if train & test:
        raise ValueError('overlap between official train and test ID rosters')
    return train, test


def dfew_rows(root, fold, cache, seed, fraction, frames_root=None, splits_root=None):
    split_dir = splits_root or root / 'EmoLabel_DataSplit'
    if not splits_root and not split_dir.exists():
        split_dir = split_dir.with_suffix('.zip')
    train, test = official_ids(split_dir, fold)
    if len(train) < 2 or not 0 < fraction < 1:
        raise ValueError('need at least two official train IDs and a dev fraction in (0,1)')
    order = sorted(train, key=lambda c: (sha256(f'{seed}:{fold}:{c}'.encode()).digest(), c))
    ndev = min(len(order)-1, max(1, round(len(order)*fraction)))
    dev = set(order[:ndev])
    source = frame_source(root, frames_root)
    folders, archives = index_source(source, train)
    missing = sorted(train - folders.keys() - archives.keys())
    if missing:
        raise ValueError(f'{len(missing)} missing official DFEW train/dev videos, e.g. {missing[:5]}')
    rows, handles = [], {}
    try:
        for clip in sorted(train):
            folder, frames = clip_folder(clip, folders.get(clip), archives.get(clip, ()), cache, handles)
            # Check frame IDs/count above, check dimensions at the endpoints here.
            # load_pair validates all other frames on access before any model sees them.
            for image in (frames[0], frames[-1]):
                with Image.open(image) as im:
                    check_source_frame(im, image)
            rows.append(dict(clip_id=clip, frames_dir=str(folder.resolve()), n_frames=len(frames),
                             fold=fold, split='dev' if clip in dev else 'train', lr_height=56, lr_width=56))
    finally:
        for z in handles.values():
            z.close()
    return rows, dict(official_train=len(train), official_test=len(test),
                      official_train_ids_sha256=sha256('\n'.join(sorted(train)).encode()).hexdigest(),
                      official_test_ids_sha256=sha256('\n'.join(sorted(test)).encode()).hexdigest(),
                      seed=seed, dev_fraction=fraction, dev_ids=len(dev),
                      reference='224 RGB8; native aligned 256 bicubic full-frame to 224; mean4 then round LR to RGB8')


def disfa_rows(baseline, original):
    active, _, _ = baseline_metadata(baseline, original)
    events = json.loads((baseline / 'training_events.json').read_text())
    rows, sources = [], {}
    for group, src in [('train', baseline), ('dev', original)]:
        data, sources[group] = cohort_rows(src, group, active, events if group == 'train' else None)
        for item in data:
            lr = array_frames(item['lr'])
            if array_frames(item['hr'], allow_uint8=True).shape != (*lr.shape[:2], 4*lr.shape[2], 4*lr.shape[3]):
                raise ValueError(f"{item['clip']}: invalid reference geometry")
            # The Stage 2 manifest stores landmark archives relative to its subject's prepared dir.
            prepared = src / 'data' / group / item['subject'] / 'prepared'
            fields = ('dataset','subject','source','clip','split','protocol','reference_window','lr','hr','au')
            row = {k: str(item[k]) for k in fields}
            row['landmarks'] = ''
            if item.get('landmarks'):
                track = below(prepared, 'clips', item['subject'], item['clip'], 'landmarks.npz')
                if prepared / item['landmarks'] != track or not track.is_file():
                    raise ValueError(f"{item['subject']}/{item['clip']}: invalid frozen landmark path")
                row['landmarks'] = str(track)
            rows.append(dict(row, lr_height=lr.shape[2], lr_width=lr.shape[3]))
    return rows, sources


def vfhq_rows(path):
    # split_rows checks that train/dev/test GROUP identifiers and source videos are disjoint
    # using manifest metadata. Only train/dev paths are subsequently opened.
    split = split_rows(path)
    rows = []
    for group in ('train','dev'):
        for s in split[group]:
            lr, _, _ = read_sample(s, need_hr=True, length=1)
            rows.append(dict(dataset=s.dataset, source=s.group, source_video=s.source_row['source_video'],
                             split=group, protocol=s.protocol, clip=s.clip, lr=str(s.lr), hr=str(s.hr),
                             frame_ids=json.dumps(s.frame_ids), lr_height=lr.shape[-2], lr_width=lr.shape[-1]))
    return rows


def write_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stage3_shape(clip):
    fields = clip.row if clip.domain == 'dfew' else clip.row.source_row
    h, w = (int(fields[k]) for k in ('lr_height','lr_width'))
    if min(h,w) <= 0:
        raise ValueError('invalid LR shape')
    return h, w


def stage3_clips(manifest_dir, fold):
    dest = Path(manifest_dir) / f'fold_{fold}'
    meta = json.loads((dest / 'data.json').read_text())
    paths = {d: dest / f'{d}.csv' for d in ('disfa','vfhq','dfew')}
    if (meta['fold'] != fold or meta['version'] != VERSION
            or meta['files'] != {d: digest(p) for d,p in paths.items()}):
        raise ValueError(f'{dest}: frozen restoration manifests changed')
    result = []
    for d, path in paths.items():
        if d == 'dfew':
            rows = csv_rows(path)
            if not rows or set(rows[0]) != set(DFEW_FIELDS):
                raise ValueError('DFEW restoration requires the ID/frames-only schema')
            if any(int(r['fold']) != fold or not re.fullmatch(r'[0-9]{5}',r['clip_id'])
                   or int(r['n_frames']) < 2 or not Path(r['frames_dir']).is_absolute() for r in rows):
                raise ValueError('invalid DFEW restoration clip')
            if len({r['clip_id'] for r in rows}) != len(rows) or len({r['frames_dir'] for r in rows}) != len(rows):
                raise ValueError('duplicate DFEW ID or pixel directory')
            part = [Clip(d,r['clip_id'],r['clip_id'],r['split'],'mean4-rgb8',r) for r in rows]
        else:
            part = [Clip(d,s.group,s.clip,s.split,s.protocol,s) for s in load_samples(path)]
        if {clip.split for clip in part} != {'train','dev'}:
            raise ValueError(f'{d}: expected training and development only')
        for clip in part:
            stage3_shape(clip)
        result.extend(part)
    return paths, result


def prepare(project, fold, out, seed=42, dev_fraction=.1, baseline=None, original=None,
            vfhq=None, dfew=None, frames_root=None, splits_root=None):
    if fold not in range(1,6) or not math.isfinite(dev_fraction) or not 0 < dev_fraction < 1:
        raise ValueError('invalid fold or dev fraction')
    out = Path(out).resolve()
    out.mkdir(exist_ok=True,parents=True)
    baseline = (baseline or project / 'runs/disfa_repair_20261208_1129').resolve()
    original = (original or Path(json.loads((baseline/'design.json').read_text())['previous'])).resolve()
    vfhq = (vfhq or project/'runs/vfhq_blind4_source_holdout/split/manifest.csv').resolve()
    dfew = (dfew or project/'data/DFEW').resolve()
    # Fresh generation verifies inputs on an explicit prepare rerun. profile/train only load the committed files.
    with TemporaryDirectory(dir=out) as temp:
        tmp = Path(temp) / f'fold_{fold}'
        tmp.mkdir()
        dr, disfa_source = disfa_rows(baseline,original)
        vr = vfhq_rows(vfhq)
        fr, dfew_source = dfew_rows(dfew,fold,out/'frames',seed,dev_fraction,frames_root,splits_root)
        parts = dict(disfa=dr,vfhq=vr,dfew=fr)
        for d, rows in parts.items():
            write_csv(tmp/f'{d}.csv',rows)
        data = dict(version=VERSION,fold=fold,files={d:digest(tmp/f'{d}.csv') for d in parts},
                    dfew=dfew_source, disfa=disfa_source,vfhq_source_manifest_sha256=digest(vfhq),
                    counts={d:dict(Counter(r['split'] for r in rows)) for d,rows in parts.items()})
        (tmp/'data.json').write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
        stage3_clips(tmp.parent,fold)
        dest = out/tmp.name
        if dest.exists():
            if (dest/'data.json').read_bytes() != (tmp/'data.json').read_bytes():
                raise ValueError(f'{dest}: frozen manifests differ; use a separate output directory')
            stage3_clips(out,fold)
        else:
            os.rename(tmp,dest)
    print(f"{dest}: train/dev windows {data['counts']}",flush=True)
    return dest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, default=project_root())
    p.add_argument('--fold',type=int,choices=range(1,6),default=1)
    p.add_argument('--out',type=Path, help='manifest root containing fold_N/')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--dev-fraction',type=float,default=.1)
    for name in ('baseline','original','vfhq','dfew','frames-root','splits-root'):
        p.add_argument('--'+name,type=Path)
    args=p.parse_args()
    args.project=args.project.resolve()
    args.out=args.out or args.project/f'runs/stage3_manifests_{VERSION}'
    prepare(**vars(args))


if __name__ == '__main__':
    main()
