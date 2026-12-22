"""Prospective name-only split, with delayed raw data access for each subject set."""
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from relief.data.clips import AUS, manifest, one_per_subject
from relief.datasets.disfa.prepare_disfa_train import WINDOW, prepare_dataset
from relief.datasets.disfa.run_disfa_study import available_windows, discover
from relief.evaluation.experiment import digest
from relief.study.fit import checked_metadata

COUNTS = dict(train=9, dev=3, calibration=9, test=6)
WINDOWS = dict(train=48, dev=24, calibration=24, test=24)


def freeze_ids(subjects):
    if len(set(subjects)) != 27 or len(subjects) != 27:
        raise ValueError('require the actual 27 distinct DISFA identities')
    ids = sorted(subjects, key=lambda s: hashlib.sha256(('relief-disfa-stage2-v1/'+s).encode()).hexdigest())
    splits, offset = {}, 0
    for group, count in COUNTS.items():
        splits[group] = sorted(ids[offset:offset+count])
        offset += count
    return splits


def find_release(project, explicit):
    if explicit:
        return discover(explicit)
    # Existing numeric run records raw paths even if the release has a nonstandard wrapper.
    plan = project/'runs/disfa_blockmean4/plan.csv'
    choices = [project/'data/disfa_left_au', project/'data/DISFA']
    if plan.is_file():
        with plan.open(encoding='utf-8-sig') as stream:
            row = next(csv.DictReader(stream), None)
        if row and row.get('annotations'):
            choices.insert(0, (plan.parent/row['annotations']).resolve().parent.parent)
    for root in choices:
        if root.is_dir():
            return discover(root)
    return discover(project/'data')


def source_record(video, label_dir, sid):
    return {'video':str(video.resolve()), 'video_sha256':digest(video),
            'labels':{str(au):digest(label_dir/f'{sid}_au{au}.txt') for au in AUS}}


def verify_alignment(row, source, zero):
    root = row['hr'].parent
    a = json.loads((root/'alignment.json').read_text())
    f = json.loads((root/'frames.json').read_text())
    ids = f['frame_ids']
    if (f['subject'] != row['subject'] or tuple(f['au_order']) != AUS or len(ids) != WINDOW
        or row['clip'] != f'w{ids[0]:06d}' or ids != list(range(ids[0],ids[0]+WINDOW)) or ids != a['frame_ids']
        or a['decoded_indices'] != [i-zero for i in ids] or a['video_zero_annotation_id'] != zero
        or str(Path(a['video']).resolve()) != source['video'] or f['fps'] != 20 or abs(a['fps']-20) > .01):
        raise ValueError(f'frame-to-label alignment audit failed in {root}')
    return ids


def audit_annotations(rows, source, label_dir, sid, zero):
    # Compare every prepared value with the raw table by annotation frame ID.
    tables = []
    for au in AUS:
        with (label_dir/f'{sid}_au{au}.txt').open(encoding='utf-8-sig') as stream:
            tables.append({int(k):int(v) for k,v in csv.reader(line for line in stream if line.strip())})
    routes = {'legacy': 0, 'contour_only': 0, 'refit': 0}
    for row in rows:
        ids = verify_alignment(row,source,zero)
        expected = np.array([[t[i] for t in tables] for i in ids], dtype=np.float32)
        if not np.array_equal(expected, np.load(row['au'], allow_pickle=False)):
            raise ValueError(f'{sid}/{row["clip"]}: prepared AU values differ from raw annotation IDs')
        details = json.loads((row['hr'].parent/'alignment.json').read_text())
        route = details.get('stage2_geometry', {}).get('route', 'legacy')
        if route not in routes:
            raise ValueError(f'{sid}/{row["clip"]}: unknown alignment route {route}')
        routes[route] += 1
    return routes


def prepare_split(group, roster, sources, out, device, *, only_subject=None, previous_run=None):
    if only_subject is not None and (group != 'train' or only_subject not in roster['train']):
        raise ValueError('single-subject preflight is restricted to a frozen training identity')
    if previous_run is not None and group not in ('train', 'dev'):
        raise ValueError('only train and dev may import strict-pass image windows')
    if group == 'calibration' and not (out/'selected.json').is_file():
        raise ValueError('lock both selected readers before opening calibration')
    if group == 'test' and not (out/'freeze.json').is_file():
        raise ValueError('freeze both readers and calibration before opening test')
    label_dirs, videos = sources
    detector = None
    all_rows = []
    for sid in ([only_subject] if only_subject is not None else roster[group]):
        root = out/'data'/group/sid
        dest = root/'prepared'
        root.mkdir(parents=True, exist_ok=True)
        source = source_record(videos[sid], label_dirs[sid], sid)
        starts, zero = available_windows(videos[sid], label_dirs[sid], sid, None)
        picks = random.Random('stage2-windows-v1/'+sid).sample(starts, WINDOWS[group])
        plan = [dict(subject=sid, split=group, clip=f'w{i:06d}', first=i, video=videos[sid],
                     annotations=label_dirs[sid], video_zero_annotation_id=zero,
                     reference_window=str(int(j==0))) for j,i in enumerate(picks)]
        source_plan = dict(source=source, zero=zero, ranked_frame_starts=picks)
        checked_metadata(root/'source.json', source_plan)
        if not dest.exists():
            cached = {}
            if previous_run is not None:
                from relief.datasets.disfa.stage2_cache import legacy_windows
                cached = legacy_windows(previous_run, group, sid, roster, source_plan)
            if detector is None and len(cached) < len(plan):
                import face_alignment
                detector = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D,
                          face_detector='sfd', device=str(device), flip_input=False)
            print(f'{group}/{sid}: {len(plan)} planned, {len(cached)} strict-pass windows to reuse, '
                  f'{len(plan)-len(cached)} windows to align', flush=True)
            prepare_dataset(plan, dest, detector.get_landmarks_from_image if detector is not None else None,
                            'FAN-2D/SFD', log_alignment_exclusions=True, stage2_geometry=True,
                            cached_clips=cached, failure_report=root/'alignment_outcomes.json')
        rows = manifest(dest/'manifest.csv')
        if any(r['subject'] != sid or r['split'] != group or r['protocol']!='blockmean4' for r in rows):
            raise ValueError('subject, split or input protocol changed')
        aligned = {r['clip'] for r in rows}
        if not aligned <= {r['clip'] for r in plan}:
            raise ValueError('unexpected cached window')
        first_aligned = next(r['clip'] for r in plan if r['clip'] in aligned)
        if one_per_subject(rows)[0]['clip'] != first_aligned:
            raise ValueError('reference window must be the first trackable window in the original draw')
        routes = audit_annotations(rows,source,label_dirs[sid],sid,zero)
        all_rows.extend(rows)
        checked_metadata(root/'alignment_audit.json', dict(subject=sid, split=group, zero=zero,
            windows_planned=len(plan), windows_aligned=len(rows), windows_excluded=len(plan)-len(rows),
            geometry_routes=routes,
            checked_frame_ids=WINDOW*len(rows),
            checked_au_values=WINDOW*len(rows)*len(AUS), reference=first_aligned,
            mapping='8 complete consecutive raw tables agree with source frame count and prepared decoded indices'))
        print(f'{group}/{sid}: prepared {len(rows)}/{len(plan)}, routes={routes}, reference={first_aligned}', flush=True)
    return all_rows
