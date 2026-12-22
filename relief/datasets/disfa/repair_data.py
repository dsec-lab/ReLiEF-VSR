"""Reuse the audited 2259 train/dev/calibration preparation and extend only the training draw."""
from pathlib import Path
import csv
import json
import numpy as np

from relief.data.clips import AUS, manifest, one_per_subject
from relief.datasets.disfa.prepare_disfa_train import prepare_dataset
from relief.datasets.disfa.run_disfa_study import available_windows
from relief.datasets.disfa.stage2_cache import check_window, below
from relief.datasets.disfa.stage2_data import audit_annotations, source_record
from relief.study.fit import checked_metadata


def allowed_rows(previous, split, person, roster):
    if split not in ('train','dev','calibration') or person not in roster[split]:
        raise ValueError('outside the repair cohort')
    root=below(previous,'data',split,person)
    plan=json.loads(below(root,'source.json').read_text())
    folder=below(root,'prepared')
    index=below(folder,'manifest.csv')
    picks={f'w{i:06d}':i for i in plan['ranked_frame_starts']}
    with index.open(newline='',encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            clip=row['clip']
            if (row['subject']!=person or row['source']!=person or row['split']!=split or
                clip not in picks or row['dataset']!='disfa' or row['protocol']!='blockmean4'):
                raise ValueError('invalid 2259 subject, split or clip')
            check_window(below(folder,'clips',person,clip),row,person,plan,picks[clip])
    rows=manifest(index)
    reference=one_per_subject(rows)[0]['clip']
    if reference != next(k for k in picks if k in {r['clip'] for r in rows}):
        raise ValueError('prespecified reference changed')
    return rows,plan


def transitions(rows):
    counts=dict(windows=len(rows),rises=0,falls=0,static=0)
    for row in rows:
        y=np.load(row['au'],allow_pickle=False)
        if y.shape!=(16,8) or not np.isfinite(y).all():
            raise ValueError('invalid transition labels')
        dif=np.diff(y[:,AUS.index(12)])
        for name,mask in [('rises',dif>0),('falls',dif<0),('static',dif==0)]:
            counts[name]+=int(mask.sum())
    return counts


def full_training(previous,out,roster,sources,device):
    labels,videos=sources
    all_rows=[]
    event_report={}
    detector=None
    for sid in roster['train']:
        old,old_plan=allowed_rows(previous,'train',sid,roster)
        video, annotations=videos[sid],labels[sid]
        source=source_record(video,annotations,sid)
        starts,zero=available_windows(video,annotations,sid,None)
        if source!=old_plan['source'] or zero!=old_plan['zero']:
            raise ValueError(f'{sid}: raw sources differ from the 2259 run')
        if not set(old_plan['ranked_frame_starts'])<=set(starts) or np.any(np.diff(starts)<16):
            raise ValueError('overlapping windows or changed frame IDs')
        folder=out/'data'/'train'/sid
        checked_metadata(folder/'source.json',dict(source=source,zero=zero,all_starts=starts))
        dest=folder/'prepared'
        if not dest.exists():
            cached={(sid,r['clip']):r['hr'].parent for r in old}
            plan=[dict(subject=sid,clip=f'w{i:06d}',first=i,video=video,annotations=annotations,
                       split='train',video_zero_annotation_id=zero,reference_window=str(int(j==0)))
                  for j,i in enumerate(starts)]
            if len(cached)<len(plan) and detector is None:
                import face_alignment
                detector=face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D,
                                      face_detector='sfd',device=str(device),flip_input=False)
            prepare_dataset(plan,dest,detector.get_landmarks_from_image if detector else None,
                            'FAN-2D/SFD',log_alignment_exclusions=True,stage2_geometry=True,
                            cached_clips=cached,compact_hr=True,failure_report=folder/'alignment_outcomes.json')
        rows=manifest(dest/'manifest.csv')
        if any(r['subject']!=sid or r['split']!='train' for r in rows):
            raise ValueError('wrong subject or split in full training manifest')
        clips={r['clip'] for r in rows}
        failed=json.loads((folder/'alignment_outcomes.json').read_text())['excluded_windows']
        rejected={r['clip'] for r in failed}
        if clips & rejected or clips|rejected != {f'w{i:06d}' for i in starts}:
            raise ValueError('full training draw is incomplete')
        routes=audit_annotations(rows,source,annotations,sid,zero)
        event_report[sid]=dict(previous=transitions(old),full=transitions(rows),planned=len(starts),
                               excluded=len(rejected),routes=routes)
        checked_metadata(folder/'counts.json',event_report[sid])
        all_rows.extend(rows)
    return all_rows,event_report


def fixed_eval_rows(previous,split,roster,sources):
    if split not in ('dev','calibration'):
        raise ValueError('only development and calibration are available')
    labels,videos=sources
    result=[]
    for sid in roster[split]:
        rows,plan=allowed_rows(previous,split,sid,roster)
        source=source_record(videos[sid],labels[sid],sid)
        if source!=plan['source']:
            raise ValueError(f'{sid}: source digest mismatch')
        audit_annotations(rows,source,labels[sid],sid,plan['zero'])
        result.extend(rows)
    return result
