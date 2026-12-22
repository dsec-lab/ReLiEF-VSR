"""Exercise the repair entry point on generated 20 fps AVI, with synthetic landmarks and no test files."""
import csv
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

from relief.core.basicvsr_backbone import build_basicvsr
from relief.core.temporal_au import make_reader
from relief.data.clips import AUS
from relief.datasets.disfa import repair
from relief.datasets.disfa.prepare_disfa_train import prepare_dataset
from relief.datasets.disfa.stage2_data import source_record
from relief.evaluation.experiment import digest
from relief.study.fit import json_write
from tests.test_alignment import landmark_template


def setup(root):
    roster=repair.read(Path(repair.__file__).with_name('stage2_split.json'))
    previous=root/'runs/disfa_stage2_20261207_2259'
    json_write(previous/'split.json',roster)
    base=root/'base.pt'
    torch.save({'params':build_basicvsr(4,1).state_dict()},base)
    data=root/'DISFA'
    videos=data/'Video_LeftCamera'
    labels=data/'ActionUnit_Labels'
    videos.mkdir(parents=True)
    src=root/'fixture.avi'
    w=cv2.VideoWriter(str(src),cv2.VideoWriter_fourcc(*'MJPG'),20.,(544,544))
    assert w.isOpened()
    for i in range(32):
        w.write(np.full((544,544,3),40+i*2,np.uint8))
    w.release()
    pts=landmark_template()
    def detector(im):
        return [(pts+(16 if im.shape[0]==136 else 0)-1.5)/4]
    api=SimpleNamespace(LandmarksType=SimpleNamespace(TWO_D='2d'),
                        FaceAlignment=lambda *args,**kwargs: SimpleNamespace(get_landmarks_from_image=detector))
    raw={}
    template=None
    for split in ('train','dev','calibration'):
        for sid in roster[split]:
            video=videos/f'LeftVideo{sid}_comp.avi'
            os.link(src,video)
            raw[sid]=str(video)
            ann=labels/sid
            ann.mkdir(parents=True)
            for au in AUS:
                (ann/f'{sid}_au{au}.txt').write_text(''.join(f'{i},{(i+au)%6}\n' for i in range(1,33)))
            old=previous/'data'/split/sid
            spec=dict(subject=sid,clip='w000001',split=split,first=1,video=video,annotations=ann,
                      video_zero_annotation_id=1,reference_window='1')
            json_write(old/'source.json',dict(source=source_record(video,ann,sid),zero=1,ranked_frame_starts=[1]))
            if template is None:
                prepare_dataset([spec],old/'prepared',detector,'FAN-2D/SFD',log_alignment_exclusions=True,
                                stage2_geometry=True)
                template=old/'prepared'
                first_sid=sid
            else:
                origin=template/'clips'/first_sid/'w000001'
                dest=old/'prepared'/'clips'/sid/'w000001'
                dest.mkdir(parents=True)
                for key in ('lr','hr','au'):
                    os.link(origin/(key+'.npy'),dest/(key+'.npy'))
                # Optional final-track file belongs to its subject; this fixture uses no regional masks.
                f=repair.read(origin/'frames.json'); f['subject']=sid; json_write(dest/'frames.json',f)
                f=repair.read(origin/'alignment.json'); f.update(video=str(video),mask_track_complete=False)
                json_write(dest/'alignment.json',f)
                with (template/'manifest.csv').open() as f:
                    row=next(csv.DictReader(f))
                row.update(source=sid,subject=sid,split=split,landmarks='')
                for k in ('lr','hr','au'):
                    row[k]=f'clips/{sid}/w000001/{k}.npy'
                with (old/'prepared/manifest.csv').open('w') as f:
                    writer=csv.DictWriter(f,fieldnames=list(row)); writer.writeheader(); writer.writerow(row)
    json_write(previous/'design.json',dict(epochs=1,rate=.0001,encoder='random',base_sha256=digest(base),
         subject_split=digest(previous/'split.json'),source_sha256=repair.ORIGINAL_PREP,raw_paths=raw))
    hashes={}
    for kind in repair.KINDS:
        path=previous/'candidates'/kind/'temporal_diff'/'best.pt'
        path.parent.mkdir(parents=True)
        torch.save(dict(model=make_reader(kind,'temporal_diff').state_dict(),meta=dict(stage=kind,
                   architecture='temporal_diff',subjects=roster['train'])),path)
        hashes[kind+'/temporal_diff']=digest(path)
    json_write(previous/'selected.json',dict(design=digest(previous/'design.json'),weights=hashes,
                                            winners={k:'temporal_diff' for k in repair.KINDS}))
    return SimpleNamespace(previous=previous,out=root/'new',stage='all',base=base,labels_root=labels,
                           device=torch.device('cpu')),api


def main():
    torch.set_num_threads(1)
    torch.manual_seed(70)
    with tempfile.TemporaryDirectory() as folder:
        a,api=setup(Path(folder).resolve())
        with patch.dict(sys.modules,{'face_alignment':api}):
            repair.run(a)
        rows=list(csv.DictReader((a.out/'intervals.csv').open()))
        assert len(rows)==63 and {r['split'] for r in rows}=={'dev','calibration_fit','calibration_loo'}
        assert '2259_joint_scaled' in {r['method'] for r in rows}
        events=repair.read(a.out/'training_events.json')
        assert all(p['previous']['windows']==1 and p['full']['windows']==2 for p in events.values())
        assert len(list((a.out/'data/train').rglob('hr_u8.npy')))==9
        assert not (a.previous/'data/test').exists() and not (a.out/'data/test').exists()
        assert (a.out/'report.md').is_file() and (a.out/'supported_pairs.csv').is_file()
        q=repair.read(a.out/'quantiles.json')
        assert '2259_joint_scaled/h1' in q and q['joint_scaled/h1']['q']<=20+1e-5
        assert '九人校准得到的倍数' in (a.out/'report.md').read_text()
        print('PASS generated AVI: full train draw, two real fits and checkpoint loads, 2259 controls, 63 comparison rows; no test payload.')


if __name__=='__main__':
    main()
