import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
from PIL import Image

from relief.data.video_data import load_samples,read_sample
from relief.evaluation.experiment import digest
from relief.datasets.disfa import balance_run
from relief.study.stage3_data import (VERSION, dfew_rows, official_ids, projected_ids,
                                       stage3_clips, stage3_shape, vfhq_rows, write_csv, prepare)


class Stage3DataTest(unittest.TestCase):
    def test_id_only_and_heldout_pixels_not_accessed(self):
        with TemporaryDirectory() as t:
            p=Path(t)
            labels=p/'EmoLabel_DataSplit'
            labels.mkdir()
            train=labels/'train_set_1.csv'
            # Non-numeric, absent and shuffled labels cannot affect the split.
            train.write_text('video_name,label\n1,SECRET\n2,6\n3,7\n4,error\n')
            (labels/'test_set_1.csv').write_text('video_name\n5\n')
            src=p/'Clip/clip_224x224'
            for i in range(1,5):
                folder=src/f'{i:05d}'
                folder.mkdir(parents=True)
                side=224 if i%2 else 256
                for frame in range(2):
                    Image.new('RGB',(side,side),(50,40,30)).save(folder/f'{frame}.png')
            # The official held-out video need not be present at all.
            rows,design=dfew_rows(p,1,p/'cache',42,.25)
            self.assertEqual(len(rows),4)
            self.assertEqual(design['official_test'],1)
            self.assertEqual(sum(r['split']=='dev' for r in rows),1)
            self.assertTrue(all('label' not in r and r['clip_id']!='00005' for r in rows))
            train.write_text('video_name\n4\n3\n1\n2\n')
            self.assertEqual(dfew_rows(p,1,p/'cache',42,.25),(rows,design))
            (labels/'test_set_1.csv').write_text('video_name\n4\n')
            with self.assertRaisesRegex(ValueError,'overlap'):
                official_ids(labels,1)

    def test_prepare_and_replay_three_domains_with_sealed_test(self):
        with TemporaryDirectory() as t:
            root=Path(t)
            old=root/'2259'; full=root/'1129'
            for folder in (old,full):
                folder.mkdir()
            roster=json.loads(Path(balance_run.__file__).with_name('stage2_split.json').read_text())
            active={k:roster[k] for k in ('train','dev','calibration')}
            (old/'split.json').write_text(json.dumps(roster))
            (old/'design.json').write_text(json.dumps(dict(subject_split=digest(old/'split.json'),base_sha256='base')))
            (old/'selected.json').write_text('{}')
            (full/'design.json').write_text(json.dumps(dict(roster=active,previous=str(old),
                previous_design=digest(old/'design.json'),previous_selection=digest(old/'selected.json'),
                base_sha256='base',scale_floor_0_5=5*balance_run.FLOOR)))
            (full/'reader_lock.json').write_text(json.dumps(dict(design=digest(full/'design.json'),weights={})))
            events={}
            for split,src in [('train',full),('dev',old)]:
                for sid in active[split]:
                    folder=src/'data'/split/sid
                    prepared=folder/'prepared'
                    rel=Path('clips')/sid/'w000001'
                    window=prepared/rel
                    window.mkdir(parents=True)
                    np.save(window/'au.npy',np.zeros((16,8),np.float32))
                    np.save(window/'lr.npy',np.zeros((16,3,4,4),np.float32))
                    np.save(window/'hr_u8.npy',np.zeros((16,3,16,16),np.uint8))
                    write_csv(prepared/'manifest.csv',[dict(dataset='disfa',source=sid,subject=sid,clip='w000001',
                        protocol='blockmean4',split=split,lr=str(rel/'lr.npy'),hr=str(rel/'hr_u8.npy'),
                        au=str(rel/'au.npy'),reference_window='1',landmarks='')])
                    (folder/'source.json').write_text(json.dumps(dict(all_starts=[1],ranked_frame_starts=[1])))
                    if split=='train':
                        (folder/'alignment_outcomes.json').write_text('{"excluded_windows":[]}')
                        events[sid]=dict(planned=1,full=dict(windows=1))
            (full/'training_events.json').write_text(json.dumps(events))
            vf=root/'vf.csv'; vr=[]
            for i,split in enumerate(('train','dev','test')):
                folder=root/f'vf{i}'
                if split!='test':
                    folder.mkdir()
                    np.save(folder/'lr.npy',np.zeros((2,3,16,16),np.float32))
                    np.save(folder/'hr.npy',np.zeros((2,3,64,64),np.float32))
                vr.append(dict(dataset='vfhq-custom',source=f'v{i}',source_video=f'v{i}',split=split,
                            protocol='blind4',clip=f'Clip+v{i}+P0+C0+F0-1',lr=str(folder/'lr.npy'),
                            hr=str(folder/'hr.npy')))
            write_csv(vf,vr)
            df=root/'DFEW'
            splits=df/'EmoLabel_DataSplit'
            splits.mkdir(parents=True)
            (splits/'train_set_1.csv').write_text('video_name\n1\n2\n')
            (splits/'test_set_1.csv').write_text('video_name\n3\n')
            for i in (1,2):
                folder=df/'Clip/clip_224x224'/f'{i:05d}'; folder.mkdir(parents=True)
                for f in (0,1):
                    Image.new('RGB',(256,256)).save(folder/f'{f}.jpg')
            with redirect_stdout(StringIO()):
                for _ in range(2):
                    prepare(root,1,root/'dest',baseline=full,vfhq=vf,dfew=df)
            paths,clips=stage3_clips(root/'dest',1)
            self.assertEqual({c.group for c in clips if c.domain=='disfa'},set(roster['train']+roster['dev']))
            self.assertEqual(len(clips),16)
            self.assertNotIn('label',paths['dfew'].read_text().splitlines()[0])
            for c in clips:
                low,high=c.pair(0,2)
                self.assertEqual(low.shape[-2:],stage3_shape(c))
                self.assertEqual(high.shape[-2:],tuple(n*4 for n in stage3_shape(c)))

    def test_invalid_ids_fail(self):
        for s in ('video_name,label\n1,1\n00001,7\n',
                  'video_name\n0\n','video_name\n../2\n'):
            with self.assertRaises(ValueError):
                projected_ids(s.encode())

    def test_compact_hr_pair_and_load_training_bundle(self):
        with TemporaryDirectory() as t:
            root=Path(t)
            dest=root/'fold_1'
            dest.mkdir()
            dr,vr,dfew=[],[],[]
            for i, split in enumerate(('train','dev','test')):
                low=np.full((2,3,4,4),i/255,dtype=np.float32)
                high=np.full((2,3,16,16),i,dtype=np.uint8)
                folder=root/str(i)
                folder.mkdir()
                np.save(folder/'lr.npy',low); np.save(folder/'hr_u8.npy',high)
                vr.append(dict(dataset='vfhq-custom',source=f's{i}',source_video=f'vid{i}',protocol='blind4',
                               clip=f'Clip+vid{i}+P0+C0+F0-1',split=split,lr=str(folder/'lr.npy'),
                               hr=str(folder/'hr_u8.npy')))
                if split=='test':
                    # This path cannot be read, yet the original source-split metadata is valid.
                    vr[-1]['hr']=str(root/'heldout_file_missing.npy')
                    continue
                dr.append(dict(dataset='disfa',source=f'SN00{i}',subject=f'SN00{i}',clip='w1',protocol='blockmean4',
                               split=split,lr=str(folder/'lr.npy'),hr=str(folder/'hr_u8.npy'),lr_height=4,lr_width=4))
                dfew.append(dict(clip_id=f'{i+1:05d}',frames_dir=str(folder),n_frames=2,fold=1,split=split,
                                 lr_height=56,lr_width=56))
            write_csv(dest/'disfa.csv',dr)
            write_csv(dest/'dfew.csv',dfew)
            write_csv(root/'vfhq.csv',vr)
            write_csv(dest/'vfhq.csv',vfhq_rows(root/'vfhq.csv'))
            ds=('disfa','dfew','vfhq')
            (dest/'data.json').write_text(json.dumps(dict(version=VERSION,fold=1,
                       files={d:digest(dest/f'{d}.csv') for d in ds})))
            paths, clips=stage3_clips(root,1)
            self.assertEqual(len(clips),6)
            shapes={c.domain:stage3_shape(c) for c in clips}
            self.assertEqual(shapes,{'disfa':(4,4),'dfew':(56,56),'vfhq':(4,4)})
            dev=next(c for c in clips if c.domain=='disfa' and c.split=='dev')
            low,high=dev.pair(0,2)
            self.assertTrue(np.allclose(high,1/255))
            self.assertEqual(high.dtype,np.float32)
            low2,high2,_=read_sample(load_samples(paths['disfa'])[1],True)
            self.assertTrue(np.array_equal(low2,low) and np.array_equal(high2,high))
            with (dest/'dfew.csv').open('a') as f:
                f.write('\n')
            with self.assertRaisesRegex(ValueError,'changed'):
                stage3_clips(root,1)


if __name__=='__main__':
    unittest.main()
