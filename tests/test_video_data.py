"""Small independent data layouts for the BasicVSR input contract."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from relief.data.video_data import create_manifest, load_samples, read_masks, read_sample
from relief.data.track_video import create_tracked_manifest


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def frames(folder, ids, w, h):
    folder.mkdir(parents=True)
    for i in ids:
        pixels = np.full((h,w,3), [i, i*2, i*3], dtype=np.uint8)
        Image.fromarray(pixels).save(folder / f'frame_{i}.png')


class VideoDataTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.low = self.root/'LR'
        self.high = self.root/'HR'
        self.out = self.root/'manifests'/'clips.csv'

    def tearDown(self):
        self.tmp.cleanup()

    def test_vfhq_pairing_real_ids_and_x4(self):
        for root, scale in ((self.low,1),(self.high,4)):
            frames(root/'Clip+A', [10,1,2], 8*scale, 6*scale)
        create_manifest('vfhq', self.low, self.out, 'bicubic4', hr_root=self.high)
        s, = load_samples(self.out)
        lr, hr, ids = read_sample(s, need_hr=True, start=1, length=2)
        self.assertEqual((s.dataset,s.subject,s.group,s.split,s.length), ('vfhq-test','','Clip+A','test',3))
        self.assertEqual(ids, [2,10])
        self.assertEqual(lr.shape, (2,3,6,8))
        self.assertEqual(hr.shape, (2,3,24,32))
        self.assertEqual(lr.dtype, np.float32)
        np.testing.assert_allclose(lr[1,:,0,0], np.array([10,20,30])/255, rtol=1e-6)
        with self.assertRaises(FileExistsError):
            create_manifest('vfhq', self.low, self.out, 'bicubic4', hr_root=self.high)

    def test_missing_frames_and_test_guard(self):
        frames(self.low/'v', [1,2], 8,6)
        frames(self.high/'v', [1,3], 32,24)
        with self.assertRaisesRegex(ValueError, 'frame IDs'):
            create_manifest('vfhq', self.low, self.out, 'blind4', hr_root=self.high)
        self.assertFalse(self.out.exists())
        mapping = self.root/'bad.csv'
        write_table(mapping, [dict(clip='v',split='train')])
        with self.assertRaisesRegex(ValueError, 'test split'):
            create_manifest('vfhq', self.low, self.out, 'blind4', mapping, self.high)

    def test_legacy_disfa_window_exact_operator_and_leakage(self):
        clip = self.root/'S'/'w'
        clip.mkdir(parents=True)
        h = np.random.default_rng(7).random((5,3,16,20)).astype(np.float32)
        l = h.reshape(5,3,4,4,5,4).mean(axis=(3,5))
        np.save(clip/'lr.npy', l)
        np.save(clip/'hr.npy', h)
        (clip/'frames.json').write_text(json.dumps({'frame_ids':list(range(45,50)),'subject':'S'}))
        row = dict(subject='S',clip='w',split='train',lr='../S/w/lr.npy',hr='../S/w/hr.npy',au='../S/w/au.npy')
        write_table(self.out,[row])
        s, = load_samples(self.out)
        a, b, ids = read_sample(s, True, 2, 2)
        self.assertEqual((s.dataset,s.protocol,s.subject,ids), ('disfa','blockmean4','S',[47,48]))
        np.testing.assert_array_equal(a,l[2:4])
        np.testing.assert_array_equal(b,h[2:4])
        # Damage another frame and show a disjoint slice still reads, then check the damaged slice.
        l[0,0,0,0] += .1
        np.save(clip/'lr.npy',l)
        read_sample(s, True, 2, 2)
        with self.assertRaisesRegex(ValueError,'blockmean4'):
            read_sample(s, True, 0, 2)
        # Inference may run on a split whose HR and AU files are absent.
        (clip/'hr.npy').unlink()
        a, b, ids = read_sample(s, False, 1, 2)
        self.assertIsNone(b)
        write_table(self.out,[row, dict(row,split='test',clip='w2')])
        with self.assertRaisesRegex(ValueError,'multiple splits'):
            load_samples(self.out)

    def test_dfew_official_folds_preserve_source_and_label(self):
        splits = self.root/'EmoLabel_DataSplit'
        for i, split in enumerate(('train','test'),start=1):
            write_table(splits/(split+'(single-labeled)')/'set_2.csv',[dict(video_name=str(i),label=7)])
            frames(self.low/f'{i:05d}', [1,2,3],8,8)
        create_manifest('dfew',self.low,self.out,'native_lr',dfew_split_root=splits,fold=2)
        a,b = load_samples(self.out)
        self.assertEqual((a.clip,b.fold,b.subject,b.split,b.source_row['label']), ('00001','2','','test','7'))
        self.assertEqual(read_sample(b)[2],[1,2,3])
        with self.assertRaisesRegex(ValueError,'missing HR'):
            read_sample(a,True)
        rows = [dict(r.source_row) for r in (a,b)]
        rows[0]['fold'] = '3'
        write_table(self.out,rows)
        with self.assertRaisesRegex(ValueError,'separate manifest'):
            load_samples(self.out)

    def test_generic_paired_mapping_relative_layout(self):
        frames(self.low/'camera'/'source1', [2,3],8,6)
        frames(self.high/'ref'/'take1', [2,3],32,24)
        mapping=self.root/'pair.csv'
        write_table(mapping,[dict(clip='take1',subject='S1',source='file1',split='train',
                                  lr_dir='camera/source1',hr_dir='ref/take1')])
        create_manifest('paired',self.low,self.out,'blockmean4',mapping,self.high,'home_video')
        sample,=load_samples(self.out)
        self.assertEqual((sample.dataset,sample.group,sample.source),('home_video','S1','file1'))
        read_sample(sample,True)
        with self.assertRaisesRegex(ValueError,'invalid window'):
            read_sample(sample,True,1,2)

    def test_dfew_controlled_generation_cache_and_blind_read(self):
        indices=[1,3,12]
        frames(self.low/'00021', indices, 16, 12)
        # A nonuniform cell has a mean that cannot be represented in an 8-bit PNG.
        path = self.low/'00021'/'frame_1.png'
        first=np.asarray(Image.open(path)).copy()
        first[0,0,0] += 1
        Image.fromarray(first).save(path)
        mapping=self.root/'selected.csv'
        write_table(mapping,[dict(clip='00021',fold='1',split='test')])
        cache=self.root/'cache'
        create_manifest('dfew',self.low,self.out,'blockmean4',mapping,blockmean_cache=cache)
        s,=load_samples(self.out)
        lr,hr,ids=read_sample(s,True)
        self.assertEqual((lr.shape,hr.shape,ids),((3,3,3,4),(3,3,12,16),indices))
        self.assertAlmostEqual(lr[0,0,0,0],(1+1/16)/255)
        # Reuse identical sources across separately named manifests.
        create_manifest('dfew',self.low,self.root/'again.csv','blockmean4',mapping,blockmean_cache=cache)
        first[0,0,0] += 1
        Image.fromarray(first).save(path)
        with self.assertRaisesRegex(ValueError,'cached inputs differ'):
            create_manifest('dfew',self.low,self.root/'stale.csv','blockmean4',mapping,blockmean_cache=cache)
        self.assertFalse((self.root/'stale.csv').exists())
        self.low.rename(self.root/'source_offline')
        lr2, truth, ids2=read_sample(load_samples(self.out)[0],need_hr=False)
        np.testing.assert_array_equal(lr,lr2)
        self.assertEqual(ids,ids2)
        self.assertIsNone(truth)

    def test_source_masks_relocation_and_missing_pairs(self):
        for root,scale in ((self.low,1),(self.high,4)):
            frames(root/'clip',[1,2],6*scale,6*scale)
        mapping = self.root/'mapping'/'sources.csv'
        mapping.parent.mkdir()
        arr = np.zeros((2,1,24,24),np.float32)
        for key in ('mouth','brow_mask'):
            np.save(mapping.parent/(key+'.npy'), arr)
        row = dict(clip='clip',split='dev',mouth='mouth.npy',brow_mask='brow_mask.npy')
        write_table(mapping,[row])
        create_manifest('paired',self.low,self.out,'blind4',mapping,self.high,'generic')
        s,=load_samples(self.out)
        a,b=read_masks(s,1,1)
        self.assertEqual(a.shape,(1,1,24,24))
        np.testing.assert_array_equal(a,b)
        write_table(mapping,[dict(row,brow_mask='')])
        with self.assertRaisesRegex(ValueError,'both soft masks'):
            create_manifest('paired',self.low,self.root/'bad.csv','blind4',mapping,self.high,'generic')

    def test_lr_only_tracked_subset_handles_unreadable_windows(self):
        from test_masks import fixed_track
        for name in ('00100','00200'):
            frames(self.low/name,[2,3,4],32,32)
        mapping=self.root/'selected.csv'
        write_table(mapping,[dict(clip=c,fold='1',split='test') for c in ('00100','00200')])
        create_manifest('dfew',self.low,self.out,'native_lr',mapping)
        self.assertEqual(read_masks(load_samples(self.out)[0],0,2),(None,None))
        def detector(im):
            # The red pixel value encodes source frame ID.
            self.assertEqual(im.shape,(32,32,3))
            return None if im[0,0,0] == 4 else [fixed_track()[0]]
        dst=self.root/'tracks'
        create_tracked_manifest(self.out,dst,detector,{'clip':'00200'})
        s,=load_samples(dst/'manifest.csv')
        self.assertEqual((s.clip,s.frame_ids,s.source_row['tracked_frames']),('00200',(2,3,4),'2'))
        a,b=read_masks(s,0,2)
        self.assertEqual(a.shape,(2,1,128,128))
        self.assertGreater(a.max(),.9)
        self.assertGreater(b.max(),.9)
        self.assertEqual(read_masks(s,1,2),(None,None))
        track_path=dst/s.source_row['landmarks']
        with np.load(track_path,allow_pickle=False) as tr:
            data=dict(tr)
        data['frame_ids']=np.array([1,2,3])
        np.savez_compressed(track_path,**data)
        with self.assertRaisesRegex(ValueError,'source frame IDs'):
            read_masks(s,0,2)


if __name__ == '__main__':
    unittest.main()
