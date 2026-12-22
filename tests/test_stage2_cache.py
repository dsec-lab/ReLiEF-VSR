"""Old strict train/dev crops may be reused only under the exact 2210 preparation protocol."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from relief.data.clips import AUS
from relief.datasets.disfa import stage2_cache as cache


class LegacyStage2CacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sid = 'SN002'
        self.roster = json.loads(Path(cache.__file__).with_name('stage2_split.json').read_text())
        self.subject = self.root/'data/train'/self.sid
        self.prepared = self.subject/'prepared'
        self.clip = 'w000017'
        self.folder = self.prepared/'clips'/self.sid/self.clip
        self.source = dict(source=dict(video='/raw/LeftVideoSN002_comp.avi', video_sha256='a'*64,
                                     labels={str(k):'b'*64 for k in AUS}), zero=1, ranked_frame_starts=[1,17])
        self.folder.mkdir(parents=True)
        split = json.dumps(self.roster).encode()
        (self.root/'split.json').write_bytes(split)
        self.design = dict(subject_split=hashlib.sha256(split).hexdigest(),source_sha256=cache.PREPARATION_SOURCE.copy(),
                           raw_paths={self.sid:self.source['source']['video']},window_length=16,window_counts={'train':2})
        self.write_design()
        (self.subject/'source.json').write_text(json.dumps(self.source))
        ids = list(range(17,33))
        frames = dict(subject=self.sid,frame_ids=ids,au_order=list(AUS),fps=20,degradation='nonoverlapping 4x4 arithmetic mean')
        align = dict(frame_ids=ids,decoded_indices=list(range(16,32)),video_zero_annotation_id=1,
                     video=self.source['source']['video'],detector='FAN-2D/SFD',fps=20,mask_track_complete=False,
                     source_rgb_shape=[530,530,3],crop_corners_in_source=[[0,0],[511,0],[0,511],[511,511]])
        (self.folder/'frames.json').write_text(json.dumps(frames))
        (self.folder/'alignment.json').write_text(json.dumps(align))
        for f,shape in [('hr',(16,3,512,512)),('lr',(16,3,128,128)),('au',(16,8))]:
            mem=np.lib.format.open_memmap(self.folder/f'{f}.npy',mode='w+',dtype=np.float32,shape=shape)
            del mem
        self.row=dict(subject=self.sid,source=self.sid,split='train',clip=self.clip,protocol='blockmean4',
                      dataset='disfa',landmarks='',reference_window='1')
        for role in ('hr','lr','au'):
            self.row[role]=f'clips/{self.sid}/{self.clip}/{role}.npy'
        self.write_manifest()

    def write_design(self):
        (self.root/'design.json').write_text(json.dumps(self.design))

    def write_manifest(self):
        with (self.prepared/'manifest.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=self.row)
            writer.writeheader()
            writer.writerow(self.row)

    def lookup(self):
        return cache.legacy_windows(self.root,'train',self.sid,self.roster,self.source)

    def test_only_published_success_returns_and_excluded_window_stays_pending(self):
        self.assertEqual(self.lookup(),{(self.sid,self.clip):self.folder.resolve()})
        (self.prepared/'manifest.csv').unlink()
        self.assertEqual(self.lookup(),{})

    def test_raw_identity_and_code_mismatch_disable_reuse(self):
        (self.subject/'source.json').write_text(json.dumps(dict(self.source,zero=0)))
        self.assertEqual(self.lookup(),{})
        (self.subject/'source.json').write_text(json.dumps(self.source))
        self.design['source_sha256']['data/align_window.py']='wrong'
        self.write_design()
        self.assertEqual(self.lookup(),{})

    def test_rejects_unsafe_paths_and_symlinked_payload(self):
        self.row['lr']='../../../test/something.npy'
        self.write_manifest()
        self.assertEqual(self.lookup(),{})
        self.row['lr']=f'clips/{self.sid}/{self.clip}/lr.npy'
        self.write_manifest()
        (self.folder/'lr.npy').unlink()
        (self.folder/'lr.npy').symlink_to(self.root/'never_open.npy')
        self.assertEqual(self.lookup(),{})

    def test_corrupt_pair_is_regenerated(self):
        arr=np.load(self.folder/'lr.npy',mmap_mode='r+')
        arr[2,1,8,9]=.7
        del arr
        self.assertEqual(self.lookup(),{})

    def test_sealed_splits_do_not_touch_old_tree(self):
        with patch.object(cache,'_validated',side_effect=AssertionError):
            for split in ('calibration','test'):
                self.assertEqual(cache.legacy_windows(self.root,split,self.roster[split][0],self.roster,self.source),{})
            self.assertEqual(cache.legacy_windows(None,'train',self.sid,self.roster,self.source),{})


if __name__=='__main__':
    unittest.main()
