"""Run-to-run pairing tests on temporary arrays and frame folders."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from relief.evaluation.basicvsr_compare import FIELDS, compare_runs
from relief.evaluation.compare import measure, write_table


class RunComparisonTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.manifest = self.root/'manifest.csv'
        self.ids = [11, 13, 17, 19, 20, 25, 28, 29, 31]
        self.rows = []
        # Two protocols, identical clip names but distinct source IDs, and one LR-only sample.
        for i, (source, protocol) in enumerate([('X','blind4'), ('Y','blind4'), ('Z','bicubic4'), ('V','native_lr')]):
            folder = self.root/source
            folder.mkdir()
            pixels = np.arange(9*3*8*8).reshape(9,3,8,8).astype(np.uint8)
            hr = pixels.astype('f4')/255.
            np.save(folder/'lr.npy', hr[:,:,::4,::4])
            if source == 'X':
                refs = folder/'reference'
                refs.mkdir()
                for idx, ref in zip(self.ids, pixels):
                    Image.fromarray(ref.transpose(1,2,0)).save(refs/f'frame{idx:03d}.png')
            else:
                refs = folder/'hr.npy'
                np.save(refs, hr)
            brow = np.zeros((9,2,2), bool)
            brow[-2:,0,0] = True
            np.save(folder/'brow.npy', brow)
            self.rows.append(dict(dataset='sample',subject=source,source=source,clip='w',
                                  split='test',protocol=protocol,fold='',lr=f'{source}/lr.npy',
                                  hr='' if source=='V' else str(refs.relative_to(self.root)),
                                  frame_ids=json.dumps(self.ids),brow=f'{source}/brow.npy'))
        write_table(self.manifest, self.rows)
        digest = hashlib.sha256(hashlib.sha256(self.manifest.read_bytes()).digest()).hexdigest()
        self.runs = []
        for n,name in enumerate(('Baseline','Regional')):
            path = self.root/name
            path.mkdir()
            self.runs.append((name,path))
            (path/'run.json').write_text(json.dumps(dict(manifest_sha256=digest)))
            index = []
            for i, row in enumerate(self.rows):
                case = path/str(i)
                case.mkdir()
                np.save(case/'frames.npy', np.full((9,3,8,8), (.25 + i*.02) if n else 0, dtype='f8'))
                identity = {k:row[k] for k in FIELDS}
                (case/'trace.json').write_text(json.dumps(dict(identity, frame_ids=self.ids)))
                index.append(dict(identity, output=f'{i}/frames.npy',trace=f'{i}/trace.json'))
            write_table(path/'index.csv',index)

    def test_folder_and_array_metrics_and_lr_only_denominators(self):
        out = self.root/'report'
        compare_runs([self.manifest],self.runs,out,tables_only=True)
        with (out/'clips.csv').open(newline='') as f:
            metrics = list(csv.DictReader(f))
        self.assertEqual(len(metrics),6)
        truth = np.load(self.root/'Y/hr.npy')  # Same reference the X folder encodes.
        pred = np.load(self.root/'Baseline/0/frames.npy')
        expected = measure(truth,pred,np.load(self.root/'X/brow.npy'))
        self.assertAlmostEqual(float(metrics[0]['mse_rgb']), expected['mse_rgb'])
        # The final one-frame chunk and first chunk have different eligible-frame counts.
        row = next(r for r in metrics if r['source']=='X' and r['method']=='Baseline')
        self.assertAlmostEqual(float(row['brow_error']), expected['brow_error'])
        self.assertEqual(row['brow_frames'], '2')
        self.assertEqual(json.loads((out/'report.json').read_text())['unpaired_source_clips'], 1)
        with (out/'summary.csv').open(newline='') as f:
            recs = list(csv.DictReader(f))
        self.assertEqual({(r['protocol'], r['groups']) for r in recs}, {('blind4','2'),('bicubic4','1')})

    def test_mismatched_ids_and_unequal_coverage(self):
        trace = self.root/'Regional/0/trace.json'
        original = trace.read_text()
        data = json.loads(original)
        data['frame_ids'] = list(range(9))
        trace.write_text(json.dumps(data))
        out = self.root/'invalid'
        with self.assertRaisesRegex(ValueError, 'frame IDs'):
            compare_runs([self.manifest], self.runs, out, tables_only=True)
        self.assertFalse(out.exists())
        trace.write_text(original)
        index = self.root/'Regional/index.csv'
        with index.open(newline='') as f:
            records = list(csv.DictReader(f))
        write_table(index, records[:-1])
        with self.assertRaisesRegex(ValueError,'different samples'):
            compare_runs([self.manifest],self.runs,out,tables_only=True)

    def test_paired_figures_for_source_frame_ids(self):
        out = self.root/'visual'
        compare_runs([self.manifest],self.runs,out,frames=('sample','blind4','X','w','11,31'))
        self.assertTrue((out/'frames.pdf').read_bytes().startswith(b'%PDF'))
        self.assertEqual(len(list(out.glob('paired-*.pdf'))),2)


if __name__ == '__main__':
    unittest.main()
