"""Calibration and checkpoint integration on disposable clips."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from relief.core.models import ActionReader, Proposer

from relief import ENTRY_POINT


class CalibrationAndRestoreTest(unittest.TestCase):
    def test_model_identity_and_paired_restore(self):
        with tempfile.TemporaryDirectory() as work:
            base = Path(work)
            rng = np.random.default_rng(117)
            lr = rng.random((3, 3, 4, 4)).astype('f4')
            raw = np.tile(lr, (1, 1, 4, 4))
            for name, arr in (('lr', lr), ('raw', raw), ('au', np.zeros((3, 8), dtype='f4'))):
                np.save(base / name, arr)
            csvpath = base / 'clips.csv'
            with csvpath.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['subject','clip','split','lr','au','raw','reference_window','hr'])
                writer.writerow(['C', 'c1', 'calibration','lr.npy','au.npy','raw.npy',1,''])
                writer.writerow(['T', 't1', 'test','lr.npy','','raw.npy',0,''])
                writer.writerow(['D', 'd1', 'dev','lr.npy','au.npy','raw.npy',0,'raw.npy'])
            for stage, model in [('lr-au',ActionReader(True)),('hr-au',ActionReader()),('proposal',Proposer())]:
                torch.save(dict(model=model.state_dict(),meta=dict(stage=stage, subjects=['A'])), base/(stage+'.pt'))

            def run(*args):
                return subprocess.run([sys.executable,'-B',str(ENTRY_POINT), 'experiment',*map(str,args)],
                                      cwd=base, text=True, capture_output=True)
            cal = base/'q.json'
            result = run('calibrate', csvpath, cal, '--lr-au','lr-au.pt','--device','cpu')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIsNone(json.loads(cal.read_text())['multiplier'])
            dev = run('check-readers', csvpath, 'dev.csv', '--lr-au','lr-au.pt','--hr-au','hr-au.pt','--device','cpu')
            self.assertEqual(dev.returncode, 0, dev.stderr)
            with (base/'dev.csv').open() as stream:
                records = list(csv.DictReader(stream))
            self.assertEqual(len(records), 16)
            self.assertTrue(all(x['subject']=='D' and x['falls']=='0' for x in records))
            args = ['--lr-au','lr-au.pt','--hr-au','hr-au.pt','--proposal','proposal.pt',
                    '--subject','T','--clip','t1','--beta','0.001','--horizon','1','--device','cpu']
            self.assertNotEqual(run('restore', csvpath, 'illegal', *args, '--pilot-scale','1').returncode, 0)
            self.assertFalse((base/'illegal').exists())
            result = run('restore', csvpath, 'result', *args,'--calibration',cal,'--save-first')
            self.assertEqual(result.returncode, 0, result.stderr)
            trace = json.loads((base/'result'/'trace.json').read_text())
            self.assertTrue(trace['fallback_to_uniform'])
            frames = np.load(base/'result'/'frames.npy')
            self.assertTrue((base/'result'/'full_first.npy').is_file())
            np.testing.assert_allclose(frames.reshape(3,3,4,4,4,4).mean(axis=(3,5)), lr, atol=1e-7, rtol=0)


if __name__ == '__main__':
    unittest.main()
