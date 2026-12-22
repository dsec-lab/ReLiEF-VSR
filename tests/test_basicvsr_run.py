"""Exercise the public train, resume, infer and evaluate commands on tiny video datasets."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from relief.training import basicvsr_run
from relief.core.basicvsr_backbone import build_basicvsr, load_basicvsr


def run_cli(*args):
    with patch.object(sys, 'argv', ['basicvsr_run.py', *map(str, args)]):
        basicvsr_run.main()


def csv_read(path):
    with path.open(newline='') as src:
        return list(csv.DictReader(src))


def write_manifest(path, rows):
    with path.open('w', newline='') as dst:
        writer = csv.DictWriter(dst, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


class BasicVSRCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root/'clips.csv'
        random = np.random.default_rng(791)
        self.rows = []
        for group, split, protocol in [('A','train','blockmean4'), ('B','test','blind4'),
                                       ('C','test','native_lr')]:
            lr = random.random((3,3,34,35), dtype=np.float32)
            low = group+'_lr.npy'
            np.save(self.root/low, lr)
            high = ''
            if protocol != 'native_lr':
                high = group+'_hr.npy'
                reference = np.repeat(np.repeat(lr, 4, axis=2), 4, axis=3)
                if protocol == 'blind4':
                    reference = 1 - reference
                np.save(self.root/high, reference)
            self.rows.append(dict(dataset='example', source=group, clip='video'+group, split=split,
                                  protocol=protocol, lr=low, hr=high, frame_ids='[101, 103, 107]'))
        write_manifest(self.path, self.rows)

    def test_base_resume_and_different_test_protocols(self):
        root, path = self.root, self.path
        args = ['--frames','2','--features','4','--blocks','1','--device','cpu','--seed','8']
        full, partial, resumed = [root/name for name in ('full','one','resume')]
        run_cli('train-base',path,full,'--epochs','2',*args)
        run_cli('train-base',path,partial,'--epochs','1',*args)
        run_cli('train-base',path,resumed,'--epochs','2','--resume',partial/'last.pt',*args)

        a = torch.load(full/'last.pt',map_location='cpu',weights_only=True)
        b = torch.load(resumed/'last.pt',map_location='cpu',weights_only=True)
        self.assertEqual(a['history'], b['history'])
        self.assertEqual(a['epoch'], 2)
        self.assertEqual(a['params'].keys(), b['params'].keys())
        for key in a['params']:
            torch.testing.assert_close(a['params'][key], b['params'][key], rtol=0, atol=0)
        torch.manual_seed(8)
        initial = build_basicvsr(4,1)
        self.assertFalse(torch.equal(initial.conv_last.weight, a['params']['conv_last.weight']))

        out = root/'predictions'
        run_cli('infer',path,out,'--base',resumed/'last.pt','--mode','projected',
                '--frames','2','--device','cpu')
        output_rows = csv_read(out/'index.csv')
        self.assertEqual({r['source'] for r in output_rows}, {'B','C'})
        model = load_basicvsr(resumed/'last.pt')
        for row in output_rows:
            trace = json.loads((out/row['trace']).read_text())
            self.assertEqual(trace['frame_ids'], [101,103,107])
            self.assertEqual(trace['observation_model'], 'pixel_box')
            tail = trace['windows'][-1]
            self.assertEqual((tail['context_first'],tail['context_last'],tail['discarded_prefix']), (103,107,1))
            frames = np.load(out/row['output'])
            self.assertEqual(frames.shape,(3,3,136,140))
            lr = torch.from_numpy(np.load(root/(row['source']+'_lr.npy')))
            with torch.inference_mode():
                last = model(lr[None,1:])[0,-1].clamp(0,1)
            np.testing.assert_allclose(frames[-1],last.numpy(),rtol=0,atol=0)

        report = root/'metrics'
        run_cli('evaluate',path,report,'--run',out)
        scored = csv_read(report/'clips.csv')
        self.assertEqual([r['source'] for r in scored], ['B'])
        self.assertEqual([r['source'] for r in csv_read(report/'unpaired.csv')], ['C'])
        predicted = next(r for r in output_rows if r['source'] == 'B')
        expected_mse = np.square(np.load(out/predicted['output']).astype('f8')
                                 - np.load(root/'B_hr.npy')).mean()
        self.assertAlmostEqual(float(scored[0]['mse_rgb']), expected_mse, places=12)

        bad = root/'heldout.csv'
        old_train_as_test = dict(self.rows[0], split='test')
        write_manifest(bad,[old_train_as_test])
        with self.assertRaisesRegex(ValueError, 'checkpoint training'):
            run_cli('infer',bad,root/'leaked','--base',full/'last.pt','--device','cpu')
        self.assertFalse((root/'leaked').exists())

    def test_proposer_checks_frozen_components_from_training(self):
        checkpoint = self.root/'proposal.pt'
        recorded = {'base_sha256':'trained-base', 'reader_sha256':'trained-reader'}
        torch.save({'meta':{'settings':recorded, 'groups':[('example', 'A')]}}, checkpoint)
        self.assertEqual(basicvsr_run.checkpoint_groups(checkpoint, recorded), {('example', 'A')})
        for key in recorded:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                basicvsr_run.checkpoint_groups(checkpoint, {**recorded, key:'other-component'})

    def test_legacy_proposal_resumes_only_with_geometric_schedule(self):
        torch.manual_seed(8)
        base = self.root/'base.pt'
        torch.save({'params':build_basicvsr(4,1).state_dict()}, base)
        args = ['--base',base,'--frames','2','--device','cpu','--full-box',
                '--feature-weight','0','--train-rounds','1','--horizon','3']
        first, resumed = self.root/'first', self.root/'resumed'
        run_cli('train-proposal',self.path,first,*args,'--epochs','1')
        state = torch.load(first/'last.pt',map_location='cpu',weights_only=True)
        old_config = state['meta']['settings']['config']
        self.assertEqual(old_config.pop('schedule'), 'geometric')
        legacy = self.root/'legacy.pt'
        torch.save(state, legacy)

        run_cli('train-proposal',self.path,resumed,*args,'--epochs','2',
                '--resume',legacy,'--schedule','geometric')
        updated = torch.load(resumed/'last.pt',map_location='cpu',weights_only=True)
        self.assertEqual(updated['meta']['settings']['config'], {**old_config,'schedule':'geometric'})
        self.assertEqual([row['epoch'] for row in updated['history']], [1,2])
        self.assertFalse(torch.equal(state['model']['out.weight'], updated['model']['out.weight']))

        changed = self.root/'changed-schedule'
        with self.assertRaisesRegex(ValueError, 'resume configuration differs'):
            run_cli('train-proposal',self.path,changed,*args,'--epochs','2',
                    '--resume',legacy,'--schedule','constant')
        self.assertFalse(changed.exists())

    def test_training_rejects_missing_hr_and_cross_split_group(self):
        missing = dict(self.rows[2], split='train')
        write_manifest(self.path, [missing])
        out = self.root/'invalid'
        with self.assertRaisesRegex(ValueError,'paired'):
            run_cli('train-base',self.path,out,'--device','cpu','--epochs','1')
        self.assertFalse(out.exists())
        write_manifest(self.path,[self.rows[0],dict(self.rows[1],source='A')])
        with self.assertRaisesRegex(ValueError,'split'):
            run_cli('train-base',self.path,out,'--device','cpu','--epochs','1')
        self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
