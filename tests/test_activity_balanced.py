import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from relief.core.temporal_au import reader_loss
from relief.data.clips import AUS
from relief.datasets.disfa import stage2
from relief.datasets.disfa.activity_sampling import BALANCED_POLICY, TrainingActivity


class ActivityTrainingTests(unittest.TestCase):
    def rows(self, tmp, subjects):
        rows = []
        for i, sid in enumerate(subjects):
            y = np.zeros((16, 8), np.float32)
            if i == 0:
                y[3:8, AUS.index(12)] = 2
            if i == 1:
                y[:, 1] = 1
            y[0, 0] = np.nan
            path = tmp / (sid + '.npy')
            np.save(path, y)
            rows.append(dict(subject=sid, clip='w0', split='train', au=path))
        return rows

    def test_epoch_count_reproducibility_and_true_population(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self.rows(Path(tmp), [str(i) for i in range(12)])
            sampler = TrainingActivity(rows)
            order, draws = sampler.epoch(22)
            self.assertEqual((order, draws), sampler.epoch(22))
            self.assertNotEqual(order, sampler.epoch(23)[0])
            self.assertEqual(draws['optimizer_steps'], len(rows))
            self.assertEqual((draws['random_draws'], draws['targeted_draws'],
                              draws['reserved_au12_transition_draws']), (6, 6, 3))
            sampled = Counter(row['subject'] for row in order)
            self.assertEqual(draws['realized_active_windows'], sampled['0'] + sampled['1'])
            self.assertEqual(draws['realized_au12_rising_pairs'], sampled['0'])
            self.assertEqual(draws['realized_au12_falling_pairs'], sampled['0'])
            self.assertGreaterEqual(sampled['0'], 3)
            self.assertEqual(sampler.pool['au8_labels']['observed'], 12 * (16 * 8 - 1))
            self.assertEqual(sampler.pool['au8_labels']['positive'], 21)
            self.assertEqual(sampler.pool['au12_frames']['positive'], 5)
            self.assertAlmostEqual(sampler.pool['au12_frames']['zero_fraction'], 1 - 5/192)

    def test_empty_transition_stratum_and_split_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self.rows(Path(tmp), ['S1','S2','S3','S4'])
            _, stats = TrainingActivity(rows[1:]).epoch(10)
            self.assertEqual(stats['reserved_au12_transition_draws'], 0)
            self.assertGreaterEqual(stats['realized_active_windows'], 1)
            with self.assertRaisesRegex(ValueError, 'no nonzero'):
                TrainingActivity(rows[2:])
            with self.assertRaisesRegex(ValueError, 'train windows only'):
                TrainingActivity([dict(split='calibration')])

    def test_balanced_hr_and_lr_losses_use_same_observed_weights(self):
        y = torch.tensor([[0.], [.6], [.6], [float('nan')], [0.]])
        mu = torch.tensor([[.1], [.2], [.5], [.9], [.2]], requires_grad=True)
        scale = torch.tensor([[.4], [.3], [.25], [.2], [.4]], requires_grad=True)
        error = torch.tensor([.1, .4, .1, .2])
        weights = torch.tensor([1.,4.,4.,1.])
        for lr in (False, True):
            weighted_loss = reader_loss((mu,scale) if lr else mu, y, True,
                                        positive_weight=4, change_weight=8)
            s = scale.flatten()[[0,1,2,4]].detach()
            intensity = error / s + torch.log(2*s) if lr else error
            expected = (weights * intensity).sum()/10 + .5*(8*.5+.3)/9
            torch.testing.assert_close(weighted_loss, expected)
            weighted_loss.backward()
            self.assertTrue(torch.isfinite(mu.grad).all())
            self.assertEqual(mu.grad[3].item(), 0)
        self.assertTrue(torch.isfinite(scale.grad).all())
        self.assertEqual(scale.grad[3].item(), 0)

    def test_balanced_train_arm_replay_provenance(self):
        roster = stage2.read(Path(stage2.__file__).with_name('stage2_split.json'))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'design.json').write_text('{}')
            train = self.rows(root, roster['train'])
            dev = [dict(split='dev', subject=sid) for sid in roster['dev']]
            args = SimpleNamespace(out=root,device=torch.device('cpu'),rate=.01,encoder='none',epochs=2)
            tiny = torch.nn.Sequential(torch.nn.Linear(8,8), torch.nn.Sigmoid())
            def training_pair(row, kind, device):
                x = torch.ones(16,8)
                return x, torch.tensor(np.load(row['au'])) / 5
            metrics = {'mae_0_5':1., 'direction_acc':.5, 'nll':None}
            with patch.object(stage2, 'make_reader', return_value=tiny), \
                    patch.object(stage2, 'reader_data', side_effect=training_pair) as read_pair, \
                    patch.object(stage2, 'health', return_value=metrics):
                info = stage2.train_arm(args,'hr-au','temporal_diff',train,dev,activity_balanced=True)
                self.assertEqual(read_pair.call_count, len(train) * args.epochs)
                self.assertEqual(json.loads(json.dumps(info['training_policy'])), BALANCED_POLICY)
                self.assertEqual(info['history'][1]['training_draw']['optimizer_steps'], len(train))
                self.assertEqual(stage2.train_arm(args,'hr-au','temporal_diff',train,dev,
                                                  activity_balanced=True)['checkpoint_sha256'],
                                 info['checkpoint_sha256'])
                with self.assertRaisesRegex(ValueError, 'different training policy'):
                    stage2.train_arm(args,'hr-au','temporal_diff',train,dev)
                with self.assertRaisesRegex(ValueError, 'frozen 9 train'):
                    stage2.train_arm(args,'hr-au','temporal_diff',train[:-1],dev,activity_balanced=True)
