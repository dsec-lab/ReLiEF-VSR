"""Controlled regression clips for the BasicVSR -> ReLiEF boundary."""
import unittest
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from relief.core.basicvsr_backbone import build_basicvsr
from relief.core.basicvsr_pipeline import observation_for, restore_clip, train_proposal_step
from relief.core.models import ActionReader, Proposer
from relief.core.relief_vsr_core import RefinementConfig, block_mean, project_blocks
from relief.training.train import intervals


class FlatActions(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.zeros(8))

    def forward(self, frames):
        return self.value.sigmoid().expand(len(frames), -1)


class PatternResidual(nn.Module):
    """Zero-cell-mean detail signal, small enough to be accepted at two rounds."""
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(.03))
        self.input_means = []

    def forward(self, lr, state, lo, hi):
        self.input_means.append(state[..., ::2].mean().item())
        pattern = torch.ones_like(state)
        pattern[..., 1::2] = -1
        return self.gain * pattern


class BasicVSRPipelineTests(unittest.TestCase):
    def setUp(self):
        self.lr = np.full((3, 3, 4, 4), .5, dtype='f4')
        self.raw = np.full((3, 3, 16, 16), .6, dtype='f4')
        self.hr = np.full_like(self.raw, .5)
        self.hr[..., ::2] += .15
        self.hr[..., 1::2] -= .15
        self.box = np.stack((np.zeros((3, 8), dtype='f4'), np.ones((3, 8), dtype='f4')))
        self.cfg = RefinementConfig(horizon=4, pixel_budget=1, early_stop=False, scales=1)

    def test_observation_policy_and_raw_projection(self):
        head = FlatActions()
        proposer = PatternResidual()
        no_move = replace(self.cfg, horizon=1, tau_pixel=2, tau_loss=2, early_stop=True)
        output = restore_clip(self.raw, self.lr, self.box, head, proposer,
                              config=no_move, protocol='blockmean4')
        np.testing.assert_allclose(output.frames, project_blocks(self.raw, self.lr))
        transfer = restore_clip(self.raw, self.lr, self.box, head, proposer,
                                config=no_move, protocol='blind4')
        np.testing.assert_allclose(transfer.frames, self.raw)
        with self.assertRaisesRegex(ValueError, 'blockmean4'):
            observation_for('native_lr', 'block_mean')

    def test_learns_from_accepted_prefix_with_single_update(self):
        proposer, reader = PatternResidual(), FlatActions()
        optimizer = torch.optim.SGD(proposer.parameters(), lr=.01)
        losses = train_proposal_step(self.raw, self.lr, self.hr, self.box, reader,
                                     proposer, optimizer, config=self.cfg,
                                     protocol='blockmean4', train_rounds=2)
        self.assertEqual(losses['train_states'], 2)
        self.assertEqual(losses['accepted_steps'], 2)
        self.assertEqual(losses['rollout_stop'], 'rollout_limit')
        np.testing.assert_allclose(proposer.input_means, [.5, .53], atol=2e-6)
        self.assertAlmostEqual(losses['loss'], (.12+.09)/2, places=5)
        self.assertAlmostEqual(proposer.gain.item(), .04, places=5)
        self.assertIsNone(reader.value.grad)

    def test_training_on_stalled_path_and_unpaired_failure(self):
        proposer, reader = PatternResidual(), FlatActions()
        optimizer = torch.optim.SGD(proposer.parameters(), lr=.01)
        stats = train_proposal_step(self.raw, self.lr, self.hr, self.box,
                                    reader, proposer, optimizer, protocol='blockmean4',
                                    config=replace(self.cfg, pixel_budget=0), train_rounds=3)
        self.assertEqual(stats['train_states'], 1)
        self.assertEqual(stats['accepted_steps'], 0)
        before = proposer.gain.item()
        with self.assertRaisesRegex(ValueError, 'does not satisfy'):
            train_proposal_step(self.raw, self.lr, self.hr * 0, self.box, reader,
                                proposer, optimizer, protocol='blockmean4', train_rounds=1)
        self.assertEqual(proposer.gain.item(), before)

    def test_neural_proposer_updates_and_returns_feasible_clip(self):
        torch.manual_seed(19)
        model = Proposer(width=4)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        original = model.out.weight.detach().clone()
        stats = train_proposal_step(self.raw, self.lr, self.hr, self.box, None, model,
                                    optimizer, config=self.cfg, protocol='blockmean4')
        self.assertEqual(stats['train_states'], 1)
        self.assertTrue(torch.isfinite(model.out.weight).all())
        self.assertFalse(torch.equal(model.out.weight, original))
        out = restore_clip(self.raw, self.lr, self.box, FlatActions(), model,
                           config=replace(self.cfg, horizon=1), protocol='blockmean4')
        np.testing.assert_allclose(block_mean(out.frames), self.lr, atol=2e-8)

    def test_basicvsr_and_both_readers_feed_residual_training(self):
        # Two frames on the actual upstream SPyNet grid, no external checkpoints.
        torch.manual_seed(7)
        backbone = build_basicvsr(num_feat=4, num_block=1).eval()
        reader = ActionReader().eval()
        lr_reader = ActionReader(estimate_scale=True).eval()
        hr = np.random.default_rng(23).random((2, 3, 144, 144), dtype=np.float32)
        lr = block_mean(hr).astype(np.float32)
        with torch.no_grad():
            raw = backbone(torch.from_numpy(lr)[None])[0].clamp(0, 1).numpy()
        box = intervals(lr_reader, lr, multiplier=1., device='cpu')
        cfg = RefinementConfig(horizon=2, scales=1, beta=1, pixel_budget=1,
                               action_budget=1, use_au12=False, early_stop=False)
        proposer = Proposer(width=4)
        optimizer = torch.optim.Adam(proposer.parameters(), lr=1e-4)
        stats = train_proposal_step(raw, lr, hr, box, reader, proposer, optimizer,
                                    protocol='blockmean4', config=cfg, train_rounds=2)
        self.assertEqual(stats['train_states'], 2)
        self.assertTrue(all(param.grad is None for param in backbone.parameters()))
        self.assertTrue(all(param.grad is None for param in reader.parameters()))
        result = restore_clip(raw, lr, box, reader, proposer, protocol='blockmean4',
                              config=cfg, mode='uniform')
        self.assertEqual(result.frames.shape, hr.shape)
        np.testing.assert_allclose(block_mean(result.frames), lr, rtol=0, atol=1e-8)


if __name__ == '__main__':
    unittest.main()
