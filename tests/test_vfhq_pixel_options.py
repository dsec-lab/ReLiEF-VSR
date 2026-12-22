"""CPU regression checks for the VFHQ training context and supervision options."""
from dataclasses import asdict, replace
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch

from relief.core.models import Proposer
from relief.datasets.vfhq.vfhq_pixel_run import Settings, STAGE, load_fit, train_clip
from relief.core.vfhq_pixel_step import pixel_step
from relief.data.video_data import parse_rows


OLD_SETTINGS = dict(epochs=1, frames=2, rounds=1, patch=33, lr=.01, budget=.125,
                    rho=.5, seed=5, schedule='capped')


class ContextBackbone(torch.nn.Module):
    """Every output pixel depends on the input's upper-left corner."""

    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, low):
        self.inputs.append(low.detach().clone())
        mixed = (low + low[..., :1, :1]) / 2
        return mixed.repeat_interleave(4, -2).repeat_interleave(4, -1)


class RecordingProposer(torch.nn.Module):
    def __init__(self, amount):
        super().__init__()
        self.amount = torch.nn.Parameter(torch.tensor(amount))
        self.calls = []

    def forward(self, low, state, lower, upper):
        self.calls.append((low.detach().clone(), state.detach().clone()))
        return self.amount.expand_as(state)


class PixelOptionsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def save_pair(self, low, high):
        np.save(self.root / 'low.npy', low)
        np.save(self.root / 'high.npy', high)
        return parse_rows([dict(dataset='vfhq-custom', protocol='blind4', split='train',
                                clip='example', lr='low.npy', hr='high.npy')], self.root)[0]

    def test_context_uses_same_window_and_paired_crop(self):
        low = np.linspace(.05, .45, 4*3*39*43, dtype=np.float32).reshape(4, 3, 39, 43)
        high = np.linspace(.15, .85, low.size*16, dtype=np.float32).reshape(4, 3, 156, 172)
        row = self.save_pair(low, high)
        cfg = Settings(**OLD_SETTINGS)
        expected_rng = random.Random(cfg.seed)
        start = expected_rng.randrange(row.length - cfg.frames + 1)
        top = expected_rng.randrange(low.shape[-2] - cfg.patch + 1)
        left = expected_rng.randrange(low.shape[-1] - cfg.patch + 1)
        self.assertTrue(start > 0 and top > 0 and left > 0)
        window = torch.from_numpy(low[start:start+cfg.frames])
        patch = window[..., top:top+cfg.patch, left:left+cfg.patch]
        hr_rows = slice(4*top, 4*(top+cfg.patch))
        hr_cols = slice(4*left, 4*(left+cfg.patch))
        target = torch.from_numpy(high[start:start+cfg.frames, :, hr_rows, hr_cols])

        for context in ('patch', 'full'):
            with self.subTest(context=context):
                model = RecordingProposer(0.)
                base = ContextBackbone()
                rng = random.Random(cfg.seed)
                optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr)
                mse = train_clip(model, base, optimizer, row, replace(cfg, base_context=context),
                                 rng, 'cpu')

                backbone_input = window if context == 'full' else patch
                self.assertEqual(len(base.inputs), 1)
                torch.testing.assert_close(base.inputs[0][0], backbone_input, atol=0, rtol=0)
                expected_state = ((patch + backbone_input[..., :1, :1]) / 2
                                  ).repeat_interleave(4, -2).repeat_interleave(4, -1)
                (seen_low, seen_state), = model.calls
                torch.testing.assert_close(seen_low, patch, atol=0, rtol=0)
                torch.testing.assert_close(seen_state, expected_state, atol=0, rtol=0)
                self.assertAlmostEqual(mse, (expected_state - target).square().mean().item(), places=7)
                self.assertEqual(rng.getstate(), expected_rng.getstate())

    def test_binding_cap_changes_gradient_but_releases_same_next_state(self):
        low = np.full((2, 3, 3, 4), .25, dtype=np.float32)
        high = np.full((2, 3, 12, 16), .75, dtype=np.float32)
        row = self.save_pair(low, high)
        cfg = replace(Settings(**OLD_SETTINGS), patch=0, rounds=2)
        for supervision in ('accepted', 'proposal'):
            with self.subTest(supervision=supervision):
                model = RecordingProposer(.25)
                optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr)
                counts = [0, 0, 0]
                mse = train_clip(model, ContextBackbone(), optimizer, row,
                                 replace(cfg, supervision=supervision), random.Random(1), 'cpu',
                                 counts=counts)
                self.assertEqual(counts, [2, 2, 0])
                self.assertEqual(len(model.calls), 2)
                for (_, state), expected in zip(model.calls, (.25, .3125)):
                    torch.testing.assert_close(state, torch.full_like(state, expected))

                # Both rounds start at the previously released state, detached from its graph.
                if supervision == 'proposal':
                    predictions, slopes = (.5, .5625), (1., 1.)
                else:
                    predictions, slopes = (.3125, .34375), (.25, .125)
                gradient = sum((p - .75) * slope for p, slope in zip(predictions, slopes))
                self.assertAlmostEqual(model.amount.grad.item(), gradient, places=6)
                self.assertAlmostEqual(model.amount.item(), .25 - cfg.lr*gradient, places=6)
                self.assertAlmostEqual(mse, sum((p - .75)**2 for p in predictions)/2, places=6)

    def test_requesting_proposal_preserves_release_and_scale(self):
        state = torch.full((3, 2, 3, 4, 8), .5)
        low = torch.ones((3, 2, 3, 1, 2))
        low[:, :, 0] = torch.tensor([1/16384, .03125, 1.]).reshape(3, 1, 1, 1)

        def residual(lr, x, lower, upper):
            return (2 * lr[0, 0, 0, 0]).expand_as(x)

        updates = 2 * low[:, 0, 0, 0, 0].reshape(3, 1, 1, 1, 1)
        full = (state + updates).clamp(0, 1)
        for cap, scales in [(None, [1., 1., 1.]), (0., [0., 0., 0.]),
                            (1/2048, [1., 1/128, 0.])]:
            with self.subTest(cap=cap):
                expected_scale = torch.tensor(scales)
                expected = (state + expected_scale.view(3, 1, 1, 1, 1) * updates).clamp(0, 1)
                ordinary = pixel_step(residual, state, low, cap)
                accepted, scale, proposal = pixel_step(residual, state, low, cap, return_scale=True,
                                                       return_proposal=True)
                for actual in (ordinary, accepted):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(scale, expected_scale, rtol=0, atol=0)
                torch.testing.assert_close(proposal, full, rtol=0, atol=0)

    def test_old_checkpoint_restores_patch_and_accepted_defaults(self):
        path = self.root / 'old.pt'
        model = Proposer()
        torch.save(dict(model=model.state_dict(), epoch=1, dev_group_balanced_mse_rgb=.1,
                        meta=dict(stage=STAGE, manifest_sha256='manifest', base_sha256='base',
                                  settings=OLD_SETTINGS, groups=[], dev_groups=[])), path)
        _, cfg, record = load_fit(path, 'manifest', 'base', dict(train=[], dev=[], test=[]), 'cpu')
        expected = dict(OLD_SETTINGS, base_context='patch', supervision='accepted', width=64)
        self.assertEqual(asdict(cfg), expected)
        self.assertEqual(record['settings'], expected)

    def test_checkpoint_restores_trained_width(self):
        path = self.root / 'wide.pt'
        model = Proposer(width=320)
        torch.save(dict(model=model.state_dict(), epoch=1, dev_group_balanced_mse_rgb=.1,
                        meta=dict(stage=STAGE, manifest_sha256='manifest', base_sha256='base',
                                  settings=dict(OLD_SETTINGS, width=320), groups=[], dev_groups=[])), path)
        restored, cfg, _ = load_fit(path, 'manifest', 'base', dict(train=[], dev=[], test=[]), 'cpu')
        self.assertEqual(cfg.width, 320)
        self.assertEqual(restored.down[0].out_channels, 160)
        torch.testing.assert_close(restored.out.weight, model.out.weight)


if __name__ == '__main__':
    unittest.main()
