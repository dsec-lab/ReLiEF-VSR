import unittest
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from relief.core.shared_refinement import project, restore, POLICIES
from relief.core.relief_vsr_core import RefinementConfig, project_blocks, refine
from relief.study.data import Clip, balanced_epoch
from relief.study.score import block_audit, cell_contrast, prescribed_window
from relief.study.fit import selection_score
from relief.core.shared_refinement import rgb8_codes
from types import SimpleNamespace


class Reader(nn.Module):

    def forward(self, x):
        a = x.mean(dim=(1, 2, 3))
        return a[:, None].expand(-1, 8)


class Pattern(nn.Module):

    def __init__(self):
        super().__init__()
        self.amplitude = nn.Parameter(torch.tensor(.07))

    def forward(self, low, state, lo, hi):
        grid = torch.ones_like(state)
        grid[:, :, :, ::2] *= -1
        return grid * self.amplitude


class SharedRefinement(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(5)
        self.low = torch.rand(3, 3, 4, 5) * .4 + .3
        self.raw = torch.rand(3, 3, 16, 20)
        self.box = (torch.zeros(3, 8), torch.ones(3, 8))
        self.masks = (torch.rand(3, 1, 16, 20), torch.rand(3, 1, 16, 20))

    def test_exact_projection_and_quantization_slab(self):
        raw = self.raw.double() * 2 - .6
        expected = project_blocks(raw.numpy(), self.low.numpy(), 4)
        np.testing.assert_allclose(project(raw, self.low, 'blockmean4').numpy(), expected, atol=2e-13)
        out = project(raw, self.low, 'mean4-rgb8')
        means = torch.nn.functional.avg_pool2d(out, 4)
        self.assertLessEqual((means - self.low).abs().max().item(), .5 / 255 + 1e-13)
        inside = (self.low.double() + .4 / 255).repeat_interleave(4, 2).repeat_interleave(4, 3)
        torch.testing.assert_close(project(inside, self.low, 'mean4-rgb8'), inside, atol=0, rtol=0)
        torch.testing.assert_close(project(raw, self.low, 'blind4'), raw.clamp(0, 1))

    def test_projection_jacobian(self):
        y = torch.tensor([[[[.457123]]]], dtype=torch.float64)
        x = torch.linspace(-.4, 1.2, 16, dtype=torch.float64).reshape(1, 1, 4, 4).requires_grad_()
        for op in ('blockmean4', 'mean4-rgb8'):
            self.assertTrue(torch.autograd.gradcheck(lambda t: project(t, y, op), (x, ), eps=1e-6, atol=1e-6))

    def test_gpu_algorithm_matches_independent_numpy_selector_on_cpu(self):
        r, p = Reader(), Pattern()
        cfg = RefinementConfig(horizon=3,
                               scales=4,
                               pixel_budget=.1,
                               early_stop=False,
                               tau_pixel=0,
                               tau_loss=0)
        for policy in ('full', 'uniform', 'equal_budget_fixed', 'no_AU12'):
            # The NumPy oracle implements the original finite grid. Check the
            # additional block-budget candidate against its own projection oracle.
            pol = replace(POLICIES[policy], cell_candidate=False)
            x, log = restore(self.raw, self.low, self.box, r, p, self.masks, 'blockmean4', cfg, pol)

            def action(y):
                return r(torch.tensor(y).float()).detach().numpy()

            def residual(y, k):
                return p(None, torch.tensor(y).float(), None, None).detach().numpy()

            ref = refine(self.raw.numpy(),
                         self.low.numpy(),
                         *self.box,
                         action,
                         residual,
                         *self.masks,
                         mode=pol.region,
                         config=replace(cfg, schedule=pol.schedule, use_au12=pol.direction))
            # FP32 mean projection followed by repeated FP32 residual additions.
            np.testing.assert_allclose(x.numpy(), ref.frames, atol=cfg.horizon*np.finfo('float32').eps)
            self.assertEqual([(s['selected'], s['scale']) for s in log],
                             [(s['selected'], s['scale']) for s in ref.history])
            for s in log:
                self.assertLessEqual(s['pixel_step'], s['pixel_cap'])
                self.assertLessEqual(s['action_step'], s['action_cap'])
            self.assertTrue(any(s['rejected_pixel'] for s in log))

    def test_no_target_no_gradient_and_selected_branch_training(self):
        p = Pattern()
        cfg = RefinementConfig(horizon=2, pixel_budget=1, action_budget=1, beta=1, tau_pixel=0, tau_loss=0)
        output, trace = restore(self.raw, self.low, self.box, Reader(), p, self.masks, 'blind4', cfg)
        self.assertFalse(output.requires_grad)
        self.assertIsNone(p.amplitude.grad)
        target = (self.raw - .01).clamp(0, 1)
        restore(self.raw, self.low, self.box, Reader(), p, self.masks, 'blind4', cfg, target=target)
        self.assertGreater(abs(p.amplitude.grad.item()), 0)
        self.assertTrue(all(s['event'] == 'accepted' for s in trace))

    def test_local_direction_selects_mouth_only_and_tail_can_stop(self):
        raw = torch.full((2, 3, 8, 8), .4)
        raw[1, :, :, :4] = .6
        low = torch.nn.functional.avg_pool2d(raw, 4)

        class Mouth(nn.Module):

            def forward(self, x):
                return x[:, :, :, :4].mean((1, 2, 3))[:, None].expand(-1, 8)

        class Edit(nn.Module):

            def forward(self, low, state, lo, hi):
                d = torch.zeros_like(state)
                d[1, :, :, :4] = -.08
                d[:, :, :, 4:] = .1
                return d

        lo = torch.full((2, 8), .4)
        hi = lo.clone()
        lo[1] = hi[1] = .55
        mouth = torch.zeros(2, 1, 8, 8)
        mouth[:, :, :, :4] = 1
        masks = (mouth, torch.zeros_like(mouth))
        cfg = RefinementConfig(horizon=1, pixel_budget=4, action_budget=4, beta=1, tau_pixel=0, tau_loss=0)
        run = lambda config, policy: restore(raw, low,
                                             (lo, hi), Mouth(), Edit(), masks, 'blind4', config, policy)
        _, full = run(cfg, POLICIES['full'])
        _, off = run(cfg, POLICIES['no_AU12'])
        self.assertEqual(full[0]['active_pairs'], 1)
        self.assertGreater(full[0]['rejected_direction'], 0)
        self.assertEqual(full[0]['selected'], 'mouth')
        self.assertEqual(off[0]['selected'], 'uniform')
        self.assertTrue(full[0]['direction_decision_changed'])
        _, cfg_off = run(replace(cfg, use_au12=False), POLICIES['full'])
        self.assertEqual(cfg_off[0]['selected'], 'uniform')
        kept, tail = run(replace(cfg, tau_pixel=10, tau_loss=10), POLICIES['full'])
        torch.testing.assert_close(kept.float(), raw)
        self.assertEqual(tail[0]['event'], 'tail')

    def test_rgb8_excess_after_rounding_and_exact_inclusive_boundary(self):
        low = torch.full((2, 3, 1, 1), 128/255, dtype=torch.float64)
        codes = torch.full((2, 3, 4, 4), 128.51, dtype=torch.float64)
        codes[:, :, 0, 0] = 127.70
        x = project(codes/255, low, 'mean4-rgb8')
        self.assertAlmostEqual(float(x.mean()*255), 128.459375)
        self.assertEqual(block_audit(rgb8_codes(x), low), (6, 6, .4375))
        codes.fill_(128)
        codes[..., :2] = 129
        self.assertEqual(block_audit(codes.byte(), low), (6, 0, 0.))
        np.testing.assert_array_equal(cell_contrast(codes[0].numpy()), np.ones((3, 1, 1)))

    def test_hold_classification(self):
        x = torch.full((2, 3, 4, 4), .5)
        low = torch.nn.functional.avg_pool2d(x, 4)
        mask = torch.zeros_like(x[:, :1])
        mask[..., :2] = 1
        box = (torch.zeros(2, 8), torch.ones(2, 8))
        cfg = RefinementConfig(horizon=4, early_stop=False, beta=1)
        def run(value, config):
            return restore(x, low, box, Reader(), lambda low, s, lo, hi: torch.full_like(s, value),
                           (mask, 1-mask), 'blockmean4', config)[1][-1]
        self.assertEqual(run(0., cfg)['termination'], 'zero_proposal')
        self.assertEqual(run(.125, cfg)['termination'], 'hold_preferred_to_feasible_change')
        self.assertFalse(run(.125, replace(cfg, pixel_budget=0))['feasible_nonzero'])

    def test_tail_continuation_observes_actual_fixed_depth(self):
        cfg = RefinementConfig(horizon=4, tau_pixel=2, tau_loss=2, beta=1)
        args = (self.raw, self.low, self.box, Reader(), Pattern(), self.masks, 'blind4', cfg)
        early, trace = restore(*args)
        final, fixed = restore(*args, POLICIES['fixed_depth'], audit_continuation=True, audit_rgb8=True)
        observed = torch.nn.functional.avg_pool2d((final-early).square(), 4).max().sqrt().item()
        self.assertEqual(trace[0]['event'], 'tail')
        self.assertGreater(observed, 0)
        self.assertAlmostEqual(observed, fixed[0]['continuation']['pixel_change'])
        self.assertLessEqual(observed, trace[0]['pixel_tail'])
        self.assertEqual(fixed[-1]['termination'], 'horizon')
        self.assertIn('rgb8_anchor_fail', fixed[-1]['rgb8_audit'])

    def test_length_alone_does_not_define_calibration_scope(self):
        row = SimpleNamespace(length=3, frame_ids=[1, 2, 3], source_row={'reference_window':'0'})
        clip = Clip('disfa', 's', 'c', 'test', 'blockmean4', row)
        cal = dict(dataset='disfa', protocol='blockmean4', calibration_lengths=[2, 3])
        self.assertFalse(prescribed_window(clip, 0, 3, cal))
        row.source_row['reference_window'] = '1'
        self.assertTrue(prescribed_window(clip, 0, 3, cal))
        self.assertFalse(prescribed_window(clip, 1, 2, cal))
        row.frame_ids[2] = 4
        self.assertFalse(prescribed_window(clip, 0, 3, cal))

    def test_mean_gain_cannot_hide_domain_regression_by_default(self):
        domains = {'a': dict(mse=.90, initial_mse=1.), 'b': dict(mse=1.005, initial_mse=1.),
                   'c': dict(mse=1., initial_mse=1.)}
        val, eligible = selection_score(domains, 0.)
        self.assertLess(val, 0)
        self.assertFalse(eligible)
        self.assertTrue(selection_score(domains, .01)[1])

    def test_only_train_rows_drawn_and_all_domains_contribute(self):
        clips = [
            Clip(d, str(i), str(i), s, 'blind4', None) for d in ('dfew', 'disfa', 'vfhq')
            for s in ('train', 'dev', 'test') for i in range(3)
        ]
        chosen = balanced_epoch(clips, 2, 1, 7) + balanced_epoch(clips, 2, 2, 7)
        self.assertTrue(all(c.split == 'train' for c in chosen))
        for d in ('dfew', 'disfa', 'vfhq'):
            ids = [c.name for c in chosen if c.domain == d]
            self.assertEqual(len(ids), 4)
            self.assertEqual(len(set(ids[:3])), 3)
