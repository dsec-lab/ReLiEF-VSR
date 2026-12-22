"""Stage 1 numerical and causal regression tests; the independent cohort is never used here."""
import unittest
from dataclasses import replace

import torch
from torch.nn import functional as F

from relief.core.motion_detail import PhaseProposer
from relief.core.relief_vsr_core import RefinementConfig
from relief.core.shared_refinement import (
    FULL, POLICIES, budget_candidate, cells, penalties, project, rgb8_codes, rollout, training_objective)


class StageOne(unittest.TestCase):
    def setUp(self):
        self.x = torch.full((3, 3, 4, 8), .5)
        self.low = F.avg_pool2d(self.x, 4)
        self.box = (torch.zeros(3, 8), torch.ones(3, 8))
        self.stripe = torch.ones_like(self.x)
        self.stripe[..., 1::2] = -1.
        self.cfg = RefinementConfig(horizon=3, pixel_budget=.3, action_budget=1.,
                                    tau_loss=0., tau_pixel=0., beta=1.)

    def run_path(self, proposal, reader=None, cfg=None, **kwargs):
        if reader is None:
            reader = lambda x: x.new_full((len(x), 8), .5)
        return rollout(self.x, self.low, self.box, reader, proposal, (None, None),
                       'blockmean4', cfg or self.cfg, **kwargs)

    def test_terminal_loss_has_gradient_to_first_update(self):
        for cross_round in (True, False):
            params = torch.tensor([.008,.007,.006], requires_grad=True)
            calls = []
            def proposal(lr, state, lo, hi):
                i = len(calls)
                calls.append(i)
                return params[i] * self.stripe
            y, trace, objective = self.run_path(proposal, target=self.x, unroll=cross_round)
            self.assertEqual([r['event'] for r in trace], ['accepted']*3)
            if cross_round:
                terminal_gradient, = torch.autograd.grad(y[..., 0].mean(), params, retain_graph=True)
                torch.testing.assert_close(terminal_gradient, torch.ones_like(params))
                calls.clear()
                actual, _, _ = self.run_path(proposal)
                torch.testing.assert_close(actual, y.detach(), rtol=0, atol=0)
            else:
                self.assertFalse(y.requires_grad)
            self.assertTrue(torch.isfinite(objective))

    def test_weighted_loss_and_monotonicity_have_expected_gradients(self):
        base = torch.tensor([2., 1., 3.], requires_grad=True)
        actual = torch.tensor([1., .5, 2.5], requires_grad=True)
        loss = training_objective(base.unbind(), actual.unbind())
        self.assertAlmostEqual(loss.item(), 2.4, places=6)
        db, ds = torch.autograd.grad(loss, (base, actual))
        torch.testing.assert_close(db, torch.tensor([.2,.3,.5]))
        torch.testing.assert_close(ds, torch.tensor([0.,-.1,.1]))
        self.assertAlmostEqual(training_objective([base[0]], [actual[0]]).item(), 2.)
        # A two-round early stop renormalizes 0.2, 0.3; the states improved.
        self.assertAlmostEqual(training_objective(base[:2].unbind(), actual[:2].unbind()).item(), 1.4, places=6)

    def test_penalty_observes_accepted_path_including_hold(self):
        anchor = torch.tensor(.013, requires_grad=True)
        def proposal(low, state, lo, hi):
            return self.stripe * (anchor if torch.equal(state, self.x) else anchor*0.)
        y, trace, objective = self.run_path(proposal, target=self.x)
        self.assertEqual([r['event'] for r in trace], ['accepted','hold'])
        self.assertAlmostEqual(trace[1]['state_loss'], penalties(y,self.x).item())
        self.assertEqual(trace[0]['state_loss'], trace[1]['state_loss'])
        self.assertTrue(torch.isfinite(torch.autograd.grad(objective, anchor)[0]))

    def test_gate_is_observable_learnable_and_can_shrink_to_zero(self):
        torch.manual_seed(3)
        net = PhaseProposer(8,uses_motion=False)
        def proposal(frac):
            return net(self.low,self.x,*self.box,budget_fraction=frac,pixel_step=.04)
        a = proposal(.25)
        self.assertAlmostEqual(net.gate.bias.sigmoid().item(), 2./3, places=6)
        gradients = torch.autograd.grad(a.square().mean(),(net.gate.weight,net.gate.bias))
        self.assertGreater(gradients[0][0,-1].abs().item(), 0.)
        self.assertGreater(gradients[0][0,:-1].abs().sum().item(), 0.)
        with torch.no_grad():
            net.gate.bias.fill_(-15)
        b = proposal(.25)
        self.assertLess(b.abs().max().item(),a.abs().max().item()*1e-5)

    def test_budget_is_an_actual_input(self):
        model = PhaseProposer(8, uses_motion=False)
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.stem.weight[0, -1, 1, 1] = 1
            model.out.weight[3, 0, 1, 1] = 1
        a = model(self.low, self.x, *self.box, budget_fraction=.25, pixel_step=.05)
        b = model(self.low, self.x, *self.box, budget_fraction=.125, pixel_step=.05)
        self.assertGreater(a.abs().max(), b.abs().max())
        steps = []
        def watch(module, args, kwargs):
            steps.append((kwargs['budget_fraction'], kwargs['pixel_step']))
        h = model.register_forward_pre_hook(watch, with_kwargs=True)
        self.run_path(model)
        h.remove()
        self.assertEqual(steps, [(.25*.75**k, .3*(.25*.75**k)) for k in range(3)])

    def test_gamma_survives_action_veto_and_replays(self):
        p = torch.tensor([.12,.015], requires_grad=True)
        prop = lambda *args: self.stripe*p.repeat_interleave(4)
        reader = lambda x: x[:, 0, 0, 0:1].expand(-1, 8)
        for gamma, allowed in ((.5, .012), (.25, .006)):
            cfg = replace(self.cfg, horizon=1, pixel_budget=.08, action_budget=allowed*4)
            actual, trace, _ = self.run_path(prop, reader, cfg)
            candidate, _ = budget_candidate(self.x, project(self.x+prop(), self.low, 'blockmean4'), .02)
            self.assertGreater((reader(candidate)-reader(self.x)).abs().max(), allowed)
            self.assertGreater(trace[0]['rejected_action'], 0)
            self.assertEqual(trace[0]['gamma'], gamma)
            self.assertLessEqual(trace[0]['action_step'], allowed)
            torch.testing.assert_close(actual, self.x + gamma*(candidate-self.x), atol=0, rtol=0)
            y, _, loss = self.run_path(prop, reader, cfg, target=self.x)
            torch.testing.assert_close(y, actual, atol=0, rtol=0)
            self.assertTrue(torch.isfinite(torch.autograd.grad(loss, p)[0]).all())

    def test_local_conflict_can_keep_small_detail(self):
        for swap in (False, True):
            for fine in (.008,.015):
                amp = torch.tensor([.12, fine])
                truth = torch.tensor([.025, fine])
                if swap:
                    amp, truth = amp.flip((0,)), truth.flip((0,))
                prop = lambda *args: self.stripe * amp.repeat_interleave(4)
                target = self.x + self.stripe * truth.repeat_interleave(4)
                cfg = replace(self.cfg, horizon=1, pixel_budget=.08)
                full, trace, _ = self.run_path(prop, cfg=cfg, policy=FULL)
                grid, _, _ = self.run_path(prop, cfg=cfg, policy=POLICIES['grid_only'])
                self.assertEqual(trace[0]['gamma'], 1.)
                self.assertLess((full-target).square().mean(), (grid-target).square().mean())

    def test_equal_means_zero_dc_and_nonzero_detail(self):
        dc = torch.tensor(.04, requires_grad=True)
        detail = torch.tensor(.03, requires_grad=True)
        y = project(self.x+dc+detail*self.stripe, self.low, 'blockmean4')
        torch.testing.assert_close(y, self.x+detail*self.stripe, atol=3e-7, rtol=0)
        gdc, gdetail = torch.autograd.grad(y[..., 0].mean(), (dc,detail))
        self.assertLess(abs(gdc.item()), 1e-6)
        self.assertAlmostEqual(gdetail.item(), 1., places=5)

    def test_fp32_vs_double_blocks_saturation_and_tiny_caps(self):
        rng = torch.Generator().manual_seed(9341)
        raw = torch.randn(3,3,16,16,generator=rng)*2.
        low = torch.rand(3,3,4,4,generator=rng)
        low[0,0,0,:2] = torch.tensor([0.,1.])
        for protocol in ('blockmean4','mean4-rgb8','blind4'):
            actual = project(raw,low,protocol)
            ref = project(raw.double(),low.double(),protocol)
            self.assertEqual(actual.dtype, torch.float32)
            torch.testing.assert_close(actual,ref.float(),atol=5e-7,rtol=0)
            self.assertTrue(((actual>=0)&(actual<=1)).all())
            if protocol != 'blind4':
                tol = .5/255 if protocol=='mean4-rgb8' else 0.
                self.assertLessEqual((F.avg_pool2d(actual,4)-low).abs().max(),tol+3e-7)
            goal = project(-raw,low,protocol)
            for cap in (0.,1e-10,1e-6,.02):
                b,_ = budget_candidate(actual,goal,cap)
                d,_ = budget_candidate(actual.double(),goal.double(),cap)
                # A single phase can carry four times the cell RMS. Account
                # for the documented inward margin and final FP32 addition.
                tol = (4*(1+8*cap)+1)*torch.finfo(b.dtype).eps
                torch.testing.assert_close(b,d.float(),atol=tol,rtol=0)
                self.assertLessEqual(cells(b-actual).square().mean(1).sqrt().max(), cap)
                torch.testing.assert_close(b,project(b,low,protocol),atol=4e-7,rtol=0)

    def test_rgb8_all_halves_and_immediate_float_neighbors(self):
        v = (torch.arange(255, dtype=torch.float32)+.5)/255
        sample = torch.cat((v, torch.nextafter(v, torch.zeros_like(v)),
                            torch.nextafter(v, torch.ones_like(v)), torch.tensor([-1.,0.,1.,2.])))
        truth = (sample.double().clamp(0,1)*255).round().byte()
        torch.testing.assert_close(rgb8_codes(sample),truth)
