import unittest
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from relief.core.basicvsr_backbone import build_basicvsr
from relief.core.motion_detail import PhaseProposer, motion_evidence
from relief.core.relief_vsr_core import RefinementConfig
from relief.core.shared_refinement import FULL, POLICIES, budget_candidate, project, restore
from relief.core.shared_refinement import penalties


class NetworkMechanisms(unittest.TestCase):
    def test_backbone_returns_same_output_and_two_directed_flows(self):
        class Sentinel(nn.Module):
            def forward(self, target, source):
                return (source-target)[:, :1].expand(-1, 2, -1, -1)
        net = build_basicvsr(4, 1, backend='upstream').eval()
        net.spynet = Sentinel()
        x = torch.rand(1, 3, 3, 34, 37)
        with torch.no_grad():
            result, prev, nxt = net(x, return_flows=True)
            torch.testing.assert_close(result, net(x), atol=0, rtol=0)
        torch.testing.assert_close(nxt[:, :, :1], x[:, 1:, :1] - x[:, :-1, :1])
        torch.testing.assert_close(prev, -nxt)

    def test_subpixel_motion_cycle_and_endpoints(self):
        low = torch.full((2, 3, 4, 5), .5)
        initial = torch.full((2, 3, 16, 20), .5)
        initial[1, :, 8, 9] += .2
        nxt = torch.zeros(1, 2, 4, 5)
        nxt[:, 0] = .25
        motion = motion_evidence(low, initial, -nxt, nxt)
        aligned = F.pixel_shuffle(motion[:, :48], 4)
        self.assertAlmostEqual(aligned[0, 0, 8, 8].item(), .1, places=6)
        self.assertAlmostEqual(aligned[0, 0, 8, 9].item(), 0., places=6)
        self.assertLessEqual(motion[:, 48].max().item(), .5)  # one neighbour at each endpoint
        bad = motion_evidence(low, initial, -nxt + 4, nxt)
        self.assertLess(bad[0, 48, 2, 2].item(), motion[0, 48, 2, 2].item()/1000)
        outside = motion_evidence(low, initial, nxt+100, nxt+100)
        self.assertEqual(outside.abs().max().item(), 0.)

    def test_phase_head_can_represent_intra_cell_detail(self):
        net = PhaseProposer(8, uses_motion=False)
        low = torch.full((2, 3, 3, 4), .5)
        x = F.interpolate(low, scale_factor=4, mode='nearest')
        box = low.new_ones((2, 8))
        with torch.no_grad():
            net.out.weight.zero_()
            net.out.bias.zero_()
            net.out.bias[3] = 1.
        detail = net(low, x, box, box)
        expected = .05 * (2./3) * (15./16) * torch.tanh(torch.tensor(1.)).item()
        self.assertAlmostEqual(detail[0, 0, 0, 0].item(), expected, places=7)
        self.assertLess(detail[0, 0, 0, 1].item(), 0.)
        self.assertLess(F.avg_pool2d(detail, 4).abs().max().item(), 1e-8)

    def test_cell_projection_gradients_and_three_observation_sets(self):
        torch.manual_seed(82)
        low = torch.rand(2, 3, 2, 3).double()*.4+.3
        raw = torch.rand(2, 3, 8, 12).double()
        for protocol in ('blockmean4', 'mean4-rgb8', 'blind4'):
            state = project(raw, low, protocol)
            goal = project(raw.roll(1, -1), low, protocol)
            candidate, _ = budget_candidate(state, goal, .034)
            peak = F.avg_pool2d((candidate-state).square(), 4).max().sqrt().item()
            self.assertLessEqual(peak, .034)
            torch.testing.assert_close(project(candidate, low, protocol), candidate, atol=1e-12, rtol=0)
        state = torch.full((1, 1, 4, 8), .5, dtype=torch.float64)
        goal = state.clone()
        goal[..., :4] += .12
        goal.requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(lambda g: budget_candidate(state, g, .02)[0], (goal,)))

    def test_local_budget_improves_detail_and_respects_action_veto(self):
        state = torch.full((2, 3, 4, 8), .5)
        low = F.avg_pool2d(state, 4)
        box = (low.new_zeros(2, 8), low.new_ones(2, 8))
        pattern = torch.ones_like(state)
        pattern[..., ::2] = -1.
        amplitude = torch.where(torch.arange(8) < 4, .12, .015)
        proposal = lambda *_: pattern*amplitude
        reader = lambda x: x.new_full((len(x), 8), .5)
        cfg = RefinementConfig(horizon=1, pixel_budget=.08, tau_pixel=0, tau_loss=0, beta=1.)
        args = (state, low, box, reader, proposal, (None, None), 'blockmean4', cfg)
        local, trace = restore(*args)
        grid, _ = restore(*args, POLICIES['grid_only'])
        truth = state + pattern * torch.where(torch.arange(8) < 4, .025, .015)
        self.assertTrue(trace[0]['selected_budget'])
        self.assertLess((local-truth).square().mean(), (grid-truth).square().mean())
        torch.testing.assert_close(local[..., 4:].float(), truth[..., 4:])
        locked_reader = lambda x: x[:, 0, 0, 0:1].expand(-1, 8)
        kept, veto = restore(state, low, box, locked_reader, proposal, (None, None), 'blockmean4',
                            replace(cfg, action_budget=10, beta=0), FULL)
        self.assertGreater(veto[0]['budget_trials'], 0)
        self.assertGreater(veto[0]['rejected_anchor'], 0)
        torch.testing.assert_close(kept, state)

    def test_selected_branch_replays_the_same_per_cell_gradient(self):
        state = torch.full((2,3,4,8), .5)
        lr = F.avg_pool2d(state,4)
        sign = torch.ones_like(state)
        sign[..., ::2] = -1
        p = nn.Parameter(torch.tensor([.12, .015]))
        def residual(*unused):
            return sign * p.repeat_interleave(4)
        cfg = RefinementConfig(horizon=1, pixel_budget=.08, tau_pixel=0, tau_loss=0, beta=1.)
        target = state + sign * .03
        reader = lambda x: x.new_full((len(x),8), .5)
        value, trace = restore(state, lr, (lr.new_zeros(2,8),lr.new_ones(2,8)), reader,
                               residual, (None,None), 'blind4', cfg, target=target)
        self.assertTrue(trace[0]['selected_budget'])
        measured = p.grad.clone()
        p.grad = None
        full = state + residual()
        # Positive stripe amplitudes have block RMS exactly equal to amplitude.
        applied = state + sign * p.clamp(max=.02).repeat_interleave(4)
        torch.testing.assert_close(applied, value, atol=1e-7, rtol=0)
        ((penalties(full,target) + penalties(applied,target))/2).backward()
        torch.testing.assert_close(measured, p.grad, atol=1e-7, rtol=1e-5)
