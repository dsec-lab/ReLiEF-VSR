"""Deterministic checks for the block-mean reference backend; no weights needed."""
import itertools
import unittest
from dataclasses import replace

import numpy as np

from relief.core import relief_vsr_core as core


def make_example():
    frames = np.full((2, 1, 4, 8), 0.5)
    halves = np.tile([1., 1., -1., -1.], (4, 1))
    frames[0, 0, :, 4:] += 0.2 * halves
    frames[1, 0, :, 4:] -= 0.2 * halves
    residual = np.zeros_like(frames)
    residual[:, 0, :, :4] = 0.1 * halves
    residual[1, 0, :, 4:] = 0.15 * halves
    lower = np.array([[0.65], [0.25]])
    upper = np.array([[0.75], [0.35]])
    mouth = np.zeros_like(frames)
    mouth[:, :, :, 4:] = 1
    read = lambda x: x[:, :, 0, 4]
    return frames, residual, lower, upper, mouth, read


class ReferenceCoreTests(unittest.TestCase):
    def test_projection_and_box(self):
        rng = np.random.default_rng(17)
        raw = rng.normal(0.5, 1.5, (2, 3, 8, 8))
        y = rng.uniform(size=(2, 3, 2, 2))
        y[0, 0, 0, :] = (0, 1)
        projected = core.project_blocks(raw, y)
        np.testing.assert_allclose(core.block_mean(projected), y, atol=1e-14, rtol=0)
        self.assertTrue(np.all((0 <= projected) & (projected <= 1)))
        np.testing.assert_allclose(core.project_blocks(projected, y), projected, atol=1e-14, rtol=0)
        # Test projection optimality by the variational inequality with random feasible clips.
        for _ in range(5):
            feasible = core.project_blocks(rng.normal(size=raw.shape), y)
            self.assertLessEqual(np.sum((raw - projected) * (feasible - projected)), 1e-12)

    def test_action_box_against_exhaustive_vertices(self):
        rng = np.random.default_rng(61)
        for t in (1, 3):
            shape = (t, 2)
            z, z0, a1, a2 = rng.uniform(size=(4, *shape))
            lower, upper = np.minimum(a1, a2), np.maximum(a1, a2)
            values, changes = [], []
            def loss(v):
                return np.mean(v ** 2) + (0.7 * np.mean(np.diff(v, axis=0) ** 2) if t > 1 else 0)
            for bits in itertools.product((0, 1), repeat=z.size):
                a = np.where(np.reshape(bits, shape), upper, lower)
                values.append(loss(z - a))
                changes.append(values[-1] - loss(z0 - a))
            self.assertAlmostEqual(core.worst_excess(z, z0, lower, upper, 0.7), max(changes))
            self.assertAlmostEqual(core.box_radius(z, lower, upper, 0.7), np.sqrt(max(values)))

    def test_local_rule_and_regional_choice(self):
        x, delta, lo, hi, mouth, read = make_example()
        cfg = core.RefinementConfig(horizon=1, au12_index=0, decay=0.5, pixel_budget=1,
                                    action_budget=1, beta=1, early_stop=False)
        args = (x, core.block_mean(x), lo, hi, read, lambda state, k: delta, mouth, 1 - mouth)
        regional = core.refine(*args, config=cfg)
        uniform = core.refine(*args, config=cfg, mode="dense_uniform")
        self.assertEqual(regional.stop_reason, "round_cap")
        self.assertEqual(regional.history[0]["selected"], "mouth")
        self.assertEqual(regional.history[0]["active_pairs"], 1)
        self.assertEqual(regional.history[0]["scale"], 1)
        self.assertGreater(regional.frames[0, 0, 0, 0], uniform.frames[0, 0, 0, 0])
        self.assertLessEqual(np.diff(read(regional.frames), axis=0).item(), -0.30)
        overlap = core.refine(x, core.block_mean(x), lo * 0, hi * 0 + 1, read,
                              lambda state, k: delta, mouth, 1 - mouth, config=cfg)
        self.assertEqual(overlap.history[0]["active_pairs"], 0)
        self.assertEqual(overlap.history[0]["selected"], "uniform")
        self.assertEqual(overlap.action_calls, 2)

    def test_hold_reasons(self):
        x = np.full((2, 1, 4, 4), 0.5)
        read = lambda v: v[:, :, 0, 0]
        mask = np.zeros_like(x)
        mask[:, :, :, :2] = 1
        args = (x, core.block_mean(x), np.zeros((2, 1)), np.ones((2, 1)), read)
        cfg = core.RefinementConfig(au12_index=0, beta=1, early_stop=False)
        zero = core.refine(*args, lambda v, k: np.zeros_like(v), mask, 1-mask, config=cfg)
        self.assertEqual(zero.stop_reason, "no_admissible_change")
        preferred = core.refine(*args, lambda v, k: np.full_like(v, 0.125), mask, 1-mask, config=cfg)
        self.assertEqual(preferred.stop_reason, "zero_preferred")
        self.assertTrue(preferred.history[0]["feasible_nonzero"])

    def test_finite_tail_against_continuation(self):
        x = np.full((2, 1, 4, 4), 0.5)
        initial = x.copy()
        observed = core.block_mean(x)
        lo, hi = np.zeros((2, 1)), np.ones((2, 1))
        read = lambda v: v[:, :, 0, 0]
        depth, decay, budget = 4, 0.5, 0.25
        residual = np.broadcast_to(np.array([0.125, 0.125, -0.125, -0.125]), x.shape)
        proposal = lambda v, k: residual * decay ** k
        settings = dict(au12_index=0, horizon=depth, decay=decay, pixel_budget=budget,
                        action_budget=budget, beta=1, tau_pixel=0.06, tau_loss=1)
        args = (x, observed, lo, hi, read, proposal)
        stopped = core.refine(*args, config=core.RefinementConfig(**settings))
        all_rounds = core.refine(*args, config=core.RefinementConfig(**settings, early_stop=False))
        self.assertEqual(stopped.stop_reason, "tail")
        self.assertEqual(all_rounds.stop_reason, "round_cap")
        terminal = stopped.history[-1]
        self.assertEqual(terminal["round"], 2)
        self.assertAlmostEqual(terminal["pixel_tail"], budget * (decay ** 2 - decay ** depth))
        self.assertLessEqual(abs(np.mean(all_rounds.frames[..., :2] - stopped.frames[..., :2]) -
                                 np.mean(all_rounds.frames[..., 2:] - stopped.frames[..., 2:])),
                             2 * terminal["pixel_tail"])
        np.testing.assert_array_equal(initial, x)

    def test_development_uniform_grid(self):
        dense = core._scales(12, "dense_uniform", 24)
        ordinary = core._scales(12, "uniform")
        self.assertEqual(len(dense), 24)
        self.assertTrue(np.all(np.diff(dense) < 0))
        self.assertTrue(set(ordinary) <= set(dense))

    def test_equal_total_budget_schedules_in_the_selector(self):
        x = np.full((2, 1, 4, 4), 0.5)
        delta = np.broadcast_to([0.09375, 0.09375, -0.09375, -0.09375], x.shape)
        args = (x, core.block_mean(x), np.zeros((2, 1)), np.ones((2, 1)),
                lambda v: v[:, :, 0, 0], lambda v, k: delta)
        cfg = core.RefinementConfig(horizon=4, decay=0.5, au12_index=0, beta=1,
                                    pixel_budget=0.25, action_budget=0.375, early_stop=False)
        expected_fractions = {"geometric": [0.5, 0.25, 0.125, 0.0625],
                              "constant": [0.9375 / 4] * 4}
        for schedule, fractions in expected_fractions.items():
            config = replace(cfg, schedule=schedule)
            whole = core.refine(*args, config=config)
            self.assertEqual(whole.stop_reason, "round_cap")
            self.assertEqual(len(whole.history), 4)
            for k, row in enumerate(whole.history):
                self.assertEqual(row["schedule"], schedule)
                self.assertEqual(row["event"], "accepted")
                for key, budget in (("pixel", cfg.pixel_budget), ("action", cfg.action_budget)):
                    self.assertEqual(row[key + "_cap"], budget * fractions[k])
                    self.assertEqual(row[key + "_tail"], budget * sum(fractions[k:]))
                    self.assertLessEqual(row[key + "_step"], row[key + "_cap"])
            # The first 0.09375 correction fits the geometric cap (0.125);
            # the constant control has only 0.05859375 and must halve it.
            self.assertEqual(whole.history[0]["scale"], 1 if schedule == "geometric" else 0.5)
            # Remove pixel pressure and force the same decision using the AU cap alone.
            action_only = core.refine(*args, config=replace(config, pixel_budget=1, action_budget=0.25),
                                      max_rounds=1)
            self.assertEqual(action_only.history[0]["scale"], whole.history[0]["scale"])
            self.assertGreater(action_only.history[0]["pixel_cap"], 0.09375)
            prefix = core.refine(*args, config=config, max_rounds=2)
            self.assertEqual(prefix.stop_reason, "rollout_limit")
            self.assertEqual(prefix.history, whole.history[:2])
            stopped = core.refine(*args, config=replace(config, early_stop=True,
                                                        tau_pixel=0.06, tau_loss=1))
            self.assertEqual(stopped.stop_reason, "tail")
            self.assertEqual(stopped.history[-1]["round"], 2 if schedule == "geometric" else 3)
            block_rms = np.sqrt(np.mean((stopped.frames - whole.frames) ** 2, axis=(-2, -1)))
            self.assertLessEqual(block_rms.max(), stopped.history[-1]["pixel_tail"])

    def test_schedule_validation_and_single_round(self):
        with self.assertRaisesRegex(ValueError, "schedule"):
            core.RefinementConfig(schedule="cosine")
        self.assertEqual(core.RefinementConfig().schedule, "geometric")
        x, delta, lo, hi, mouth, read = make_example()
        args = (x, core.block_mean(x), lo, hi, read, lambda v, k: delta, mouth, 1 - mouth)
        cfg = core.RefinementConfig(horizon=1, au12_index=0, beta=1)
        geometric = core.refine(*args, config=cfg)
        constant = core.refine(*args, config=replace(cfg, schedule="constant"))
        np.testing.assert_array_equal(geometric.frames, constant.frames)
        for key in ("pixel_cap", "action_cap", "pixel_tail", "action_tail", "loss_tail", "event"):
            self.assertEqual(geometric.history[0][key], constant.history[0][key])

    def test_input_failures(self):
        x, delta, lo, hi, _, read = make_example()
        with self.assertRaises(ValueError):
            core.project_blocks(x, np.full((2, 1, 1, 2), np.nan))
        with self.assertRaises(ValueError):
            core.refine(x, core.block_mean(x), hi, lo, read, lambda state, k: delta)


if __name__ == "__main__":
    unittest.main()
