import math
import unittest
from unittest.mock import patch

import torch

from src.models.deeponet import PeriodicHarmonicSkip, PeriodicShiftResidualDeepONet


class PeriodicShiftTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(15)
        self.shifts = torch.tensor([-0.25, 0.123, 0.65], dtype=torch.float64)
        self.positions = torch.arange(24, dtype=torch.float64) / 24
        self.phase = math.tau * (self.positions - self.shifts[:, None])

    def test_initial_readout_is_exactly_the_skip_and_uses_signed_sines(self):
        model = PeriodicShiftResidualDeepONet(harmonics=3, fusion_width=7).double()
        expected_count = 7**2 + (2 * 3 + 3) * 7 + 2 * 3 + 2
        self.assertEqual(sum(p.numel() for p in model.parameters()), expected_count)
        torch.testing.assert_close(model.skip.residual_scale.item(), 1.0)
        with torch.no_grad():
            model.skip.coefficients.copy_(torch.tensor([1., -2., 0., 0.5, 0., -0.75]))
            model.skip.bias.fill_(-0.25)
        skip = model.skip.forward_grid(self.shifts, self.positions)
        expected = (self.phase.cos() - 2 * (2 * self.phase).cos()
                    + 0.5 * self.phase.sin() - 0.75 * (3 * self.phase).sin() - 0.25)
        torch.testing.assert_close(skip, expected, rtol=1e-13, atol=1e-13)
        torch.testing.assert_close(model.forward_grid(self.shifts, self.positions), skip, rtol=0, atol=0)

    def test_active_correction_is_invariant_to_simultaneous_translation(self):
        model = PeriodicShiftResidualDeepONet(3, 5).double()
        torch.nn.init.normal_(model.correction.output.weight)
        shifts = self.shifts.detach().requires_grad_()
        positions = self.positions[:3].detach().requires_grad_()
        paired = model(shifts, positions)
        offsets = torch.tensor([0.2, -3.124, 1.7], dtype=torch.float64)
        torch.testing.assert_close(model(shifts + offsets, positions + offsets), paired)
        torch.testing.assert_close(model(shifts + 2, positions - 3), paired)
        grad_shift, grad_position = torch.autograd.grad(paired.sum(), (shifts, positions))
        torch.testing.assert_close(grad_shift, -grad_position)
        self.assertGreater(grad_shift.abs().sum().item(), 0)

    def test_cartesian_grid_encodes_each_axis_once_and_matches_cached_queries(self):
        model = PeriodicShiftResidualDeepONet(3, 8).double()
        torch.nn.init.normal_(model.correction.output.weight)
        with patch.object(model.skip, "_embed", wraps=model.skip._embed) as embed:
            grid = model.forward_grid(self.shifts[:, None], self.positions[:, None])
        self.assertEqual([call.args[0].numel() for call in embed.call_args_list], [3, 24])
        cached = model.fuse(model.encode(self.shifts)[:, None], model.encode(self.positions))
        paired = model(self.shifts[:, None], self.positions)
        torch.testing.assert_close(grid, cached)
        torch.testing.assert_close(grid, paired)
        self.assertEqual(tuple(model.forward_grid(0.3, 0.1).shape), (1, 1))
        self.assertEqual(tuple(model(0.3, 0.1).shape), ())

    def test_asymmetric_training_profile_fit_and_scale_floor(self):
        skip = PeriodicHarmonicSkip(2).double()
        target = 0.25 + self.phase.cos() + 0.5 * (2 * self.phase).sin()
        scale = skip.fit_grid(self.shifts, self.positions, target)
        self.assertEqual(scale.item(), 1e-7)
        self.assertFalse(any(p.requires_grad for p in skip.parameters()))
        torch.testing.assert_close(skip.coefficients, torch.tensor([1., 0., 0., 0.5]).double())
        test_shifts = torch.tensor([0.481, 0.82], dtype=torch.float64)
        phase = math.tau * (self.positions - test_shifts[:, None])
        torch.testing.assert_close(skip.forward_grid(test_shifts, self.positions),
                                   0.25 + phase.cos() + 0.5 * (2 * phase).sin())
        # A constant field also has a finite correction scale.
        skip.fit_grid(self.shifts[:1], self.positions[:1], torch.ones(1, 1), freeze=False)
        self.assertEqual(skip.residual_scale.item(), 1e-7)
        self.assertTrue(all(p.requires_grad for p in skip.parameters()))

    def test_measured_rms_scales_the_trainable_residual_and_round_trips(self):
        model = PeriodicShiftResidualDeepONet(2, 5).double()
        target = self.phase.sin() + 0.4 * (5 * self.phase).cos()
        scale = model.fit_skip(self.shifts, self.positions, target[..., None])
        self.assertAlmostEqual(scale.item(), 0.4 / math.sqrt(2), places=12)
        baseline = model.skip.forward_grid(self.shifts, self.positions)
        torch.testing.assert_close(baseline, self.phase.sin())
        prediction = model.forward_grid(self.shifts, self.positions)
        torch.testing.assert_close(prediction, baseline, rtol=0, atol=0)
        loss = ((prediction - target) / scale).square().mean()
        loss.backward()
        self.assertIsNone(model.skip.coefficients.grad)
        self.assertGreater(model.correction.output.weight.grad.abs().sum().item(), 0)
        with torch.no_grad():
            model.correction.output.bias.fill_(0.75)
        expected = baseline + 0.75 * scale
        torch.testing.assert_close(model.forward_grid(self.shifts, self.positions), expected)
        restored = PeriodicShiftResidualDeepONet(2, 5).double()
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(restored.forward_grid(self.shifts, self.positions), expected)


if __name__ == "__main__":
    unittest.main()
