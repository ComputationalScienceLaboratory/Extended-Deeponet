import unittest

import torch
from torch import nn

from src.models.deeponet import DeepONetV2, ResidualDeepONet


class ResidualDeepONetTests(unittest.TestCase):
    def test_initial_prediction_is_dot_for_every_output(self):
        torch.manual_seed(7)
        control, point = torch.randn(5, 3), torch.randn(5, 2)
        for outputs in (1, 3):
            for normalized in (False, True):
                with self.subTest(outputs=outputs, normalized=normalized):
                    model = ResidualDeepONet(3, 2, 4, outputs, normalize_dot=normalized)
                    branch = model.branch_net(control).reshape(5, outputs, 4)
                    trunk = model.trunk_net(point)
                    expected = (branch * trunk[:, None, :]).sum(-1)
                    if normalized:
                        expected = expected / 2
                    torch.testing.assert_close(model(control, point), expected, atol=0, rtol=0)

    def test_correction_learns_and_weights_round_trip(self):
        torch.manual_seed(17)
        control, point, target = torch.randn(7, 3), torch.randn(7, 2), torch.randn(7, 3)
        model = ResidualDeepONet(3, 2, 4, 3, encoder_width=9, fusion_width=8, activation=nn.GELU)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        for step in range(2):
            optimizer.zero_grad()
            (model(control, point) - target).square().mean().backward()
            self.assertGreater(model.correction.output.weight.grad.abs().sum().item(), 0)
            self.assertGreater(model.branch_net.network[-1].weight.grad.abs().sum().item(), 0)
            self.assertGreater(model.trunk_net.network[-1].weight.grad.abs().sum().item(), 0)
            if step == 1:
                self.assertGreater(model.correction.hidden1.weight.grad.abs().sum().item(), 0)
            optimizer.step()
        restored = ResidualDeepONet(3, 2, 4, 3, encoder_width=9, fusion_width=8, activation=nn.GELU)
        restored.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(restored(control, point), model(control, point), rtol=0, atol=0)

    def test_grid_uses_same_fusion_as_individual_queries(self):
        torch.manual_seed(42)
        model = ResidualDeepONet(3, 2, 4, 2, encoder_width=8, fusion_width=8)
        control, points = torch.randn(3, 3), torch.randn(5, 2)
        # Include an active nonlinear correction in the comparison.
        nn.init.normal_(model.correction.output.weight)
        encoded = model.branch_net(control)
        grid = model.fuse(encoded[:, None, :], model.trunk_net(points))
        paired = torch.stack([model(c.expand(len(points), -1), points) for c in control])
        torch.testing.assert_close(grid, paired)

    def test_legacy_mlp_accepts_old_state_and_unpickled_layer(self):
        torch.manual_seed(32)
        model = DeepONetV2(3, 2, 5, 7, 3)
        # Legacy checkpoints had no configurable activation module.
        del model.combining_layer.activation
        control, point = torch.randn(4, 3), torch.randn(4, 2)
        features = torch.cat([model.branch_net(control), model.trunk_net(point)], dim=1)
        head = model.combining_layer
        expected = head.output(head.hidden2(head.hidden1(features).relu()).relu())
        restored = DeepONetV2(3, 2, 5, 7, 3)
        restored.load_state_dict(model.state_dict(), strict=True)
        for instance in (model, restored):
            torch.testing.assert_close(instance(control, point), expected, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
