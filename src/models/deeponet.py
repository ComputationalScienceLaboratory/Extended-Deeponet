import math

import torch
import torch.nn as nn
from .branch_network import BranchNetwork
from .trunk_network import TrunkNetwork
from .ternary_network import CombiningNetwork


class ResidualDeepONet(nn.Module):
    """A per-output dot product plus an MLP correction initialized to zero."""

    def __init__(
        self, branch_input_size, trunk_input_size, latent_size, output_size=1, *,
        encoder_width=128, fusion_width=128, activation=nn.ReLU, normalize_dot=False,
    ):
        super().__init__()
        if min(branch_input_size, trunk_input_size, latent_size, output_size,
               encoder_width, fusion_width) < 1:
            raise ValueError("Input, latent, output and hidden sizes must all be positive.")
        self.latent_size = latent_size
        self.output_size = output_size
        self.dot_scale = latent_size ** -0.5 if normalize_dot else 1.0
        self.branch_net = BranchNetwork(
            branch_input_size, output_size * latent_size, encoder_width, activation=activation
        )
        self.trunk_net = TrunkNetwork(
            trunk_input_size, latent_size, encoder_width, activation=activation
        )
        self.dot_bias = nn.Parameter(torch.zeros(output_size))
        self.correction = CombiningNetwork(
            (output_size + 1) * latent_size, fusion_width, fusion_width, output_size,
            activation=activation,
        )
        nn.init.zeros_(self.correction.output.weight)
        nn.init.zeros_(self.correction.output.bias)

    def fuse(self, branch_features, trunk_features):
        """Combine precomputed features with broadcastable leading dimensions."""
        if branch_features.shape[-1] != self.output_size * self.latent_size:
            raise ValueError("Expected one branch feature vector per output.")
        if trunk_features.shape[-1] != self.latent_size:
            raise ValueError("Expected a shared trunk vector of length latent_size.")
        batch_shape = torch.broadcast_shapes(branch_features.shape[:-1], trunk_features.shape[:-1])
        branch = branch_features.expand(*batch_shape, branch_features.shape[-1])
        trunk = trunk_features.expand(*batch_shape, self.latent_size)
        heads = branch.unflatten(-1, (self.output_size, self.latent_size))
        dot = (heads * trunk.unsqueeze(-2)).sum(dim=-1)
        correction = self.correction(torch.cat((branch, trunk), dim=-1))
        return dot * self.dot_scale + self.dot_bias + correction

    def forward(self, control, point):
        return self.fuse(self.branch_net(control), self.trunk_net(point))


class PeriodicHarmonicSkip(nn.Module):
    """A trainable Fourier series in the relative position of two unit-period inputs."""

    def __init__(self, harmonics=8):
        super().__init__()
        if harmonics < 1:
            raise ValueError("harmonics must be positive.")
        self.harmonics = harmonics
        self.register_buffer("modes", torch.arange(1, harmonics + 1))
        self.register_buffer("residual_scale", torch.ones(()))
        self.coefficients = nn.Parameter(torch.empty(2 * harmonics))
        self.bias = nn.Parameter(torch.zeros(()))
        nn.init.uniform_(self.coefficients[:harmonics], -1 / math.sqrt(harmonics), 1 / math.sqrt(harmonics))
        nn.init.zeros_(self.coefficients[harmonics:])

    @staticmethod
    def _embed(coordinates, modes):
        phase = (coordinates.remainder(1).unsqueeze(-1) * math.tau) * modes
        return torch.stack((phase.cos(), phase.sin()), dim=-1)

    def encode(self, coordinates):
        """Map scalar shifts or positions of shape [...] to unit vectors [..., K, 2]."""
        coordinates = torch.as_tensor(
            coordinates, dtype=self.coefficients.dtype, device=self.coefficients.device
        )
        return self._embed(coordinates, self.modes)

    def relative_features(self, shift_features, position_features):
        """Return K relative cosines followed by K sines for broadcastable encodings."""
        expected = (self.harmonics, 2)
        if shift_features.shape[-2:] != expected or position_features.shape[-2:] != expected:
            raise ValueError("Each encoding must end in (harmonics, 2).")
        cos_shift, sin_shift = shift_features.unbind(dim=-1)
        cos_position, sin_position = position_features.unbind(dim=-1)
        # Dot products and signed areas give cos(x-c) and sin(x-c) for each mode.
        relative_cos = cos_position * cos_shift + sin_position * sin_shift
        relative_sin = sin_position * cos_shift - cos_position * sin_shift
        return torch.cat((relative_cos, relative_sin), dim=-1)

    def _grid_features(self, shifts, positions, *, dtype, device):
        modes = self.modes.to(device=device)

        def encode_axis(coordinates):
            axis = torch.as_tensor(coordinates, dtype=dtype, device=device)
            if axis.ndim == 2 and axis.shape[1] == 1:
                axis = axis.squeeze(1)
            if axis.ndim > 1:
                raise ValueError("Each grid axis must be a scalar, vector, or column vector.")
            return self._embed(axis.reshape(-1), modes)

        branch, trunk = encode_axis(shifts), encode_axis(positions)
        return self.relative_features(branch[:, None], trunk)

    def grid_features(self, shifts, positions):
        """Encode each shift and position once and return [shifts, points, 2K] features."""
        return self._grid_features(
            shifts, positions, dtype=self.coefficients.dtype, device=self.coefficients.device
        )

    def readout(self, relative_features):
        return (relative_features * self.coefficients).sum(dim=-1) + self.bias

    def forward(self, shift, position):
        return self.readout(self.relative_features(self.encode(shift), self.encode(position)))

    def forward_grid(self, shifts, positions):
        return self.readout(self.grid_features(shifts, positions))

    @torch.no_grad()
    def fit_grid(self, shifts, positions, targets, *, freeze=True):
        """Fit physical-unit training targets [shifts, points] and return their residual RMS."""
        features = self._grid_features(shifts, positions, dtype=torch.float64, device="cpu")
        target = torch.as_tensor(targets, dtype=torch.float64, device="cpu")
        if target.ndim == 3 and target.shape[-1] == 1:
            target = target.squeeze(-1)
        if target.shape != features.shape[:-1] or target.numel() == 0:
            raise ValueError("targets must be a nonempty [number of shifts, number of positions] grid.")
        if not torch.isfinite(features).all() or not torch.isfinite(target).all():
            raise ValueError("Training coordinates and targets must be finite.")
        target = target.reshape(-1)
        design = torch.cat((features.flatten(0, 1), torch.ones_like(target[:, None])), dim=-1)
        # The CPU SVD also handles rank-deficient sampling grids.
        weights = torch.linalg.lstsq(design, target, driver="gelsd").solution
        scale = (design @ weights - target).square().mean().sqrt().clamp_min(1e-7)
        self.coefficients.copy_(weights[:-1])
        self.bias.copy_(weights[-1])
        self.residual_scale.copy_(scale)
        self.requires_grad_(not freeze)
        return self.residual_scale


class PeriodicShiftResidualDeepONet(nn.Module):
    """A translation-invariant harmonic skip plus a zero-initialized nonlinear correction."""

    def __init__(self, harmonics=8, fusion_width=32):
        super().__init__()
        if fusion_width < 1:
            raise ValueError("fusion_width must be positive.")
        self.skip = PeriodicHarmonicSkip(harmonics)
        self.correction = CombiningNetwork(
            2 * harmonics, fusion_width, fusion_width, 1, activation=nn.GELU
        )
        nn.init.zeros_(self.correction.output.weight)
        nn.init.zeros_(self.correction.output.bias)

    def encode(self, coordinates):
        return self.skip.encode(coordinates)

    def _predict(self, relative_features):
        residual = self.correction(relative_features).squeeze(-1)
        return self.skip.readout(relative_features) + self.skip.residual_scale * residual

    def fuse(self, shift_features, position_features):
        """Predict from cached shift and position encodings with broadcastable leading shapes."""
        return self._predict(self.skip.relative_features(shift_features, position_features))

    def forward(self, shift, position):
        """Predict one scalar per broadcast pair of shifts and positions."""
        return self.fuse(self.encode(shift), self.encode(position))

    def forward_grid(self, shifts, positions):
        """Evaluate the Cartesian grid using one encoding for each shift and position."""
        return self._predict(self.skip.grid_features(shifts, positions))

    def fit_skip(self, shifts, positions, targets, *, freeze=True):
        """Fit only the harmonic skip and update its persistent residual scale."""
        return self.skip.fit_grid(shifts, positions, targets, freeze=freeze)


# The older public names are also used by saved experiments and checkpoints.
ResidualEDeepONet = ResidualDeepONet
PeriodicShiftResidualEDeepONet = PeriodicShiftResidualDeepONet


class DeepONetV2(nn.Module):
    def __init__(self, branch_input_size, trunk_input_size, branch_output_size, trunk_output_size, output_size):
        super(DeepONetV2, self).__init__()
        self.branch_net = BranchNetwork(input_size=branch_input_size, output_size=branch_output_size)
        self.trunk_net = TrunkNetwork(input_size=trunk_input_size, output_size=trunk_output_size)
        self.combining_layer = CombiningNetwork(branch_output_size + trunk_output_size, hidden_size1 = 128, hidden_size2 = 128, output_size=output_size)

    def forward(self, λ, X):
        branch_output = self.branch_net(λ)
        trunk_output = self.trunk_net(X)
        combined = torch.cat((branch_output, trunk_output), dim=1)
        output = self.combining_layer(combined)
        return output

class DeepONet(nn.Module):
    def __init__(self, branch_input_size, trunk_input_size, branch_output_size, trunk_output_size, output_size):
        super(DeepONet, self).__init__()
        self.branch_net = BranchNetwork(input_size=branch_input_size, output_size=branch_output_size)
        self.trunk_net = TrunkNetwork(input_size=trunk_input_size, output_size=trunk_output_size)
        self.combining_layer = nn.Linear(branch_output_size + trunk_output_size, output_size)

    def forward(self, λ, X):
        branch_output = self.branch_net(λ)
        trunk_output = self.trunk_net(X)
        combined = torch.cat((branch_output, trunk_output), dim=1)
        output = self.combining_layer(combined)
        return output
