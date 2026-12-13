"""Fourier controls for time-one advection on a uniform, periodic unit grid."""
import math

import torch
from torch import nn

if __package__:
    from .reviewer_burgers_models import FourierOperator
else:
    from reviewer_burgers_models import FourierOperator


def _layout(channels, modes, budget):
    """Set widths using real-valued parameter counts only, before training."""
    candidates = []
    for width in range(2, math.isqrt(budget // (6 * modes)) + 1):
        lift = (channels + 1) * width
        # Each block has one real DC matrix, two real matrices per positive
        # frequency and a pointwise affine map with bias.
        blocks = 3 * (2 * modes * width**2 + width)
        base = lift + blocks + 1  # Last readout bias.
        lower = (budget - base) // (width + 2)
        for readout in (lower, lower + 1):
            if not 4 <= readout <= 128:
                continue
            count = base + (width + 2) * readout
            if abs(count - budget) > .01 * budget:
                continue
            # Favor the spectral width that best fits using the original
            # 32-unit readout, then fine-tune the readout to the budget.
            score = (abs(base + (width + 2) * 32 - budget),
                     abs(count - budget), abs(readout - 32))
            candidates.append((score, width, readout))
    if not candidates:
        raise ValueError("No three-block layout matches this budget within 1%.")
    _, width, readout = min(candidates)
    return width, readout


class AdvectionFNO(nn.Module):
    """Predict one field per raw speed on the supplied shared spatial grid."""

    def __init__(self, kind, harmonics, budget, modes):
        super().__init__()
        if kind not in ("standard", "aligned"):
            raise ValueError("kind must be 'standard' or 'aligned'")
        if min(harmonics, modes, budget) < 1:
            raise ValueError("harmonics, modes and budget must be positive")
        self.kind = kind
        self.harmonics = harmonics
        self.modes = modes  # Includes the real DC mode.
        channels = 4 if kind == "standard" else 2 * harmonics
        self.width, self.readout_width = _layout(channels, modes, budget)
        self.fourier = FourierOperator(self.width, modes, input_features=channels)
        if self.readout_width != 32:
            self.fourier.readout = nn.Sequential(
                nn.Linear(self.width, self.readout_width), nn.GELU(),
                nn.Linear(self.readout_width, 1),
            )

    def zero_readout(self):
        """Initialize the correction to zero when an external analytic skip is used."""
        nn.init.zeros_(self.fourier.readout[-1].weight)
        nn.init.zeros_(self.fourier.readout[-1].bias)

    def forward(self, speed, grid):
        """Map speeds [N] and equispaced periodic coordinates [M] to values [N,M]."""
        if speed.ndim != 1 or grid.ndim != 1:
            raise ValueError("Expected one vector of speeds and one shared spatial grid")
        if grid.numel() < 2 * self.modes - 1:
            raise ValueError("Grid too short to resolve all requested positive Fourier modes")
        if self.kind == "aligned":
            k = torch.arange(1, self.harmonics + 1, dtype=grid.dtype, device=grid.device)
            phase = (2 * math.pi * (grid[None, :] - speed[:, None]))[:, :, None] * k
            features = torch.cat((phase.cos(), phase.sin()), dim=-1)
        else:
            phase_c, phase_x = 2 * math.pi * speed, 2 * math.pi * grid
            controls = torch.stack((phase_c.cos(), phase_c.sin()), dim=-1)
            positions = torch.stack((phase_x.cos(), phase_x.sin()), dim=-1)
            features = torch.cat((controls[:, None, :].expand(-1, len(grid), -1),
                                  positions[None, :, :].expand(len(speed), -1, -1)), dim=-1)
        return self.fourier.forward_features(features)


def build_fno(kind, harmonics, budget=7450, *, modes=8):
    """Build a fresh FNO with three spectral blocks and normally initialized output.

    Standard inputs are cos/sin of the speed followed by cos/sin of position.
    Aligned inputs are cos(2*pi*k*(x-c)) for k=1,...,K followed by all K sines.
    `modes` counts DC and the retained positive frequencies. For the standard
    eight-mode layout, load compatible earlier weights through
    `model.fourier.load_state_dict(previous_model.fourier.state_dict())`.
    """
    return AdvectionFNO(kind, harmonics, budget, modes)
