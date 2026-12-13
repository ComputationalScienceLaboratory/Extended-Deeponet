# DeepONet-Extension

From the repository root, run `python src/train.py --fusion residual --dataset sin_dataset`
to train and evaluate the residual E-DeepONet ensemble. Both `mlp` (the default) and `residual` are E-DeepONet fusion options.

`models.deeponet.ResidualEDeepONet` computes a separate branch--trunk dot product for
each output, using one shared trunk encoding. It adds a two-hidden-layer MLP on all
branch features and the trunk features. The final MLP weights and bias start at zero.
Set `normalize_dot=True` to divide the dot product by the square root of its latent
dimension. To predict on a common grid with one encoder call per input collection:

```python
branch = model.branch_net(controls)       # [fields, outputs * latent_size]
trunk = model.trunk_net(coordinates)      # [points, latent_size]
predictions = model.fuse(branch[:, None, :], trunk)  # [fields, points, outputs]
```

### Periodic translation at a known shift

`PeriodicShiftResidualEDeepONet` accepts a scalar shift and query position on a
domain of period one. For transport at speed `c` over time `t`, supply `shift=c*t`.
It encodes each coordinate using the same `K` unit-circle harmonics. Pairwise dot
products and signed areas give `cos(2πk(x−shift))` and `sin(2πk(x−shift))` for
each mode. Both the harmonic skip and the nonlinear fusion use these relative
features, so rotating both inputs by the same amount preserves the prediction.

```python
from src.models.deeponet import PeriodicShiftResidualEDeepONet

model = PeriodicShiftResidualEDeepONet(harmonics=8, fusion_width=32)
# Optional. Fit the harmonic skip using training fields in their original units.
scale = model.fit_skip(train_shifts, positions, train_fields)
baseline = model.skip.forward_grid(test_shifts, positions)  # [fields, points]
prediction = model.forward_grid(test_shifts, positions)     # [fields, points]
```

The standalone `PeriodicHarmonicSkip(K)` exposes the same baseline fit as
`skip.fit_grid(shifts, positions, targets, freeze=True)`. The grid methods accept
vectors or column vectors. Targets have shape `[fields, points]`. The fit uses
float64 least squares and freezes the fitted weights by default. Pass
`freeze=False` to continue training them. The persistent scalar
`model.skip.residual_scale` stores the training RMS residual with a floor of
`1e-7` in target units. Predictions equal the skip plus this scale times a
two-hidden-layer GELU MLP whose final weights and bias start at zero. An
unfitted model starts with trainable harmonic coefficients and unit scale.
For example, `((model.forward_grid(shifts, positions) - targets) / scale).square().mean()`
trains on normalized residuals while predictions stay in the target units.

`model(shift, position)` predicts at broadcast pairs. For repeated queries,
cache `branch = model.encode(shifts)` and `trunk = model.encode(positions)`, then
call `model.fuse(branch[:, None], trunk)`. With `K` harmonics and hidden width
`W`, the model contains `2K+1` harmonic coefficients including the bias and
`W²+(2K+3)W+1` MLP parameters.

The experiment supplement includes fitted periodic residual E-DeepONets for
time-one advection of the broad (concentration 2) and narrow (32) pulse. From
the repository or supplement root, evaluate the model at new speeds and points:

```python
import torch
from scripts.reviewer_advection_search import load_fitted_advection

model = load_fitted_advection(concentration=32, seed=0)
with torch.no_grad():
    profiles = model(torch.tensor([0.12, 0.47]), torch.arange(64) / 64)
```
