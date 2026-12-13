"""Train the periodic Burgers models and compare their held-out predictions.

The default run reproduces the three original models. After that run, use
--residual to fit the dot-plus-MLP model and compare all four saved predictions.
"""
import argparse
import copy
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch import nn


EPOCHS = 100
BATCH = 32
SEEDS = range(5)
LATENT = 24
NGRID = 64
ORIGINAL_MODELS = ("dot", "mlp", "fno")


def mlp(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.GELU(),
                         nn.Linear(width, width), nn.GELU(), nn.Linear(width, outputs))


def circle_coordinates():
    phase = 2 * math.pi * torch.arange(NGRID) / NGRID
    return torch.stack([phase.cos(), phase.sin()], dim=-1)


class BranchTrunk(nn.Module):
    def __init__(self, fusion, width):
        super().__init__()
        self.branch = mlp(NGRID, width, LATENT)
        self.trunk = mlp(2, width, LATENT)
        self.register_buffer("coordinates", circle_coordinates())
        self.fusion = fusion
        if fusion in ("dot", "residual"):
            self.bias = nn.Parameter(torch.zeros(()))
        if fusion in ("mlp", "residual"):
            self.head = mlp(2 * LATENT, width, 1)
        if fusion == "residual":
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def dot_product(self, branch, trunk):
        return (branch @ trunk.T) / math.sqrt(LATENT) + self.bias

    def forward(self, initial):
        b, t = self.branch(initial), self.trunk(self.coordinates)
        if self.fusion == "dot":
            return self.dot_product(b, t)
        features = torch.cat((b[:, None, :].expand(-1, NGRID, -1),
                              t[None, :, :].expand(len(b), -1, -1)), dim=-1)
        learned = self.head(features).squeeze(-1)
        if self.fusion == "residual":
            return self.dot_product(b, t) + learned
        return learned


class FourierLayer(nn.Module):
    """Periodic Fourier convolution with a real DC mode and a pointwise map."""
    def __init__(self, width, modes):
        super().__init__()
        scale = 1 / math.sqrt(width)
        self.dc = nn.Parameter(scale * torch.randn(width, width))
        self.positive = nn.Parameter(scale * torch.randn(modes - 1, width, width, 2))
        self.local = nn.Linear(width, width)

    def forward(self, values):
        spectrum = torch.fft.rfft(values.transpose(1, 2).contiguous(), dim=-1)
        result = torch.zeros_like(spectrum)
        result[:, :, 0] = spectrum[:, :, 0].real @ self.dc
        weights = torch.view_as_complex(self.positive)
        stop = 1 + weights.shape[0]
        result[:, :, 1:stop] = torch.einsum("bik,kio->bok", spectrum[:, :, 1:stop], weights)
        nonlocal_part = torch.fft.irfft(result, n=values.shape[1], dim=-1)
        return self.local(values) + nonlocal_part.transpose(1, 2)


class FourierOperator(nn.Module):
    def __init__(self, width=12, modes=8, input_features=3):
        super().__init__()
        self.register_buffer("coordinates", circle_coordinates())
        self.lift = nn.Linear(input_features, width)
        self.blocks = nn.ModuleList([FourierLayer(width, modes) for _ in range(3)])
        self.readout = nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, initial):
        grid = self.coordinates.expand(len(initial), -1, -1)
        return self.forward_features(torch.cat([initial[:, :, None], grid], dim=-1))

    def forward_features(self, features):
        """Apply the spectral operator to preassembled per-grid-point features."""
        features = self.lift(features)
        for i, block in enumerate(self.blocks):
            features = block(features)
            if i < len(self.blocks) - 1:
                features = nn.functional.gelu(features)
        return self.readout(features).squeeze(-1)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def branch_width(fusion, budget):
    # Count every trainable parameter, including each path's output bias.
    def count(inp, w, out):
        return (inp + 1) * w + (w + 1) * w + (w + 1) * out

    def total(w):
        encoders = count(NGRID, w, LATENT) + count(2, w, LATENT)
        head = 0 if fusion == "dot" else count(2 * LATENT, w, 1)
        return encoders + head + int(fusion in ("dot", "residual"))
    return min(range(8, 129), key=lambda w: abs(total(w) - budget))


def field_errors(prediction, truth):
    error = prediction - truth
    relative = torch.linalg.vector_norm(error, dim=1) / torch.linalg.vector_norm(truth, dim=1)
    return relative.mean().item(), error.square().mean().item()


def run(job):
    name, seed, directory, dest = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(directory / "burgers.npz") as data:
        x_train, y_train, x_val, y_val, x_test, y_test = [
            torch.from_numpy(data[key]) for key in
            ("x_train", "y_train", "x_val", "y_val", "x_test", "y_test")]
    x_mean, x_scale = x_train.mean(), x_train.std(unbiased=False)
    y_mean, y_scale = y_train.mean(), y_train.std(unbiased=False)
    x_train, x_val, x_test = [(x - x_mean) / x_scale for x in (x_train, x_val, x_test)]
    y_standard = (y_train - y_mean) / y_scale
    reference_budget = count_parameters(FourierOperator())
    width = 12 if name == "fno" else branch_width(name, reference_budget)
    torch.manual_seed(seed)
    model = FourierOperator() if name == "fno" else BranchTrunk(name, width)
    shuffle = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=1e-4)
    validation = []
    best_error, best_epoch, best_weights = float("inf"), None, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for indices in torch.randperm(len(x_train), generator=shuffle).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(x_train[indices]) - y_standard[indices]).square().mean()
            loss.backward()
            optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            prediction = model(x_val) * y_scale + y_mean
            val_error, _ = field_errors(prediction, y_val)
        validation.append(val_error)
        if val_error < best_error:
            best_error, best_epoch = val_error, epoch
            best_weights = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_weights)
    with torch.no_grad():
        prediction = model(x_test) * y_scale + y_mean
        relative, mse = field_errors(prediction, y_test)
    record = dict(model=name, seed=seed, width=width, parameters=count_parameters(model),
                  best_epoch=best_epoch, best_validation_relative_l2=best_error,
                  test_relative_l2=relative, test_mse=mse, validation_relative_l2=validation)
    if name == "residual":
        # This inference ablation uses the same jointly learned encoders and bias.
        with torch.no_grad():
            skip = model.dot_product(model.branch(x_test), model.trunk(model.coordinates))
            skip = skip * y_scale + y_mean
        record["skip_only_relative_l2"], record["skip_only_mse"] = field_errors(skip, y_test)
        torch.save(best_weights, dest / f"{name}_{seed}.pt")
    np.save(dest / f"{name}_{seed}_prediction.npy", prediction.numpy(), allow_pickle=False)
    (dest / f"{name}_{seed}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{name} seed {seed}: {record['parameters']} parameters, test relative L2 {relative:.5f}", flush=True)
    return record


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def diagnostics(directory, output):
    """Decompose physical-unit MSE by |k| and compare models on identical fields."""
    with np.load(directory / "burgers.npz") as data:
        truth = data["y_test"].astype(np.float64)
    ngrid = truth.shape[1]
    # The negative-frequency partner contributes the same power as each interior mode.
    weights = np.full(ngrid // 2 + 1, 2.0)
    weights[0] = 1.0
    if ngrid % 2 == 0:
        weights[-1] = 1.0
    norms = np.linalg.norm(truth, axis=1)
    spectra, fields, pairs = [], [], []
    names = ("dot", "mlp", "residual", "fno")
    for seed in SEEDS:
        relative = {}
        for name in names:
            source = output / "runs" if name == "residual" else directory / "burgers_runs"
            prediction = np.load(source / f"{name}_{seed}_prediction.npy", allow_pickle=False)
            if prediction.shape != truth.shape:
                raise ValueError(f"Incompatible prediction shape for {name} seed {seed}")
            errors = prediction - truth
            relative[name] = np.linalg.norm(errors, axis=1) / norms
            power = np.abs(np.fft.rfft(errors, axis=1, norm="forward")) ** 2
            spectrum = weights * power.mean(axis=0)
            np.testing.assert_allclose(spectrum.sum(), np.mean(errors**2), rtol=1e-12)
            spectra.extend(dict(model=name, seed=seed, absolute_wavenumber=k, mse=value)
                           for k, value in enumerate(spectrum))
            fields.extend(dict(model=name, seed=seed, test_trajectory=i, relative_l2=value)
                          for i, value in enumerate(relative[name]))
        for first, second in combinations(names, 2):
            difference = relative[first] - relative[second]
            pairs.append(dict(seed=seed, first_model=first, second_model=second,
                              first_wins=int(np.sum(difference < 0)), second_wins=int(np.sum(difference > 0)),
                              ties=int(np.sum(difference == 0)), first_minus_second_mean=difference.mean()))
    write_csv(output / "spectral_mse.csv", spectra)
    write_csv(output / "per_trajectory.csv", fields)
    write_csv(output / "paired_trajectory_counts.csv", pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("artifacts/reviewer_r2"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--residual", action="store_true",
                        help="Fit the zero-initialized residual model and compare with existing reference runs.")
    args = parser.parse_args()
    if args.residual:
        output = args.directory / "burgers_residual"
        dest = output / "runs"
        summary_file = output / "summary.json"
        models = ("residual",)
        for model in ORIGINAL_MODELS:
            for seed in SEEDS:
                prediction = args.directory / "burgers_runs" / f"{model}_{seed}_prediction.npy"
                if not prediction.is_file():
                    parser.error(f"Reproduce the original runs first. Missing {prediction}")
    else:
        dest = args.directory / "burgers_runs"
        summary_file = args.directory / "burgers_summary.json"
        models = ORIGINAL_MODELS
    dest.mkdir(parents=True, exist_ok=True)
    jobs = [(model, seed, args.directory, dest) for seed in SEEDS for model in models]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run, jobs, chunksize=1))
    summary = {}
    for name in models:
        rows = [r for r in records if r["model"] == name]
        summary[name] = {"parameters": rows[0]["parameters"], "width": rows[0]["width"]}
        for measure in ("test_relative_l2", "test_mse"):
            values = [r[measure] for r in rows]
            summary[name][measure] = dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)))
    summary_file.write_text(json.dumps(summary, indent=2) + "\n")
    if args.residual:
        diagnostics(args.directory, output)


if __name__ == "__main__":
    main()
