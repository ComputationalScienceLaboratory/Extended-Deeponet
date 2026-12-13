"""Compare fusion rules on a fixed initial pulse transported at an unseen speed."""
import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch import nn

if __package__:
    from .reviewer_burgers_models import FourierOperator, count_parameters, mlp
else:
    from reviewer_burgers_models import FourierOperator, count_parameters, mlp

DIRECTORY = Path("artifacts/reviewer_r2/advection")
MODELS = ("ann", "dot8", "dot24", "mlp8", "residual8", "fno")
CONCENTRATIONS = (2, 32)
SEEDS = range(5)
GRID = 64
EPOCHS = 100
BATCH = 32


def circle(values):
    angle = 2 * math.pi * values
    return torch.stack((angle.cos(), angle.sin()), dim=-1)


class TransportModel(nn.Module):
    def __init__(self, name, width):
        super().__init__()
        self.name = name
        self.register_buffer("grid", circle(torch.arange(GRID) / GRID))
        if name == "ann":
            self.head = mlp(4, width, 1)
        elif name == "fno":
            self.fourier = FourierOperator()
            self.fourier.lift = nn.Linear(4, 12)
        else:
            self.latent = 24 if name == "dot24" else 8
            self.branch = mlp(2, width, self.latent)
            self.trunk = mlp(2, width, self.latent)
            if name in ("dot8", "dot24", "residual8"):
                self.bias = nn.Parameter(torch.zeros(()))
            if name in ("mlp8", "residual8"):
                self.head = mlp(2 * self.latent, width, 1)
                if name == "residual8":
                    nn.init.zeros_(self.head[-1].weight)
                    nn.init.zeros_(self.head[-1].bias)

    def forward(self, speed):
        if self.name in ("ann", "fno"):
            speeds = speed[:, None, :].expand(-1, GRID, -1)
            positions = self.grid.expand(len(speed), -1, -1)
            pairs = torch.cat((speeds, positions), dim=-1)
            if self.name == "ann":
                return self.head(pairs).squeeze(-1)
            return self.fourier.forward_features(pairs)

        b, t = self.branch(speed), self.trunk(self.grid)
        if self.name in ("dot8", "dot24", "residual8"):
            dot = (b @ t.T) / math.sqrt(self.latent) + self.bias
            if self.name != "residual8":
                return dot
        joined = torch.cat((b[:, None, :].expand(-1, GRID, -1),
                            t.expand(len(speed), -1, -1)), dim=-1)
        correction = self.head(joined).squeeze(-1)
        if self.name == "residual8":
            return dot + correction
        return correction


def widths():
    budget = count_parameters(TransportModel("fno", 12))
    def size(name, w):
        def layers(d, m):
            return (d+1)*w + (w+1)*w + (w+1)*m
        if name == "ann":
            return layers(4, 1)
        p = 24 if name == "dot24" else 8
        return (2*layers(2, p) + int(name != "mlp8")
                + (layers(2*p, 1) if name in ("mlp8", "residual8") else 0))
    return {name: (12 if name == "fno" else
                   min(range(8, 129), key=lambda w: abs(size(name, w) - budget)))
            for name in MODELS}


def make_data():
    speeds = np.random.Generator(np.random.PCG64(20261211)).uniform(0, 1, 448)
    grid = np.arange(GRID)/GRID
    arrays = dict(speed=speeds, grid=grid, boundaries=np.array([0, 256, 320, 448]))
    for k in CONCENTRATIONS:
        arrays[f"y{k}"] = np.exp(k*(np.cos(2*np.pi*(grid[None, :]-speeds[:, None]))-1))
    return arrays


def run(job):
    name, k, seed, width, root = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(root/"data.npz") as arrays:
        speed = circle(torch.tensor(arrays["speed"], dtype=torch.float32))
        truth = torch.tensor(arrays[f"y{k}"], dtype=torch.float32)
        train_end, val_end = arrays["boundaries"][1:3]
    ymean, ysd = truth[:train_end].mean(), truth[:train_end].std(unbiased=False)
    target = (truth[:train_end] - ymean) / ysd
    torch.manual_seed(seed)
    model = TransportModel(name, width)
    shuffle = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=0.0001)
    def evaluate(start, stop):
        with torch.no_grad():
            pred = model(speed[start:stop])*ysd + ymean
            exact = truth[start:stop]
            errors = torch.linalg.vector_norm(pred-exact, dim=1) / torch.linalg.vector_norm(exact, dim=1)
            return pred, float(errors.mean())

    best = math.inf
    history = []
    for epoch in range(1, EPOCHS+1):
        model.train()
        for ids in torch.randperm(train_end, generator=shuffle).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(speed[ids])-target[ids]).square().mean()
            loss.backward()
            optimizer.step()
        scheduler.step()
        model.eval()
        _, val = evaluate(train_end, val_end)
        history.append(val)
        if val < best:
            best, epoch_chosen = val, epoch
            weights = deepcopy(model.state_dict())
    model.load_state_dict(weights)
    prediction, score = evaluate(val_end, len(speed))
    record = dict(model=name, concentration=k, seed=seed, width=width,
                  parameters=count_parameters(model), epoch=epoch_chosen,
                  validation_relative_l2=history, test_relative_l2=score)
    stem = f"{name}_k{k}_s{seed}"
    np.save(root/"runs"/(stem+".npy"), prediction.numpy(), allow_pickle=False)
    (root/"runs"/(stem+".json")).write_text(json.dumps(record)+"\n")
    print(f"{stem}: test relative L2 {score:.5f}", flush=True)


def summarize(root):
    with np.load(root/"data.npz") as data:
        for key, raw in make_data().items():
            np.testing.assert_array_equal(data[key], raw)
        tests = {k: data[f"y{k}"][320:] for k in CONCENTRATIONS}
    # On a regular grid of equally spaced shifts, the exact fields form a
    # circulant matrix. All rows have the same mean. Its DC component can be
    # recovered by the scalar dot-product bias. The SVD tail of the centered
    # matrix measures the best possible rank-p reconstruction of this family.
    grid = np.arange(GRID) / GRID
    with (root / "span_diagnostic.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["concentration", "rank", "relative_frobenius_error"])
        for k in CONCENTRATIONS:
            profile = np.exp(k * (np.cos(2 * np.pi * grid) - 1))
            shifted = np.stack([np.roll(profile, index) for index in range(GRID)])
            singular = np.linalg.svd(shifted - shifted.mean(), compute_uv=False)
            for rank in (8, 24):
                writer.writerow([k, rank, np.linalg.norm(singular[rank:]) / np.linalg.norm(shifted)])
    rows = []
    for k in CONCENTRATIONS:
        for name in MODELS:
            scores = []
            for seed in SEEDS:
                stem = root/"runs"/f"{name}_k{k}_s{seed}"
                record = json.loads(stem.with_suffix(".json").read_text())
                pred = np.load(stem.with_suffix(".npy"), allow_pickle=False)
                y = tests[k]
                errors = np.linalg.norm(pred-y, axis=1)/np.linalg.norm(y,axis=1)
                np.testing.assert_allclose(errors.mean(), record["test_relative_l2"], rtol=5e-6)
                assert record["epoch"] == np.argmin(record["validation_relative_l2"]) + 1
                scores.append(record["test_relative_l2"])
            rows.append(dict(concentration=k, model=name, parameters=record["parameters"],
                             mean_relative_l2=mean(scores), sd_relative_l2=stdev(scores)))
    with (root/"summary.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=DIRECTORY)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--summarize-only",action="store_true")
    args=parser.parse_args()
    if not args.summarize_only:
        root = args.directory
        (root/"runs").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(root/"data.npz", **make_data())
        layout = widths()
        jobs = [(m,k,s,layout[m],root) for s in SEEDS for k in CONCENTRATIONS for m in MODELS]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run, jobs, chunksize=1))
    summarize(args.directory)
