"""Reproduce the repeated, matched-budget parametric fusion comparisons.

Run from the checkout using python scripts/reviewer_parametric.py --workers 4.
To train the zero-initialized residual variant on those same saved splits,
run python scripts/reviewer_parametric.py --residual-only --workers 4.
Outputs include split row IDs, train-only scalers, model dimensions, validation
histories, best checkpoints, and validation/test metrics in original units.
"""

import argparse
import csv
import hashlib
import json
import math
import multiprocessing
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("sin_dataset", "lorenz63_dataset", "antiderivative_dataset")
BASELINES = ("ann", "dot", "hadamard", "bilinear", "full_bilinear", "gated")
COARSE = ("edeep15", "edeep50", "edeep85")
MODELS = BASELINES + tuple(f"edeep{share}" for share in range(5, 100, 5))
RESIDUAL = "residual50"
BUDGET = 6144
LATENT = 16
RANK = 8
SPLIT_SEED = 42
SPLIT_SIZES = (6144, 1536, 1536)
SEEDS = range(5)
EPOCHS = 40
BATCH = 256
LR = 0.001
LOG_2PI = math.log(2 * math.pi)
VAR_FLOOR = 1e-4


def csv_payload(path):
    with path.open("rb") as stream:
        header = stream.readline()
        if header.startswith(b"version https://git-lfs.github.com/spec/v1"):
            oid = stream.readline().decode().strip().removeprefix("oid sha256:")
            obj = ROOT / ".git" / "lfs" / "objects" / oid[:2] / oid[2:4] / oid
            if not obj.is_file():
                raise FileNotFoundError(f"Hydrate the CSV with git lfs pull: {path}")
            return obj
    return path


def prepare_dataset(dataset, data_root, output, verify_existing):
    source = data_root / dataset
    control = pd.read_csv(csv_payload(source / "control_input.csv")).to_numpy()
    # Select one example per distinct control value/tuple to hold out parameters.
    permutation = np.random.default_rng(SPLIT_SEED).permutation(len(control))
    indices = []
    seen = set()
    for row in permutation:
        key = tuple(control[row])
        if key not in seen:
            indices.append(row)
            seen.add(key)
            if len(indices) == sum(SPLIT_SIZES):
                break
    if len(indices) != sum(SPLIT_SIZES):
        raise ValueError(f"Insufficient distinct control vectors in {dataset}")
    train_end = SPLIT_SIZES[0]
    validation_end = train_end + SPLIT_SIZES[1]
    indices = np.array(indices, dtype=np.int64)
    arrays = {"row_ids": indices}
    for name, file in (("branch", "control_input"), ("trunk", "instance_input"), ("target", "output")):
        raw = control if name == "branch" else pd.read_csv(csv_payload(source / f"{file}.csv")).to_numpy()
        if len(raw) != len(control):
            raise ValueError(f"Unaligned input and output row counts in {dataset}")
        sampled = raw[indices]
        train = sampled[:train_end]
        center = train.mean(axis=0)
        scale = train.std(axis=0)
        scale[scale == 0] = 1
        arrays[f"{name}_mean"] = center
        arrays[f"{name}_scale"] = scale
        arrays[name] = ((sampled - center) / scale).astype(np.float32)
        if not np.isfinite(arrays[name]).all():
            raise ValueError(f"Non-finite data in {dataset}/{file}.csv")
    arrays["split_boundaries"] = np.array([0, train_end, validation_end, len(indices)])
    dest = output / f"{dataset}_split.npz"
    if verify_existing:
        with np.load(dest) as prior:
            if set(arrays) != set(prior) or any(not np.array_equal(v, prior[k]) for k, v in arrays.items()):
                raise ValueError(f"Existing sample differs from requested data or split: {dest}")
    else:
        np.savez_compressed(dest, **arrays)


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                         nn.ReLU(), nn.Linear(hidden, outputs))


def mlp_size(inputs, hidden, outputs):
    return (inputs + 1) * hidden + (hidden + 1) * hidden + (hidden + 1) * outputs


def widths(method, branch_dim, trunk_dim, outputs):
    """Choose widths by counts alone, before seeing any performance data."""
    if method == "ann":
        width = min(range(4, 129), key=lambda w: abs(mlp_size(branch_dim + trunk_dim, w, outputs) - BUDGET))
        return width, 0
    branch_out = LATENT * outputs if method in ("dot", RESIDUAL) else LATENT
    if method.startswith("edeep") or method == RESIDUAL:
        goal = 0.5 if method == RESIDUAL else int(method.removeprefix("edeep")) / 100
        best = None
        for hidden in range(4, 100):
            encoder = mlp_size(branch_dim, hidden, branch_out) + mlp_size(trunk_dim, hidden, LATENT)
            for fusion in range(4, 100):
                head = mlp_size(branch_out + LATENT, fusion, outputs)
                if method == RESIDUAL:
                    head += outputs  # Output biases on the dot-product path.
                total = encoder + head
                # Relative errors in total count and absolute proportion have equal weight.
                score = (total / BUDGET - 1)**2 + (head / total - goal)**2
                if best is None or score < best[0]:
                    best = (score, hidden, fusion)
        return best[1:]
    head_count = {"dot": outputs, "hadamard": (LATENT + 1) * outputs,
                  "bilinear": 2 * LATENT * RANK + (RANK + 1) * outputs,
                  "full_bilinear": (LATENT * LATENT + 1) * outputs,
                  "gated": (2 * LATENT + 1) * LATENT + (LATENT + 1) * outputs}[method]
    def distance(h):
        n = mlp_size(branch_dim, h, branch_out) + mlp_size(trunk_dim, h, LATENT) + head_count
        return abs(n - BUDGET)
    return min(range(4, 129), key=distance), 0


class FusionModel(nn.Module):
    def __init__(self, method, branch_dim, trunk_dim, target_dim):
        super().__init__()
        self.method = method
        self.outputs = 2 * target_dim
        self.width, self.fusion_width = widths(method, branch_dim, trunk_dim, self.outputs)
        if method == "ann":
            self.head = mlp(branch_dim + trunk_dim, self.width, self.outputs)
            return
        branch_out = LATENT * self.outputs if method in ("dot", RESIDUAL) else LATENT
        self.branch = mlp(branch_dim, self.width, branch_out)
        self.trunk = mlp(trunk_dim, self.width, LATENT)
        if method in ("dot", RESIDUAL):
            self.bias = nn.Parameter(torch.zeros(self.outputs))
            if method == RESIDUAL:
                self.head = mlp(branch_out + LATENT, self.fusion_width, self.outputs)
                nn.init.zeros_(self.head[-1].weight)
                nn.init.zeros_(self.head[-1].bias)
        elif method.startswith("edeep"):
            self.head = mlp(2 * LATENT, self.fusion_width, self.outputs)
        elif method == "bilinear":
            self.left = nn.Linear(LATENT, RANK, bias=False)
            self.right = nn.Linear(LATENT, RANK, bias=False)
            self.head = nn.Linear(RANK, self.outputs)
        elif method == "full_bilinear":
            self.head = nn.Linear(LATENT * LATENT, self.outputs)
        else:
            self.head = nn.Linear(LATENT, self.outputs)
            if method == "gated":
                self.gate = nn.Linear(2 * LATENT, LATENT)

    def forward(self, control, point):
        if self.method == "ann":
            return self.head(torch.cat((control, point), -1))
        b, t = self.branch(control), self.trunk(point)
        if self.method in ("dot", RESIDUAL):
            dot = (b.reshape(-1, self.outputs, LATENT) * t[:, None, :]).sum(-1) + self.bias
            if self.method == RESIDUAL:
                return dot + self.head(torch.cat((b, t), -1))
            return dot
        if self.method.startswith("edeep"):
            return self.head(torch.cat((b, t), -1))
        if self.method == "bilinear":
            return self.head(self.left(b) * self.right(t))
        if self.method == "full_bilinear":
            return self.head((b[:, :, None] * t[:, None, :]).flatten(1))
        if self.method == "gated":
            gate = self.gate(torch.cat((b, t), -1)).sigmoid()
            return self.head(gate * b + (1 - gate) * t)
        return self.head(b * t)


def gaussian_outputs(model, branch, trunk, y):
    mu, raw_var = model(branch, trunk).chunk(2, dim=-1)
    var = F.softplus(raw_var) + VAR_FLOOR
    err = (mu - y).square()
    return 0.5 * (LOG_2PI + var.log() + err / var), err


@torch.no_grad()
def metrics(model, blocks, scale):
    model.eval()
    nll, squared_errors = gaussian_outputs(model, *blocks)
    return {"nll": (nll.double() + scale.log()).mean().item(),
            "mse": (squared_errors.double() * scale.square()).mean().item()}


def run_one(task):
    dataset, method, seed, output = task
    torch.manual_seed(seed)
    order_rng = torch.Generator().manual_seed(seed)
    with np.load(output / f"{dataset}_split.npz") as samples:
        tensors = [torch.from_numpy(samples[key]) for key in ("branch", "trunk", "target")]
        scale = torch.from_numpy(samples["target_scale"])
        starts = samples["split_boundaries"]
    train, validation, test = [[v[i:j] for v in tensors] for i, j in zip(starts[:-1], starts[1:])]
    model = FusionModel(method, *(v.shape[1] for v in train))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    nparams = sum(p.numel() for p in model.parameters())
    fusion_n = sum(p.numel() for p in model.head.parameters()) if method.startswith("edeep") else None
    if method == RESIDUAL:
        fusion_n = sum(p.numel() for p in model.head.parameters()) + model.bias.numel()
    history = []
    best_value = math.inf
    clock = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for group in torch.randperm(len(train[0]), generator=order_rng).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = gaussian_outputs(model, *(v[group] for v in train))[0].mean()
            loss.backward()
            optimizer.step()
        result = metrics(model, validation, scale)
        history.append(result)
        if result["nll"] < best_value:
            best_value = result["nll"]
            best_epoch = epoch
            best_state = {key: val.detach().clone() for key, val in model.state_dict().items()}
    model.load_state_dict(best_state)
    result = {"dataset": dataset, "model": method, "seed": seed, "parameters": nparams,
              "encoder_or_ann_width": model.width, "fusion_width": model.fusion_width,
              "fusion_parameters": fusion_n, "fusion_fraction": fusion_n / nparams if fusion_n else None,
              "best_epoch": best_epoch, "validation": metrics(model, validation, scale),
              "test": metrics(model, test, scale), "seconds": time.perf_counter() - clock,
              "validation_history": history}
    stem = output / "runs" / f"{dataset}_{method}_seed{seed}"
    torch.save(best_state, stem.with_suffix(".pt"))
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{dataset:23} {method:8} {seed} test {result['test']['mse']:.5g}, "
          f"epoch {best_epoch:2}, {result['seconds']:.2f}s", flush=True)
    return result


def write_summary(runs, output, methods=MODELS, prefix=""):
    table = []
    individual = []
    for dataset in DATASETS:
        for method in methods:
            group = [r for r in runs if r["dataset"] == dataset and r["model"] == method]
            assert [r["seed"] for r in group] == list(SEEDS)
            first = group[0]
            row = {k: first[k] for k in ("dataset", "model", "parameters", "encoder_or_ann_width",
                                         "fusion_width", "fusion_parameters", "fusion_fraction")}
            for run in group:
                individual.append({**row, "seed": run["seed"], "best_epoch": run["best_epoch"],
                                   "seconds": run["seconds"],
                                   **{f"{split}_{name}": run[split][name] for split in ("validation", "test")
                                      for name in ("nll", "mse")}})
            for split in ("validation", "test"):
                for name in ("nll", "mse"):
                    values = [r[split][name] for r in group]
                    row[f"{split}_{name}_mean"] = np.mean(values)
                    row[f"{split}_{name}_sd"] = np.std(values, ddof=1)
            table.append(row)
    for name, rows in (("summary.csv", table), ("per_seed.csv", individual)):
        with (output / (prefix + name)).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def recover_coarse(task):
    """Verify the prior model dimensions, best epoch, and both split scores before reuse."""
    dataset, method, seed, output = task
    stem = output / "runs" / f"{dataset}_{method}_seed{seed}"
    record = json.loads(stem.with_suffix(".json").read_text())
    assert (record["dataset"], record["model"], record["seed"]) == (dataset, method, seed)
    history = record["validation_history"]
    assert len(history) == EPOCHS and record["best_epoch"] == 1 + np.argmin([x["nll"] for x in history])
    with np.load(output / f"{dataset}_split.npz") as data:
        tensors = [torch.from_numpy(data[key]) for key in ("branch", "trunk", "target")]
        scale = torch.from_numpy(data["target_scale"])
        bounds = data["split_boundaries"]
    model = FusionModel(method, *(t.shape[1] for t in tensors))
    model.load_state_dict(torch.load(stem.with_suffix(".pt"), map_location="cpu", weights_only=True))
    assert record["parameters"] == sum(p.numel() for p in model.parameters())
    for name, i, j in zip(("validation", "test"), bounds[1:-1], bounds[2:]):
        checked = metrics(model, [v[i:j] for v in tensors], scale)
        for metric in checked:
            np.testing.assert_allclose(checked[metric], record[name][metric], rtol=1e-10, atol=1e-12)
    return record


def init_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets_small")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/reviewer_r2/parametric")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--extend-coarse-sweep", action="store_true",
                      help="Reuse the six baselines and three completed 15/50/85%% targets.")
    mode.add_argument("--residual-only", action="store_true",
                      help="Fit the dot-plus-residual model on the saved parametric splits.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    clock = time.perf_counter()
    (args.output / "runs").mkdir(parents=True, exist_ok=True)
    settings = {"source": args.data.name, "source_split_seed": SPLIT_SEED, "split_sizes": list(SPLIT_SIZES),
                "training_seeds": list(SEEDS), "parameter_target": BUDGET, "latent_width": LATENT,
                "bilinear_rank": RANK, "optimizer": "Adam", "learning_rate": LR, "batch_size": BATCH,
                "epochs": EPOCHS, "variance_floor": VAR_FLOOR, "checkpoint": "minimum validation NLL",
                "torch_threads_per_worker": 1,
                "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                "pandas": pd.__version__, "platform": platform.platform()}
    prior_seconds = 0
    if args.extend_coarse_sweep or args.residual_only:
        prior = json.loads((args.output / "protocol.json").read_text())
        if any(prior[k] != v for k, v in settings.items()):
            raise ValueError("The prior protocol differs. Run the full study in a fresh output directory.")
        if args.extend_coarse_sweep:
            prior_seconds = prior["elapsed_s"]
    for dataset in DATASETS:
        prepare_dataset(dataset, args.data, args.output, args.extend_coarse_sweep or args.residual_only)
    methods = (RESIDUAL,) if args.residual_only else MODELS
    tasks = [(ds, method, seed, args.output) for ds in DATASETS for method in methods for seed in SEEDS]
    prior_tasks = [t for t in tasks if args.extend_coarse_sweep and t[1] in BASELINES + COARSE]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_worker) as executor:
        runs = list(executor.map(recover_coarse, prior_tasks))
        runs.extend(executor.map(run_one, [t for t in tasks if t not in prior_tasks]))
    prefix = "residual_" if args.residual_only else ""
    write_summary(runs, args.output, methods, prefix)
    if args.residual_only:
        settings.update(model=RESIDUAL, fusion_target=0.5,
                        fusion_parameters="Residual MLP weights and biases plus the per-head dot biases",
                        dot="One 16-vector per output head, shared trunk features and one bias per head",
                        residual_input="All branch output vectors concatenated with the shared trunk vector",
                        initialization="Zero weights and biases in the residual MLP final layer",
                        split_sha256={ds: hashlib.sha256((args.output / f"{ds}_split.npz").read_bytes()).hexdigest()
                                      for ds in DATASETS})
    settings.update(workers=args.workers, elapsed_s=prior_seconds + time.perf_counter() - clock,
                    reused_verified_runs=len(prior_tasks), training_runs=len(runs))
    (args.output / (prefix + "protocol.json")).write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
