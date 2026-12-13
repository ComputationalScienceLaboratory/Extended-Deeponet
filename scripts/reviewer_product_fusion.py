"""Compare learned product features and matched FNO controls on time-one advection.

Run this file from the repository root. Training/selection uses only training
and validation fields. A separate evaluation stage reads the locked choices.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from reviewer_advection import circle
from reviewer_advection_fno import _layout
from reviewer_advection_search import data, dump, make_model, predictor, rel, sha256
from reviewer_burgers_models import FourierOperator

ROOT = HERE.parent / "artifacts/reviewer_r2"
SETTINGS = {"product_mlp": (40, 64, 96, 128), "product_fno": (4, 8, 12, 16)}
REFERENCES = ("fno", "mlp8", "residual8")
PULSES = (2, 32)
SEEDS = tuple(range(5))
BUDGET = 7450
TRAIN_SEED = 20261211
FRESH_SEED = 20261214
EPOCHS = 100
BATCH = 32


class ProductFusionOperator(nn.Module):
    """Predict fields using separate period-one control/position encodings and their products.

    The learned bilinear skip is b(c)^T A t(x) + a, with unconstrained A.
    The correction receives [b0,b1,t0,t1,b0*t0,b0*t1,b1*t0,b1*t1].
    Setting denotes the first hidden width for the MLP or the retained mode
    count (including DC) for the FNO. Both start with a zero correction.
    """
    def __init__(self, family="product_mlp", setting=64, budget=BUDGET):
        super().__init__()
        self.family = family
        self.skip = nn.Linear(4, 1)
        if family == "product_mlp":
            # Count skip (5), input affine (9h), second affine ((h+1)j),
            # output affine (j+1). Match the budget by adjusting j alone.
            second = max(1, round((budget - 6 - 9 * setting) / (setting + 2)))
            self.layout = {"first_width": setting, "second_width": second}
            self.correction = nn.Sequential(
                nn.Linear(8, setting), nn.GELU(), nn.Linear(setting, second),
                nn.GELU(), nn.Linear(second, 1),
            )
            final = self.correction[-1]
        elif family == "product_fno":
            width, readout = _layout(8, setting, budget - 5)
            self.layout = {"modes_including_dc": setting, "width": width, "readout": readout}
            self.correction = FourierOperator(width, setting, input_features=8)
            self.correction.readout = nn.Sequential(
                nn.Linear(width, readout), nn.GELU(), nn.Linear(readout, 1)
            )
            final = self.correction.readout[-1]
        else:
            raise ValueError(f"Unknown product-fusion family {family}")
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    @staticmethod
    def features(speed, grid):
        """Return [len(speed),len(grid),8] features, reusing separate encodings."""
        if speed.ndim != 1 or grid.ndim != 1:
            raise ValueError("Expected vectors of speeds and shared grid coordinates.")
        branch = circle(speed)[:, None, :]
        trunk = circle(grid)[None, :, :]
        cross = (branch.unsqueeze(-1) * trunk.unsqueeze(-2)).flatten(-2)
        return torch.cat((branch.expand(-1, len(grid), -1),
                          trunk.expand(len(speed), -1, -1), cross), dim=-1)

    def forward_features(self, features):
        baseline = self.skip(features[..., 4:]).squeeze(-1)
        if self.family == "product_mlp":
            residual = self.correction(features).squeeze(-1)
        else:
            if features.shape[-2] < 2 * self.layout["modes_including_dc"] - 1:
                raise ValueError("Grid cannot resolve the requested Fourier modes.")
            residual = self.correction.forward_features(features)
        return baseline + residual

    def forward(self, speed, grid):
        return self.forward_features(self.features(speed, grid))


def fit_candidate(job):
    directory, family, setting, kappa, seed = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    speed, grid, truth = data(TRAIN_SEED, 320, kappa)
    raw_features = ProductFusionOperator.features(speed, grid)
    ymean, ysd = truth[:256].mean(), truth[:256].std(unbiased=False)
    target = (truth[:256] - ymean) / ysd
    torch.manual_seed(seed)
    model = ProductFusionOperator(family, setting)
    order = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.0001)
    best = float("inf")
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for indices in torch.randperm(256, generator=order).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = (model.forward_features(raw_features[indices]) - target[indices]).square().mean()
            loss.backward()
            opt.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            prediction = model.forward_features(raw_features[256:]) * ysd + ymean
            error = float(rel(prediction, truth[256:]).mean())
        history.append(error)
        if error < best:
            best, best_epoch = error, epoch
            checkpoint = deepcopy(model.state_dict())
    if not np.isfinite(history).all():
        raise ValueError("Nonfinite validation history")
    stem = directory / "fits" / f"k{kappa}_{family}_{setting}_s{seed}"
    torch.save(checkpoint, stem.with_suffix(".pt"))
    dump(stem.with_suffix(".json"), dict(
        family=family, setting=setting, concentration=kappa, seed=seed,
        parameters=sum(p.numel() for p in model.parameters()), layout=model.layout,
        checkpoint_epoch=best_epoch, validation_relative_l2=best, validation_history=history,
        target_mean=float(ymean), target_sd=float(ysd),
        checkpoint_sha256=sha256(stem.with_suffix(".pt")),
    ))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def lock_reference(references):
    prior = json.loads((references / "selection.json").read_text())
    if prior["protocol_sha256"] != sha256(references / "protocol.json"):
        raise ValueError("Invalid previous selection manifest")
    locked = []
    for group in prior["decisions"]:
        if group["family"] not in REFERENCES:
            continue
        best = min(group["candidates"], key=lambda c: (c["mean"], c["setting"]))
        if best["setting"] != group["selected"]:
            raise ValueError("Previous reference selection inconsistent")
        locked.append(dict(concentration=group["concentration"], family=group["family"],
                           setting=best["setting"], records=best["records"]))
    if {(g["concentration"], g["family"]) for g in locked} != {
        (k, f) for k in PULSES for f in REFERENCES
    }:
        raise ValueError("Missing reference groups")
    return locked


def train_select(directory, references, workers):
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "selection.json").exists():
        raise FileExistsError("Selection already locked. Use --stage evaluate or a new directory.")
    (directory / "fits").mkdir(exist_ok=True)
    protocol = dict(
        candidates=SETTINGS, concentrations=PULSES, seeds=SEEDS, train_validation_seed=TRAIN_SEED,
        training=256, validation=64, grid=64, epochs=EPOCHS, field_batch=BATCH, target_budget=BUDGET,
        optimizer="Adam 0.001, cosine annealed to 0.0001; MSE on train-only standardized targets.",
        selection="Per family and concentration, minimize mean (five seeds) best validation "
                  "field-relative L2; ties use smaller setting. Earliest minimizing epoch per seed.",
        input_features="Four unconstrained separate period-one cosine/sine control and spatial "
                       "features, followed by all four raw outer products in branch-major order.",
        skip="Both families start each seed with identical nn.Linear(4,1) on outer products. "
             "Train jointly with zero-readout nonlinear correction; no fitted or fixed transport shift.",
        product_mlp="Two GELU hidden layers; choose second width nearest the common total budget.",
        product_fno="Three spectral blocks; modes include DC; hidden/readout sizes match the common budget.",
        test_seed=FRESH_SEED, test_fields=256,
        evaluation="Generate the new test set after selection and evaluate the selected new models, "
                   "their jointly-trained skips in isolation, and the independently locked references.",
        reference_sha256=sha256(references / "selection.json"),
    )
    previous = lock_reference(references)
    dump(directory / "protocol.json", protocol)
    jobs = [(directory, family, setting, k, seed) for seed in SEEDS for k in PULSES
            for family, settings in SETTINGS.items() for setting in settings]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(fit_candidate, jobs, chunksize=1):
            pass
    selected = []
    candidates = []
    for k in PULSES:
        for family, settings in SETTINGS.items():
            choices = []
            for setting in settings:
                stems = [directory / "fits" / f"k{k}_{family}_{setting}_s{s}.json" for s in SEEDS]
                records = [json.loads(p.read_text()) for p in stems]
                scores = [r["validation_relative_l2"] for r in records]
                candidate = dict(concentration=k, family=family, setting=setting,
                                 parameters=records[0]["parameters"], mean=mean(scores), sd=stdev(scores))
                candidates.append(candidate)
                choices.append(dict(**candidate, records={p.name: sha256(p) for p in stems}))
            selected.append(min(choices, key=lambda c: (c["mean"], c["setting"])))
    write_csv(directory / "validation_candidates.csv", candidates)
    dump(directory / "selection.json", dict(protocol_sha256=sha256(directory / "protocol.json"),
         validation_candidates_sha256=sha256(directory / "validation_candidates.csv"),
         choices=selected, references=previous))


def evaluate(directory, references):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    protocol = json.loads((directory / "protocol.json").read_text())
    lock = json.loads((directory / "selection.json").read_text())
    if (lock["protocol_sha256"] != sha256(directory / "protocol.json")
            or lock["validation_candidates_sha256"] != sha256(directory / "validation_candidates.csv")
            or protocol["reference_sha256"] != sha256(references / "selection.json")):
        raise ValueError("Locked selection or protocol was modified")
    rows, arrays = [], {}
    for kappa in PULSES:
        speed, grid, truth = data(FRESH_SEED, 256, kappa)
        arrays.update(speed=speed.numpy(), grid=grid.numpy())
        arrays[f"k{kappa}_truth"] = truth.numpy()
        features = ProductFusionOperator.features(speed, grid)
        for group in lock["choices"] + lock["references"]:
            if group["concentration"] != kappa:
                continue
            family, setting = group["family"], group["setting"]
            new = family in SETTINGS
            source = directory if new else references
            for seed in SEEDS:
                stem = source / "fits" / f"k{kappa}_{family}_{setting}_s{seed}"
                if group["records"][stem.name + ".json"] != sha256(stem.with_suffix(".json")):
                    raise ValueError(f"Record differs from locked hash: {stem}")
                record = json.loads(stem.with_suffix(".json").read_text())
                if record["checkpoint_sha256"] != sha256(stem.with_suffix(".pt")):
                    raise ValueError(f"Checkpoint differs from training record: {stem}")
                model = ProductFusionOperator(family, setting) if new else make_model(family, setting)
                model.load_state_dict(torch.load(stem.with_suffix(".pt"), weights_only=True, map_location="cpu"))
                model.eval()
                with torch.no_grad():
                    if new:
                        outputs = {family: model.forward_features(features),
                                   family + "_joint_skip_only": model.skip(features[..., 4:]).squeeze(-1)}
                    else:
                        outputs = {family: predictor(family, model, speed, grid)}
                    for name, standardized in outputs.items():
                        pred = standardized * record["target_sd"] + record["target_mean"]
                        errors = rel(pred, truth)
                        arrays[f"k{kappa}_{name}_s{seed}"] = pred.numpy()
                        rows.append(dict(concentration=kappa, family=name, setting=setting, seed=seed,
                                         parameters=5 if name.endswith("skip_only") else record["parameters"],
                                         test_relative_l2=float(errors.mean()),
                                         test_mse=float((pred - truth).square().mean())))
    np.savez_compressed(directory / "fresh_predictions.npz", **arrays)
    write_csv(directory / "fresh_per_seed.csv", rows)
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["concentration"], row["family"]].append(row)
    summary = []
    for (k, f), group in by_family.items():
        score = dict(concentration=k, family=f, setting=group[0]["setting"], parameters=group[0]["parameters"])
        for metric in ("test_relative_l2", "test_mse"):
            scores = [r[metric] for r in group]
            score[metric + "_mean"], score[metric + "_sd"] = mean(scores), stdev(scores)
        summary.append(score)
        print(k, f, score["test_relative_l2_mean"], score["test_relative_l2_sd"], flush=True)
    write_csv(directory / "fresh_summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("train", "evaluate", "all"), default="all")
    parser.add_argument("--directory", type=Path, default=ROOT / "product_fusion")
    parser.add_argument("--references", type=Path, default=ROOT / "advection_search")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.stage in ("train", "all"):
        train_select(args.directory, args.references, args.workers)
    if args.stage in ("evaluate", "all"):
        evaluate(args.directory, args.references)
