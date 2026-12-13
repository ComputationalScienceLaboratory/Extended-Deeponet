"""Validation-selected periodic E-DeepONet and FNO comparisons on fresh speeds."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.deeponet import PeriodicHarmonicSkip, PeriodicShiftResidualDeepONet
if __package__:
    from .reviewer_advection import TransportModel, circle, widths
    from .reviewer_advection_fno import build_fno
else:
    from reviewer_advection import TransportModel, circle, widths
    from reviewer_advection_fno import build_fno

BUDGET = 7450
PULSES = (2, 32)
SEEDS = tuple(range(5))
HARMONICS = (2, 4, 8, 16)
MODES = (4, 8, 12, 16)
FAMILIES = {"periodic_edeep": HARMONICS, "periodic_fno": HARMONICS, "fno": MODES,
            "mlp8": (8,), "residual8": (8,)}
EPOCHS = 100
FRESH_SEED = 20261213


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data(seed, n, kappa):
    speeds = np.random.Generator(np.random.PCG64(seed)).uniform(0, 1, n)
    grid = np.arange(64) / 64
    y = np.exp(kappa * (np.cos(2*np.pi*(grid[None, :] - speeds[:, None])) - 1))
    return tuple(torch.as_tensor(x, dtype=torch.float32) for x in (speeds, grid, y))


def make_model(family, setting):
    if family == "periodic_edeep":
        def size(w):
            return w*w + (2*setting+3)*w + 2*setting+2
        width = min(range(8, 129), key=lambda w: abs(size(w)-BUDGET))
        return PeriodicShiftResidualDeepONet(harmonics=setting, fusion_width=width)
    if family == "periodic_fno":
        # The shared fitted skip adds 2K coefficients and one bias.
        fno = build_fno("aligned", setting, budget=BUDGET-2*setting-1)
        fno.zero_readout()
        return nn.ModuleDict({"skip": PeriodicHarmonicSkip(setting), "fno": fno})
    if family == "fno":
        return build_fno("standard", 1, budget=BUDGET, modes=setting)
    return TransportModel(family, widths()[family])


def skip_of(family, model):
    if family == "periodic_edeep":
        return model.skip
    if family == "periodic_fno":
        return model["skip"]
    return None


def predictor(family, model, speed, grid):
    if family == "periodic_edeep":
        return model.forward_grid(speed, grid)
    if family == "periodic_fno":
        skip = model["skip"]
        return skip.forward_grid(speed, grid) + skip.residual_scale * model["fno"](speed, grid)
    if family == "fno":
        return model(speed, grid)
    return model(circle(speed))


def rel(pred, truth):
    return torch.linalg.vector_norm(pred-truth, dim=1) / torch.linalg.vector_norm(truth, dim=1)


def run_fit(job):
    directory, kappa, family, setting, seed = job
    stem = directory/"fits"/f"k{kappa}_{family}_{setting}_s{seed}"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    # Only the training and validation speeds are drawn in this phase.
    speeds, grid, truth = data(20261211, 320, kappa)
    ymean, ysd = truth[:256].mean(), truth[:256].std(unbiased=False)
    target = (truth[:256] - ymean) / ysd
    torch.manual_seed(seed)
    model = make_model(family, setting)
    skip = skip_of(family, model)
    scale = 1.0
    if skip is not None:
        skip.fit_grid(speeds[:256], grid, target)
        scale = float(skip.residual_scale)
    params = list(model.parameters())
    opt = torch.optim.Adam((p for p in params if p.requires_grad), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.0001)
    order = torch.Generator().manual_seed(seed)
    val_history = []
    best_error = float("inf")
    for epoch in range(EPOCHS):
        model.train()
        for idx in torch.randperm(256, generator=order).split(32):
            opt.zero_grad(set_to_none=True)
            prediction = predictor(family, model, speeds[idx], grid)
            ((prediction-target[idx])/scale).square().mean().backward()
            opt.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            prediction = predictor(family, model, speeds[256:], grid) * ysd + ymean
            error = float(rel(prediction, truth[256:]).mean())
        val_history.append(error)
        if error < best_error:
            best_error = error
            checkpoint = deepcopy(model.state_dict())
    if not np.isfinite(val_history).all():
        raise ValueError(f"Nonfinite validation error in {stem}")
    torch.save(checkpoint, stem.with_suffix(".pt"))
    record = dict(family=family, setting=setting, concentration=kappa, seed=seed,
                  parameters=sum(p.numel() for p in params),
                  gradient_parameters=sum(p.numel() for p in params if p.requires_grad),
                  checkpoint_epoch=int(np.argmin(val_history))+1,
                  validation_relative_l2=best_error, validation_history=val_history,
                  target_mean=float(ymean), target_sd=float(ysd), skip_residual_sd=scale,
                  checkpoint_sha256=sha256(stem.with_suffix(".pt")))
    dump(stem.with_suffix(".json"), record)


def train_select(directory, workers):
    if (directory/"selection.json").exists():
        raise FileExistsError("Selection already saved. Use --stage evaluate or choose a new directory.")
    (directory/"fits").mkdir(parents=True, exist_ok=True)
    protocol = dict(candidates=FAMILIES, concentrations=PULSES, training_seeds=SEEDS,
                    train_validation_seed=20261211, train=256, validation=64, grid_size=64,
                    epochs=EPOCHS, target_parameter_count=BUDGET, test_seed=FRESH_SEED, test=256,
                    selection="Minimize five-seed mean of each run's best validation relative L2, per family and concentration. Ties use smaller numerical setting.",
                    common_skip="Fourier least squares on standardized training targets only. Equal fitted skip, residual scaling, zero output-layer initialization and eight FNO spectral modes for periodic families.",
                    standard_comparator="FNO given separate sine/cosine speed and position. Search 4/8/12/16 retained modes at matching total parameter count.",
                    evaluation="Fresh speeds generated after selection. Report all selected families, two fixed E-DeepONet references, and selected E-DeepONet's harmonic skip alone.")
    dump(directory/"protocol.json", protocol)
    jobs = [(directory,k,f,v,s) for s in SEEDS for k in PULSES
            for f, settings in FAMILIES.items() for v in settings]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run_fit, jobs, chunksize=1))
    selected = []
    for k in PULSES:
        for f, settings in FAMILIES.items():
            candidates = []
            for v in settings:
                paths = [directory/"fits"/f"k{k}_{f}_{v}_s{s}.json" for s in SEEDS]
                records = [json.loads(path.read_text()) for path in paths]
                scores = [r["validation_relative_l2"] for r in records]
                candidates.append(dict(setting=v, mean=mean(scores), sd=stdev(scores),
                                       records={p.name:sha256(p) for p in paths}))
            best = min(candidates, key=lambda c: (c["mean"], c["setting"]))
            selected.append(dict(concentration=k, family=f, selected=best["setting"], candidates=candidates))
    dump(directory/"selection.json", {"protocol_sha256": sha256(directory/"protocol.json"), "decisions":selected})


class FittedAdvectionEDeepONet(nn.Module):
    """Evaluate a fitted periodic residual E-DeepONet in physical output units."""

    def __init__(self, model, target_mean, target_sd):
        super().__init__()
        self.model = model
        self.register_buffer("target_mean", torch.tensor(target_mean))
        self.register_buffer("target_sd", torch.tensor(target_sd))

    def forward(self, speeds, positions):
        return self.model.forward_grid(speeds, positions) * self.target_sd + self.target_mean


def load_fitted_advection(concentration, seed=0, directory=None):
    """Load a validation-selected model for the stated pulse concentration."""
    directory = Path(directory) if directory is not None else ROOT / "artifacts/reviewer_r2/advection_search"
    if concentration not in PULSES or seed not in SEEDS:
        raise ValueError(f"Choose concentration from {PULSES} and seed from {SEEDS}.")
    lock = json.loads((directory / "selection.json").read_text())
    group = next(d for d in lock["decisions"] if d["family"] == "periodic_edeep"
                 and d["concentration"] == concentration)
    candidate = next(c for c in group["candidates"] if c["setting"] == group["selected"])
    stem = directory / "fits" / f"k{concentration}_periodic_edeep_{group['selected']}_s{seed}"
    record_file = stem.with_suffix(".json")
    checkpoint = stem.with_suffix(".pt")
    if sha256(record_file) != candidate["records"][record_file.name]:
        raise ValueError("Training record disagrees with the saved selection.")
    rec = json.loads(record_file.read_text())
    if sha256(checkpoint) != rec["checkpoint_sha256"]:
        raise ValueError("Checkpoint disagrees with its training record.")
    model = make_model("periodic_edeep", group["selected"])
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    return FittedAdvectionEDeepONet(model, rec["target_mean"], rec["target_sd"]).eval()


def evaluate(directory):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock = json.loads((directory/"selection.json").read_text())
    if lock["protocol_sha256"] != sha256(directory/"protocol.json"):
        raise ValueError("protocol disagrees with selection")
    rows, by_group, fields = [], defaultdict(list), {}
    for group in lock["decisions"]:
        k, f, v = group["concentration"],group["family"],group["selected"]
        chosen = min(group["candidates"],key=lambda c:(c["mean"],c["setting"]))
        if v != chosen["setting"]:
            raise ValueError("selection disagrees with validation scores")
        speed,grid,truth = data(FRESH_SEED,256,k)
        fields.update(speed=speed.numpy(),grid=grid.numpy())
        fields[f"k{k}_truth"] = truth.numpy()
        for s in SEEDS:
            stem = directory/"fits"/f"k{k}_{f}_{v}_s{s}"
            if chosen["records"][stem.name+".json"] != sha256(stem.with_suffix(".json")):
                raise ValueError("training record changed after selection")
            rec = json.loads(stem.with_suffix(".json").read_text())
            if rec["checkpoint_sha256"] != sha256(stem.with_suffix(".pt")):
                raise ValueError("checkpoint changed after selection")
            model = make_model(f,v)
            model.load_state_dict(torch.load(stem.with_suffix(".pt"),weights_only=True,map_location="cpu"))
            model.eval()
            with torch.no_grad():
                preds = {f: predictor(f,model,speed,grid)}
                if f=="periodic_edeep":
                    preds["skip_only"]=model.skip.forward_grid(speed,grid)
                for key, pred in preds.items():
                    pred=pred * rec["target_sd"] + rec["target_mean"]
                    score=float(rel(pred, truth).mean())
                    by_group[k,key].append(score)
                    rows.append(dict(concentration=k,family=key,setting=v,seed=s,
                                     parameters=2*v+1 if key=="skip_only" else rec["parameters"],
                                     test_relative_l2=score))
                    fields[f"k{k}_{key}_s{s}"]=pred.numpy()
    np.savez_compressed(directory/"fresh_predictions.npz",**fields)
    with (directory/"fresh_per_seed.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary=[dict(concentration=k,family=f,mean=mean(scores),sd=stdev(scores)) for (k,f),scores in by_group.items()]
    dump(directory/"fresh_summary.json",{"selection_sha256":sha256(directory/"selection.json"),"results":summary})
    for row in summary:
        print(row)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=ROOT/"artifacts/reviewer_r2/advection_search")
    parser.add_argument("--stage",choices=("train","evaluate"),required=True)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if args.stage=="train":
        train_select(args.directory,args.workers)
    else:
        evaluate(args.directory)
