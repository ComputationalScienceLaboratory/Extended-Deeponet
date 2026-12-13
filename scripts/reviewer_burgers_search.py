"""Tune two matched-budget Burgers model families, then evaluate a fresh test set.

python scripts/reviewer_burgers_search.py --phase select
python scripts/reviewer_burgers_search.py --phase evaluate

Selection reads only the four published training/validation arrays. Evaluation
requires the locked selection, verifies its checkpoints, and then draws 256 fields.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

import reviewer_burgers as reference
from reviewer_burgers_models import BATCH, EPOCHS, NGRID, BranchTrunk, FourierOperator, count_parameters


ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "reviewer_r2"
SEEDS = tuple(range(5))
FRESH_SEED = 20261212
FRESH_COUNT = 256
BUDGET = 7445
FAMILIES = {
    "residual": ["plain_residual", "sensor_relative", "fourier8_relative",
                 "fourier8_relative_symmetric", "fourier4_relative_symmetric"],
    "fno": ["published_fno", "fno8_stationary", "fno4_stationary",
            "fno8_stationary_symmetric", "fno4_stationary_symmetric"],
}
MODE_COUNT = {"fourier8_relative": 8, "fourier8_relative_symmetric": 8, "fourier4_relative_symmetric": 4,
              "fno8_stationary": 8, "fno4_stationary": 4, "fno8_stationary_symmetric": 8,
              "fno4_stationary_symmetric": 4}


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha_path(path):
    return sha_bytes(path.read_bytes())


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


class RelativeResidual(nn.Module):
    """Apply a shared scalar residual MLP in a local frame at each query point.

    The skip reads out either the centered field (a learned circulant kernel) or
    phase-aligned Fourier features (a dot product against a Fourier query basis).
    Sign/reflection projection implements the Burgers symmetry u(x) -> -u(-x).
    """
    def __init__(self, modes, symmetric):
        super().__init__()
        self.modes = modes
        self.symmetric = symmetric
        inputs = 2 * modes if modes else NGRID
        grid = torch.arange(NGRID)
        if modes:
            angle = (2 * math.pi / NGRID) * (grid[:, None] * torch.arange(1, modes + 1))
            self.register_buffer("phase", torch.polar(torch.ones_like(angle, dtype=torch.float64),
                                                      angle.double()))
        else:
            self.register_buffer("offsets", (grid[:, None] + grid[None]) % NGRID)
        skip_inputs = modes if symmetric else inputs
        self.skip = nn.Linear(skip_inputs, 1, bias=not symmetric)
        def size(w):
            return (inputs + 1) * w + (w + 1) * w + w + int(not symmetric) + count_parameters(self.skip)
        self.width = min(range(16, 130), key=lambda w: abs(size(w) - BUDGET))
        w = self.width
        self.head = nn.Sequential(nn.Linear(inputs, w), nn.GELU(), nn.Linear(w, w),
                                  nn.GELU(), nn.Linear(w, 1, bias=not symmetric))
        nn.init.zeros_(self.head[-1].weight)
        if self.head[-1].bias is not None:
            nn.init.zeros_(self.head[-1].bias)

    def features(self, field):
        if not self.modes:
            return field[:, self.offsets]
        coeff = torch.fft.rfft(field.double(), dim=-1, norm="forward")[:, 1:self.modes + 1]
        aligned = 2 * coeff[:, None, :] * self.phase
        return torch.cat((aligned.real, aligned.imag), dim=-1).to(field.dtype)

    def forward(self, features):
        if self.symmetric:
            real, imag = features.split(self.modes, dim=-1)
            reflected = torch.cat((-real, imag), dim=-1)
            direct, reverse = self.head(torch.cat((features, reflected), 0)).chunk(2, dim=0)
            return (self.skip(real) + 0.5 * (direct - reverse)).squeeze(-1)
        return (self.skip(features) + self.head(features)).squeeze(-1)


class StationaryFNO(FourierOperator):
    """Fourier operator without absolute position channels; optionally symmetrized."""
    def __init__(self, modes, symmetric):
        def param_count(width, readout):
            lift = 2 * width
            blocks = 3 * (2 * modes * width**2 + width)
            head = (width + 1) * readout + readout + int(not symmetric)
            return lift + blocks + head
        width, readout = min(((w, r) for w in range(8, 25) for r in range(12, 81)),
                             key=lambda wr: (abs(param_count(*wr) - BUDGET), abs(wr[1] - 32)))
        super().__init__(width=width, modes=modes, input_features=1)
        self.width, self.readout_width, self.symmetric = width, readout, symmetric
        self.readout = nn.Sequential(nn.Linear(width, readout), nn.GELU(), nn.Linear(readout, 1, bias=not symmetric))
        self.register_buffer("reflect", (-torch.arange(NGRID)) % NGRID)
        assert count_parameters(self) == param_count(width, readout)

    def forward(self, field):
        if self.symmetric:
            inputs = torch.cat((field, -field[:, self.reflect]), 0)
            direct, reverse = self.forward_features(inputs[:, :, None]).chunk(2, dim=0)
            return 0.5 * (direct - reverse[:, self.reflect])
        return self.forward_features(field[:, :, None])


def model_for(name):
    if name == "plain_residual":
        return BranchTrunk("residual", 29)
    if name == "published_fno":
        return FourierOperator()
    if name == "sensor_relative":
        return RelativeResidual(0, False)
    modes = MODE_COUNT[name]
    symmetric = name.endswith("_symmetric")
    if name.startswith("fno"):
        return StationaryFNO(modes, symmetric)
    return RelativeResidual(modes, symmetric)


def prepare(model, field):
    return model.features(field) if isinstance(model, RelativeResidual) else field


def tuning_data(file):
    with np.load(file, allow_pickle=False) as z:
        return {key: z[key] for key in ("x_train", "y_train", "x_val", "y_val")}


def settings(train_val):
    here = Path(__file__).parent
    return dict(families=FAMILIES, seeds=list(SEEDS), parameter_target=BUDGET, epochs=EPOCHS,
                batch_size=BATCH, optimizer="Adam", learning_rate=1e-3,
                schedule="cosine annealing to 1e-4", objective="standardized pointwise MSE",
                normalization="one training-only mean and population SD each for input and output fields",
                checkpoint_rule="lowest validation trajectory-mean relative L2, earliest epoch on a tie",
                selection_rule="lowest five-seed mean best validation relative L2 within family; listed order breaks ties",
                fresh_fields=FRESH_COUNT, fresh_seed=FRESH_SEED, reference_grid=reference.N_REFERENCE,
                threads_per_training_worker=1, python=platform.python_version(), numpy=np.__version__,
                torch=torch.__version__, source_arrays={k:sha_bytes(v.tobytes()) for k,v in train_val.items()},
                scripts={n:sha_path(here / n) for n in ("reviewer_burgers_search.py", "reviewer_burgers_models.py",
                                                        "reviewer_burgers.py")})


def train_one(job):
    name, seed, datafile, out = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = {k:torch.from_numpy(v) for k,v in tuning_data(datafile).items()}
    x, y = data["x_train"], data["y_train"]
    xm, xs = x.mean(), x.std(unbiased=False)
    ym, ys = y.mean(), y.std(unbiased=False)
    torch.manual_seed(seed)
    model = model_for(name)
    features = prepare(model, (x - xm)/xs)
    truth = (y - ym)/ys
    vfeatures = prepare(model, (data["x_val"] - xm)/xs)
    vtruth = data["y_val"]
    val_norms = torch.linalg.vector_norm(vtruth, dim=-1)
    perm = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=1e-4)
    best = math.inf
    history = []
    start = time.perf_counter()
    for ep in range(1, EPOCHS + 1):
        model.train()
        for batch in torch.randperm(len(x), generator=perm).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(features[batch]) - truth[batch]).square().mean()
            loss.backward()
            optimizer.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            pred = model(vfeatures) * ys + ym
            val = (torch.linalg.vector_norm(pred - vtruth, dim=-1) / val_norms).mean().item()
        history.append(val)
        if val < best:
            best, best_epoch = val, ep
            weights = {k:v.detach().clone() for k,v in model.state_dict().items()}
    stem = out / "candidates" / f"{name}_s{seed}"
    torch.save(weights, stem.with_suffix(".pt"))
    cfg = dict(width=getattr(model, "width", 29 if name=="plain_residual" else 12),
               readout_width=getattr(model, "readout_width",32 if name=="published_fno" else None),
               modes=MODE_COUNT.get(name, 8 if name=="published_fno" else None))
    rec = dict(candidate=name, seed=seed, parameters=count_parameters(model), **cfg,
               best_epoch=best_epoch, validation_relative_l2=best, elapsed_s=time.perf_counter()-start,
               checkpoint_sha256=sha_path(stem.with_suffix(".pt")), history=history)
    write_json(stem.with_suffix(".json"),rec)
    print(f"{name} s{seed} validation {best:.6f} epoch {best_epoch} params {rec['parameters']}",flush=True)
    return rec


def select(datafile, out, workers):
    protocol = settings(tuning_data(datafile))
    protocol_file = out / "search_protocol.json"
    if protocol_file.exists():
        if json.loads(protocol_file.read_text())["settings"] != protocol:
            raise ValueError("Source, data or protocol differed from the previously recorded search.")
    else:
        write_json(protocol_file, {"declared_utc": now(), "settings": protocol})
    if (out/"selection_lock.json").exists():
        return
    if (out/"fresh_test.npz").exists():
        raise ValueError("Fresh targets already exist without their selection manifest.")
    (out/"candidates").mkdir(exist_ok=True)
    tasks=[(name,s,datafile,out) for names in FAMILIES.values() for name in names for s in SEEDS]
    records=[]
    pending=[]
    for task in tasks:
        name,seed,_,_=task
        stem=out/"candidates"/f"{name}_s{seed}"
        if stem.with_suffix(".json").exists():
            row=json.loads(stem.with_suffix(".json").read_text())
            if row["checkpoint_sha256"] != sha_path(stem.with_suffix(".pt")):
                raise ValueError(f"Corrupt checkpoint {stem}")
            records.append(row)
        else:
            pending.append(task)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records.extend(pool.map(train_one,pending))
    table=[]
    for family,names in FAMILIES.items():
        for name in names:
            group=sorted([r for r in records if r["candidate"]==name],key=lambda r:r["seed"])
            assert [r["seed"] for r in group]==list(SEEDS)
            vals=np.array([r["validation_relative_l2"] for r in group])
            table.append(dict(family=family,candidate=name, parameters=group[0]["parameters"],
                              width=group[0]["width"],readout_width=group[0]["readout_width"],modes=group[0]["modes"],
                              validation_mean=float(vals.mean()),validation_sd=float(vals.std(ddof=1))))
    write_csv(out/"candidate_summary.csv",table)
    winners={f:min([t for t in table if t["family"]==f],key=lambda t:t["validation_mean"])["candidate"] for f in FAMILIES}
    locked=dict(locked_utc=now(),search_protocol_sha256=sha_path(protocol_file),
                candidate_means=table,winners=winners,
                checkpoints={f"{r['candidate']}_s{r['seed']}":r["checkpoint_sha256"] for r in records})
    write_json(out/"selection_lock.json",locked)
    print("Selection locked", winners, flush=True)


def fresh_reference(out, lock_hash):
    """Called only after the selection lock and all 50 checkpoint hashes verify."""
    path=out/"fresh_test.npz"
    rng=np.random.Generator(np.random.PCG64(FRESH_SEED))
    k=np.arange(1,reference.N_MODES+1)
    cosine,sine=rng.standard_normal((2,FRESH_COUNT,reference.N_MODES))
    coeff=(cosine-1j*sine)*(25/((2*np.pi*k)**2+25))/np.sqrt(2)
    initial,final=reference.solve(coeff,reference.N_REFERENCE)
    _,refined=reference.solve(coeff,2*reference.N_REFERENCE)
    relative=np.linalg.norm(refined[:,::2]-final,axis=1)/np.linalg.norm(refined[:,::2],axis=1)
    mass=np.abs(initial.mean(1)-final.mean(1))
    energy=np.square(final).sum(1)/np.square(initial).sum(1)
    if relative.max()>=1e-8 or mass.max()>=1e-9 or energy.max()>1:
        raise ArithmeticError("Independent references failed physical/refinement checks")
    stride=reference.N_REFERENCE//NGRID
    arrays={"x":initial[:,::stride].astype(np.float32),"y":final[:,::stride].astype(np.float32)}
    if path.exists():
        meta=json.loads((out/"fresh_source.json").read_text())
        if meta["selection_lock_sha256"]!=lock_hash:
            raise ValueError("Test fields tied to a different selection.")
        with np.load(path) as z:
            for k,v in arrays.items(): np.testing.assert_array_equal(z[k],v)
    else:
        np.savez_compressed(path,**arrays)
        write_json(out/"fresh_source.json",dict(generated_utc=now(),selection_lock_sha256=lock_hash,
                   seed=FRESH_SEED, fields=FRESH_COUNT, initial_modes=reference.N_MODES,
                   reference_grid=reference.N_REFERENCE,grid=NGRID,nu=reference.VISCOSITY,time=reference.FINAL_TIME,
                   refinement_max=float(relative.max()),mass_drift_max=float(mass.max()),
                   energy_ratio_max=float(energy.max()),array_sha256={k:sha_bytes(v.tobytes()) for k,v in arrays.items()}))
    return arrays


@torch.no_grad()
def evaluate(datafile,out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data=tuning_data(datafile)
    protocol=out/"search_protocol.json"
    lock_path=out/"selection_lock.json"
    lock=json.loads(lock_path.read_text())
    if sha_path(protocol)!=lock["search_protocol_sha256"] or settings(data)!=json.loads(protocol.read_text())["settings"]:
        raise ValueError("Selection lock does not match training data, source or protocol.")
    for key,digest in lock["checkpoints"].items():
        if sha_path(out/"candidates"/(key+".pt"))!=digest:
            raise ValueError(f"Changed checkpoint {key}")
    arrays=fresh_reference(out,sha_path(lock_path))
    x,y=[torch.from_numpy(data[key]) for key in ("x_train","y_train")]
    xm,xs=x.mean(),x.std(unbiased=False)
    ym,ys=y.mean(),y.std(unbiased=False)
    test=(torch.from_numpy(arrays["x"])-xm)/xs
    truth=arrays["y"].astype(float)
    norms=np.linalg.norm(truth,axis=1)
    names=list(dict.fromkeys(["plain_residual",lock["winners"]["residual"],"published_fno",lock["winners"]["fno"]]))
    rows,per_field,summary=[],[],[]
    forecasts={}
    fields={}
    for name in names:
        metrics=[]
        for seed in SEEDS:
            model=model_for(name)
            model.load_state_dict(torch.load(out/"candidates"/f"{name}_s{seed}.pt",weights_only=True))
            model.eval()
            pred=(model(prepare(model,test))*ys+ym).numpy()
            forecasts[f"{name}_s{seed}"]=pred
            delta=pred.astype(float)-truth
            relative=np.linalg.norm(delta,axis=1)/norms
            fields[name,seed]=relative
            per_field.extend(dict(candidate=name,seed=seed,trajectory=i,relative_l2=v) for i,v in enumerate(relative))
            result=dict(candidate=name,seed=seed,parameters=count_parameters(model),relative_l2=relative.mean(),
                        pointwise_mse=np.square(delta).mean())
            rows.append(result); metrics.append(result)
        summary.append(dict(candidate=name,parameters=metrics[0]["parameters"],
                            **{metric+"_"+stat:float(fun([r[metric] for r in metrics]))
                               for metric in ("relative_l2","pointwise_mse")
                               for stat,fun in (("mean",np.mean),("sd",lambda val:np.std(val,ddof=1)))}))
    pairs=[]
    for i,a in enumerate(names):
        for b in names[i+1:]:
            for s in SEEDS:
                gap=fields[a,s]-fields[b,s]
                pairs.append(dict(seed=s,first=a,second=b,first_wins=int((gap<0).sum()),second_wins=int((gap>0).sum()),
                                  tied=int((gap==0).sum()),mean_first_minus_second=float(gap.mean())))
    np.savez_compressed(out/"fresh_predictions.npz",**forecasts)
    write_csv(out/"fresh_per_seed.csv",rows)
    write_csv(out/"fresh_per_trajectory.csv",per_field)
    write_csv(out/"fresh_paired.csv",pairs)
    write_csv(out/"fresh_summary.csv",summary)
    print(json.dumps(summary,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,default=ROOT/"burgers.npz")
    parser.add_argument("--output", type=Path,default=ROOT/"burgers_search")
    parser.add_argument("--workers", type=int,default=3)
    parser.add_argument("--phase",choices=("all","select","evaluate"),default="all")
    args=parser.parse_args()
    if args.workers<1:parser.error("workers must be positive")
    args.output.mkdir(exist_ok=True,parents=True)
    if args.phase in ("all","select"):select(args.data,args.output,args.workers)
    if args.phase in ("all","evaluate"):evaluate(args.data,args.output)


if __name__=="__main__":
    main()
