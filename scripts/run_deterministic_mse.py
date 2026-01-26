import json
import pathlib
import sys
from typing import Dict, Tuple

import numpy as np
import torch

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from models.base_network import BaseModel
from models.deeponet import DeepONet, DeepONetV2
from utils.data_loader import create_dataloader, load_split_data


def set_seed(seed: int = 0) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_mse(
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    *,
    epochs: int,
    lr: float,
    device: torch.device,
    print_every: int = 10,
) -> Tuple[list, list]:
    crit = torch.nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    model.to(device)
    train_hist = []
    val_hist = []

    for ep in range(1, epochs + 1):
        model.train()
        tr_sum = 0.0
        tr_n = 0
        for lam_b, x_b, y_b in train_loader:
            lam_b = lam_b.to(device)
            x_b = x_b.to(device)
            y_b = y_b.to(device)

            opt.zero_grad(set_to_none=True)
            pred = model(lam_b, x_b)
            loss = crit(pred, y_b)
            loss.backward()
            opt.step()
            tr_sum += loss.item() * lam_b.shape[0]
            tr_n += lam_b.shape[0]
        train_mse = tr_sum / max(tr_n, 1)
        train_hist.append(train_mse)

        model.eval()
        va_sum = 0.0
        va_n = 0
        with torch.no_grad():
            for lam_b, x_b, y_b in val_loader:
                lam_b = lam_b.to(device)
                x_b = x_b.to(device)
                y_b = y_b.to(device)
                pred = model(lam_b, x_b)
                loss = crit(pred, y_b)
                va_sum += loss.item() * lam_b.shape[0]
                va_n += lam_b.shape[0]
        val_mse = va_sum / max(va_n, 1)
        val_hist.append(val_mse)

        if print_every and (ep == 1 or ep % print_every == 0 or ep == epochs):
            print(f"epoch {ep:4d}/{epochs}  train_mse={train_mse:.6g}  val_mse={val_mse:.6g}")

    return train_hist, val_hist


@torch.no_grad()
def eval_test_mse(
    model: torch.nn.Module,
    test_loader: torch.utils.data.DataLoader,
    *,
    device: torch.device,
) -> float:
    crit = torch.nn.MSELoss(reduction="sum")
    model.eval()

    total = 0.0
    n = 0
    for lam_b, x_b, y_b in test_loader:
        lam_b = lam_b.to(device)
        x_b = x_b.to(device)
        y_b = y_b.to(device)
        pred = model(lam_b, x_b)
        total += crit(pred, y_b).item()
        n += lam_b.shape[0]

    # average per-sample MSE
    return total / max(n, 1)


def run_all(
    *,
    width: int = 128,
    epochs: int = 1000,
    lr: float = 5e-5,
    batch_size: int = 32,
    seed: int = 0,
) -> Dict[str, Dict[str, float]]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    datasets = ["sin_dataset", "lorenz63_dataset", "antiderivative_dataset"]
    results: Dict[str, Dict[str, float]] = {}

    for ds in datasets:
        print(f"\n=== {ds} ===")
        (lam_tr, x_tr, y_tr), (lam_va, x_va, y_va), (lam_te, x_te, y_te) = load_split_data(ds)
        train_loader = create_dataloader(lam_tr, x_tr, y_tr, batch_size=batch_size, shuffle=True)
        val_loader = create_dataloader(lam_va, x_va, y_va, batch_size=batch_size, shuffle=False)
        test_loader = create_dataloader(lam_te, x_te, y_te, batch_size=batch_size, shuffle=False)

        in_b = lam_tr.shape[1]
        in_t = x_tr.shape[1]
        out = y_tr.shape[1]

        models = {
            "ann": BaseModel(in_b + in_t, width, out),
            "deeponet": DeepONet(in_b, in_t, width, width, out),
            "edeep": DeepONetV2(in_b, in_t, width, width, out),
        }

        results[ds] = {}
        for name, model in models.items():
            print(f"\n[{ds}] training {name} (width={width}, epochs={epochs}, lr={lr}, bs={batch_size}, seed={seed}, device={device.type})")
            # reset seed per model to reduce variance between runs
            set_seed(seed)
            train_mse(model, train_loader, val_loader, epochs=epochs, lr=lr, device=device, print_every=10)
            mse = eval_test_mse(model, test_loader, device=device)
            results[ds][name] = float(mse)
            print(f"[{ds}] {name} test_mse={mse:.6g}")

    return results


def main() -> None:
    results = run_all()

    outdir = pathlib.Path("artifacts")
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = outdir / "deterministic_mse_matched_width.json"
    with open(outfile, "w") as f:
        json.dump(results, f, indent=2)

    print("\nSaved:", outfile)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
