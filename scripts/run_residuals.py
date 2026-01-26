import json
import pathlib
import sys
from typing import Dict

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from models.base_network import BaseModel
from models.deeponet import DeepONet, DeepONetV2
from train import model_training_with_validation
from utils.data_loader import create_dataloader, load_split_data


DATASET_LABELS: Dict[str, str] = {
    "sin_dataset": "Sinusoidal",
    "lorenz63_dataset": "Lorenz 63",
    "antiderivative_dataset": "Antiderivative",
}

DATASET_HYPER: Dict[str, Dict[str, float]] = {
    "sin_dataset": {"epochs": 50, "lr": 5e-5, "batch_size": 256},
    "lorenz63_dataset": {"epochs": 50, "lr": 5e-5, "batch_size": 256},
    "antiderivative_dataset": {"epochs": 50, "lr": 5e-5, "batch_size": 256},
}


def run_for_dataset(dataset_name: str, batch_size: int = 256, lr: float = 5e-5, epochs: int = 250):
    # Override with per-dataset settings if provided
    hyper = DATASET_HYPER.get(dataset_name, {})
    batch_size = hyper.get("batch_size", batch_size)
    lr = hyper.get("lr", lr)
    epochs = hyper.get("epochs", epochs)

    models = {
        "ann": lambda in_b, in_t, out: BaseModel(in_b + in_t, 64, out),
        "deeponet": lambda in_b, in_t, out: DeepONet(in_b, in_t, 16, 16, out),
        "edeep": lambda in_b, in_t, out: DeepONetV2(in_b, in_t, 16, 16, out),
    }
    colors = {"ann": "#fb9a99", "deeponet": "#1f78b4", "edeep": "#33a02c"}
    labels = {"ann": "Standard ANN", "deeponet": "DeepONet", "edeep": "E-DeepONet"}
    results = {}

    (lam_train, x_train, y_train), (lam_val, x_val, y_val), (lam_test, x_test, y_test) = load_split_data(
        dataset_name
    )
    train_loader = create_dataloader(lam_train, x_train, y_train, batch_size)
    val_loader = create_dataloader(lam_val, x_val, y_val, batch_size, shuffle=False)
    test_loader = create_dataloader(lam_test, x_test, y_test, batch_size, shuffle=False)

    for name, ctor in models.items():
        print(f"[{dataset_name}] Training {name}")
        model = ctor(lam_train.shape[1], x_train.shape[1], y_train.shape[1])
        train_hist, val_hist = model_training_with_validation(model, train_loader, val_loader, epochs, lr)

        crit = torch.nn.MSELoss()
        total = 0.0
        res = []
        with torch.no_grad():
            for lam_b, x_b, y_b in test_loader:
                pred = model(lam_b, x_b)
                total += crit(pred, y_b).item()
                res.append((pred - y_b).cpu().numpy())
        mse = total / len(test_loader)
        residuals = np.concatenate(res, axis=0).squeeze()
        results[name] = {"mse": mse, "residuals": residuals, "train_loss": train_hist, "val_loss": val_hist}

        outdir = pathlib.Path("artifacts") / dataset_name
        outdir.mkdir(parents=True, exist_ok=True)
        np.save(outdir / f"{name}_residuals.npy", residuals)
        json.dump(
            {"mse": mse, "train_loss": train_hist, "val_loss": val_hist},
            open(outdir / f"{name}_metrics.json", "w"),
            indent=2,
        )

    matplotlib.use("Agg")
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for name in ["ann", "deeponet", "edeep"]:
        res = results[name]["residuals"]
        counts, bins = np.histogram(res, bins=120, density=True)
        centers = 0.5 * (bins[1:] + bins[:-1])
        ax.plot(
            centers,
            counts,
            label=f"{labels[name]} (MSE {results[name]['mse']:.3f})",
            color=colors[name],
            linewidth=2,
        )
    ax.set_xlabel("Residual (prediction - truth)")
    ax.set_ylabel("Density")
    ax.set_title(f"Validation residual distributions — {DATASET_LABELS.get(dataset_name, dataset_name)}")
    ax.grid(alpha=0.3, linestyle="--", linewidth=0.5)
    ax.legend(frameon=False)
    plt.tight_layout()
    outdir_img = pathlib.Path("paper/Images")
    outdir_img.mkdir(parents=True, exist_ok=True)
    outfile = outdir_img / f"error_distribution_{dataset_name}.png"
    plt.savefig(outfile, dpi=300)
    
    if dataset_name == "sin_dataset":
        plt.savefig(outdir_img / "error_distribution.png", dpi=300)
    print(f"Saved plot to {outfile}")


def main():
    for ds in ["sin_dataset", "lorenz63_dataset", "antiderivative_dataset"]:
        run_for_dataset(ds)


if __name__ == "__main__":
    main()
