"""Render the manuscript tables and figures from the individual training records."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, ScalarFormatter

ROOT = Path(__file__).resolve().parents[1]
SEEDS = tuple(range(5))
TASKS = {"sin_dataset": "Sinusoidal", "lorenz63_dataset": "Lorenz 63",
         "antiderivative_dataset": "Antiderivative"}
FUSIONS = {"ann": "ANN", "dot": "DeepONet", "hadamard": "Hadamard",
           "bilinear": "Rank-8 bilinear", "full_bilinear": "Full bilinear",
           "gated": "Gated", "edeep50": "E-DeepONet (MLP)", "residual50": "E-DeepONet (residual)"}
OPERATORS = {"dot": "DeepONet", "mlp": "E-DeepONet (MLP)", "residual": "E-DeepONet (residual)", "fno": "FNO"}
COLORS = ("#0072B2", "#D55E00", "#7954A1", "#00866C")
ROW = r" \\"


def pm(center, spread, scale=1):
    return rf"${center * scale:.5g}\,\pm\,{spread * scale:.2g}$"


def table(path, caption, label, alignment, rows):
    lines = [r"\begin{table}[htbp]", r"\centering", rf"\caption{{{caption}}}",
             rf"\label{{tab:{label}}}", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}" + alignment + r"@{}}", r"\toprule", *rows,
             r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def same(value, expected):
    if not math.isclose(value, expected, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"Aggregate differs from saved summary: {value} vs {expected}")


def parametric_groups(root, methods):
    with (root / "summary.csv").open(newline="") as f:
        summary = {(r["dataset"], r["model"]): r for r in csv.DictReader(f)}
    if "residual50" in methods:
        with (root / "residual_summary.csv").open(newline="") as f:
            summary.update({(r["dataset"], r["model"]): r for r in csv.DictReader(f)})
    groups = {}
    for task in TASKS:
        for method in methods:
            key = (task, method)
            if method.startswith("edeep"):
                # Accept zero-padded or unpadded percentage labels.
                candidates = [k for k in summary if k[0] == task and k[1].startswith("edeep")
                              and int(k[1][5:]) == int(method[5:])]
                if len(candidates) != 1:
                    raise ValueError(f"Expected one allocation summary for {key}")
                key = candidates[0]
            summary_row = summary[key]
            runs = []
            for seed in SEEDS:
                path = root / "runs" / f"{task}_{key[1]}_seed{seed}.json"
                row = json.loads(path.read_text())
                if (row["dataset"], row["model"], row["seed"]) != (*key, seed):
                    raise ValueError(f"Record identity mismatch in {path}")
                if row["parameters"] != int(summary_row["parameters"]):
                    raise ValueError(f"Parameter count mismatch in {path}")
                if method.startswith("edeep"):
                    same(row["fusion_parameters"] / row["parameters"], row["fusion_fraction"])
                    same(row["fusion_fraction"], float(summary_row["fusion_fraction"]))
                runs.append(row)
            result = {"parameters": runs[0]["parameters"], "fusion": runs[0]["fusion_fraction"]}
            for split, metric in (("validation", "nll"), ("test", "mse")):
                values = [r[split][metric] for r in runs]
                center, spread = mean(values), stdev(values)
                same(center, float(summary_row[f"{split}_{metric}_mean"]))
                same(spread, float(summary_row[f"{split}_{metric}_sd"]))
                result[metric] = (center, spread)
            groups[task, method] = result
    return groups


def fusion_table(groups, output):
    rows = []
    for metric, label in (("mse", "Test MSE"), ("nll", "Validation NLL")):
        if rows:
            rows.extend([r"\midrule"])
        rows.append(r"\multicolumn{4}{@{}l}{\textit{" + label + "}}" + ROW)
        headers = list(TASKS.values())
        if metric == "mse":
            headers[-1] += r" ($10^{-3}$)"
        rows.extend(["Architecture & " + " & ".join(headers) + ROW, r"\midrule"])
        for method, name in FUSIONS.items():
            cells = [pm(*groups[t, method][metric],
                        scale=1000 if metric == "mse" and t == "antiderivative_dataset" else 1)
                     for t in TASKS]
            rows.append(" & ".join([name, *cells]) + ROW)
    caption = (r"Parametric task comparisons under a common parameter budget. Entries give the mean "
               r"and sample standard deviation over five training seeds. Both MLP fusion models target a "
               r"50\% fusion share. Antiderivative test MSE is reported in units of $10^{-3}$.")
    table(output / "r2_parametric.tex", caption, "parametric", "lccc", rows)


def allocation_table(groups, output):
    rows = [r"Target (\%) & Actual (\%) & Parameters & Validation NLL & Test MSE" + ROW]
    for task, name in TASKS.items():
        rows.extend([r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{name}}}}}" + ROW])
        for target in (15, 50, 85):
            rec = groups[task, f"edeep{target}"]
            cells = [str(target), f'{100 * rec["fusion"]:.2f}', f'{rec["parameters"]:,}',
                     pm(*rec["nll"]), pm(*rec["mse"])]
            rows.append(" & ".join(cells) + ROW)
    caption = ("Representative E-DeepONet allocations. The actual share counts fusion-network "
               "weights and biases as a percentage of all trainable parameters. Errors give "
               "the mean and sample standard deviation across five training seeds.")
    table(output / "r2_allocation.tex", caption, "allocation", "rrrcc", rows)


def allocation_plot(groups, output):
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.6), layout="constrained")
    for ax, (task, title) in zip(axes, TASKS.items()):
        rows = sorted((groups[task, f"edeep{p}"] for p in range(5, 100, 5)),
                      key=lambda r: r["fusion"])
        x = np.array([100 * r["fusion"] for r in rows])
        center, sd = np.array([r["nll"] for r in rows]).T
        ax.fill_between(x, center - sd, center + sd, color=COLORS[0], alpha=0.18, linewidth=0)
        ax.plot(x, center, color=COLORS[0], marker="o", markersize=2.3, lw=1.2)
        best = int(np.argmin(center))
        ax.scatter(x[best], center[best], marker="*", s=65, c=COLORS[1], zorder=3)
        ax.set_title(title)
        ax.text(0.04, 0.04, f"Minimum at {x[best]:.1f}%", fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": 1.5},
                transform=ax.transAxes)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Validation NLL")
    fig.supxlabel("Measured fraction of parameters in the fusion network (%)", fontsize=9)
    fig.savefig(output / "r2_allocation.png", dpi=300)
    plt.close(fig)


def burgers(root, output):
    summary = json.loads((root / "burgers_summary.json").read_text())
    residual_dir = root / "burgers_residual"
    summary.update(json.loads((residual_dir / "summary.json").read_text()))
    with np.load(root / "burgers.npz", allow_pickle=False) as data:
        truth = data["y_test"].astype(np.float64)
    groups = {}
    rows = [r"Architecture & Parameters & Relative $L^2$ & Pointwise MSE ($10^{-3}$)" + ROW,
            r"\midrule"]
    for model, name in OPERATORS.items():
        runs = []
        run_dir = residual_dir / "runs" if model == "residual" else root / "burgers_runs"
        for seed in SEEDS:
            stem = run_dir / f"{model}_{seed}"
            rec = json.loads(stem.with_suffix(".json").read_text())
            if (rec["model"], rec["seed"]) != (model, seed):
                raise ValueError(f"Record identity mismatch in {stem}")
            hist = np.asarray(rec["validation_relative_l2"])
            if hist.shape != (100,) or not np.isfinite(hist).all():
                raise ValueError(f"Expected 100 finite validation entries in {stem}")
            if rec["best_epoch"] != int(np.argmin(hist)) + 1:
                raise ValueError(f"Inconsistent checkpoint epoch in {stem}")
            prediction = np.load(stem.with_name(stem.name + "_prediction.npy"), allow_pickle=False)
            if prediction.shape != truth.shape:
                raise ValueError(f"Prediction shape mismatch in {stem}")
            residual = prediction - truth
            relative = np.linalg.norm(residual, axis=1) / np.linalg.norm(truth, axis=1)
            np.testing.assert_allclose([relative.mean(), np.square(residual).mean()],
                                       [rec["test_relative_l2"], rec["test_mse"]], rtol=5e-6)
            if rec["parameters"] != summary[model]["parameters"]:
                raise ValueError(f"Parameter count mismatch in {stem}")
            runs.append(rec)
        cells = [name, f'{runs[0]["parameters"]:,}']
        for key, scale in (("test_relative_l2", 1), ("test_mse", 1000)):
            values = [r[key] for r in runs]
            center, spread = mean(values), stdev(values)
            same(center, summary[model][key]["mean"])
            same(spread, summary[model][key]["sd"])
            cells.append(pm(center, spread, scale))
        rows.append(" & ".join(cells) + ROW)
        groups[model] = runs
    table(output / "r2_burgers.tex",
          (r"Time-one Burgers prediction on 128 held-out trajectories. Test metrics give the "
           r"mean and sample standard deviation across five training seeds. Relative $L^2$ "
           r"error gives equal weight to each trajectory. Pointwise MSE is in units of $10^{-3}$."),
          "burgers", "lrcc", rows)

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 2.9), layout="constrained")
    positions = np.arange(len(OPERATORS))
    for seed in SEEDS:
        errors = [groups[m][seed]["test_relative_l2"] for m in OPERATORS]
        # A common visual offset keeps individual seeds visible without altering any y value.
        x = positions + (seed - 2) * .027
        left.plot(x, errors, color="#939aa1", lw=0.75, alpha=.85, zorder=1)
        left.scatter(x, errors, c=COLORS, s=16, edgecolors="white", linewidths=.35, zorder=2)
    left.set_xticks(positions, ["Dot", "E-DeepONet\n(MLP)", "E-DeepONet\n(residual)", "FNO"], fontsize=7.5)
    left.set_xlim(-.2, len(positions) - .8)
    left.set_ylim(bottom=0)
    left.set_ylabel(r"Mean trajectory-relative $L^2$ error")
    left.set_title("(a) Test error by training seed", loc="left")
    right.set_title("(b) Validation error during training", loc="left")
    epochs = np.arange(1, 101)
    positive_bands = True
    for (model, name), color in zip(OPERATORS.items(), COLORS):
        values = np.asarray([r["validation_relative_l2"] for r in groups[model]])
        center = values.mean(axis=0)
        sd = values.std(axis=0, ddof=1)
        positive_bands &= bool(np.all(center - sd > 0))
        right.plot(epochs, center, label=name, color=color, lw=1.5)
        right.fill_between(epochs, center - sd, center + sd, color=color,
                           alpha=.16, linewidth=0)
    if positive_bands:
        right.set_yscale("log")
        right.set_yticks([.05, .1, .2, .5, 1])
        right.yaxis.set_major_formatter(ScalarFormatter())
        right.tick_params(axis="y", which="minor", length=0, labelleft=False)
    right.set_xlim(1, 100)
    right.set_xticks([1, 25, 50, 75, 100])
    right.set_xlabel("Epoch")
    right.legend(loc="upper right", fontsize=8, frameon=False)
    for ax in (left, right):
        ax.grid(axis="y", alpha=.22)
    fig.savefig(output / "r2_burgers.png", dpi=300)
    plt.close(fig)


def advection_table(root, output):
    names = {"ann": "ANN", "dot8": "DeepONet (8 features)",
             "dot24": "DeepONet (24 features)", "mlp8": "E-DeepONet (MLP, 8 features)",
             "residual8": "E-DeepONet (residual, 8 features)", "fno": "FNO"}
    with (root / "advection" / "summary.csv").open(newline="") as f:
        results = {(r["model"], int(r["concentration"])): r for r in csv.DictReader(f)}
    rows = [r"Architecture & Parameters & Broad pulse & Narrow pulse" + ROW, r"\midrule"]
    for model, name in names.items():
        broad, narrow = results[model, 2], results[model, 32]
        if broad["parameters"] != narrow["parameters"]:
            raise ValueError(f"Model size changed across pulse widths for {model}")
        errors = [pm(float(r["mean_relative_l2"]), float(r["sd_relative_l2"]))
                  for r in (broad, narrow)]
        rows.append(" & ".join([name, f'{int(broad["parameters"]):,}', *errors]) + ROW)
    caption = (r"Periodic advection at 128 held-out speeds. Entries give mean test "
               r"relative $L^2$ error and sample standard deviation across five training seeds. "
               r"Pulse concentrations are $\kappa=2$ (broad) and $\kappa=32$ (narrow).")
    table(output / "r2_advection.tex", caption, "advection", "lrcc", rows)


def confirmation_table(root, output):
    """Compare selected advection models with their controls on common fresh speeds."""
    folder = root / "advection_search"
    with (folder / "fresh_per_seed.csv").open(newline="") as stream:
        scores = list(csv.DictReader(stream))

    def formatted(values, identical=False):
        center = mean(values)
        spread = stdev(values)
        if center >= 0.001:
            return f"${center:.4f}$" if identical else rf"${center:.4f}\pm{spread:.4f}$"
        exponent = math.floor(math.log10(center))
        unit = 10 ** exponent
        if identical:
            return rf"${center/unit:.2f}\times10^{{{exponent}}}$"
        return rf"$({center/unit:.3g}\pm{spread/unit:.2g})\times10^{{{exponent}}}$"

    rows = [r"Model & Broad pulse & Narrow pulse" + ROW, r"\midrule"]
    names = {
        "mlp8": "E-DeepONet (MLP)",
        "residual8": "E-DeepONet (residual)",
        "fno": "FNO",
        "skip_only": "Fitted harmonic sum alone",
        "periodic_fno": "FNO with shift features",
        "periodic_edeep": "Residual E-DeepONet with shift features",
    }
    for family, name in names.items():
        cells = [name]
        for concentration in (2, 32):
            group = [r for r in scores if int(r["concentration"]) == concentration
                     and r["family"] == family]
            if {int(r["seed"]) for r in group} != set(SEEDS) or len(group) != len(SEEDS):
                raise ValueError(f"Incomplete seed set for {family}, {concentration}.")
            cells.append(formatted([float(r["test_relative_l2"]) for r in group], family == "skip_only"))
        rows.append(" & ".join(cells) + ROW)
    table(output / "r2_confirmation.tex",
          r"Mean test relative $L^2$ error on 256 independent advection speeds. "
          r"Spreads are sample standard deviations over five training seeds. "
          r"The least-squares harmonic sum is deterministic.", "confirmation", "lcc", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=ROOT / "artifacts/reviewer_r2", type=Path)
    parser.add_argument("--output", default=ROOT / "submission", type=Path)
    parser.add_argument("--part", choices=["all", "fusion", "representative", "sweep", "burgers", "advection", "confirmation"],
                        default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.titlepad": 7,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "legend.handlelength": 1.4})
    if args.part in ("all", "fusion", "representative", "sweep"):
        methods = set()
        if args.part in ("all", "fusion"):
            methods.update(FUSIONS)
        if args.part == "representative":
            methods.update(f"edeep{p}" for p in (15, 50, 85))
        if args.part in ("all", "sweep"):
            methods.update(f"edeep{p}" for p in range(5, 100, 5))
        groups = parametric_groups(args.results / "parametric", sorted(methods))
        if args.part in ("all", "fusion"):
            fusion_table(groups, args.output)
        if args.part in ("all", "representative"):
            allocation_table(groups, args.output)
        if args.part in ("all", "sweep"):
            allocation_plot(groups, args.output)
    if args.part in ("all", "burgers"):
        burgers(args.results, args.output)
    if args.part in ("all", "advection"):
        advection_table(args.results, args.output)
    if args.part in ("all", "confirmation"):
        confirmation_table(args.results, args.output)


if __name__ == "__main__":
    main()
