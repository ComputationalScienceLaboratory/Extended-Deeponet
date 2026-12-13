# Extended-DeepONets

Code and data for *Extended-DeepONets: A Learnable Fusion Network for Operator
Approximation*. E-DeepONet uses a multilayer perceptron (MLP) to combine the
branch and trunk features. The MLP can predict the full output or learn a
residual correction to a dot product. The [model examples](src/README.md)
cover both forms and a periodic model for a known translation.

## Data and reproducibility files

The [five HDF5 files](results/hdf5/) contain the original CSV collections,
training records, models, predictions and scripts. The
[data guide](results/hdf5/README.md) describes how to download individual
files, check their SHA-256 digests and extract them without losing the
directory structure. The raw CSVs and the two ZIP files below contain the
same underlying data. You can choose the format that suits your workflow.

## Reproduce the figures and tables from saved runs

Run these commands from the root of a fresh checkout. The experiments used
Python 3.13.5 and CPU PyTorch 2.9.1. The two results archives are ordinary Git
files, so this step works without downloading the raw CSVs.

```sh
python -m pip install -r src/env/requirements.lock.txt
python -m unittest discover -s tests
unzip -n results/ESM_5_repeated_experiments.zip 'artifacts/*'
python scripts/reviewer_tables.py --output artifacts/exhibits
```

The last command writes five LaTeX tables and two PNG figures to
`artifacts/exhibits/`. The `-n` flag keeps existing files. Use a clean checkout
if you have already run experiments in `artifacts/reviewer_r2/`.

| Paper results | Data and code |
| --- | --- |
| Table 2 and Figure 5 | The [results archive](results/ESM_4_supplementary_results.zip) contains the matched-width training log, test MSEs, residual arrays and plotting instructions. |
| Tables 4–5 and Figure 9 | The [five-seed archive](results/ESM_5_repeated_experiments.zip) contains the parametric splits, fusion comparisons and 19 allocation settings from [the parametric experiments](scripts/reviewer_parametric.py). |
| Table 6 and Figure 10 | The five-seed archive includes the [periodic Burgers fields](scripts/reviewer_burgers.py), [model runs](scripts/reviewer_burgers_models.py) and [validation search](scripts/reviewer_burgers_search.py). |
| Tables 7–8 | The five-seed archive includes the [advection benchmark](scripts/reviewer_advection.py), [shift-aware comparisons](scripts/reviewer_advection_search.py) and [product-feature comparison](scripts/reviewer_product_fusion.py). |

The five-seed archive includes validation histories, checkpoints, held-out
predictions and the configuration selected for each model family. Its
`README.txt` gives the full retraining and evaluation commands. To verify
the archived files separately from your checkout, use an empty directory.

```sh
python -m zipfile -e results/ESM_5_repeated_experiments.zip artifacts/verification
(cd artifacts/verification && sha256sum --quiet -c SHA256SUMS.txt)
```

## Train from the raw data

The sinusoidal, Lorenz 63 and antiderivative tasks use two collections
tracked by Git LFS. Within each task, the same row in `control_input.csv`,
`instance_input.csv` and `output.csv` identifies one example. The five-seed
parametric comparisons use `datasets_small/`. The ensemble example in
[`src/train.py`](src/train.py) uses `datasets/`.

```sh
git lfs pull --include="datasets_small/**"
python scripts/reviewer_parametric.py --workers 4 --output artifacts/replay/parametric
python scripts/reviewer_parametric.py --residual-only --workers 4 --output artifacts/replay/parametric
```

To run the ensemble example, use `git lfs pull --include="datasets/**"`
and then `python src/train.py --fusion residual --dataset sin_dataset`.
The other fusion option is `mlp`.

The five-seed comparisons use fixed data splits and report the sample
standard deviation across training seeds 0–4. The exact row selections for
some other experiments, including the 200,000-parameter allocation study,
are unavailable. Table 2 reports one run per task and architecture. Its
scores and the separate Figure 5 residuals are preserved in the results archive.
