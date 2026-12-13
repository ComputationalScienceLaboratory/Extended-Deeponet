# Data and code for Extended-DeepONets

Each HDF5 file contains one part of the study. Select a filename to open
its GitHub page and download the file, or use Git LFS. The five files total
926 MB. The number at the start of each filename identifies its contents.

| File | Size | Contents |
| --- | ---: | --- |
| [ESM_1_source_pool_sin.h5](ESM_1_source_pool_sin.h5) | 298 MB | Sinusoidal inputs and targets in both CSV collections |
| [ESM_2_source_pool_lorenz63.h5](ESM_2_source_pool_lorenz63.h5) | 321 MB | Lorenz 63 parameters, states and targets in both collections |
| [ESM_3_source_pool_antiderivative.h5](ESM_3_source_pool_antiderivative.h5) | 260 MB | Antiderivative inputs and targets in both collections |
| [ESM_4_supplementary_results.h5](ESM_4_supplementary_results.h5) | 8.6 MB | Run log and test MSEs for Table 2, test residuals and metrics for Figure 5 |
| [ESM_5_repeated_experiments.h5](ESM_5_repeated_experiments.h5) | 37 MB | Section 4.4 splits, PDE fields, per-seed records, fitted models, predictions, training and analysis scripts |

The first three files contain the raw source collections. Exact row selections
are unavailable for some experiments, including the 200,000-parameter
allocation study. The fifth file contains the split records for the five-seed
comparisons.

## Download and verify

From the repository root, run the following commands to fetch all five files
in a Git LFS checkout and check them against [SHA256SUMS.txt](SHA256SUMS.txt).

```sh
git lfs pull --include="results/hdf5/*.h5"
(cd results/hdf5 && sha256sum -c SHA256SUMS.txt)
```

## Read the files

Install h5py and run the [extraction script](../../scripts/extract_hdf5.py)
from the repository root. It creates one directory for each file under
`extracted/`, checks each extracted file's SHA-256 digest and stops if a
destination already exists.

```sh
python -m pip install "h5py>=3.11"
python scripts/extract_hdf5.py
```

To regenerate Tables 4–8 and Figures 9–10 using just the fifth file, run
these commands from the repository root with the
[experiment dependencies](../../src/env/requirements.lock.txt) installed.

```sh
python scripts/extract_hdf5.py --output example results/hdf5/ESM_5_repeated_experiments.h5
python example/ESM_5/scripts/reviewer_tables.py --output example/exhibits
```

Each HDF5 file has a UTF-8 `/README` dataset with extraction instructions.
Under `/files`, each original path points to a one-dimensional array of
unsigned bytes. For example, this reads the smaller sinusoidal collection's
control inputs directly into pandas.

```python
import io
import h5py
import pandas as pd

with h5py.File("results/hdf5/ESM_1_source_pool_sin.h5", "r") as data:
    raw = data["files/datasets_small/sin_dataset/control_input.csv"]
    controls = pd.read_csv(io.BytesIO(raw[:].tobytes()))
```
