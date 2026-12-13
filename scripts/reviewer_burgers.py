"""Generate the periodic viscous Burgers field-to-field benchmark used in the revision."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SPLITS = {"train": 512, "val": 96, "test": 128}
SEED = 20260125
N_SENSORS = 64
N_REFERENCE = 256
N_MODES = 31
VISCOSITY = 0.01
FINAL_TIME = 1.0


def draw_fields(n_fields):
    """Sample coefficients for modes 1,...,31 of a real Gaussian Fourier series."""
    mode = np.arange(1, N_MODES + 1)
    amplitudes = 25 / ((2 * np.pi * mode) ** 2 + 25)
    rng = np.random.Generator(np.random.PCG64(SEED))
    cosine, sine = rng.standard_normal((2, n_fields, N_MODES))
    # sqrt(2)*cos and sqrt(2)*sin are orthonormal on the unit torus.
    return (cosine - 1j * sine) * amplitudes / np.sqrt(2)


def solve(coefficients, n_grid):
    """Use the periodic Cole–Hopf transform and exact Fourier heat evolution."""
    k = 2 * np.pi * np.arange(n_grid // 2 + 1)
    spectrum = np.zeros((len(coefficients), len(k)), dtype=complex)
    spectrum[:, 1 : N_MODES + 1] = coefficients * n_grid
    initial = np.fft.irfft(spectrum, n=n_grid)

    primitive = np.zeros_like(spectrum)
    primitive[:, 1:] = spectrum[:, 1:] / (1j * k[1:])
    log_phi = -np.fft.irfft(primitive, n=n_grid) / (2 * VISCOSITY)
    # Per-field constant factors cancel in the logarithmic derivative.
    phi_initial = np.exp(log_phi - log_phi.max(axis=1, keepdims=True))
    phi_hat = np.fft.rfft(phi_initial) * np.exp(-VISCOSITY * k**2 * FINAL_TIME)
    phi = np.fft.irfft(phi_hat, n=n_grid)
    if np.any(phi <= 0):
        raise ArithmeticError("Cole–Hopf heat solution lost positivity")
    phi_x = np.fft.irfft(1j * k * phi_hat, n=n_grid)
    return initial, -2 * VISCOSITY * phi_x / phi


def generate(output_dir):
    coefficients = draw_fields(sum(SPLITS.values()))
    initial, final = solve(coefficients, N_REFERENCE)
    _, refined = solve(coefficients, 2 * N_REFERENCE)
    refinement_error = np.linalg.norm(refined[:, ::2] - final, axis=1)
    refinement_error /= np.linalg.norm(refined[:, ::2], axis=1)
    mass_error = np.abs(final.mean(axis=1) - initial.mean(axis=1))
    energy_ratio = np.sum(final**2, axis=1) / np.sum(initial**2, axis=1)
    if not (refinement_error.max() < 1e-8 and mass_error.max() < 1e-9
            and energy_ratio.max() <= 1):
        raise ArithmeticError("Reference solution failed refinement or conservation checks")

    arrays = {}
    first = 0
    for split, count in SPLITS.items():
        rows = slice(first, first + count)
        stride = N_REFERENCE // N_SENSORS
        arrays[f"x_{split}"] = initial[rows, ::stride].astype(np.float32)
        arrays[f"y_{split}"] = final[rows, ::stride].astype(np.float32)
        first += count

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "burgers.npz", **arrays)
    metadata = {
        "provenance": "Generated for this study with scripts/reviewer_burgers.py.",
        "problem_reference": "https://openreview.net/forum?id=c8P9NQVtmnO",
        "equation": "u_t + (u^2/2)_x = nu*u_xx, x in [0,1), periodic, unforced",
        "nu": VISCOSITY,
        "target_time": FINAL_TIME,
        "initial_condition": (
            "Independent cosine and sine coefficients at integer modes k=1,...,31 "
            "have standard deviation sqrt(2)*25/((2*pi*k)^2+25), in the "
            "unnormalized cosine/sine basis. Zero spatial mean."
        ),
        "solver": (
            "Periodic zero-mean Cole-Hopf transformation: form phi0=exp(-integral(u0)/(2*nu)), "
            "evolve its Fourier coefficients by exp(-nu*(2*pi*k)^2*t), then "
            "recover u=-2*nu*phi_x/phi. Float64 reference arithmetic."
        ),
        "reference_grid": N_REFERENCE,
        "spatial_grid": "j/64, j=0,...,63, periodic endpoint excluded",
        "arrays": (
            "x_train/x_val/x_test are initial values and y_train/y_val/y_test are "
            "time-one values in physical units. Each float32 row is one trajectory."
        ),
        "split": SPLITS,
        "split_order": "Contiguous, nonoverlapping blocks of independent generated fields, train then val then test.",
        "rng": "NumPy Generator(PCG64)",
        "seed": SEED,
        "numpy_version": np.__version__,
        "refinement_grid": 2 * N_REFERENCE,
        "validation_trajectories_checked": len(coefficients),
        "max_relative_l2_refined_solution_difference": float(refinement_error.max()),
        "max_absolute_spatial_mean_drift": float(mass_error.max()),
        "max_final_to_initial_squared_l2_ratio": float(energy_ratio.max()),
        "array_sha256_c_order": {
            key: hashlib.sha256(value.tobytes(order="C")).hexdigest()
            for key, value in arrays.items()
        },
    }
    (output_dir / "burgers_source.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/reviewer_r2"))
    args = parser.parse_args()
    print(json.dumps(generate(args.output_dir), indent=2))
