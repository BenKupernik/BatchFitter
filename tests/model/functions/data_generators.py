"""Generate synthetic x, y data sets for testing the fit functions.

Each generator draws its true parameters from a seeded random number
generator, so the same seed always produces the same parameters and the
same noisy data. The true parameters are returned alongside the data so
tests can check that a fit recovers them.

Run this file directly to (re)write the CSV files in ./data:

    python -m tests.model.functions.data_generators
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

DEFAULT_SEED = 42
DEFAULT_N_POINTS = 200


def linear(x, slope, intercept):
    """y = slope * x + intercept"""
    return slope * x + intercept


def gaussian(x, amplitude, center, sigma):
    """y = amplitude * exp(-(x - center)^2 / (2 * sigma^2))"""
    return amplitude * np.exp(-((x - center) ** 2) / (2 * sigma**2))


def generate_linear_data(seed=DEFAULT_SEED, n_points=DEFAULT_N_POINTS,
                         x_min=0.0, x_max=10.0, noise_fraction=0.05):
    """Create noisy linear data with randomly chosen slope and intercept.

    Noise is Gaussian with a standard deviation of ``noise_fraction`` times
    the range of the noise-free y values.

    Returns (DataFrame with columns x, y; dict of the true parameters).
    """
    rng = np.random.default_rng(seed)
    params = {
        "slope": float(rng.uniform(-5.0, 5.0)),
        "intercept": float(rng.uniform(-10.0, 10.0)),
    }

    x = np.linspace(x_min, x_max, n_points)
    y_true = linear(x, **params)
    noise_sd = noise_fraction * max(np.ptp(y_true), 1e-12)
    y = y_true + rng.normal(0.0, noise_sd, n_points)

    return pd.DataFrame({"x": x, "y": y}), params


def generate_gaussian_data(seed=DEFAULT_SEED, n_points=DEFAULT_N_POINTS,
                           x_min=0.0, x_max=10.0, noise_fraction=0.02):
    """Create noisy data with one Gaussian peak with random parameters.

    The center is kept away from the edges and sigma is kept small enough
    that the whole peak lies inside [x_min, x_max]. Noise is Gaussian with
    a standard deviation of ``noise_fraction`` times the amplitude.

    Returns (DataFrame with columns x, y; dict of the true parameters).
    """
    rng = np.random.default_rng(seed)
    span = x_max - x_min
    params = {
        "amplitude": float(rng.uniform(1.0, 100.0)),
        "center": float(rng.uniform(x_min + 0.3 * span, x_max - 0.3 * span)),
        "sigma": float(rng.uniform(0.02 * span, 0.08 * span)),
    }

    x = np.linspace(x_min, x_max, n_points)
    y_true = gaussian(x, **params)
    y = y_true + rng.normal(0.0, noise_fraction * params["amplitude"], n_points)

    return pd.DataFrame({"x": x, "y": y}), params


def save_csv(df, path):
    """Write a data set to CSV (columns x, y; no index) and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def write_test_data(seed=DEFAULT_SEED, out_dir=DATA_DIR):
    """Generate the linear and Gaussian data sets and save them as CSV.

    Also writes a params CSV per data set holding the true parameters.
    Returns a dict of name -> (data path, params).
    """
    out_dir = Path(out_dir)
    results = {}
    for name, generator in (("linear", generate_linear_data),
                            ("gaussian", generate_gaussian_data)):
        df, params = generator(seed=seed)
        data_path = save_csv(df, out_dir / f"{name}_seed{seed}.csv")
        save_csv(pd.DataFrame([params]), out_dir / f"{name}_seed{seed}_params.csv")
        results[name] = (data_path, params)
    return results


if __name__ == "__main__":
    for name, (path, params) in write_test_data().items():
        print(f"{name}: {path}")
        for key, value in params.items():
            print(f"    {key} = {value:.6g}")
