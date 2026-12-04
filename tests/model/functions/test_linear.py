import numpy as np
import pandas as pd
import pytest

from model.data_input.data.pandas_data import PandasData
from model.functions.linear import Linear
from tests.model.functions.data_generators import generate_gaussian_data, generate_linear_data

SEEDS = [1, 7, 42]


def make_data(seed):
    df, true_params = generate_linear_data(seed=seed)
    return PandasData(df), true_params


def test_formula():
    np.testing.assert_allclose(Linear.formula(np.array([0.0, 1.0, 2.0]), 2.0, 1.0), [1.0, 3.0, 5.0])


def test_variables_empty_before_fit():
    assert Linear().variables == {}


def guess_line_with_noise(n_points, noise_pattern):
    """Guess the line y = 2x + 1 with a repeating noise pattern added."""
    x = np.arange(n_points, dtype=float)
    noise = np.resize(noise_pattern, n_points)
    data = PandasData(pd.DataFrame({"x": x, "y": 2.0 * x + 1.0 + noise}))
    return Linear().guess_parameters(data)


# The noise patterns below only cancel out when exactly the expected number of
# neighbouring points is averaged, so the guess is exact only if the right
# number of points is used.

def test_guess_uses_3_points_when_larger_than_1_percent():
    # 100 points -> 1% is 1 point, so 3 points are averaged.
    guess = guess_line_with_noise(100, [1.0, -2.0, 1.0])
    assert guess["slope"] == pytest.approx(2.0)
    assert guess["intercept"] == pytest.approx(1.0)


def test_guess_uses_1_percent_when_larger_than_3_points():
    # 400 points -> 1% is 4 points, so 4 points are averaged.
    guess = guess_line_with_noise(400, [1.0, -1.0])
    assert guess["slope"] == pytest.approx(2.0)
    assert guess["intercept"] == pytest.approx(1.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_guess_parameters_close_to_true(seed):
    data, true_params = make_data(seed)
    guess = Linear().guess_parameters(data)
    assert guess["slope"] == pytest.approx(true_params["slope"], abs=1.0)


THRESHOLD = 0.7  # score find_function will use to decide whether to fit


def test_guess_fit_perfect_line_scores_1():
    x = np.linspace(0, 10, 100)
    data = PandasData(pd.DataFrame({"x": x, "y": -3.0 * x + 2.0}))
    assert Linear().guess_fit(data) == pytest.approx(1.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_guess_fit_linear_data_passes_threshold(seed):
    data, _ = make_data(seed)
    score = Linear().guess_fit(data)
    assert THRESHOLD < score <= 1.0


@pytest.mark.parametrize("seed", SEEDS)
def test_guess_fit_gaussian_data_fails_threshold(seed):
    df, _ = generate_gaussian_data(seed=seed)
    score = Linear().guess_fit(PandasData(df))
    assert 0.0 <= score < THRESHOLD


@pytest.mark.parametrize("seed", SEEDS)
def test_fit_recovers_true_parameters(seed):
    data, true_params = make_data(seed)
    function = Linear()
    result = function.fit(data)
    assert result is function.variables
    assert result["slope"] == pytest.approx(true_params["slope"], abs=0.1)
    assert result["intercept"] == pytest.approx(true_params["intercept"], abs=0.5)
