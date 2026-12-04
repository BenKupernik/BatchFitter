import numpy as np
import pytest

from model.data_input.data.pandas_data import PandasData
from model.functions.gaussian import Gaussian
from tests.model.functions.data_generators import generate_gaussian_data, generate_linear_data

SEEDS = [1, 7, 42]


def make_data(seed):
    df, true_params = generate_gaussian_data(seed=seed)
    return PandasData(df), true_params


def test_formula():
    y = Gaussian.formula(np.array([4.0, 5.0, 6.0]), 10.0, 5.0, 1.0)
    np.testing.assert_allclose(y, [10.0 * np.exp(-0.5), 10.0, 10.0 * np.exp(-0.5)])


def test_variables_empty_before_fit():
    assert Gaussian().variables == {}


@pytest.mark.parametrize("seed", SEEDS)
def test_guess_parameters_close_to_true(seed):
    data, true_params = make_data(seed)
    guess = Gaussian().guess_parameters(data)
    assert guess["amplitude"] == pytest.approx(true_params["amplitude"], rel=0.2)
    assert guess["center"] == pytest.approx(true_params["center"], abs=0.5)
    assert guess["sigma"] == pytest.approx(true_params["sigma"], rel=0.5)


THRESHOLD = 0.7  # score find_function will use to decide whether to fit


@pytest.mark.parametrize("seed", SEEDS)
def test_guess_fit_gaussian_data_passes_threshold(seed):
    data, _ = make_data(seed)
    score = Gaussian().guess_fit(data)
    assert THRESHOLD < score <= 1.0


@pytest.mark.parametrize("seed", SEEDS)
def test_guess_fit_linear_data_fails_threshold(seed):
    df, _ = generate_linear_data(seed=seed)
    score = Gaussian().guess_fit(PandasData(df))
    assert 0.0 <= score < THRESHOLD


@pytest.mark.parametrize("seed", SEEDS)
def test_fit_recovers_true_parameters(seed):
    data, true_params = make_data(seed)
    function = Gaussian()
    result = function.fit(data)
    assert result is function.variables
    assert result["amplitude"] == pytest.approx(true_params["amplitude"], rel=0.05)
    assert result["center"] == pytest.approx(true_params["center"], abs=0.05)
    assert abs(result["sigma"]) == pytest.approx(true_params["sigma"], rel=0.05)
