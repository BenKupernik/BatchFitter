import numpy as np
import pandas as pd
import pytest

from tests.model.functions import data_generators as gen

GENERATORS = [gen.generate_linear_data, gen.generate_gaussian_data]


@pytest.mark.parametrize("generator", GENERATORS)
def test_same_seed_is_repeatable(generator):
    df1, params1 = generator(seed=7)
    df2, params2 = generator(seed=7)
    assert params1 == params2
    pd.testing.assert_frame_equal(df1, df2)


@pytest.mark.parametrize("generator", GENERATORS)
def test_different_seed_changes_parameters(generator):
    _, params1 = generator(seed=1)
    _, params2 = generator(seed=2)
    assert params1 != params2


@pytest.mark.parametrize("generator", GENERATORS)
def test_shape_and_columns(generator):
    df, _ = generator(n_points=50)
    assert list(df.columns) == ["x", "y"]
    assert len(df) == 50
    assert np.all(np.isfinite(df.to_numpy()))


def test_gaussian_peak_inside_range():
    df, params = gen.generate_gaussian_data()
    assert df["x"].min() + 3 * params["sigma"] < params["center"]
    assert params["center"] < df["x"].max() - 3 * params["sigma"]


def test_csv_round_trip(tmp_path):
    results = gen.write_test_data(seed=3, out_dir=tmp_path)
    for name, generator in (("linear", gen.generate_linear_data),
                            ("gaussian", gen.generate_gaussian_data)):
        expected, params = generator(seed=3)
        path, saved_params = results[name]
        pd.testing.assert_frame_equal(pd.read_csv(path), expected)
        assert saved_params == params
        read_params = pd.read_csv(tmp_path / f"{name}_seed3_params.csv").iloc[0]
        assert read_params.to_dict() == pytest.approx(params)
