import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from model.data_input.data.pandas_data import PandasData
from model.functions.gaussian import Gaussian
from model.functions.linear import Linear
from model.model.model import Model
from tests.model.functions.data_generators import generate_gaussian_data, generate_linear_data


def fitted_model(function_class, generator, seed=42):
    df, _ = generator(seed=seed)
    data = PandasData(df.rename(columns={"x": "angle", "y": "counts"}))
    function = function_class()
    function.fit(data)
    return Model(data, function)


# aic

@pytest.mark.parametrize("seed", [1, 7, 42])
def test_aic_lower_for_the_right_function(seed):
    linear_on_linear = fitted_model(Linear, generate_linear_data, seed).aic()
    gaussian_on_linear = fitted_model(Gaussian, generate_linear_data, seed).aic()
    assert linear_on_linear < gaussian_on_linear

    gaussian_on_gaussian = fitted_model(Gaussian, generate_gaussian_data, seed).aic()
    linear_on_gaussian = fitted_model(Linear, generate_gaussian_data, seed).aic()
    assert gaussian_on_gaussian < linear_on_gaussian


def test_aic_formula():
    # 4 points, residuals all 1 -> SS = 4, n = 4, k = 2 -> 4 * ln(1) + 4 = 4
    x = np.arange(4.0)
    data = PandasData(pd.DataFrame({"x": x, "y": 2 * x + 1 + 1}))
    function = Linear()
    function.variables = {"slope": 2.0, "intercept": 1.0}
    assert Model(data, function).aic() == pytest.approx(4.0)


# display

def test_display_with_fit():
    model = fitted_model(Linear, generate_linear_data)
    figure = model.display(title="linear.csv")
    assert isinstance(figure, go.Figure)

    data_trace, fit_trace = figure.data
    np.testing.assert_array_equal(data_trace.x, model.data.x)
    np.testing.assert_array_equal(data_trace.y, model.data.y)
    np.testing.assert_allclose(fit_trace.y, model.function.evaluate(model.data.x))
    assert fit_trace.name.startswith("Linear (slope=")

    assert figure.layout.title.text == "linear.csv"
    assert figure.layout.xaxis.title.text == "angle"
    assert figure.layout.yaxis.title.text == "counts"


def test_display_without_fit():
    df, _ = generate_linear_data(seed=42)
    figure = Model(PandasData(df), None).display(title="linear.csv")
    assert len(figure.data) == 1
    assert "no function fit the data" in figure.layout.title.text
