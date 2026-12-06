import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from model.data_input.data.pandas_data import PandasData
from model.functions.gaussian import Gaussian
from model.functions.linear import Linear
from model.model.model import Model
from model.model.report import Report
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


# nrmse

def test_nrmse_formula():
    # Every point misses by 1 and y goes from 2 to 8 -> 1 / 6
    x = np.arange(4.0)
    data = PandasData(pd.DataFrame({"x": x, "y": 2 * x + 1 + 1}))
    function = Linear()
    function.variables = {"slope": 2.0, "intercept": 1.0}
    assert Model(data, function).nrmse() == pytest.approx(1 / 6)


# report

@pytest.mark.parametrize("function_class, generator, name, equation", [
    (Linear, generate_linear_data, "Linear", "y = slope * x + intercept"),
    (Gaussian, generate_gaussian_data, "Gaussian",
     "y = amplitude * exp(-(x - center)^2 / (2 * sigma^2))"),
])
def test_report_saves_fit_results(function_class, generator, name, equation):
    model = fitted_model(function_class, generator)
    assert model.report == Report(name=name, equation=equation,
                                  parameters=model.function.variables, aic=model.aic(),
                                  nrmse=model.nrmse())


def test_report_display():
    report = Report(name="Linear", equation="y = slope * x + intercept",
                    parameters={"slope": 2.74671, "intercept": -1.28289}, aic=79.883, nrmse=0.0381)
    assert report.display() == [
        ("Function", "Linear"),
        ("Equation", "y = slope * x + intercept"),
        ("slope", "2.747"),
        ("intercept", "-1.283"),
        ("AIC", "79.9"),
        ("NRMSE", "3.8%"),
    ]


def test_report_is_none_without_fit():
    df, _ = generate_linear_data(seed=42)
    assert Model(PandasData(df), None).report is None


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
