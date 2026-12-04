import numpy as np
import plotly.graph_objects as go

from model.data_input.data.abstract_data import AbstractData
from model.functions.abstract_function import AbstractFunction


class Model:
    """Data together with the function fitted to it (or None if nothing fit)."""

    def __init__(self, data: AbstractData, function: AbstractFunction | None):
        self.data = data
        self.function = function

    def aic(self) -> float:
        """Akaike information criterion of the fit: lower is better.

        n * ln(SS_residual / n) + 2k, for n data points and k fitted variables.
        The 2k term penalises extra variables, so a function with more
        variables only wins if it fits clearly better.
        """
        x, y = self.data.x, self.data.y
        n, k = len(x), len(self.function.parameter_names)
        ss_residual = np.sum((y - self.function.evaluate(x)) ** 2)
        return float(n * np.log(ss_residual / n) + 2 * k)

    def display(self, title: str = "") -> go.Figure:
        """A Plotly figure of the data as points and the fit as a line."""
        x, y = self.data.x, self.data.y

        figure = go.Figure()
        figure.add_trace(go.Scatter(x=x, y=y, mode="markers", name="Data"))

        if self.function is None:
            title += " (no function fit the data)"
        else:
            variables = ", ".join(f"{name}={value:.4g}"
                                  for name, value in self.function.variables.items())
            figure.add_trace(go.Scatter(
                x=x, y=self.function.evaluate(x), mode="lines",
                name=f"{type(self.function).__name__} ({variables})",
            ))

        figure.update_layout(title=title, xaxis_title=self.data.x_label,
                             yaxis_title=self.data.y_label,
                             legend={"orientation": "h", "y": -0.2})
        return figure
