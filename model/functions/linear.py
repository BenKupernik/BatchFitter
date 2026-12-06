import math

from model.functions.abstract_function import AbstractFunction


class Linear(AbstractFunction):
    """A straight line."""

    equation = "y = slope * x + intercept"
    parameter_names = ("slope", "intercept")

    @staticmethod
    def formula(x, slope, intercept):
        return slope * x + intercept

    def guess_parameters(self, data):
        # Straight line through two points: the average of the first n points
        # and the average of the last n, where n is 3 or 1% of the data,
        # whichever is larger.
        x, y = data.x, data.y
        n = max(3, math.ceil(0.01 * len(x)))
        x_start, y_start = x[:n].mean(), y[:n].mean()
        x_end, y_end = x[-n:].mean(), y[-n:].mean()
        slope = (y_end - y_start) / (x_end - x_start)
        return {"slope": float(slope), "intercept": float(y_start - slope * x_start)}
