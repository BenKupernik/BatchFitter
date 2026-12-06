from abc import ABC, abstractmethod

import numpy as np
from scipy.optimize import curve_fit

from model.data_input.data.abstract_data import AbstractData


class AbstractFunction(ABC):
    """A function y = formula(x, **variables) that can be fitted to data.

    Subclasses set ``equation`` and ``parameter_names`` and implement
    ``formula`` and ``guess_parameters``.
    """

    # The formula as text, for the report.
    equation: str = ""

    # Names of the function's variables, in the order formula takes them.
    parameter_names: tuple = ()

    def __init__(self):
        # Current values of the variables: empty until fit is run.
        self.variables: dict[str, float] = {}

    @staticmethod
    @abstractmethod
    def formula(x, *params) -> np.ndarray:
        """Evaluate the function at x for the given parameter values."""

    @abstractmethod
    def guess_parameters(self, data: AbstractData) -> dict[str, float]:
        """Estimate the variables from the data, as a starting point for fit."""

    def evaluate(self, x) -> np.ndarray:
        """Evaluate the function at x using the current variables."""
        return self.formula(np.asarray(x, dtype=float),
                            *(self.variables[name] for name in self.parameter_names))

    def guess_fit(self, data: AbstractData) -> float:
        """A rough score from 0 to 1 of how well this function could fit the data.

        Used to weed out functions that would fit badly before running fit:
        1 means a likely good fit, 0 a likely bad one. The score is R^2 of
        the curve from guess_parameters against the data, clipped to [0, 1].
        """
        guess = self.guess_parameters(data)
        y_guess = self.formula(data.x, *(guess[name] for name in self.parameter_names))
        ss_residual = np.sum((data.y - y_guess) ** 2)
        ss_total = np.sum((data.y - np.mean(data.y)) ** 2)
        return float(np.clip(1 - ss_residual / ss_total, 0.0, 1.0))

    def fit(self, data: AbstractData) -> dict[str, float]:
        """Fit the function to the data, starting from the guessed values.

        Sets and returns the best-fit variables.
        """
        guess = self.guess_parameters(data)
        p0 = [guess[name] for name in self.parameter_names]
        best, _covariance = curve_fit(self.formula, data.x, data.y, p0=p0)
        self.variables = {name: float(v) for name, v in zip(self.parameter_names, best)}
        return self.variables
