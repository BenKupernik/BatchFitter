import numpy as np

from model.functions.abstract_function import AbstractFunction

# Full width at half maximum = FWHM_PER_SIGMA * sigma
FWHM_PER_SIGMA = 2 * np.sqrt(2 * np.log(2))


class Gaussian(AbstractFunction):
    """A single peak."""

    equation = "y = amplitude * exp(-(x - center)^2 / (2 * sigma^2))"
    parameter_names = ("amplitude", "center", "sigma")

    @staticmethod
    def formula(x, amplitude, center, sigma):
        return amplitude * np.exp(-((x - center) ** 2) / (2 * sigma**2))

    def guess_parameters(self, data):
        # Peak height and position from the highest point; width from the
        # span of points that are above half the peak height.
        x, y = data.x, data.y
        peak = int(np.argmax(y))
        above_half = x[y >= y[peak] / 2]
        fwhm = max(above_half.max() - above_half.min(), np.diff(x).min())
        return {
            "amplitude": float(y[peak]),
            "center": float(x[peak]),
            "sigma": float(fwhm / FWHM_PER_SIGMA),
        }
