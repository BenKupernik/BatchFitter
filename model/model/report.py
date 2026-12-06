from dataclasses import dataclass


@dataclass
class Report:
    """The results of one fit."""

    name: str                     # name of the fitted function, e.g. "Linear"
    equation: str                 # e.g. "y = slope * x + intercept"
    parameters: dict[str, float]  # best-fit value of each variable
    aic: float                    # lower is better; only compare fits to the same data
    nrmse: float                  # typical miss as a fraction of the y range; 0 is perfect

    def display(self) -> list[tuple[str, str]]:
        """The report as (label, text) rows, ready to show on the page."""
        return [
            ("Function", self.name),
            ("Equation", self.equation),
            *((name, f"{value:.4g}") for name, value in self.parameters.items()),
            ("AIC", f"{self.aic:.1f}"),
            ("NRMSE", f"{self.nrmse:.1%}"),
        ]
