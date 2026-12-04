from abc import ABC, abstractmethod

import numpy as np

from model.data_input.errors import DataError


class AbstractData(ABC):
    """Two columns of data, x and y, that can be plotted on a 2D graph.

    Data requirements:
      R1  The data shall be plottable on a 2 dimensional graph.
      R2  There shall be 2 data columns.
      R3  The 2 data columns shall be the same length.
      R4  The data shall be numeric.
      R5  The data shall be ordered so that the x column is increasing.

    R2 depends on how a subclass stores its data, so each subclass checks it.
    check_data checks the rest; subclasses call it when they are created.
    """

    @property
    @abstractmethod
    def x(self) -> np.ndarray:
        """The column plotted on the x axis."""

    @property
    @abstractmethod
    def y(self) -> np.ndarray:
        """The column plotted on the y axis."""

    @property
    @abstractmethod
    def x_label(self) -> str:
        """Name of the x column, for the x axis label."""

    @property
    @abstractmethod
    def y_label(self) -> str:
        """Name of the y column, for the y axis label."""

    def check_data(self) -> None:
        """Raise DataError if the data breaks requirement R1, R3, R4 or R5."""
        x, y = self.x, self.y

        # R4: numeric (booleans do not count as numeric data).
        for name, col in (("x", x), ("y", y)):
            if not np.issubdtype(col.dtype, np.number):
                raise DataError(f"The {name} column is not numeric.")

        # R3: same length. A missing value (NaN) makes a column shorter.
        x_count, y_count = np.count_nonzero(~np.isnan(x)), np.count_nonzero(~np.isnan(y))
        if len(x) != len(y) or x_count != y_count or x_count != len(x):
            raise DataError(
                f"The columns are not the same length: x has {x_count} values, y has {y_count}."
            )

        # R1: plottable. Infinite values cannot be placed on a graph.
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            raise DataError("The data contains infinite values, which cannot be plotted.")

        # R5: x increasing.
        if np.any(np.diff(x) <= 0):
            raise DataError("The x column is not in increasing order.")
