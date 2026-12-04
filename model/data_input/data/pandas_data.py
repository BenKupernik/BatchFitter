import numpy as np
import pandas as pd

from model.data_input.data.abstract_data import AbstractData
from model.data_input.errors import DataError


class PandasData(AbstractData):
    """Data stored in a pandas DataFrame with 2 columns.

    The first column is x and the second is y. The columns can have any names.
    Raises DataError if the DataFrame does not meet the data requirements.
    """

    def __init__(self, dataframe: pd.DataFrame):
        # R2: 2 data columns.
        if dataframe.shape[1] != 2:
            raise DataError(f"The data needs 2 columns, got {dataframe.shape[1]}.")
        self._df = dataframe.reset_index(drop=True).copy()
        self.check_data()

    @property
    def data(self) -> pd.DataFrame:
        """The underlying DataFrame (a copy, so callers cannot change this object)."""
        return self._df.copy()

    @property
    def x(self) -> np.ndarray:
        return self._df.iloc[:, 0].to_numpy()

    @property
    def y(self) -> np.ndarray:
        return self._df.iloc[:, 1].to_numpy()

    @property
    def x_label(self) -> str:
        return str(self._df.columns[0])

    @property
    def y_label(self) -> str:
        return str(self._df.columns[1])
