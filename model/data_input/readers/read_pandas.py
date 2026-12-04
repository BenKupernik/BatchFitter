import pandas as pd

from model.data_input.data.pandas_data import PandasData
from model.data_input.errors import DataError
from model.data_input.readers.abstract_reader import AbstractReader


class ReadPandas(AbstractReader):
    """Reads CSV files with pandas into PandasData.

    A header row is optional: if the first row is not all numbers it is
    used as the column names.
    """

    def read_data(self, source) -> PandasData:
        return self.read_csv(source)

    def read_csv(self, source) -> PandasData:
        try:
            raw = pd.read_csv(source, header=None, dtype=str)
        except Exception as exc:
            raise DataError(f"Could not read the file: {exc}") from exc

        first_row = pd.to_numeric(raw.iloc[0], errors="coerce")
        if first_row.isna().any():
            raw.columns = [str(name).strip() for name in raw.iloc[0]]
            raw = raw.iloc[1:]

        try:
            data = raw.apply(pd.to_numeric)
        except ValueError as exc:
            raise DataError(f"The data is not numeric: {exc}") from exc

        return PandasData(data)
