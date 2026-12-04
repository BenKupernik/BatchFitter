"""Tests that PandasData meets the data requirements (see AbstractData)."""

import numpy as np
import pandas as pd
import pytest

from model.data_input.data.pandas_data import PandasData
from model.data_input.errors import DataError


def test_valid_data_is_accepted():
    data = PandasData(pd.DataFrame({"x": [1, 2, 3], "y": [10, 20, 30]}))
    np.testing.assert_array_equal(data.x, [1, 2, 3])
    np.testing.assert_array_equal(data.y, [10, 20, 30])


def test_columns_can_have_any_names():
    data = PandasData(pd.DataFrame({"2theta": [1.0, 2.0], "intensity": [5.0, 6.0]}))
    np.testing.assert_array_equal(data.x, [1.0, 2.0])
    np.testing.assert_array_equal(data.y, [5.0, 6.0])
    assert (data.x_label, data.y_label) == ("2theta", "intensity")


# R1: plottable on a 2D graph
@pytest.mark.parametrize("df", [
    pd.DataFrame({"x": [1, 2, np.inf], "y": [1, 2, 3]}),
    pd.DataFrame({"x": [1, 2, 3], "y": [1, -np.inf, 3]}),
])
def test_r1_unplottable_values_rejected(df):
    with pytest.raises(DataError, match="infinite"):
        PandasData(df)


# R2: 2 data columns
@pytest.mark.parametrize("df", [
    pd.DataFrame({"x": [1, 2, 3]}),
    pd.DataFrame({"x": [1, 2, 3], "y": [1, 2, 3], "z": [1, 2, 3]}),
])
def test_r2_wrong_number_of_columns_rejected(df):
    with pytest.raises(DataError, match="2 columns"):
        PandasData(df)


# R3: same length
@pytest.mark.parametrize("df", [
    pd.DataFrame({"x": [1, 2, 3], "y": [1, np.nan, 3]}),
    pd.DataFrame({"x": [1, np.nan, 3], "y": [1, 2, 3]}),
])
def test_r3_different_lengths_rejected(df):
    with pytest.raises(DataError, match="same length"):
        PandasData(df)


# R4: numeric
@pytest.mark.parametrize("df", [
    pd.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "c"]}),
    pd.DataFrame({"x": ["1", "2", "3"], "y": [1, 2, 3]}),
    pd.DataFrame({"x": [1, 2, 3], "y": [True, False, True]}),
])
def test_r4_non_numeric_rejected(df):
    with pytest.raises(DataError, match="not numeric"):
        PandasData(df)


# R5: x increasing
@pytest.mark.parametrize("df", [
    pd.DataFrame({"x": [3, 2, 1], "y": [1, 2, 3]}),
    pd.DataFrame({"x": [1, 3, 2], "y": [1, 2, 3]}),
    pd.DataFrame({"x": [1, 2, 2], "y": [1, 2, 3]}),
])
def test_r5_x_not_increasing_rejected(df):
    with pytest.raises(DataError, match="increasing"):
        PandasData(df)
