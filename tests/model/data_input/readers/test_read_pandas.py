"""Tests that ReadPandas reads CSV files into data that meets the data
requirements, and rejects files whose data does not."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model.data_input.data.pandas_data import PandasData
from model.data_input.errors import DataError
from model.data_input.readers.read_pandas import ReadPandas

GENERATED_DATA = Path(__file__).parents[2] / "functions" / "data"


def read_text(tmp_path, text):
    path = tmp_path / "data.csv"
    path.write_text(text)
    return ReadPandas().read_data(path)


def test_reads_file_with_header(tmp_path):
    data = read_text(tmp_path, "angle,counts\n1,10\n2,20\n3,30\n")
    assert isinstance(data, PandasData)
    assert list(data.data.columns) == ["angle", "counts"]
    np.testing.assert_array_equal(data.x, [1, 2, 3])
    np.testing.assert_array_equal(data.y, [10, 20, 30])


def test_reads_file_without_header(tmp_path):
    data = read_text(tmp_path, "1,10\n2,20\n3,30\n")
    np.testing.assert_array_equal(data.x, [1, 2, 3])
    np.testing.assert_array_equal(data.y, [10, 20, 30])


@pytest.mark.parametrize("name", ["linear_seed42.csv", "gaussian_seed42.csv"])
def test_reads_generated_test_data(name):
    path = GENERATED_DATA / name
    data = ReadPandas().read_data(path)
    expected = pd.read_csv(path)
    np.testing.assert_allclose(data.x, expected["x"])
    np.testing.assert_allclose(data.y, expected["y"])


@pytest.mark.parametrize("requirement, text", [
    ("R1", "x,y\n1,10\n2,inf\n3,30\n"),
    ("R2", "x\n1\n2\n3\n"),
    ("R2", "x,y,z\n1,10,5\n2,20,5\n3,30,5\n"),
    ("R3", "x,y\n1,10\n2,\n3,30\n"),
    ("R4", "x,y\n1,10\n2,oops\n3,30\n"),
    ("R5", "x,y\n3,10\n2,20\n1,30\n"),
])
def test_file_breaking_a_requirement_rejected(tmp_path, requirement, text):
    with pytest.raises(DataError):
        read_text(tmp_path, text)
