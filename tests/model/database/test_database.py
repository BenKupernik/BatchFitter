import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, replace

import pandas as pd
import pytest

from model.data_input.data.pandas_data import PandasData
from model.database.database import Database
from model.model.report import Report

DATA = PandasData(pd.DataFrame({"x": [1, 2, 3], "y": [10, 20, 30]}))
OTHER_DATA = PandasData(pd.DataFrame({"x": [1, 2, 3], "y": [10, 20, 31]}))
REPORT = Report(name="Linear", equation="y = slope * x + intercept",
                parameters={"slope": 10.0, "intercept": 0.0}, aic=1.0, nrmse=0.01)


@pytest.fixture
def database(tmp_path):
    return Database(tmp_path / "test.db")


def rows(database, query):
    with closing(database.connect()) as connection:
        return connection.execute(query).fetchall()


def test_same_data_is_saved_as_one_file(database):
    first = database.save_file("a.csv", DATA)
    second = database.save_file("b.csv", DATA)
    assert first == second
    assert rows(database, "SELECT hash, name FROM file") == [(first, "a.csv")]


def test_save_file_stores_labels_and_values(database):
    database.save_file("a.csv", DATA)
    [(x_label, y_label, x, y)] = rows(database, "SELECT x_label, y_label, x, y FROM file")
    assert (x_label, y_label) == ("x", "y")
    assert (json.loads(x), json.loads(y)) == ([1, 2, 3], [10, 20, 30])


def test_list_files_returns_hash_and_name_oldest_first(database):
    first = database.save_file("a.csv", DATA)
    second = database.save_file("b.csv", OTHER_DATA)
    assert database.list_files() == [(first, "a.csv"), (second, "b.csv")]


def test_load_file_returns_saved_name_and_data(database):
    file_hash = database.save_file("a.csv", DATA)
    name, data = database.load_file(file_hash)
    assert name == "a.csv"
    pd.testing.assert_frame_equal(data.data, DATA.data, check_dtype=False)


def test_load_file_returns_none_for_unknown_hash(database):
    assert database.load_file("no_such_file") is None


def test_different_data_is_saved_as_different_files(database):
    assert database.save_file("a.csv", DATA) != database.save_file("a.csv", OTHER_DATA)
    assert len(rows(database, "SELECT * FROM file")) == 2


def test_save_model_stores_report_as_json(database):
    file_hash = database.save_file("a.csv", DATA)
    database.save_model(file_hash, REPORT)
    [(model_id, saved_hash, report)] = rows(database, "SELECT id, file_hash, report FROM model")
    assert (model_id, saved_hash) == (1, file_hash)
    assert json.loads(report) == asdict(REPORT)


def test_duplicate_function_and_parameters_excluded(database):
    file_hash = database.save_file("a.csv", DATA)
    database.save_model(file_hash, REPORT)
    database.save_model(file_hash, REPORT)
    assert len(rows(database, "SELECT * FROM model")) == 1


@pytest.mark.parametrize("change", [
    {"name": "Other"},
    {"parameters": {"slope": 11.0, "intercept": 0.0}},
])
def test_different_function_or_parameters_kept(database, change):
    file_hash = database.save_file("a.csv", DATA)
    database.save_model(file_hash, REPORT)
    database.save_model(file_hash, replace(REPORT, **change))
    assert len(rows(database, "SELECT * FROM model")) == 2


def test_same_fit_on_different_files_kept(database):
    database.save_model(database.save_file("a.csv", DATA), REPORT)
    database.save_model(database.save_file("b.csv", OTHER_DATA), REPORT)
    assert len(rows(database, "SELECT * FROM model")) == 2


def test_model_must_belong_to_a_saved_file(database):
    with pytest.raises(sqlite3.IntegrityError):
        database.save_model("no_such_file", REPORT)
