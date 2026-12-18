import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict

import pandas as pd

from model.data_input.data.abstract_data import AbstractData
from model.data_input.data.pandas_data import PandasData
from model.model.report import Report

# The unique index stops the same fit (same file, function and parameters)
# from being saved twice.
SCHEMA = """
CREATE TABLE IF NOT EXISTS file (
    hash     TEXT PRIMARY KEY,
    name     TEXT NOT NULL,
    x_label  TEXT NOT NULL,
    y_label  TEXT NOT NULL,
    x        TEXT NOT NULL,
    y        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS model (
    id         INTEGER PRIMARY KEY,
    file_hash  TEXT NOT NULL REFERENCES file(hash),
    report     TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS unique_fit ON model (
    file_hash,
    json_extract(report, '$.name'),
    json_extract(report, '$.parameters')
);
"""


def hash_data(data: AbstractData) -> str:
    """SHA-256 of the x and y values. File and column names do not affect it."""
    values = data.x.astype(float).tobytes() + data.y.astype(float).tobytes()
    return hashlib.sha256(values).hexdigest()


class Database:
    """Saves files and their fit reports in a SQLite database file."""

    def __init__(self, path):
        self.path = path
        with closing(self.connect()) as connection:
            connection.executescript(SCHEMA)

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        # SQLite only enforces REFERENCES if each connection asks for it.
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def save_file(self, name: str, data: AbstractData) -> str:
        """Save the file, unless its data is already saved. Returns its hash."""
        file_hash = hash_data(data)
        with closing(self.connect()) as connection, connection:
            connection.execute(
                "INSERT INTO file (hash, name, x_label, y_label, x, y)"
                " VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                (file_hash, name, data.x_label, data.y_label,
                 json.dumps(data.x.tolist()), json.dumps(data.y.tolist())))
        return file_hash

    def list_files(self) -> list[tuple[str, str]]:
        """(hash, name) of every saved file, oldest first."""
        with closing(self.connect()) as connection:
            return connection.execute("SELECT hash, name FROM file ORDER BY rowid").fetchall()

    def load_file(self, file_hash: str) -> tuple[str, PandasData] | None:
        """The saved file's name and data, or None if no file has that hash."""
        with closing(self.connect()) as connection:
            row = connection.execute(
                "SELECT name, x_label, y_label, x, y FROM file WHERE hash = ?",
                (file_hash,)).fetchone()
        if row is None:
            return None
        name, x_label, y_label, x, y = row
        dataframe = pd.DataFrame(zip(json.loads(x), json.loads(y)), columns=[x_label, y_label])
        return name, PandasData(dataframe)

    def save_model(self, file_hash: str, report: Report) -> None:
        """Save the report, unless the same fit is already saved for this file."""
        with closing(self.connect()) as connection, connection:
            connection.execute(
                "INSERT INTO model (file_hash, report) VALUES (?, ?) ON CONFLICT DO NOTHING",
                (file_hash, json.dumps(asdict(report))))
