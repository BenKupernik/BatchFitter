import io
import os
import sqlite3
import subprocess
from contextlib import closing

import pytest

from controller.run_model import (DEPLOY_TOKEN_HEADER, EXAMPLES_DIR, MAX_UPLOAD_MB,
                                  PROJECT_DIR, create_app, find_function, fit_function)
from model.data_input.data.pandas_data import PandasData
from model.functions.gaussian import Gaussian
from model.functions.linear import Linear
from tests.model.functions.data_generators import generate_gaussian_data, generate_linear_data


@pytest.fixture
def database_path(tmp_path):
    return tmp_path / "test.db"


@pytest.fixture
def client(database_path):
    return create_app(database_path).test_client()


def upload(client, text):
    return client.post("/load_data", data={"file": (io.BytesIO(text.encode()), "data.csv")},
                       content_type="multipart/form-data")


def test_main_page_loads(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Batch Data Fitter" in response.data


def test_load_data_returns_plotly_figure(client):
    df, _ = generate_linear_data(seed=42)
    response = upload(client, df.to_csv(index=False))
    assert response.status_code == 200
    figure = response.get_json()["figure"]
    assert set(figure) >= {"data", "layout"}
    assert figure["layout"]["title"]["text"] == "data.csv"


@pytest.mark.parametrize("generator, expected_name", [
    (generate_linear_data, "Linear"),
    (generate_gaussian_data, "Gaussian"),
])
def test_load_data_returns_best_fit(client, generator, expected_name):
    df, _ = generator(seed=42)
    response = upload(client, df.to_csv(index=False))
    result = response.get_json()
    traces = result["figure"]["data"]
    assert [trace["name"].split(" ")[0] for trace in traces] == ["Data", expected_name]
    assert result["report"][0] == ["Function", expected_name]


def test_load_data_saves_file_and_model_once(client, database_path):
    df, _ = generate_linear_data(seed=1)  # not seed 42, which is the saved example
    for _ in range(2):
        upload(client, df.to_csv(index=False))
    with closing(sqlite3.connect(database_path)) as connection:
        saved = connection.execute(
            "SELECT file.name, json_extract(model.report, '$.name')"
            " FROM model JOIN file ON file.hash = model.file_hash").fetchall()
    assert saved == [("data.csv", "Linear")]


def test_load_data_rejects_file_over_upload_limit(client):
    response = upload(client, "x" * (MAX_UPLOAD_MB * 1024 * 1024 + 1))
    assert response.status_code == 413
    assert f"{MAX_UPLOAD_MB} MB" in response.get_json()["error"]


# Saved files


def saved_files(client):
    return client.get("/files").get_json()["files"]


def test_example_files_are_saved_when_app_starts(client):
    names = [file["name"] for file in saved_files(client)]
    assert names == sorted(path.name for path in EXAMPLES_DIR.glob("*.csv"))
    assert names  # there is at least one example


def test_uploaded_file_is_added_to_saved_files(client):
    df, _ = generate_linear_data(seed=1)
    upload(client, df.to_csv(index=False))
    assert saved_files(client)[-1]["name"] == "data.csv"


def test_load_file_fits_saved_file_like_an_upload(client):
    df, _ = generate_gaussian_data(seed=1)
    uploaded = upload(client, df.to_csv(index=False)).get_json()
    loaded = client.post(f"/load_file/{saved_files(client)[-1]['hash']}").get_json()
    assert loaded == uploaded


def test_load_file_unknown_hash_is_404(client):
    response = client.post("/load_file/no_such_file")
    assert response.status_code == 404
    assert "error" in response.get_json()


# deploy

TOKEN = "test-token"


@pytest.fixture
def wsgi_file(tmp_path):
    path = tmp_path / "wsgi.py"
    path.write_text("")
    os.utime(path, (0, 0))  # an old modified time, so a touch is easy to see
    return path


class FakeGit:
    """Stands in for subprocess.run: records each command instead of running
    it. Set returncode to 1 to make the command fail."""

    def __init__(self):
        self.calls = []
        self.returncode = 0

    def run(self, command, **kwargs):
        self.calls.append((command, kwargs["cwd"]))
        return subprocess.CompletedProcess(command, self.returncode,
                                           stdout="Updated.", stderr="pull failed")


@pytest.fixture
def git(monkeypatch):
    fake = FakeGit()
    monkeypatch.setattr(subprocess, "run", fake.run)
    return fake


@pytest.fixture
def deploy_client(monkeypatch, database_path, wsgi_file):
    monkeypatch.setenv("DEPLOY_TOKEN", TOKEN)
    monkeypatch.setenv("WSGI_FILE", str(wsgi_file))
    return create_app(database_path).test_client()


def deploy(client, token=None):
    headers = {} if token is None else {DEPLOY_TOKEN_HEADER: token}
    return client.post("/deploy", headers=headers)


def test_deploy_with_right_token_pulls_and_reloads(deploy_client, git, wsgi_file):
    response = deploy(deploy_client, TOKEN)
    assert response.status_code == 200
    assert git.calls == [(["git", "pull"], PROJECT_DIR)]
    assert wsgi_file.stat().st_mtime > 0  # touched


@pytest.mark.parametrize("token", [None, "", "wrong-token"])
def test_deploy_with_missing_or_wrong_token_is_refused(deploy_client, git, wsgi_file, token):
    response = deploy(deploy_client, token)
    assert response.status_code == 403
    assert git.calls == []
    assert wsgi_file.stat().st_mtime == 0  # not touched


@pytest.mark.parametrize("unset", ["DEPLOY_TOKEN", "WSGI_FILE"])
def test_deploy_refused_when_not_set_up(monkeypatch, database_path, wsgi_file, git, unset):
    monkeypatch.setenv("DEPLOY_TOKEN", TOKEN)
    monkeypatch.setenv("WSGI_FILE", str(wsgi_file))
    monkeypatch.delenv(unset)
    response = deploy(create_app(database_path).test_client(), TOKEN)
    assert response.status_code == 403
    assert git.calls == []


def test_deploy_does_not_reload_when_pull_fails(deploy_client, git, wsgi_file):
    git.returncode = 1
    response = deploy(deploy_client, TOKEN)
    assert response.status_code == 500
    assert response.get_json()["error"] == "pull failed"
    assert wsgi_file.stat().st_mtime == 0


# find_function


@pytest.mark.parametrize("generator, expected_class", [
    (generate_linear_data, Linear),
    (generate_gaussian_data, Gaussian),
])
def test_find_function_returns_only_the_matching_function(generator, expected_class):
    df, _ = generator(seed=42)
    found = find_function(PandasData(df))
    assert [type(f) for f in found] == [expected_class]


def test_find_function_does_not_fit():
    df, _ = generate_linear_data(seed=42)
    found = find_function(PandasData(df))
    assert found[0].variables == {}


def test_find_function_returns_empty_when_nothing_passes_threshold():
    df, _ = generate_linear_data(seed=42)
    assert find_function(PandasData(df), threshold=1.0) == []


# fit_function


class FailingFunction(Linear):
    """A function whose fit always fails, like curve_fit not converging."""

    def fit(self, data):
        raise RuntimeError("Optimal parameters not found")


@pytest.mark.parametrize("generator, expected_class", [
    (generate_linear_data, Linear),
    (generate_gaussian_data, Gaussian),
])
def test_fit_function_returns_best_fit(generator, expected_class):
    df, true_params = generator(seed=42)
    best = fit_function(PandasData(df), [Linear(), Gaussian()])
    assert type(best) is expected_class
    for name, value in true_params.items():
        assert best.variables[name] == pytest.approx(value, rel=0.1, abs=0.1)


def test_fit_function_skips_function_whose_fit_fails():
    df, _ = generate_linear_data(seed=42)
    best = fit_function(PandasData(df), [FailingFunction(), Linear()])
    assert type(best) is Linear


@pytest.mark.parametrize("functions", [[], [FailingFunction()]])
def test_fit_function_returns_none_when_nothing_fits(functions):
    df, _ = generate_linear_data(seed=42)
    assert fit_function(PandasData(df), functions) is None
