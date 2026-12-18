"""Controller: serves the main page and ties the model and view together.

Run from the project root with:

    python -m controller.run_model
"""

import hmac
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request

from model.data_input.data.abstract_data import AbstractData
from model.data_input.errors import DataError
from model.data_input.readers.read_pandas import ReadPandas
from model.database.database import Database
from model.functions.abstract_function import AbstractFunction
from model.functions.gaussian import Gaussian
from model.functions.linear import Linear
from model.model.model import Model

PROJECT_DIR = Path(__file__).resolve().parent.parent
VIEW_DIR = PROJECT_DIR / "view"
DATABASE_PATH = PROJECT_DIR / "batchfitter.db"

# CSV files saved to the database when the app starts, so every user can
# load them as examples.
EXAMPLES_DIR = PROJECT_DIR / "examples"

# Header the GitHub Actions deploy job sends the deploy token in.
DEPLOY_TOKEN_HEADER = "X-Deploy-Token"

# Largest upload accepted, in bytes.
MAX_UPLOAD_MB = 5

# Every function find_function tries. Add new function classes here.
AVAILABLE_FUNCTIONS = [Linear, Gaussian]

# guess_fit score a function needs to be passed on to fit_function.
GUESS_FIT_THRESHOLD = 0.7


def find_function(data: AbstractData, functions=AVAILABLE_FUNCTIONS,
                  threshold=GUESS_FIT_THRESHOLD) -> list[AbstractFunction]:
    """Return the functions whose guess_fit score is above the threshold.

    The functions are not fitted yet. The list is empty if none pass.
    """
    candidates = []
    for function_class in functions:
        function = function_class()
        if function.guess_fit(data) > threshold:
            candidates.append(function)
    return candidates


def fit_function(data: AbstractData, functions: list[AbstractFunction]) -> AbstractFunction | None:
    """Fit each function to the data and return the best fit (lowest Model.aic).

    A function whose fit fails is skipped. Returns None if every fit fails
    or the list is empty.
    """
    best, best_aic = None, np.inf
    for function in functions:
        try:
            function.fit(data)
        except RuntimeError:
            continue  # the fit did not converge
        score = Model(data, function).aic()
        if score < best_aic:
            best, best_aic = function, score
    return best


def create_app(database_path=DATABASE_PATH):
    # Set in the WSGI file on PythonAnywhere. If either is missing (as when
    # running locally) /deploy refuses every request.
    deploy_token = os.environ.get("DEPLOY_TOKEN")
    wsgi_file = os.environ.get("WSGI_FILE")

    database = Database(database_path)
    for path in sorted(EXAMPLES_DIR.glob("*.csv")):
        database.save_file(path.name, ReadPandas().read_data(path))

    app = Flask(
        __name__,
        template_folder=str(VIEW_DIR / "templates"),
        static_folder=str(VIEW_DIR / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

    def fit_and_respond(name: str, data: AbstractData):
        """Find and fit the best function, save the file and report to the
        database, and send back the Model's Plotly figure and report rows."""
        best = fit_function(data, find_function(data))
        model = Model(data, best)

        file_hash = database.save_file(name, data)
        if model.report is not None:
            database.save_model(file_hash, model.report)

        figure = model.display(title=name)
        report = [] if model.report is None else model.report.display()
        return jsonify(figure=json.loads(figure.to_json()), report=report)

    @app.errorhandler(413)
    def upload_too_large(_error):
        # Sent as JSON so the page can show it like any other error.
        return jsonify(error=f"The file is larger than {MAX_UPLOAD_MB} MB."), 413

    @app.get("/")
    def main():
        return render_template("main.html")

    @app.post("/load_data")
    def load_data():
        """Read an uploaded file into a data object, then fit it."""
        upload = request.files.get("file")
        if upload is None:
            return jsonify(error="No file was uploaded."), 400
        try:
            data = ReadPandas().read_data(upload.stream)
        except DataError as exc:
            return jsonify(error=str(exc)), 400
        return fit_and_respond(upload.filename, data)

    @app.get("/files")
    def files():
        """The files saved in the database, for the page's file list."""
        return jsonify(files=[{"hash": file_hash, "name": name}
                              for file_hash, name in database.list_files()])

    @app.post("/load_file/<file_hash>")
    def load_file(file_hash):
        """Load a saved file's data from the database, then fit it like an upload."""
        saved = database.load_file(file_hash)
        if saved is None:
            return jsonify(error="That file is not in the database."), 404
        name, data = saved
        return fit_and_respond(name, data)

    @app.post("/deploy")
    def deploy():
        """Pull the latest code from GitHub and reload the app.

        Called by the GitHub Actions deploy job after the tests pass. The
        request must carry the deploy token. Touching the WSGI file makes
        PythonAnywhere reload the app, which loads the pulled code.
        """
        sent_token = request.headers.get(DEPLOY_TOKEN_HEADER, "")
        # compare_digest takes the same time whether or not the tokens
        # match, so the time taken gives no clue to the right token.
        if not (deploy_token and wsgi_file
                and hmac.compare_digest(sent_token.encode(), deploy_token.encode())):
            return jsonify(error="Not allowed."), 403

        pull = subprocess.run(["git", "pull"], cwd=PROJECT_DIR,
                              capture_output=True, text=True)
        if pull.returncode != 0:
            return jsonify(error=pull.stderr), 500

        Path(wsgi_file).touch()
        return jsonify(output=pull.stdout)

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
