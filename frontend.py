"""
Smart Waste Classification - frontend launcher

Run from the project folder:

    python frontend.py

It serves the web app in frontend/ at http://127.0.0.1:5500, starts the
FastAPI backend on port 8000 if it is not already running, and reads the
MLflow runs, dataset split and test results shown in the app.
Only the Python standard library is used here.
"""

import csv
import importlib.util
import json
import math
import re
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "frontend"
BACKEND_DIR = ROOT / "backend"
HOST = "127.0.0.1"
FRONTEND_PORT = 5500
BACKEND_PORT = 8000
EXPERIMENT = "Smart-Waste-Classification"

WEIGHT_FILES = {
    "waste_cnn": ROOT / "waste_cnn.pth",
    "resnet18_waste": BACKEND_DIR / "models" / "resnet18_waste.pth",
    "resnet18_optuna": ROOT / "resnet18_optuna.pth",
}


# ------------------------------
# Model weights
# ------------------------------

def weight_status(path):
    """A Git LFS pointer is a tiny text file, not a trained model."""
    if not path.exists():
        return "missing"
    with path.open("rb") as file:
        start = file.read(40)
    return "pointer" if start.startswith(b"version https://git-lfs") else "ready"


# ------------------------------
# MLflow results
# ------------------------------

def read_mlflow_database(path):
    """Read runs from mlflow.db (the default store in recent MLflow versions)."""
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT r.run_uuid, r.name, r.start_time, r.end_time FROM runs r "
            "JOIN experiments e ON e.experiment_id = r.experiment_id "
            "WHERE e.name = ? AND r.lifecycle_stage = 'active' "
            "ORDER BY r.start_time",
            (EXPERIMENT,),
        ).fetchall()

        runs = []
        for run_id, name, started, ended in rows:
            params = dict(connection.execute(
                "SELECT key, value FROM params WHERE run_uuid = ?", (run_id,)
            ))
            metrics = {}
            for key, step, value in connection.execute(
                "SELECT key, step, value FROM metrics "
                "WHERE run_uuid = ? AND is_nan = 0 ORDER BY key, step, timestamp",
                (run_id,),
            ):
                metrics.setdefault(key, {})[step] = value
            runs.append(make_run(run_id, name, started, ended, params, metrics))
        return runs
    finally:
        connection.close()


def read_mlruns_folder(folder):
    """Read runs from mlruns/ (the default store in older MLflow versions)."""
    runs = []
    for experiment in folder.iterdir():
        meta = read_meta(experiment / "meta.yaml")
        if meta.get("name") != EXPERIMENT:
            continue
        for run in experiment.iterdir():
            meta = read_meta(run / "meta.yaml")
            if not meta or meta.get("lifecycle_stage") == "deleted":
                continue
            params = {
                p.name: p.read_text(encoding="utf-8").strip()
                for p in (run / "params").glob("*")
            }
            metrics = {}
            for file in (run / "metrics").glob("*"):
                for line in file.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) >= 3:
                        metrics.setdefault(file.name, {})[int(parts[2])] = float(parts[1])
            started = int(meta.get("start_time") or 0)
            ended = int(meta.get("end_time") or 0) if meta.get("end_time") != "null" else None
            runs.append(make_run(run.name, meta.get("run_name"), started, ended, params, metrics))
    return sorted(runs, key=lambda r: r["started"] or 0)


def read_meta(path):
    if not path.is_file():
        return {}
    meta = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition(":")
        if separator:
            meta[key.strip()] = value.strip().strip("'\"")
    return meta


def make_run(run_id, name, started, ended, params, metrics):
    series = {}
    for key, points in metrics.items():
        values = [(s, v) for s, v in sorted(points.items()) if math.isfinite(v)]
        # Some training scripts log accuracy as 0-1 and others as 0-100.
        if "accuracy" in key and values and max(v for _, v in values) <= 1:
            values = [(s, v * 100) for s, v in values]
        series[key] = values
    return {
        "id": run_id, "name": name or run_id[:8], "started": started,
        "minutes": (ended - started) / 60000 if ended and started else None,
        "params": params, "metrics": series,
    }


# ------------------------------
# Dataset split and test results
# ------------------------------

def dataset_counts():
    """Count photos per class in train.csv, validation.csv and test.csv."""
    counts = {}
    for split in ("train", "validation", "test"):
        path = ROOT / f"{split}.csv"
        if not path.is_file():
            return None
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                label = counts.setdefault(row["label"], {"train": 0, "validation": 0, "test": 0})
                label[split] += 1
    return counts


def test_results():
    """Results saved by test_model.py."""
    path = ROOT / "test_results.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def sample_photos():
    """Photos from the test split. The class is the first part of the file name."""
    return [
        {"file": path.name, "label": re.match(r"[a-z]+", path.name).group()}
        for path in sorted((WEB_DIR / "samples").glob("[a-z]*.jpg"))
    ]


def training_data():
    data = {
        "source": None, "error": None, "runs": [],
        "dataset": None, "test": None, "samples": sample_photos(),
        "weights": {key: weight_status(path) for key, path in WEIGHT_FILES.items()},
    }
    try:
        data["dataset"] = dataset_counts()
        data["test"] = test_results()
        if (ROOT / "mlflow.db").is_file():
            data["runs"] = read_mlflow_database(ROOT / "mlflow.db")
            data["source"] = "mlflow.db"
        if not data["runs"] and (ROOT / "mlruns").is_dir():
            data["runs"] = read_mlruns_folder(ROOT / "mlruns")
            data["source"] = "mlruns"
    except (sqlite3.Error, OSError, ValueError, KeyError) as error:
        data["error"] = str(error)
    return data


# ------------------------------
# Web server
# ------------------------------

class Handler(SimpleHTTPRequestHandler):
    # Set here because Windows can report the wrong type for .js files.
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript", ".css": "text/css", ".woff2": "font/woff2",
    }

    def do_GET(self):
        if self.path.split("?")[0] == "/api/training":
            body = json.dumps(training_data()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            super().do_GET()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args):
        pass


def port_in_use(port):
    with socket.socket() as probe:
        probe.settimeout(0.5)
        return probe.connect_ex((HOST, port)) == 0


def start_backend():
    if port_in_use(BACKEND_PORT):
        print(f"Backend   already running on port {BACKEND_PORT}")
        return None

    needed = {
        "fastapi": "fastapi", "uvicorn": "uvicorn", "sqlalchemy": "sqlalchemy",
        "multipart": "python-multipart", "PIL": "pillow",
        "torch": "torch", "torchvision": "torchvision",
    }
    missing = [pip for module, pip in needed.items()
               if importlib.util.find_spec(module) is None]
    if missing:
        print("Backend   not started, some packages are missing. Install them with:")
        print(f'          "{sys.executable}" -m pip install {" ".join(missing)}')
        return None

    print(f"Backend   starting on http://{HOST}:{BACKEND_PORT}")
    return subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app",
         "--host", HOST, "--port", str(BACKEND_PORT)],
        cwd=BACKEND_DIR,
    )


def wait_for_backend(backend, url):
    """Report progress while PyTorch and the model load, then open the browser."""
    started = time.time()
    next_message = 0
    while not port_in_use(BACKEND_PORT):
        if backend.poll() is not None:
            print("\nBackend   stopped before it was ready. The error is printed above.")
            return
        waited = int(time.time() - started)
        if waited >= next_message:
            print(f"Backend   loading the model, please wait ({waited}s). Do not press Ctrl+C yet.", flush=True)
            next_message = waited + 10
        time.sleep(1)
    print(f"\nREADY     Open {url}")
    print("Keep this window open while you use the app. Press Ctrl+C only to stop it.", flush=True)
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)


def main():
    url = f"http://{HOST}:{FRONTEND_PORT}"
    if port_in_use(FRONTEND_PORT):
        print(f"Port {FRONTEND_PORT} is busy. If the app is already running, open {url}")
        return

    server = ThreadingHTTPServer(
        (HOST, FRONTEND_PORT), partial(Handler, directory=str(WEB_DIR))
    )
    backend = start_backend()
    print(f"Frontend  {url}")
    if backend:
        threading.Thread(target=wait_for_backend, args=(backend, url), daemon=True).start()
    elif "--no-browser" not in sys.argv:
        threading.Timer(1, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        server.server_close()
        if backend:
            backend.terminate()


if __name__ == "__main__":
    main()
