import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import httpx
import pandas as pd


def _port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def _start(port, storage, log_path):
    env = os.environ.copy()
    env["AUTOPREP_DATA_DIR"] = str(storage)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    log = open(log_path, "ab")
    process = subprocess.Popen([sys.executable, "-m", "uvicorn", "api_server:app",
        "--host", "127.0.0.1", "--port", str(port), "--log-level", "info"],
        cwd=Path(__file__).resolve().parents[2], env=env, stdout=log, stderr=subprocess.STDOUT)
    process._log_handle = log
    return process


def _stop(process):
    process.terminate()
    process.wait(timeout=20)
    process._log_handle.close()


def _client(port, process):
    url = f"http://127.0.0.1:{port}"
    for _ in range(120):
        if process.poll() is not None:
            raise AssertionError("Backend exited before becoming ready.")
        try:
            response = httpx.get(url + "/api/capabilities", timeout=1)
            if response.status_code == 200:
                return httpx.Client(base_url=url, timeout=90)
        except httpx.HTTPError:
            time.sleep(.25)
    raise AssertionError("Backend did not become ready.")


def test_protected_session_and_one_shot_guard_survive_real_backend_restarts(tmp_path):
    root = Path(__file__).resolve().parents[2]
    storage = tmp_path / "persistent-store"
    port = _port()
    log_path = tmp_path / "backend.log"
    rows = 80
    frame = pd.DataFrame({"signal": [str(i % 9) for i in range(rows)],
        "time": pd.date_range("2025-01-01", periods=rows, freq="D").astype(str),
        "target": [i % 2 for i in range(rows)], "marker": [""] * rows})
    frame.loc[64:, "signal"] = [f"HOLDOUT_SIGNAL_SECRET_{i}" for i in range(16)]
    frame.loc[64:, "marker"] = [f"HOLDOUT_LABEL_SECRET_{i}" for i in range(16)]
    process = _start(port, storage, log_path)
    client = _client(port, process)
    try:
        upload = client.post("/api/upload?protected=1", files={
            "file": ("restart.csv", frame.to_csv(index=False).encode())})
        assert upload.status_code == 200, upload.text
        identity = {key: upload.json()[key] for key in ("session_id", "dataset_fingerprint")}
        protocol = {**identity, "mode": "final_holdout", "split": "time", "seed": 17,
            "holdout_fraction": .2, "time_column": "time", "time_gap_rows": 0}
        configured = client.post("/api/config", json={**identity, "mode": "supervised",
            "target": "target", "task": "classification", "final_protocol": protocol})
        assert configured.status_code == 200, configured.text
        assert min(configured.json()["reservation"]["final_test_positions"]) >= 64
        processed = client.post("/api/process-development", json={**identity, "choices": {},
            "options": {"test_size_pct": 20, "outlier_method": "none", "selection_method": "variance"}})
        assert processed.status_code == 200, processed.text
        selection = {**identity, "family": "logistic", "outer_folds": 2, "inner_folds": 2,
            "time_column": "time", "time_gap_rows": 0,
            "options": {"selection_method": "variance", "outlier_method": "none"}}
        selected = client.post("/api/protected/model-selection", json=selection)
        assert selected.status_code == 200, selected.text
        frozen = client.post("/api/protected/freeze", json=selection)
        assert frozen.status_code == 200, frozen.text
        before = client.get(f"/api/protected/state/{identity['session_id']}").json()
        assert before["processed"] and before["selection"] and before["frozen"]
        assert before["evaluation_status"] == "NOT_STARTED"
        client.close()
        _stop(process)

        process = _start(port, storage, log_path)
        client = _client(port, process)
        restored = client.get(f"/api/protected/state/{identity['session_id']}")
        assert restored.status_code == 200, restored.text
        assert restored.json()["processed"]
        assert restored.json()["selection"]["fingerprint"] == selected.json()["configuration_fingerprint"]
        assert restored.json()["frozen"]["integrity"]
        assert restored.json()["evaluation_status"] == "NOT_STARTED"
        for kind in ("train", "test", "full", "report_json"):
            artifact = client.get(f"/api/download/{identity['session_id']}/{kind}")
            assert artifact.status_code == 200, artifact.text
            assert b"HOLDOUT_SIGNAL_SECRET" not in artifact.content
            assert b"HOLDOUT_LABEL_SECRET" not in artifact.content
        request = {**selection, "protocol": protocol}
        evaluated = client.post("/api/evaluate-final", json=request)
        assert evaluated.status_code == 200, evaluated.text
        assert evaluated.json()["final_test_row_count"] == 16
        assert client.get(f"/api/protected/state/{identity['session_id']}").json()["evaluation_status"] == "COMPLETED"
        client.close()
        _stop(process)

        process = _start(port, storage, log_path)
        client = _client(port, process)
        after = client.get(f"/api/protected/state/{identity['session_id']}")
        assert after.status_code == 200
        assert after.json()["evaluation_status"] == "COMPLETED"
        repeated = client.post("/api/evaluate-final", json=request)
        assert repeated.status_code == 409, repeated.text
        assert client.get(f"/api/final-result/{identity['session_id']}").status_code == 200
    finally:
        client.close()
        if process.poll() is None:
            _stop(process)
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    assert log_text.count("Uvicorn running on") >= 3
