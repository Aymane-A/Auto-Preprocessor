"""M8.1 API and protected train-only diagnosis behavior."""

import json

import pandas as pd
from fastapi.testclient import TestClient

import encoding_assistant
from api_server import create_app
from dataset_diagnosis import Diagnosis
from protocol_contracts import dataset_fingerprint
from web_contracts import WebOptions
from web_processing import diagnose_dataset


def frame(regression=False):
    return pd.DataFrame({"signal": [float(i % 9) for i in range(70)],
                         "segment": ["bronze", "silver", "gold", "bronze", "silver"] * 14,
                         "target": [float(i) / 10 if regression else i % 2 for i in range(70)]})


def test_api_classification_regression_contract_and_invalid_session():
    with TestClient(create_app(), base_url="http://localhost") as client:
        for regression in (False, True):
            source = frame(regression)
            uploaded = client.post("/api/upload", files={"file": ("diagnosis.csv", source.to_csv(index=False).encode())})
            assert uploaded.status_code == 200, uploaded.text
            identity = {key: uploaded.json()[key] for key in ("session_id", "dataset_fingerprint")}
            configured = client.post("/api/config", json={**identity, "mode": "supervised", "target": "target",
                "task": "regression" if regression else "classification"})
            assert configured.status_code == 200, configured.text
            result = client.post("/api/dataset-diagnosis", json={**identity})
            assert result.status_code == 200, result.text
            report = Diagnosis.model_validate(result.json())
            assert report.status == "completed" and report.dataset_fingerprint == identity["dataset_fingerprint"]
            assert report.summary.rows < len(source) and report.provenance.scope == "training"
            assert report.interpretation.status == "disabled"
            assert report.coverage["class_imbalance"] == ("not_applicable" if regression else "available")
            wrong = client.post("/api/dataset-diagnosis", json={**identity, "dataset_fingerprint": "0" * 64})
            assert wrong.status_code == 409
        assert client.post("/api/dataset-diagnosis", json={"session_id": "missing"}).status_code == 404


def test_api_invalid_target_and_ollama_unavailable_fallback(monkeypatch):
    monkeypatch.setattr(encoding_assistant, "_http", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    with TestClient(create_app(), base_url="http://localhost") as client:
        uploaded = client.post("/api/upload", files={"file": ("diagnosis.csv", frame().to_csv(index=False).encode())})
        identity = {key: uploaded.json()[key] for key in ("session_id", "dataset_fingerprint")}
        invalid = client.post("/api/config", json={**identity, "mode": "supervised", "target": "absent",
                                                   "task": "classification"})
        assert invalid.status_code == 422
        configured = client.post("/api/config", json={**identity, "mode": "supervised", "target": "target",
                                                      "task": "classification"})
        assert configured.status_code == 200
        result = client.post("/api/dataset-diagnosis", json={**identity, "interpret": True})
        assert result.status_code == 200, result.text
        assert result.json()["findings"]
        assert result.json()["interpretation"]["status"] == "unavailable"


def test_protected_final_rows_cannot_change_diagnosis(tmp_path):
    original = frame()
    changed = original.copy()
    changed.loc[60:, "segment"] = "holdout_secret_value"
    changed.loc[60:, "signal"] = 9999
    changed.loc[60:, "target"] = 1
    paths = [tmp_path / "first.csv", tmp_path / "changed.csv"]
    reports = []
    for source, path in zip((original, changed), paths):
        source.to_csv(path, index=False)
        fingerprint = dataset_fingerprint(source)
        reservation = {"dataset_fingerprint": fingerprint,
                       "development_positions": list(range(60)), "final_test_positions": list(range(60, 70))}
        report = diagnose_dataset(path, 1_000_000, "target", "classification", WebOptions().model_dump(),
                                  {}, fingerprint, reservation)
        Diagnosis.model_validate(report)
        assert report["provenance"]["development_rows"] == 60
        assert report["summary"]["rows"] < 60
        assert "holdout_secret_value" not in json.dumps(report)
        reports.append(report)
    assert reports[0]["findings"] == reports[1]["findings"]
    assert reports[0]["summary"] == reports[1]["summary"]


def test_protected_api_uses_reserved_development_only():
    source = frame()
    with TestClient(create_app(), base_url="http://localhost") as client:
        uploaded = client.post("/api/upload?protected=1", files={"file": ("protected.csv", source.to_csv(index=False).encode())})
        assert uploaded.status_code == 200, uploaded.text
        identity = {key: uploaded.json()[key] for key in ("session_id", "dataset_fingerprint")}
        protocol = {**identity, "mode": "final_holdout", "split": "row", "seed": 42,
                    "stratify": False, "holdout_fraction": .1, "version": 1}
        configured = client.post("/api/config", json={**identity, "mode": "supervised", "target": "target",
            "task": "classification", "final_protocol": protocol})
        assert configured.status_code == 200, configured.text
        result = client.post("/api/dataset-diagnosis", json=identity)
        assert result.status_code == 200, result.text
        report = Diagnosis.model_validate(result.json())
        assert report.provenance.development_rows == len(configured.json()["reservation"]["development_positions"])
        assert report.summary.rows < report.provenance.development_rows
