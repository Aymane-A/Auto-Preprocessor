"""Selection preview must agree with execution when all inputs stay raw."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api_server import create_app
from web_processing import InputError, selection_preview


def test_all_passthrough_supervised_preview_uses_target_only_fit(tmp_path):
    frame = pd.DataFrame({"signal": range(30), "target": [0, 1] * 15})
    source = tmp_path / "passthrough.csv"
    frame.to_csv(source, index=False)
    preview = selection_preview(source, 100_000, "target", "classification",
                                {"selection_method": "variance"}, {"signal": "none"})
    assert preview["status"] == "estimated_train_fit"
    assert preview["selected"] == ["signal"]
    assert preview["encoded_count"] == 0
    assert preview["selected_count"] == 1
    assert preview["output_count"] == 2
    assert preview["expected_rows"] == 24
    assert preview["feature_sources"] == {"signal": "signal"}


def test_all_passthrough_http_preview_returns_valid_result():
    frame = pd.DataFrame({"signal": range(30), "target": [0, 1] * 15})
    with TestClient(create_app(), base_url="http://localhost") as client:
        uploaded = client.post("/api/upload", files={"file": ("passthrough.csv", frame.to_csv(index=False).encode())})
        assert uploaded.status_code == 200, uploaded.text
        identity = {key: uploaded.json()[key] for key in ("session_id", "dataset_fingerprint")}
        configured = client.post("/api/config", json={**identity, "mode": "supervised",
                                                       "target": "target", "task": "classification"})
        assert configured.status_code == 200, configured.text
        preview = client.post("/api/selection-preview", json={**identity,
            "options": {"selection_method": "variance"}, "choices": {"signal": "none"}})
        assert preview.status_code == 200, preview.text
        assert preview.json()["selected"] == ["signal"]


def test_all_passthrough_unsupervised_preview_preserves_raw_columns(tmp_path):
    source = tmp_path / "raw.csv"
    pd.DataFrame({"signal": range(30), "segment": ["A", "B"] * 15}).to_csv(source, index=False)
    preview = selection_preview(source, 100_000, None, "auto", {},
                                {"signal": "none", "segment": "none"})
    assert preview["selected"] == ["signal", "segment"]
    assert preview["encoded_count"] == 0
    assert preview["output_count"] == 2
    assert preview["expected_rows"] == 24


def test_passthrough_preview_rejects_recipe_without_processed_inputs(tmp_path):
    source = tmp_path / "raw.csv"
    pd.DataFrame({"signal": range(30), "target": [0, 1] * 15}).to_csv(source, index=False)
    options = {"feature_engineering": {"version": 1, "operations": [{"id": "band",
        "kind": "numeric_bin", "inputs": ["signal"], "output": "band",
        "params": {"strategy": "quantile", "bins": 4}}]}}
    with pytest.raises(InputError, match="colonne traitée"):
        selection_preview(source, 100_000, "target", "classification", options, {"signal": "none"})


def test_http_preview_accepts_structured_knn_imputer_choice():
    frame = pd.DataFrame({"signal": [None if i % 7 == 0 else float(i % 9)
                                      for i in range(72)],
                          "second": [i % 7 + 1 for i in range(72)],
                          "target": [i % 2 for i in range(72)]})
    with TestClient(create_app(), base_url="http://localhost") as client:
        uploaded = client.post("/api/upload", files={"file": ("knn.csv", frame.to_csv(index=False).encode())})
        assert uploaded.status_code == 200, uploaded.text
        identity = {key: uploaded.json()[key] for key in ("session_id", "dataset_fingerprint")}
        configured = client.post("/api/config", json={**identity, "mode": "supervised",
                                                       "target": "target", "task": "classification"})
        assert configured.status_code == 200, configured.text
        preview = client.post("/api/selection-preview", json={**identity,
            "options": {"test_size_pct": 20},
            "choices": {"signal": {"missing": {"action": "KNN",
                                                "parameters": "3, manhattan, distance"}}}})
        assert preview.status_code == 200, preview.text
        assert preview.json()["status"] == "estimated_train_fit"
