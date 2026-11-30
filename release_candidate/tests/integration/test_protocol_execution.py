import json

import pandas as pd
import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from auto_preprocessor import AutoPreprocessor
from app_preprocess import Options, preview_train_frame
import api_server
from protocol_contracts import dataset_fingerprint
from web_processing import execute, upload_summary
from web_processing import preview
from web_processing import selection_preview
from web_contracts import AnalysisRequest, FinalPartitionRequest
from sklearn.model_selection import train_test_split


def test_web_execution_contract_and_legacy_split(tmp_path):
    frame = pd.DataFrame({"measurement": list(range(40)), "category": ["a", "b"] * 20,
                          "target": [0, 1] * 20})
    source = tmp_path / "data.csv"
    frame.to_csv(source, index=False)
    output = tmp_path / "output"
    output.mkdir()
    uploaded = upload_summary(source, 1024 * 1024)
    result = execute(source, 1024 * 1024, "target", "classification", {}, {}, output, "data.csv")
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert result["dataset_fingerprint"] == uploaded["dataset_fingerprint"] == dataset_fingerprint(frame)
    assert result["configuration_fingerprint"] == report["contract"]["configuration_fingerprint"]
    assert report["contract"]["row_provenance"]["source_overlap_count"] == 0
    assert report["contract"]["row_provenance"]["source_test_count"] == 8
    assert report["summary"]["Part test demandée (%)"] == 20
    assert result["train_shape"][0] + result["test_shape"][0] == 40
    loaded = AutoPreprocessor.load(output / "preprocesseur.joblib")
    assert loaded.fit_lineage_.fit_scope == "train"
    assert set(loaded.get_feature_names_out()).issubset(pd.read_csv(output / "train.csv").columns)
    alternate = tmp_path / "alternate"
    alternate.mkdir()
    changed = execute(source, 1024 * 1024, "target", "classification", {},
                      {"category": "none"}, alternate, "data.csv")
    assert changed["configuration_fingerprint"] != result["configuration_fingerprint"]


def test_final_partition_http_contract_and_stale_dataset_guard(tmp_path, monkeypatch):
    frame = pd.DataFrame({"x": range(40), "group": [i // 4 for i in range(40)],
                          "target": [0, 1] * 20})
    source = tmp_path / "rows.csv"
    frame.to_csv(source, index=False)
    fingerprint = dataset_fingerprint(frame)
    monkeypatch.setattr(api_server, "isolated", lambda fn, *args, **kwargs: (fn(*args), {}))
    app = api_server.create_app()
    app.state.store = api_server.SessionStore(tmp_path, 1800)
    app.state.store.sessions["known"] = api_server.Session(
        tmp_path, source, "rows.csv", 10**12, dataset_fingerprint=fingerprint,
        target="target", task="classification", configured=True)
    endpoint = next(route.endpoint for route in app.routes if route.path == "/api/final-partition")
    result = endpoint(FinalPartitionRequest(session_id="known", dataset_fingerprint=fingerprint,
                                            split="group", group_column="group"))
    assert result["dataset_fingerprint"] == fingerprint
    assert not set(frame.iloc[list(result["development_positions"])].group) & set(
        frame.iloc[list(result["final_test_positions"])].group)
    with pytest.raises(HTTPException) as stale:
        endpoint(FinalPartitionRequest(session_id="known", dataset_fingerprint="0" * 64))
    assert stale.value.status_code == 409
    with pytest.raises(ValidationError):
        FinalPartitionRequest(session_id="known", split="group", time_column="x")


def test_web_preview_fits_only_export_training_rows(tmp_path):
    frame = pd.DataFrame({"x": list(range(40)), "target": [0, 1] * 20})
    _, test = train_test_split(frame, test_size=.2, random_state=42, stratify=frame.target)
    frame.loc[test.index, "x"] = 10000
    source = tmp_path / "preview.csv"
    frame.to_csv(source, index=False)
    result = preview(source, 1024 * 1024, "target", "classification", "x", "scaling:STANDARD")
    assert result["rows"] == 32
    assert all(row["original"] != 10000 for row in result["samples"])


def test_feature_engineering_preview_excludes_validation_sentinel(tmp_path):
    frame = pd.DataFrame({"x": list(range(40)), "target": [0, 1] * 20})
    _, test = train_test_split(frame, test_size=.2, random_state=42, stratify=frame.target)
    frame.loc[test.index, "x"] = 10000
    source = tmp_path / "fe-preview.csv"
    frame.to_csv(source, index=False)
    operation = {"id": "x_band", "kind": "numeric_bin", "inputs": ["x"],
                 "output": "x_band", "params": {"strategy": "quantile", "bins": 3}}
    options = {"feature_engineering": {"version": 1, "operations": [operation]},
               "outlier_method": "none", "scaler_type": "none"}
    result = selection_preview(source, 1024 * 1024, "target", "classification", options, {})
    assert result["feature_engineering"]["generated"] == ["x_band"]
    assert result["feature_engineering"]["sample"]
    assert all(row["x_band"] in {0, 1, 2} for row in result["feature_engineering"]["sample"])
    assert result["feature_engineering"]["recipe"]["feature_engineering"]["operations"] == [operation]


def test_desktop_and_web_share_training_partition_rule():
    frame = pd.DataFrame({"x": range(40), "target": [0, 1] * 20})
    train = preview_train_frame(frame, "target", Options(task="classification", test_size_pct=20))
    expected, _ = train_test_split(frame, test_size=.2, random_state=42, stratify=frame.target)
    assert train.index.tolist() == expected.index.tolist()


def test_changed_analysis_configuration_invalidates_server_export(tmp_path, monkeypatch):
    frame = pd.DataFrame({"x": range(20), "target": [0, 1] * 10})
    source = tmp_path / "rows.csv"
    frame.to_csv(source, index=False)
    old_export = tmp_path / "old-export"
    old_export.mkdir()
    (old_export / "report.json").write_text("{}", encoding="utf-8")
    app = api_server.create_app()
    app.state.store = api_server.SessionStore(tmp_path, 1800)
    app.state.store.sessions["known"] = api_server.Session(
        tmp_path, source, "rows.csv", 10**12,
        dataset_fingerprint=dataset_fingerprint(frame), target="target",
        task="classification", configured=True, output=old_export, output_key="old")
    monkeypatch.setattr(api_server, "isolated", lambda fn, *args, **kwargs:
                        ({"features": [], "sample_note": "computed"},
                         {"elapsed_seconds": 0, "peak_rss_bytes": 0}))
    endpoint = next(route.endpoint for route in app.routes if route.path == "/api/analyze")
    response = endpoint(AnalysisRequest(session_id="known", options={"scaler_type": "robust"}))
    assert response.status_code == 200
    assert app.state.store.sessions["known"].output is None
    assert not old_export.exists()
    cached_old = tmp_path / "cached-old-export"
    cached_old.mkdir()
    app.state.store.sessions["known"].output = cached_old
    app.state.store.sessions["known"].output_key = "different"
    response = endpoint(AnalysisRequest(session_id="known", options={"scaler_type": "robust"}))
    assert response.status_code == 200
    assert app.state.store.sessions["known"].output is None
    assert not cached_old.exists()
