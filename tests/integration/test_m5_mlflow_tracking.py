"""Optional tracking consumes completed results and never owns evaluation."""
import json
import sys
import types

import numpy as np
import pandas as pd
import pytest

from experiment_tracking import result_manifest, track_completed
from web_processing import evaluate_final


@pytest.fixture
def completed_result(tmp_path):
    n = 60
    frame = pd.DataFrame({"x": np.arange(n) / 10, "z": np.arange(n) % 5,
                          "target": np.arange(n) % 2})
    path = tmp_path / "source.csv"
    frame.to_csv(path, index=False)
    result = evaluate_final(path, 1_000_000, "target", "classification",
        {"selection_method": "variance", "outlier_method": "none",
         "min_features_for_collinearity": 100, "random_state": 13},
        "logistic", 2, 2, None, None, [], [], [{}],
        {"mode": "final_holdout", "split": "row", "stratify": True, "seed": 13})
    request = {"options": {"selection_method": "variance", "random_state": 13},
               "family": "logistic", "task": "classification"}
    return result, request


def test_disabled_does_not_import_mlflow(monkeypatch):
    monkeypatch.delitem(sys.modules, "mlflow", raising=False)
    result = track_completed("final_holdout", {}, {}, {"enabled": False})
    assert result["status"] == "disabled"
    assert "mlflow" not in sys.modules


def test_manifest_uses_real_final_metrics_and_no_rows(completed_result):
    result, request = completed_result
    params, metrics, summary, key = result_manifest("final_holdout", result, request)
    assert metrics["final_holdout.accuracy"] == result["final_test_metrics"]["accuracy"]
    assert metrics["development.accuracy"] == result["development_cv_metrics"]["accuracy"]
    assert params["dataset_fingerprint"] == result["dataset_fingerprint"]
    assert params["configuration_fingerprint"] == result["configuration_fingerprint"]
    assert len(key) == 64
    serialized = json.dumps(summary)
    for forbidden in ("predictions", "targets", "positions", "selected_features", "target"):
        assert f'"{forbidden}"' not in serialized
    assert result_manifest("final_holdout", result, request)[3] == key


def test_stage_namespaces_and_unavailable_metrics(completed_result):
    result, request = completed_result
    cv = {"contract": {"dataset_fingerprint": result["dataset_fingerprint"],
                       "configuration_fingerprint": result["configuration_fingerprint"]},
          "folds": 2, "results": [{"scaler": "none", "mean": .75, "std": .1}]}
    nested = {"contract": cv["contract"], "split_mode": "row",
              "predicted_row_positions": [0, 1], "unscored_row_positions": [],
              "global_metrics": {"accuracy": .8, "confusion_matrix": [[2, 1], [0, 3]], "roc_auc": None},
              "outer_summary": {"accuracy": {"mean": .7, "std": .2, "folds": 2}}}
    assert result_manifest("cv", cv, request)[1] == {"cv.none.mean": .75, "cv.none.std": .1}
    nested_metrics = result_manifest("nested_cv", nested, request)[1]
    assert nested_metrics["nested_cv.global.accuracy"] == .8
    assert "nested_cv.global.roc_auc" not in nested_metrics
    assert "nested_cv.global.confusion_matrix" not in nested_metrics
    assert nested_metrics["nested_cv.outer.accuracy.mean"] == .7


def test_missing_mlflow_and_invalid_local_path(monkeypatch, completed_result):
    result, request = completed_result
    assert track_completed("final_holdout", result, request,
                           {"enabled": True, "backend_dir": "https://remote.example"})["status"] == "invalid"
    monkeypatch.setitem(sys.modules, "mlflow", None)
    assert track_completed("final_holdout", result, request,
                           {"enabled": True})["status"] == "unavailable"


class FakeClient:
    runs = []
    fail_at = None

    def __init__(self, tracking_uri):
        assert tracking_uri.startswith("sqlite:///")

    def get_experiment_by_name(self, name):
        if self.fail_at == "backend":
            raise OSError("fake backend offline")
        return None

    def create_experiment(self, name, artifact_location):
        assert artifact_location.startswith("file:")
        return "1"

    def search_runs(self, ids, filter_string, max_results):
        key = filter_string.split("'")[1]
        return [run for run in self.runs if run.data["key"] == key and run.info.status == "FINISHED"]

    def create_run(self, experiment_id, run_name, tags):
        run = types.SimpleNamespace(info=types.SimpleNamespace(run_id=str(len(self.runs) + 1), status="RUNNING"),
                                    data={"key": tags["autoprepa_run_key"], "params": {}, "metrics": {}})
        self.runs.append(run)
        return run

    def log_param(self, run_id, key, value):
        self.runs[-1].data["params"][key] = value

    def log_metric(self, run_id, key, value):
        self.runs[-1].data["metrics"][key] = value

    def log_dict(self, run_id, value, filename):
        if self.fail_at == "artifact":
            raise OSError("fake backend error")
        assert filename == "evaluation_summary.json"
        assert "predictions" not in json.dumps(value)

    def set_terminated(self, run_id, status):
        if self.fail_at == "finalize":
            raise OSError("fake finalization error")
        self.runs[-1].info.status = status


def test_enabled_run_deduplicates_and_failure_is_isolated(monkeypatch, tmp_path, completed_result):
    FakeClient.runs = []
    FakeClient.fail_at = None
    mlflow = types.ModuleType("mlflow")
    tracking = types.ModuleType("mlflow.tracking")
    tracking.MlflowClient = FakeClient
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    monkeypatch.setitem(sys.modules, "mlflow.tracking", tracking)
    result, request = completed_result
    config = {"enabled": True, "backend_dir": str(tmp_path / "tracking")}
    first = track_completed("final_holdout", result, request, config)
    assert first["status"] == "logged" and first["run_id"] == "1"
    assert FakeClient.runs[0].data["metrics"]["final_holdout.accuracy"] == result["final_test_metrics"]["accuracy"]
    assert track_completed("final_holdout", result, request, config)["run_id"] == "1"
    assert len(FakeClient.runs) == 1
    FakeClient.runs = []
    FakeClient.fail_at = "backend"
    assert track_completed("final_holdout", result, request, config)["status"] == "failed"
    assert FakeClient.runs == []
    FakeClient.runs = []
    FakeClient.fail_at = "artifact"
    assert track_completed("final_holdout", result, request, config)["status"] == "failed"
    assert FakeClient.runs[0].info.status == "FAILED"
    assert result["status"] == "completed"
    FakeClient.runs = []
    FakeClient.fail_at = "finalize"
    assert track_completed("final_holdout", result, request, config)["status"] == "failed"
    assert result["status"] == "completed"


def test_api_final_commits_before_tracking_failure_and_remains_one_shot(monkeypatch, completed_result, tmp_path):
    from fastapi import HTTPException
    import api_server
    import time
    from web_contracts import FinalEvaluation, FinalPartitionRequest

    result, _ = completed_result
    calls = []
    def failing_tracking(kind, result, request, config):
        session = app.state.store.sessions[request["session_id"]]
        assert session.final_evaluated
        assert (session.folder / "final_evaluation.json").is_file()
        assert result["status"] == "completed"
        calls.append(kind)
        return {"status": "failed", "message": "Suivi indisponible.", "run_id": None}

    monkeypatch.setattr(api_server, "track_completed", failing_tracking)
    def completed_worker(function, *args, limits):
        assert function is api_server.work.evaluate_final
        calls.append("worker")
        return result.copy(), {}
    monkeypatch.setattr(api_server, "isolated", completed_worker)
    app = api_server.create_app()
    app.state.store = api_server.SessionStore(tmp_path, 1800)
    sid, fingerprint = "m5-test", result["dataset_fingerprint"]
    protocol = {"session_id": sid, "dataset_fingerprint": fingerprint,
                "mode": "final_holdout", "split": "row", "seed": 13, "stratify": True}
    canonical = FinalPartitionRequest.model_validate(protocol).model_dump(exclude={"session_id", "dataset_fingerprint"})
    folder = tmp_path / sid
    folder.mkdir()
    session = api_server.Session(folder, folder / "source.csv", "source.csv", time.monotonic() + 1800,
        fingerprint, target="target", task="classification", configured=True,
        final_reservation={"protocol_fingerprint": result["protocol_fingerprint"]}, final_protocol=canonical)
    app.state.store.sessions[sid] = session
    body = FinalEvaluation.model_validate({"session_id": sid, "dataset_fingerprint": fingerprint,
        "protocol": protocol, "family": "logistic", "outer_folds": 2, "inner_folds": 2,
        "options": {"selection_method": "variance", "outlier_method": "none",
                    "min_features_for_collinearity": 100}, "tracking": {"enabled": True}})
    evaluate_route = next(route.endpoint for route in app.routes if route.path == "/api/evaluate-final")
    result_route = next(route.endpoint for route in app.routes if route.path == "/api/final-result/{session_id}")
    response = evaluate_route(body)
    assert response["tracking"]["status"] == "failed"
    stored = result_route(sid)
    assert stored["final_test_metrics"] == response["final_test_metrics"]
    assert stored["tracking"]["status"] == "failed"
    with pytest.raises(HTTPException) as repeated:
        evaluate_route(body)
    assert repeated.value.status_code == 409
    assert calls == ["worker", "final_holdout"]
