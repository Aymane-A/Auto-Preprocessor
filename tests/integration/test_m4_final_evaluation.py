"""Final evaluation uses development rows for selection and a single untouched test."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, mean_absolute_error

from protocol_contracts import EvaluationProtocol, dataset_fingerprint, partition_final_holdout
from web_processing import evaluate_final


def _source(tmp_path, *, regression=False):
    n = 60
    values = np.arange(n)
    frame = pd.DataFrame({"signal": np.sin(values / 5), "noise": values % 7,
                          "group": values // 5,
                          "when": pd.date_range("2024-01-01", periods=n),
                          "target": values / 10 if regression else values % 2})
    path = tmp_path / "m4.csv"
    frame.to_csv(path, index=False)
    return frame, path


def _run(path, task, family, protocol, **extra):
    return evaluate_final(path, 1_000_000, "target", task,
        {"selection_method": "variance", "outlier_method": "none",
         "min_features_for_collinearity": 100, "random_state": 13},
        family, 2, 2, extra.get("time_column"), extra.get("group_column"),
        [], [], [{}], protocol, extra.get("time_gap_rows", 0))


def test_final_classification_metrics_and_reproducibility(tmp_path):
    frame, path = _source(tmp_path)
    protocol = {"mode": "final_holdout", "split": "row", "stratify": True, "seed": 13}
    first = _run(path, "classification", "logistic", protocol)
    second = _run(path, "classification", "logistic", protocol)
    expected = partition_final_holdout(frame, EvaluationProtocol(**protocol), target="target")
    assert first["status"] == "completed"
    assert first["dataset_fingerprint"] == dataset_fingerprint(pd.read_csv(path))
    assert first["protocol_fingerprint"] == expected["protocol_fingerprint"]
    assert first["final_test_positions"] == list(expected["final_test_positions"])
    assert first["targets"] == frame.iloc[first["final_test_positions"]]["target"].tolist()
    assert not set(first["development_positions"]) & set(first["final_test_positions"])
    assert first["final_test_metrics"]["accuracy"] == accuracy_score(first["targets"], first["predictions"])
    assert first["predictions"] == second["predictions"]
    assert first["configuration_fingerprint"] == second["configuration_fingerprint"]
    assert first["final_test_metrics"] == second["final_test_metrics"]
    assert first["development_row_count"] == 54 and first["final_test_row_count"] == 6


def test_final_regression_and_temporal_gap(tmp_path):
    frame, path = _source(tmp_path, regression=True)
    protocol = {"mode": "final_holdout", "split": "time", "time_column": "when",
                "time_gap_rows": 2}
    result = _run(path, "regression", "linear", protocol, time_column="when", time_gap_rows=2)
    assert result["final_test_metrics"]["mae"] == pytest.approx(mean_absolute_error(result["targets"], result["predictions"]))
    assert result["final_test_positions"] == list(range(54, 60))
    assert max(result["development_positions"]) == 51
    assert result["development_row_count"] == 52
    assert result["final_test_row_count"] == 6


def test_group_holdout_and_input_invalidation(tmp_path):
    frame, path = _source(tmp_path)
    protocol = {"mode": "final_holdout", "split": "group", "group_column": "group", "seed": 13}
    result = _run(path, "classification", "logistic", protocol, group_column="group")
    assert set(frame.iloc[result["development_positions"]]["group"]).isdisjoint(
        frame.iloc[result["final_test_positions"]]["group"])
    changed = frame.copy()
    changed.loc[0, "signal"] += 4
    changed.to_csv(path, index=False)
    again = _run(path, "classification", "logistic", protocol, group_column="group")
    assert result["dataset_fingerprint"] != again["dataset_fingerprint"]


def test_training_only_resampling_metadata(tmp_path):
    from nested_cv import nested_cross_validate
    from auto_preprocessor import PreprocessConfig
    frame, _ = _source(tmp_path)
    result = nested_cross_validate(frame.drop(columns=["group", "when"]), "target", "logistic",
        config=PreprocessConfig(selection_method="variance", outlier_method="none",
            min_features_for_collinearity=100, verbose=0), task="classification",
        outer_cv=2, inner_cv=2,
        resampling={"method": "random_over", "ratio": 1.0, "neighbors": 5, "seed": 13})
    for fold in result["outer_folds"]:
        assert len(fold["predictions"]) == len(fold["validation_row_positions"])
        assert fold["resampling"]["before"]["counts"]
        assert set(fold["train_row_positions"]).isdisjoint(fold["validation_row_positions"])


def test_final_http_contract_and_route():
    from api_server import create_app
    from web_contracts import FinalEvaluation
    app = create_app()
    assert any(route.path == "/api/evaluate-final" and "POST" in route.methods for route in app.routes)
    body = {"session_id": "s", "dataset_fingerprint": "a" * 64,
            "protocol": {"session_id": "s", "dataset_fingerprint": "a" * 64}}
    assert FinalEvaluation.model_validate(body).protocol.holdout_fraction == .1
    with pytest.raises(ValueError, match="empreinte"):
        FinalEvaluation.model_validate({"session_id": "s", "protocol": {"session_id": "s"}})
    with pytest.raises(ValueError, match="correspondre"):
        FinalEvaluation.model_validate({**body, "protocol": {"session_id": "wrong", "dataset_fingerprint": "a" * 64}})


def test_reserved_test_rows_are_absent_from_development_nested_cv(tmp_path):
    from web_processing import evaluate_nested
    frame, path = _source(tmp_path)
    protocol = EvaluationProtocol(mode="final_holdout", split="row", stratify=True, seed=13)
    reservation = partition_final_holdout(pd.read_csv(path), protocol, target="target")
    result = evaluate_nested(path, 1_000_000, "target", "classification",
        {"selection_method": "variance", "outlier_method": "none",
         "min_features_for_collinearity": 100}, "logistic", 2, 2, None, None,
        [], [], [{}], 0, reservation)
    test_rows = set(reservation["final_test_positions"])
    assert not test_rows & set(result["predicted_row_positions"])
    for fold in result["outer_folds"]:
        assert not test_rows & set(fold["train_row_positions"])
        assert not test_rows & set(fold["validation_row_positions"])


def test_http_final_reservation_and_one_shot_evaluation():
    from fastapi.testclient import TestClient
    from api_server import create_app
    n = 60
    frame = pd.DataFrame({"x": np.arange(n) / 10, "z": np.arange(n) % 5,
                          "target": np.arange(n) % 2})
    with TestClient(create_app(), base_url="http://localhost") as client:
        uploaded = client.post("/api/upload", files={"file": ("m4.csv", frame.to_csv(index=False).encode())})
        assert uploaded.status_code == 200, uploaded.text
        sid = uploaded.json()["session_id"]
        fingerprint = uploaded.json()["dataset_fingerprint"]
        assert client.post("/api/config", json={"session_id": sid, "dataset_fingerprint": fingerprint,
            "mode": "supervised", "target": "target", "task": "classification"}).status_code == 200
        protocol = {"session_id": sid, "dataset_fingerprint": fingerprint,
                    "mode": "final_holdout", "split": "row", "seed": 13, "stratify": True}
        reserved = client.post("/api/final-partition", json=protocol)
        assert reserved.status_code == 200, reserved.text
        body = {"session_id": sid, "dataset_fingerprint": fingerprint, "protocol": protocol,
                "family": "logistic", "outer_folds": 2, "inner_folds": 2,
                "options": {"selection_method": "variance", "outlier_method": "none",
                            "min_features_for_collinearity": 100}}
        response = client.post("/api/evaluate-final", json=body)
        assert response.status_code == 200, response.text
        assert response.json()["protocol_fingerprint"] == reserved.json()["protocol_fingerprint"]
        assert response.json()["final_test_row_count"] == 6
        stored = client.get(f"/api/final-result/{sid}")
        assert stored.status_code == 200
        assert stored.json()["final_test_metrics"] == response.json()["final_test_metrics"]
        assert client.post("/api/evaluate-final", json=body).status_code == 409
        assert client.post("/api/final-partition", json=protocol).status_code == 409


def test_desktop_uses_the_shared_evaluation_options_contract():
    from app_preprocess import Options, desktop_evaluation_options
    from web_contracts import WebOptions
    opts = Options(test_size_pct=0, scaler_type="robust", random_state=9,
                   engine_options={"feature_engineering": {"version": 1, "operations": []}})
    payload = desktop_evaluation_options(opts, "knn")
    assert WebOptions.model_validate(payload).model_family == "knn"
    assert payload["scaler_type"] == "robust"
    assert payload["random_state"] == 9
    assert payload["test_size_pct"] == 20


def test_smote_donor_pool_is_fold_training_only(monkeypatch):
    from auto_preprocessor import PreprocessConfig
    from nested_cv import nested_cross_validate
    import nested_cv
    n = 60
    frame = pd.DataFrame({"signal": np.arange(n, dtype=float),
                          "target": [0] * 42 + [1] * 18})
    observed = []
    real_rebalance = nested_cv.rebalance

    def record(features, labels, *args):
        observed.append(set(pd.DataFrame(features).iloc[:, 0].tolist()))
        return real_rebalance(features, labels, *args)

    monkeypatch.setattr(nested_cv, "rebalance", record)
    result = nested_cross_validate(frame, "target", "logistic",
        config=PreprocessConfig(selection_method="variance", outlier_method="none",
            scaler_type="none", min_features_for_collinearity=100, verbose=0),
        task="classification", outer_cv=2, inner_cv=2,
        resampling={"method": "smote", "ratio": 1, "neighbors": 3, "seed": 13})
    assert len(observed) == 6  # Four inner fits and two outer refits.
    assert all(fold["resampling"]["synthetic_rows"] > 0 for fold in result["outer_folds"])
    assert all(item["resampling"] and all(meta["synthetic_rows"] > 0 for meta in item["resampling"])
               for fold in result["outer_folds"] for item in fold["inner_search"])
    assert all(len(fold["validation_row_positions"]) == len(fold["predictions"])
               for fold in result["outer_folds"])


def test_nested_resampling_rejects_sparse_output_explicitly():
    from auto_preprocessor import PreprocessConfig
    from nested_cv import nested_cross_validate
    frame = pd.DataFrame({"x": np.arange(40), "target": np.arange(40) % 2})
    with pytest.raises(ValueError, match="sortie dense"):
        nested_cross_validate(frame, "target", "logistic",
            config=PreprocessConfig(sparse_output=True, selection_method="variance", verbose=0),
            task="classification", outer_cv=2, inner_cv=2,
            resampling={"method": "smote", "ratio": 1, "neighbors": 3, "seed": 13})


def test_final_custom_knn_configuration_survives_fit(tmp_path):
    frame, path = _source(tmp_path)
    protocol = {"mode": "final_holdout", "split": "row", "stratify": True, "seed": 13}
    result = evaluate_final(path, 1_000_000, "target", "classification",
        {"selection_method": "variance", "outlier_method": "none",
         "min_features_for_collinearity": 100},
        "knn", 2, 2, None, None, [], [],
        [{"n_neighbors": 5, "metric": "manhattan", "weights": "distance"}], protocol)
    assert result["effective_model_params"] == {"n_neighbors": 5, "metric": "manhattan", "weights": "distance"}
    assert result["final_test_row_count"] == len(result["predictions"])


def test_metric_input_integrity_distinguishes_invalid_from_zero():
    from nested_cv import _metrics
    assert _metrics([0, 1], [0, 1], None, np.array([0, 1]), True)["accuracy"] == 1.0
    assert _metrics([0, 1], [1, 0], None, np.array([0, 1]), True)["accuracy"] == 0.0
    with pytest.raises(ValueError, match="alignées"):
        _metrics([0, 1], [0], None, np.array([0, 1]), True)
    with pytest.raises(ValueError, match="non finies"):
        _metrics([1.0, 2.0], [1.0, float("inf")], None, None, False)
    with pytest.raises(ValueError, match="Scores"):
        _metrics([0, 1], [0, 1], [float("nan"), .5], np.array([0, 1]), True)


def test_exploratory_temporal_column_is_split_metadata_only():
    from model_evaluation import compare_preprocessing
    from auto_preprocessor import PreprocessConfig
    n = 40
    frame = pd.DataFrame({"signal": np.sin(np.arange(n) / 3),
                          "when": pd.date_range("2024-01-01", periods=n),
                          "target": np.arange(n) % 2})
    config = PreprocessConfig(selection_method="variance", outlier_method="none",
                              min_features_for_collinearity=100, verbose=0)
    first = compare_preprocessing(frame, "target", "logistic", config=config,
                                  task="classification", cv=2, time_column="when", candidates=("none",))
    changed = frame.copy()
    changed["when"] = changed["when"] + pd.Timedelta(days=3650)
    second = compare_preprocessing(changed, "target", "logistic", config=config,
                                   task="classification", cv=2, time_column="when", candidates=("none",))
    assert first["results"] == second["results"]


def test_final_test_sentinel_never_reaches_any_preprocessing_fit(tmp_path, monkeypatch):
    from auto_preprocessor import AutoPreprocessor
    frame, path = _source(tmp_path)
    frame.loc[54:, "signal"] = 999.0
    frame.to_csv(path, index=False)
    seen = []
    actual_fit = AutoPreprocessor.fit

    def record_fit(self, X, y=None):
        seen.append(float(pd.to_numeric(X["signal"]).max()))
        return actual_fit(self, X, y)

    monkeypatch.setattr(AutoPreprocessor, "fit", record_fit)
    _run(path, "classification", "logistic",
         {"mode": "final_holdout", "split": "time", "time_column": "when"},
         time_column="when")
    assert len(seen) >= 5  # Four inner fits, outer refits, and final development fit.
    assert all(value < 999 for value in seen)
