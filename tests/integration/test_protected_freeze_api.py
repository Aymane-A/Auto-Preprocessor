import pandas as pd
from fastapi.testclient import TestClient

from api_server import create_app


def _protected_session(client, frame):
    uploaded = client.post("/api/upload?protected=1", files={
        "file": ("freeze.csv", frame.to_csv(index=False).encode())})
    assert uploaded.status_code == 200
    identity = {"session_id": uploaded.json()["session_id"],
                "dataset_fingerprint": uploaded.json()["dataset_fingerprint"]}
    protocol = {**identity, "mode": "final_holdout", "split": "row", "seed": 7,
                "stratify": True, "holdout_fraction": .2}
    configured = client.post("/api/config", json={**identity, "mode": "supervised",
        "target": "target", "task": "classification", "final_protocol": protocol})
    assert configured.status_code == 200, configured.text
    return identity, protocol


def test_protected_selection_freeze_and_final_evaluation_require_prerequisites(tmp_path):
    frame = pd.DataFrame({"signal": list(range(50)), "target": [0, 1] * 25})
    with TestClient(create_app(storage_root=tmp_path / "store"), base_url="http://localhost") as client:
        identity, protocol = _protected_session(client, frame)
        selection = {**identity, "family": "logistic", "outer_folds": 2, "inner_folds": 2,
                     "options": {"selection_method": "variance", "outlier_method": "none"}}
        selected = client.post("/api/protected/model-selection", json=selection)
        frozen = client.post("/api/protected/freeze", json=selection)
        final = client.post("/api/evaluate-final", json={**selection, "protocol": protocol})

        assert selected.status_code == 409
        assert frozen.status_code == 409
        assert final.status_code == 409
        session = client.app.state.store.sessions[identity["session_id"]]
        assert session.evaluation_status == "NOT_STARTED"
        assert session.frozen_configuration is None


def test_protected_state_read_returns_conflict_while_session_is_busy_then_recovers(tmp_path):
    frame = pd.DataFrame({"signal": list(range(30)), "target": [0, 1] * 15})
    with TestClient(create_app(storage_root=tmp_path / "store"), base_url="http://localhost") as client:
        identity, _ = _protected_session(client, frame)
        session = client.app.state.store.sessions[identity["session_id"]]
        assert session.lock.acquire(blocking=False)
        try:
            busy = client.get(f"/api/protected/state/{identity['session_id']}")
            assert busy.status_code == 409
            assert busy.json()["detail"] == "Une opération est déjà en cours pour cette session."
        finally:
            session.lock.release()

        restored = client.get(f"/api/protected/state/{identity['session_id']}")
        assert restored.status_code == 200, restored.text
        assert restored.json()["reservation"] is not None
        assert restored.json()["evaluation_status"] == "NOT_STARTED"


def test_freeze_rejects_configuration_tampering_after_selection(tmp_path, monkeypatch):
    frame = pd.DataFrame({"signal": list(range(50)), "target": [0, 1] * 25})
    with TestClient(create_app(storage_root=tmp_path / "store"), base_url="http://localhost") as client:
        identity, _ = _protected_session(client, frame)
        session = client.app.state.store.sessions[identity["session_id"]]
        session.output = session.folder
        session.final_reservation = {"protocol_fingerprint": "a" * 64}
        session.final_protocol = {"group_column": None, "time_column": None, "time_gap_rows": 0}
        body = {**identity, "family": "logistic", "outer_folds": 2, "inner_folds": 2,
                "options": {"selection_method": "variance", "outlier_method": "none"}}
        session.development_selection = {"fingerprint": "wrong", "result": {},
            "dataset_fingerprint": identity["dataset_fingerprint"], "protocol_fingerprint": "a" * 64}
        response = client.post("/api/protected/freeze", json=body)
        assert response.status_code == 409
        assert session.frozen_configuration is None


def test_protected_processing_selection_freeze_and_final_evaluation_happy_path(tmp_path):
    rows = 80
    frame = pd.DataFrame({"signal": [str(index % 11) for index in range(rows)],
        "time": pd.date_range("2024-01-01", periods=rows, freq="D").astype(str),
        "target": [index % 2 for index in range(rows)],
        "protected_marker": [""] * rows})
    frame.loc[64:, "signal"] = [f"PROTECTED_SIGNAL_SENTINEL_{index}" for index in range(16)]
    frame.loc[64:, "protected_marker"] = [f"PROTECTED_LABEL_SENTINEL_{index}" for index in range(16)]
    storage = tmp_path / "persistent"
    with TestClient(create_app(storage_root=storage), base_url="http://localhost") as client:
        uploaded = client.post("/api/upload?protected=1", files={
            "file": ("sentinel.csv", frame.to_csv(index=False).encode())})
        assert uploaded.status_code == 200, uploaded.text
        identity = {"session_id": uploaded.json()["session_id"],
                    "dataset_fingerprint": uploaded.json()["dataset_fingerprint"]}
        protocol = {**identity, "mode": "final_holdout", "split": "time", "seed": 7,
                    "holdout_fraction": .2, "time_column": "time", "time_gap_rows": 0}
        configured = client.post("/api/config", json={**identity, "mode": "supervised",
            "target": "target", "task": "classification", "final_protocol": protocol})
        assert configured.status_code == 200, configured.text
        reservation = configured.json()["reservation"]
        assert min(reservation["final_test_positions"]) >= 64

        processing = client.post("/api/process-development", json={**identity, "choices": {},
            "options": {"test_size_pct": 20, "outlier_method": "none", "selection_method": "variance"}})
        assert processing.status_code == 200, processing.text
        assert processing.json()["dataset_fingerprint"] == identity["dataset_fingerprint"]
        assert processing.json()["development_dataset_fingerprint"] != identity["dataset_fingerprint"]
        for kind in ("train", "test", "full", "report_json"):
            exported = client.get(f"/api/download/{identity['session_id']}/{kind}")
            assert exported.status_code == 200, exported.text
            assert b"PROTECTED_SIGNAL_SENTINEL" not in exported.content
            assert b"PROTECTED_LABEL_SENTINEL" not in exported.content

        selection = {**identity, "family": "logistic", "outer_folds": 2, "inner_folds": 2,
            "time_column": "time", "time_gap_rows": 0,
            "options": {"selection_method": "variance", "outlier_method": "none"}}
        selected = client.post("/api/protected/model-selection", json=selection)
        assert selected.status_code == 200, selected.text
        frozen = client.post("/api/protected/freeze", json=selection)
        assert frozen.status_code == 200, frozen.text
        changed_selection = {**selection, "family": "decision_tree"}
        assert client.post("/api/protected/model-selection", json=changed_selection).status_code == 409
        assert client.post("/api/protected/freeze", json=changed_selection).status_code == 409
        assert client.post("/api/evaluate-final", json={**changed_selection, "protocol": protocol}).status_code == 409
        result_body = {**selection, "protocol": protocol}
        evaluated = client.post("/api/evaluate-final", json=result_body)
        assert evaluated.status_code == 200, evaluated.text
        assert evaluated.json()["final_test_row_count"] == len(reservation["final_test_positions"])
        assert client.post("/api/evaluate-final", json=result_body).status_code == 409
        persisted = client.get(f"/api/final-result/{identity['session_id']}")
        assert persisted.status_code == 200
        assert persisted.json()["final_test_metrics"] == evaluated.json()["final_test_metrics"]


def test_internal_test_percentage_does_not_change_protected_reservation(tmp_path):
    rows = 80
    frame = pd.DataFrame({
        "signal": list(range(rows)),
        "time": pd.date_range("2024-01-01", periods=rows, freq="D").astype(str),
        "target": [index % 2 for index in range(rows)],
        "protected_marker": [""] * 64 + [f"PROTECTED_SENTINEL_{index}" for index in range(64, rows)],
    })
    with TestClient(create_app(storage_root=tmp_path / "store"), base_url="http://localhost") as client:
        uploaded = client.post("/api/upload?protected=1", files={
            "file": ("internal-split.csv", frame.to_csv(index=False).encode())})
        assert uploaded.status_code == 200, uploaded.text
        identity = {"session_id": uploaded.json()["session_id"],
                    "dataset_fingerprint": uploaded.json()["dataset_fingerprint"]}
        protocol = {**identity, "mode": "final_holdout", "split": "time", "seed": 7,
                    "holdout_fraction": .2, "time_column": "time", "time_gap_rows": 0}
        configured = client.post("/api/config", json={**identity, "mode": "supervised",
            "target": "target", "task": "classification", "final_protocol": protocol})
        assert configured.status_code == 200, configured.text
        original = configured.json()["reservation"]
        assert len(original["development_positions"]) == 64
        assert original["final_test_positions"] == list(range(64, rows))

        for percentage, expected_internal_test_rows in ((20, 13), (30, 20)):
            processed = client.post("/api/process-development", json={**identity, "choices": {},
                "options": {"test_size_pct": percentage, "outlier_method": "none",
                            "selection_method": "variance"}})
            assert processed.status_code == 200, processed.text
            body = processed.json()
            assert body["scope"] == "development"
            assert body["input_shape"][0] == 64
            assert body["test_shape"][0] == expected_internal_test_rows
            assert body["train_shape"][0] == 64 - expected_internal_test_rows
            for kind in ("train", "test", "full", "report_json"):
                exported = client.get(f"/api/download/{identity['session_id']}/{kind}")
                assert exported.status_code == 200, exported.text
                assert b"PROTECTED_SENTINEL_" not in exported.content
            state = client.get(f"/api/protected/state/{identity['session_id']}")
            assert state.status_code == 200, state.text
            current = state.json()["reservation"]
            assert current["final_test_positions"] == original["final_test_positions"]
            assert current["protocol_fingerprint"] == original["protocol_fingerprint"]
