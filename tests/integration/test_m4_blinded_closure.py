"""Protected sessions reserve before returning data-dependent development evidence."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api_server import create_app
from protocol_contracts import EvaluationProtocol, dataset_fingerprint, partition_final_holdout
from web_processing import development_frame, eda, feature_eda, upload_summary


def _frame():
    n = 60
    frame = pd.DataFrame({"signal": np.arange(n, dtype=float),
                          "other": np.arange(n) % 3,
                          "when": pd.date_range("2024-01-01", periods=n).astype(str),
                          "target": np.arange(n) % 2})
    frame.loc[54:, "signal"] = 10000
    return frame


def test_development_views_exclude_temporal_test_sentinels(tmp_path):
    source = tmp_path / "protected.csv"
    frame = _frame()
    frame.to_csv(source, index=False)
    protocol = EvaluationProtocol(mode="final_holdout", split="time", time_column="when")
    reservation = {**partition_final_holdout(frame, protocol, target="target"),
                   "dataset_fingerprint": dataset_fingerprint(frame)}
    assert upload_summary(source, 1_000_000, protected=True)["preview"] == []
    subset = development_frame(source, 1_000_000, reservation)
    assert len(subset) == 54 and subset.signal.max() == 53
    assert eda(source, 1_000_000, "target", "classification", reservation)["shape"][0] == 54
    profile = feature_eda(source, 1_000_000, "signal", "target", "classification", reservation=reservation)
    assert profile["scope"] == "development"
    assert profile["max"] == 53
    frame.loc[0, "signal"] = -999
    frame.to_csv(source, index=False)
    with pytest.raises(ValueError, match="changé"):
        development_frame(source, 1_000_000, reservation)


def test_protected_http_reserves_during_config_before_eda():
    frame = _frame()
    with TestClient(create_app(), base_url="http://localhost") as client:
        uploaded = client.post("/api/upload?protected=1", files={"file": ("protected.csv", frame.to_csv(index=False).encode())})
        assert uploaded.status_code == 200, uploaded.text
        data = uploaded.json()
        assert data["protected"] is True and data["preview"] == []
        sid, fingerprint = data["session_id"], data["dataset_fingerprint"]
        assert client.get(f"/api/eda/{sid}").status_code == 409
        protocol = {"session_id": sid, "dataset_fingerprint": fingerprint,
                    "mode": "final_holdout", "split": "time", "time_column": "when"}
        base_config = {"session_id": sid, "dataset_fingerprint": fingerprint,
                       "mode": "supervised", "target": "target", "task": "classification"}
        assert client.post("/api/config", json=base_config).status_code == 422
        assert client.post("/api/config", json={**base_config, "task": "auto", "final_protocol": protocol}).status_code == 422
        assert client.get(f"/api/eda/{sid}").status_code == 409
        configured = client.post("/api/config", json={"session_id": sid, "dataset_fingerprint": fingerprint,
            "mode": "supervised", "target": "target", "task": "classification", "final_protocol": protocol})
        assert configured.status_code == 200, configured.text
        reservation = configured.json()["reservation"]
        assert list(reservation["final_test_positions"]) == list(range(54, 60))
        assert list(reservation["development_positions"]) == list(range(54))
        assert reservation["dataset_fingerprint"] == fingerprint
        assert client.get(f"/api/eda/{sid}").json()["shape"][0] == 54
        assert client.get(f"/api/eda/{sid}/feature/signal").json()["max"] == 53
        analysis = client.post("/api/analyze", json={"session_id": sid, "dataset_fingerprint": fingerprint,
            "options": {"selection_method": "variance", "outlier_method": "none"}})
        assert analysis.status_code == 200, analysis.text
        assert analysis.json()["scope"] == "development"
        selection = client.post("/api/selection-preview", json={"session_id": sid,
            "dataset_fingerprint": fingerprint, "options": {"selection_method": "variance", "outlier_method": "none"}})
        assert selection.status_code == 200, selection.text
        assert selection.json()["expected_rows"] <= 54
        assert client.post("/api/preprocess", json={"session_id": sid, "dataset_fingerprint": fingerprint}).status_code == 409
        changed = {**protocol, "time_gap_rows": 1}
        assert client.post("/api/final-partition", json=changed).status_code == 409
        reconfigured = client.post("/api/config", json={**base_config, "task": "regression", "final_protocol": changed})
        assert reconfigured.status_code == 200, reconfigured.text
        assert reconfigured.json()["reservation"]["protocol_fingerprint"] != reservation["protocol_fingerprint"]
        assert client.get(f"/api/eda/{sid}").json()["shape"][0] == 53


def test_default_final_fraction_is_ten_percent():
    from web_contracts import FinalPartitionRequest
    assert FinalPartitionRequest(session_id="s").holdout_fraction == .1
    assert EvaluationProtocol(mode="final_holdout", split="time", time_column="when").holdout_fraction == .1


def test_tk_protected_reservation_hides_test_rows_and_invalidates(tmp_path):
    import tkinter
    from app_preprocess import App

    source = tmp_path / "desktop_protected.csv"
    _frame().to_csv(source, index=False)
    try:
        app = App()
    except tkinter.TclError as exc:
        pytest.skip(f"Tkinter display unavailable: {exc}")
    try:
        app.root.withdraw()
        app.messagebox.showerror = lambda title, detail: (_ for _ in ()).throw(AssertionError(f"{title}: {detail}"))
        app.messagebox.showinfo = lambda title, detail: (_ for _ in ()).throw(AssertionError(f"{title}: {detail}"))
        app.v_protected.set(True)
        app._load_path(str(source))
        assert app._protected_mode is True
        assert app._desktop_reservation is None
        assert not app.tree_data.get_children("")
        app.v_target.set("target")
        app.v_task.set("classification")
        app.v_final_split.set("time")
        app.v_final_column.set("when")
        assert app._reserve_desktop() is True
        reservation = app._desktop_reservation
        assert list(reservation["final_test_positions"]) == list(range(54, 60))
        assert list(reservation["development_positions"]) == list(range(54))
        assert len(app.tree_data.get_children("")) == min(54, app.PREVIEW_ROWS)
        assert "10000" not in str([app.tree_data.item(item)["values"]
                                   for item in app.tree_data.get_children("")])
        app.v_final_gap.set("1")
        assert app._desktop_reservation is None
        assert app.analysis is None
        assert app._reserve_desktop() is True
        assert app._desktop_reservation["protocol_fingerprint"] != reservation["protocol_fingerprint"]
        app.v_target.set("other")
        assert app._desktop_reservation is None
    finally:
        app.root.destroy()
