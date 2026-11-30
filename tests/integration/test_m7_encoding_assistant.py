"""M7 advisor to existing encoding engine over the public API."""

import json

from fastapi.testclient import TestClient

import encoding_assistant as assistant
from api_server import create_app
from web_contracts import WebOptions
from web_processing import dataset_fingerprint, encoding_assistant_metadata
import pandas as pd


def test_advice_requires_review_then_existing_engine_executes(monkeypatch):
    def local_ollama(path, payload=None, timeout=5):
        if path == "/api/tags":
            return {"models": [{"name": assistant.MODEL}]}
        assert payload["model"] == assistant.MODEL
        prompt = payload["messages"][0]["content"]
        assert "private_name" not in prompt and "customer_secret" not in prompt
        return {"model": assistant.MODEL, "done": True, "message": {"content": json.dumps({
            "recommendations": [{"feature_id": "feature_0", "method": "ONEHOT",
                                 "alternatives": [], "confidence": "high", "human_review": False}]})}}
    monkeypatch.setattr(assistant, "_http", local_ollama)
    rows = ["private_name,segment,target"]
    rows += [f"customer_secret_{i},{['bronze','silver','gold'][i % 3]},{i % 2}" for i in range(90)]
    with TestClient(create_app(), base_url="http://localhost") as client:
        upload = client.post("/api/upload", files={"file": ("m7.csv", "\n".join(rows).encode())})
        assert upload.status_code == 200, upload.text
        session = upload.json()["session_id"]
        config = client.post("/api/config", json={"session_id": session, "mode": "supervised",
                                                   "target": "target", "task": "classification"})
        assert config.status_code == 200, config.text
        assert client.get("/api/encoding-assistant/check").json()["status"] == "available"
        body = {"session_id": session, "features": ["segment"]}
        advised = client.post("/api/encoding-assistant/recommend", json=body)
        assert advised.status_code == 200, advised.text
        advice = advised.json()
        assert advice["status"] == "success" and advice["recommendations"][0]["method"] == "ONEHOT"
        execute = client.post("/api/preprocess", json={"session_id": session, "choices": {
            "segment": {"encoding": {"action": "ONEHOT", "parameters": ""}}}})
        assert execute.status_code == 200, execute.text
        report = client.get(f"/api/report/{session}")
        assert report.status_code == 200, report.text
        segment = next(item for item in report.json()["features"] if item["column"] == "segment")
        assert segment["applied"] == "ONEHOT" or segment["parameters"].get("encoding") == "ONEHOT"


def test_unavailable_model_does_not_break_api(monkeypatch):
    monkeypatch.setattr(assistant, "_http", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    with TestClient(create_app(), base_url="http://localhost") as client:
        status = client.get("/api/encoding-assistant/check")
        assert status.status_code == 200
        assert status.json()["status"] == "unavailable"


def test_protected_holdout_categories_never_enter_advisor_profile(tmp_path):
    frame = pd.DataFrame({"segment": ["bronze", "silver", "gold"] * 30 + ["holdout_only"] * 10,
                          "target": [0, 1] * 50})
    path = tmp_path / "protected.csv"
    frame.to_csv(path, index=False)
    reservation = {"dataset_fingerprint": dataset_fingerprint(frame),
                   "development_positions": list(range(90)), "final_test_positions": list(range(90, 100))}
    metadata = encoding_assistant_metadata(path, 1_000_000, "target", "classification",
                                           WebOptions().model_dump(), {}, ["segment"], reservation)
    assert metadata[0]["rows"] < 90
    assert metadata[0]["cardinality"] == 3
