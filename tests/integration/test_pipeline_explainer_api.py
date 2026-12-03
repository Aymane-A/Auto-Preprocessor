"""M8.2 session-bound API returns an advisory recipe without executing it."""

import pandas as pd
from fastapi.testclient import TestClient

from api_server import create_app


def test_pipeline_explanation_api_and_fingerprint():
    frame = pd.DataFrame({"signal": [float(i % 7) for i in range(60)],
                          "group": ["a", "b", "c"] * 20, "target": [i % 2 for i in range(60)]})
    with TestClient(create_app(), base_url="http://localhost") as client:
        uploaded = client.post("/api/upload", files={"file": ("m82.csv", frame.to_csv(index=False).encode())})
        assert uploaded.status_code == 200, uploaded.text
        identity = {key: uploaded.json()[key] for key in ("session_id", "dataset_fingerprint")}
        configured = client.post("/api/config", json={**identity, "mode": "supervised", "target": "target", "task": "classification"})
        assert configured.status_code == 200, configured.text
        response = client.post("/api/pipeline-explanation", json=identity)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["status"] == "completed"
        assert report["dataset_fingerprint"] == identity["dataset_fingerprint"]
        assert report["interpretation"]["status"] == "disabled"
        assert report["operations"]
        assert all(op["certainty"] in {"configured", "fit_dependent"} for op in report["operations"])
        wrong = client.post("/api/pipeline-explanation", json={**identity, "dataset_fingerprint": "0" * 64})
        assert wrong.status_code == 409


def test_protected_explainer_never_consumes_final_result():
    frame = pd.DataFrame({"signal": [float(i % 7) for i in range(60)],
                          "target": [i % 2 for i in range(60)]})
    with TestClient(create_app(), base_url="http://localhost") as client:
        uploaded = client.post("/api/upload?protected=1", files={"file": ("m82-protected.csv", frame.to_csv(index=False).encode())})
        assert uploaded.status_code == 200, uploaded.text
        identity = {key: uploaded.json()[key] for key in ("session_id", "dataset_fingerprint")}
        protocol = {**identity, "mode": "final_holdout", "split": "row", "seed": 42,
                    "stratify": False, "holdout_fraction": .1, "version": 1}
        configured = client.post("/api/config", json={**identity, "mode": "supervised", "target": "target",
            "task": "classification", "final_protocol": protocol})
        assert configured.status_code == 200, configured.text
        response = client.post("/api/pipeline-explanation", json=identity)
        assert response.status_code == 200, response.text
        assert response.json()["status"] == "completed"
        assert client.get(f"/api/final-result/{identity['session_id']}").status_code != 200
