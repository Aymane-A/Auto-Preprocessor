"""M8.3 route contract using a real dataset and the authoritative engine."""

import time

import pandas as pd
import pytest
from fastapi import HTTPException

import api_server
import web_processing as work
from web_contracts import PipelineAdvisorRequest


def test_advisor_route_preview_confirmation_and_cancellation(monkeypatch, tmp_path):
    def direct(function, *args, **kwargs):
        try:
            return function(*args), None
        except work.InputError as exc:
            raise HTTPException(422, str(exc)) from exc

    monkeypatch.setattr(api_server, "isolated", direct)
    frame = pd.DataFrame({"signal": [float(i % 7) for i in range(80)],
                          "group": ["a", "b", "c", "d"] * 20,
                          "target": [i % 2 for i in range(80)]})
    path = tmp_path / "m83.csv"
    frame.to_csv(path, index=False)
    app = api_server.create_app()
    app.state.store = api_server.SessionStore(tmp_path, 1800)
    session = api_server.Session(tmp_path, path, "m83.csv", time.monotonic() + 1800,
                                 "f" * 64, target="target", task="classification", configured=True)
    app.state.store.sessions["session"] = session
    endpoint = next(route.endpoint for route in app.routes if route.path == "/api/pipeline-advisor")
    request = {"session_id": "session", "dataset_fingerprint": "f" * 64,
               "options": {"model_family": "random_forest"}}
    report = endpoint(PipelineAdvisorRequest.model_validate(request))
    assert report["dataset_fingerprint"] == "f" * 64
    assert {path["id"] for path in report["execution_order"]["paths"]} == {"export", "cross_validation", "nested_cv"}
    assert "tree_scaling" in {item["id"] for item in report["recommendations"]}
    with pytest.raises(HTTPException) as direct_apply:
        endpoint(PipelineAdvisorRequest.model_validate({**request, "recommendation_id": "tree_scaling", "confirmed": True}))
    assert direct_apply.value.status_code == 409
    with pytest.raises(HTTPException) as unknown:
        endpoint(PipelineAdvisorRequest.model_validate({**request, "recommendation_id": "unknown"}))
    assert unknown.value.status_code == 422
    preview = endpoint(PipelineAdvisorRequest.model_validate({**request, "recommendation_id": "tree_scaling"}))
    assert preview["current"]["options"]["scaler_type"] == "standard"
    assert preview["proposed"]["options"]["scaler_type"] == "none"
    assert preview["operations_removed"] and not preview["operations_added"]
    assert endpoint(PipelineAdvisorRequest.model_validate({**request, "cancel": True})) == {"status": "cancelled"}
    with pytest.raises(HTTPException):
        endpoint(PipelineAdvisorRequest.model_validate({**request, "recommendation_id": "tree_scaling", "confirmed": True}))
    endpoint(PipelineAdvisorRequest.model_validate({**request, "recommendation_id": "tree_scaling"}))
    confirmed = endpoint(PipelineAdvisorRequest.model_validate({**request, "recommendation_id": "tree_scaling", "confirmed": True}))
    assert confirmed["status"] == "confirmed"
    assert endpoint(PipelineAdvisorRequest.model_validate(request))["configuration_fingerprint"] == report["configuration_fingerprint"]
    with pytest.raises(HTTPException) as wrong:
        endpoint(PipelineAdvisorRequest.model_validate({**request, "dataset_fingerprint": "0" * 64}))
    assert wrong.value.status_code == 409
