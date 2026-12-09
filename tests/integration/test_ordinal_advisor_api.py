"""M8.3 ordinal action uses the existing session preview and confirmation."""

import json
import time

import pandas as pd
import pytest
from fastapi import HTTPException

import api_server
import encoding_assistant
import web_processing as work
from app_preprocess import run_preprocessing
from web_contracts import PipelineAdvisorRequest


def test_opt_in_preview_confirm_and_cancel(monkeypatch, tmp_path):
    def direct(function, *args, **kwargs):
        try:
            return function(*args), None
        except work.InputError as exc:
            raise HTTPException(422, str(exc)) from exc
    monkeypatch.setattr(api_server, "isolated", direct)
    calls = []
    monkeypatch.setattr(encoding_assistant, "check_connection", lambda: {"status": "available"})
    def local(path, payload=None, timeout=5):
        calls.append(payload)
        assert "education" not in payload["messages"][0]["content"]
        assert "target" not in payload["messages"][0]["content"]
        content = {"items": [{"column_id": "column_0", "decision": "ORDINAL",
            "ordered_categories": ["High School", "Bachelor", "Master", "PhD"],
            "confidence": .8, "reasoning": "Progressive education qualifications.", "ambiguity": ""}]}
        return {"model": encoding_assistant.MODEL, "done": True,
                "message": {"content": json.dumps(content)}}
    monkeypatch.setattr(encoding_assistant, "_http", local)
    frame = pd.DataFrame({"education": ["High School", "Bachelor", "Master", "PhD"] * 20,
                          "target": [(i // 4) % 2 for i in range(80)]})
    path = tmp_path / "ordinal.csv"
    frame.to_csv(path, index=False)
    app = api_server.create_app()
    app.state.store = api_server.SessionStore(tmp_path, 1800)
    session = api_server.Session(tmp_path, path, "ordinal.csv", time.monotonic() + 1800,
                                 "f" * 64, target="target", task="classification", configured=True)
    app.state.store.sessions["session"] = session
    endpoint = next(route.endpoint for route in app.routes if route.path == "/api/pipeline-advisor")
    base = {"session_id": "session", "dataset_fingerprint": "f" * 64}
    disabled = endpoint(PipelineAdvisorRequest.model_validate({**base, "ordinal_action": "analyze",
        "ordinal_features": ["education"]}))
    assert disabled["status"] == "privacy_disabled" and calls == []
    analyzed = endpoint(PipelineAdvisorRequest.model_validate({**base, "ordinal_action": "analyze",
        "ordinal_features": ["education"], "share_category_labels": True}))
    assert analyzed["status"] == "completed" and analyzed["items"][0]["decision"] == "ORDINAL"
    assert analyzed["columns"][0]["column"] == "education"
    assert len(calls) == 1 and "High School" in calls[0]["messages"][0]["content"]
    assert session.advisor_preview is None
    monkeypatch.setattr(encoding_assistant, "_http", lambda *args, **kwargs: {
        "model": encoding_assistant.MODEL, "done": True, "message": {"content": "not json"}})
    invalid_analysis = endpoint(PipelineAdvisorRequest.model_validate({**base, "ordinal_action": "analyze",
        "ordinal_features": ["education"], "share_category_labels": True}))
    assert invalid_analysis["status"] == "invalid" and session.advisor_preview is None
    monkeypatch.setattr(encoding_assistant, "check_connection", lambda: {"status": "unavailable", "message": "offline"})
    unavailable = endpoint(PipelineAdvisorRequest.model_validate({**base, "ordinal_action": "analyze",
        "ordinal_features": ["education"], "share_category_labels": True}))
    assert unavailable["status"] == "unavailable" and session.advisor_preview is None
    monkeypatch.setattr(encoding_assistant, "check_connection", lambda: {"status": "available"})
    monkeypatch.setattr(encoding_assistant, "_http", local)
    request = {**base, "ordinal_action": "preview", "recommendation_id": "ordinal_order",
               "ordinal_column": "education", "ordinal_order": ["High School", "Bachelor", "Master", "PhD"]}
    with pytest.raises(HTTPException) as premature:
        endpoint(PipelineAdvisorRequest.model_validate({**request, "confirmed": True}))
    assert premature.value.status_code == 409
    preview = endpoint(PipelineAdvisorRequest.model_validate(request))
    assert preview["current"]["options"]["ordinal_orders"] is None
    assert preview["proposed"]["options"]["ordinal_orders"]["education"] == request["ordinal_order"]
    assert preview["proposed"]["choices"]["education"]["clean_variants"]["action"] == "KEEP"
    assert endpoint(PipelineAdvisorRequest.model_validate({**base, "cancel": True})) == {"status": "cancelled"}
    assert session.advisor_preview is None
    with pytest.raises(HTTPException):
        endpoint(PipelineAdvisorRequest.model_validate({**request, "confirmed": True}))
    with pytest.raises(HTTPException) as invalid:
        endpoint(PipelineAdvisorRequest.model_validate({**request, "ordinal_order": ["High School", "Bachelor", "Master", "Made up"]}))
    assert invalid.value.status_code == 422
    endpoint(PipelineAdvisorRequest.model_validate(request))
    confirmed = endpoint(PipelineAdvisorRequest.model_validate({**request, "confirmed": True}))
    assert confirmed["status"] == "confirmed"
    assert session.advisor_preview is None
    proposed = confirmed["preview"]["proposed"]
    opts = work.processing_options("classification", proposed["options"])
    analysis = work.analyze_choices(frame, "target", opts, proposed["choices"])
    opts.column_overrides, _ = work.selected_overrides(analysis, "target", proposed["choices"])
    fitted = run_preprocessing(frame, "target", opts).prep
    assert fitted.ordinal_encoders_["education"].categories_[0].tolist() == request["ordinal_order"]
    assert fitted._preprocess_raw_dataframe(frame.drop(columns="target").iloc[:4], is_fit=False)["education"].tolist() == request["ordinal_order"]
