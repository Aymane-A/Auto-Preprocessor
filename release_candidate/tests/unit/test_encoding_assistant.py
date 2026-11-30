"""M7 local advisor contracts and privacy boundaries."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

import encoding_assistant as assistant


def profile(kind="CATEGORICAL_LOW_CARD", choices=None, values=None, target=None, options=None):
    values = values or ["a", "b", "a", "c", "b", "a"]
    frame = pd.DataFrame({"private_customer_name": values})
    if target:
        frame[target] = [i % 2 for i in range(len(values))]
    row = {"colonne": "private_customer_name", "type": kind, "est_cible": False,
           "steps": {"encoding": {"action": "ONEHOT", "choices": choices or ["ONEHOT", "HASH_ENCODE", "TARGET_ENCODE", "ORDINAL"]}}}
    return assistant.prepare_metadata(SimpleNamespace(columns=[row]), frame, target,
                                      options or {}, ["private_customer_name"])[0]


def response(method="ONEHOT", alternatives=None, feature_id="feature_0"):
    return json.dumps({"recommendations": [{"feature_id": feature_id, "method": method,
                       "alternatives": alternatives or [], "confidence": "high", "human_review": method == "REVIEW"}]})


def test_train_metadata_and_privacy(monkeypatch):
    meta = profile()
    assert meta["cardinality"] == 3 and meta["rows"] == 6
    assert meta["frequency_counts"] == [3, 2, 1]
    assert "TARGET_ENCODE" not in meta["eligible_methods"]
    captured = {}
    def fake_http(path, payload=None, timeout=5):
        if path == "/api/tags": return {"models": [{"name": assistant.MODEL}]}
        captured.update(payload)
        return {"model": assistant.MODEL, "done": True, "message": {"content": response()}}
    monkeypatch.setattr(assistant, "_http", fake_http)
    result = assistant.recommend([meta], "unsupervised")
    assert result["status"] == "success"
    prompt = captured["messages"][0]["content"]
    assert "private_customer_name" not in prompt
    assert all(value not in prompt for value in ['"a"', '"b"', '"c"'])
    assert captured["model"] == assistant.MODEL


def test_ordinal_high_cardinality_and_identifier():
    ordinal = profile(kind="ORDINAL", options={"ordinal_orders": {"private_customer_name": ["a", "b", "c"]}})
    assert "ORDINAL" in ordinal["eligible_methods"]
    assert "ONEHOT" in ordinal["eligible_methods"] or ordinal["eligible_methods"] == ["ORDINAL"]
    high = profile(kind="CATEGORICAL_HIGH_CARD", target="target", options={"supervised_encoding": True})
    assert "TARGET_ENCODE" in high["eligible_methods"]
    assert assistant.validate_proposals(response("TARGET_ENCODE"), [high])[0]["requires_cross_validation"]
    identifier = profile(kind="DROP_ID", values=[str(i) for i in range(6)])
    assert identifier["identifier_like"] and not identifier["eligible_methods"]
    assert assistant.validate_proposals(response("REVIEW"), [identifier])[0]["human_review"]


@pytest.mark.parametrize("raw", ["not json", response("UNSUPPORTED"), response(feature_id="wrong"),
                                  response(alternatives=["TARGET_ENCODE"]),
                                  '{"recommendations":[]}'])
def test_invalid_model_response_rejected(raw):
    with pytest.raises(ValueError): assistant.validate_proposals(raw, [profile()])


def test_missing_metadata_and_unavailable(monkeypatch):
    with pytest.raises(ValueError): assistant.prepare_metadata(SimpleNamespace(columns=[]),
        pd.DataFrame({"x": [1]}), None, {}, ["x"])
    monkeypatch.setattr(assistant, "_http", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    assert assistant.recommend([profile()], "unsupervised")["status"] == "unavailable"
    monkeypatch.setenv("AUTOPREPA_OLLAMA_MODEL", "other")
    assert assistant.check_connection()["status"] == "invalid"


def test_valid_subset_returns_truthful_partial_status(monkeypatch):
    first = profile()
    second = {**profile(), "feature_id": "feature_1", "name": "second_feature"}
    def fake_http(path, payload=None, timeout=5):
        return {"models": [{"name": assistant.MODEL}]} if path == "/api/tags" else {
            "model": assistant.MODEL, "done": True, "message": {"content": response()}}
    monkeypatch.setattr(assistant, "_http", fake_http)
    result = assistant.recommend([first, second], "classification")
    assert result["status"] == "partial_success"
    assert len(result["recommendations"]) == 1
