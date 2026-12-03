"""M8.2 recipe order, deterministic checks, numeric grounding and privacy."""

import json

import pytest

import pipeline_explainer as explainer
from web_contracts import WebOptions


def report(options=None, choices=None, task="classification", target="target"):
    return explainer.build(WebOptions.model_validate(options or {}).model_dump(), choices or {},
                           ["age", "group", "target"], target, task, "f" * 64)


def test_order_and_configured_vs_conditional():
    result = report(choices={"age": {"missing": {"action": "KNN", "parameters": ""},
                                      "scaling": {"action": "ROBUST", "parameters": ""}}})
    assert [op["position"] for op in result["operations"]] == sorted(op["position"] for op in result["operations"])
    assert next(op for op in result["operations"] if op["action"] == "KNN")["certainty"] == "configured"
    assert next(op for op in result["operations"] if op["action"] == "AUTO")["certainty"] == "fit_dependent"
    assert result["interpretation"]["status"] == "disabled"


def test_consistency_and_privacy():
    result = report({"selection_include": ["age"], "selection_exclude": ["age"],
                     "imbalance_method": "smote"}, task="regression")
    assert {f["code"] for f in result["findings"]} >= {"selection_overlap", "imbalance_task"}
    prompt = explainer.safe_prompt(result)
    assert "age" not in prompt and "group" not in prompt and "target" not in prompt
    with pytest.raises(ValueError):
        report(choices={"absent": "none"})


def test_numeric_claims_allow_only_exact_ids():
    ids = ["operation_0"]
    good = json.dumps({"items": [{"operation_id": ids[0], "explanation": "operation_0 demande une revue.",
                                  "limitation": "Contexte métier inconnu."}]})
    assert explainer.validate_advice(good, ids).items[0].operation_id == ids[0]
    for text in ("Feature 0 est actif.", "operation_0 utilise 12 voisins.", "operation_9 est actif."):
        bad = json.dumps({"items": [{"operation_id": ids[0], "explanation": text, "limitation": "Inconnue."}]})
        with pytest.raises(ValueError):
            explainer.validate_advice(bad, ids)
    with pytest.raises(ValueError):
        explainer.validate_advice(good, ["operation_1"])


def test_ollama_unavailable_preserves_report(monkeypatch):
    result = report()
    monkeypatch.setattr(explainer.encoding_assistant, "check_connection", lambda: {"status": "unavailable", "message": "Hors ligne."})
    interpreted = explainer.interpret(result)
    assert interpreted["operations"] == result["operations"]
    assert interpreted["interpretation"]["status"] == "unavailable"


def test_local_model_valid_and_invalid_replies(monkeypatch):
    result = report()
    ids = [op["id"] for op in result["operations"][:12]]
    monkeypatch.setattr(explainer.encoding_assistant, "check_connection", lambda: {"status": "available"})
    def respond(payload):
        assert "age" not in payload["messages"][0]["content"]
        assert "group" not in payload["messages"][0]["content"]
        return {"model": "qwen3.5:9b", "done": True, "message": {"content": json.dumps({"items": [
            {"operation_id": identifier, "explanation": "Vérifier l'effet de " + identifier + ".",
             "limitation": "Le contexte métier manque."} for identifier in ids]})}}
    monkeypatch.setattr(explainer.encoding_assistant, "_http", lambda path, payload, timeout: respond(payload))
    good = explainer.interpret(result)
    assert good["interpretation"]["status"] == "completed"
    assert good["operations"] == result["operations"]
    monkeypatch.setattr(explainer.encoding_assistant, "_http", lambda *args, **kwargs: {
        "model": "qwen3.5:9b", "done": True, "message": {"content": '{"items": []}'}})
    bad = explainer.interpret(result)
    assert bad["interpretation"]["status"] == "invalid"
    assert bad["operations"] == result["operations"]
