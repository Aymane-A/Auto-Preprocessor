import copy
import json

import pytest

import pipeline_advisor as advisor
from pipeline_explainer import build as explain
from web_contracts import WebOptions


class Analysis:
    columns = [{"colonne": "signal"}]


def report():
    return advisor.build({"model_family": "random_forest"}, {}, ["signal", "target"],
                         "target", "classification", "f" * 64, Analysis())


def test_grounded_recommendations_and_immutable_preview():
    current = WebOptions.model_validate({"model_family": "random_forest"}).model_dump()
    original = copy.deepcopy(current)
    result = report()
    recipe = explain(current, {}, ["signal", "target"], "target", "classification", "f" * 64)
    advisor.validate_report(result, recipe)
    result["recommendations"][0]["operation_ids"] = ["unknown"]
    with pytest.raises(ValueError):
        advisor.validate_report(result, recipe)
    result = report()
    change = advisor.preview(result, "tree_scaling", current, {}, ["signal", "target"], "target", "classification")
    assert current == original
    assert change["proposed"]["options"]["scaler_type"] == "none"
    with pytest.raises(ValueError):
        advisor.preview(result, "unknown", current, {}, ["signal", "target"], "target", "classification")


def test_privacy_and_invalid_ollama_numeric_claim(monkeypatch):
    result = report()
    prompt = advisor.safe_prompt(result)
    assert "signal" not in prompt and "target" not in prompt and "rows" not in prompt
    monkeypatch.setattr(advisor.encoding_assistant, "check_connection", lambda: {"status": "unavailable", "message": "offline"})
    assert advisor.interpret(result)["interpretation"]["status"] == "unavailable"
    monkeypatch.setattr(advisor.encoding_assistant, "check_connection", lambda: {"status": "available"})
    ids = [item["id"] for item in result["recommendations"]]
    reply = {"items": [{"recommendation_id": item, "explanation": "Gain de 42%.", "limitation": "À vérifier."} for item in ids]}
    monkeypatch.setattr(advisor.encoding_assistant, "_http", lambda *a, **k: {
        "model": advisor.encoding_assistant.MODEL, "done": True, "message": {"content": json.dumps(reply)}})
    invalid = advisor.interpret(result)
    assert invalid["interpretation"]["status"] == "invalid"
    assert invalid["recommendations"] == result["recommendations"]


def test_confirmed_selection_conflict_is_validated_and_private():
    options = WebOptions.model_validate({"selection_include": ["signal"],
                                         "selection_exclude": ["signal"]}).model_dump()
    result = advisor.build(options, {}, ["signal", "target"], "target", "classification", "f" * 64, Analysis())
    item = next(item for item in result["recommendations"] if item["id"] == "selection_overlap")
    assert item["kind"] == "confirmed" and item["evidence"] == {"overlap_count": 1}
    assert "signal" not in advisor.safe_prompt(result)
    change = advisor.preview(result, item["id"], options, {}, ["signal", "target"], "target", "classification")
    assert change["current"]["options"]["selection_exclude"] == ["signal"]
    assert change["proposed"]["options"]["selection_exclude"] == []


def test_feature_choice_recommendation_uses_engine_type_and_preserves_options():
    class MissingAnalysis:
        columns = [{"colonne": "private_feature", "type": "NUMERIC_CONTINUOUS", "manquants_pct": 12.5}]
    options = WebOptions().model_dump()
    choices = {"private_feature": "none"}
    result = advisor.build(options, choices, ["private_feature", "target"], "target",
                           "classification", "f" * 64, MissingAnalysis())
    item = result["recommendations"][0]
    assert item["id"] == "missing_bypass:feature_0"
    assert item["evidence"] == {"missing_pct": 12.5, "choice": "none"}
    assert "private_feature" not in advisor.safe_prompt(result)
    change = advisor.preview(result, item["id"], options, choices,
                             ["private_feature", "target"], "target", "classification")
    assert change["current"]["choices"] == choices
    assert change["proposed"]["choices"] == {"private_feature": "recommended"}
    assert change["proposed"]["options"] == options


def test_missing_scaling_step_uses_dependency_operation_id():
    class NumericAnalysis:
        columns = [{"colonne": "signal", "type": "NUMERIC_CONTINUOUS", "manquants_pct": 0}]
    result = advisor.build({"model_family": "knn", "scaler_type": "none"}, {},
                           ["signal", "target"], "target", "classification", "f" * 64, NumericAnalysis())
    item = next(item for item in result["recommendations"] if item["id"] == "distance_scaling")
    assert item["operation_ids"] == ["export:numeric_scaling"]
