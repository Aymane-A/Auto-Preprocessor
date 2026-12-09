"""M8.1 deterministic contract, priority and privacy boundaries."""

import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import dataset_diagnosis as diagnosis


def sample_report():
    eda = {"shape": (100, 3), "features": [
        {"column": "private_customer_name", "missing_pct": 45.0, "missing_count": 45,
         "unique": 99, "detected_type": "ID_LIKE", "iqr": {"count": 8}},
        {"column": "secret_category", "missing_pct": 0.0, "missing_count": 0, "unique": 3},
        {"column": "target", "missing_pct": 0.0, "missing_count": 0, "unique": 2}],
        "duplicate_count": 12, "imbalance": {"minority_ratio": .08},
        "target_relations": [{"column": "secret_category", "effect": .8, "q_value": .01,
                              "sample_size": 100}]}
    analysis = SimpleNamespace(columns=[{"colonne": "private_customer_name",
        "alerte_identifiant": True, "fuite_suspectee": True, "score_fuite": .99}])
    return diagnosis.build_diagnosis(eda, analysis, "f" * 64, development_rows=110)


def test_contract_priority_and_existing_evidence():
    report = sample_report()
    diagnosis.Diagnosis.model_validate(report)
    assert report["summary"] == {"rows": 100, "columns": 3, "finding_count": 7, "omitted_count": 0,
                                  "high_priority_count": 4, "scope": "training"}
    assert [item["priority"] for item in report["findings"]] == ["high"] * 4 + ["medium"] * 3
    assert report["findings"][0]["id"] == "class_imbalance:dataset"
    assert next(item for item in report["findings"] if item["category"] == "leakage")["basis"] == "heuristic"
    assert next(item for item in report["findings"] if item["category"] == "duplicates")["evidence"]["duplicate_count"] == 12
    assert report["provenance"]["training_rows"] == 100
    with pytest.raises(ValidationError):
        diagnosis.Diagnosis.model_validate({**report, "unexpected": True})


def test_empty_and_unavailable_diagnostics():
    report = diagnosis.build_diagnosis({"shape": (0, 0), "features": [],
        "duplicate_count": 0, "imbalance": None, "target_relations": []}, None,
        "f" * 64, development_rows=0)
    assert report["findings"] == []
    assert report["coverage"]["class_imbalance"] == "not_applicable"
    assert report["coverage"]["identifier"] == "unavailable"
    assert report["interpretation"]["status"] == "disabled"


def test_prompt_omits_names_labels_rows_and_examples():
    report = sample_report()
    report["duplicate_examples"] = [{"private_customer_name": "customer_secret_123"}]
    report["findings"][0]["column"] = "private_customer_name"
    prompt = diagnosis.safe_prompt(report)
    for value in ("private_customer_name", "secret_category", "customer_secret_123",
                  "duplicate_examples", '"column":'):
        assert value not in prompt
    assert "feature_0" in prompt
    assert "minority_ratio" in prompt


def test_ollama_unavailable_preserves_engine_findings(monkeypatch):
    report = sample_report()
    monkeypatch.setattr(diagnosis.encoding_assistant, "check_connection", lambda: {
        "status": "unavailable", "message": "Ollama local indisponible."})
    result = diagnosis.interpret(report)
    assert result["findings"] == report["findings"]
    assert result["interpretation"]["status"] == "unavailable"


@pytest.mark.parametrize("reply", ["not json", json.dumps({"items": [{"finding_id": "invented",
    "explanation": "x", "next_step": "x", "uncertainty": "x"}]}), json.dumps({"items": []})])
def test_malformed_unknown_or_incomplete_llm_output_is_rejected(monkeypatch, reply):
    report = sample_report()
    monkeypatch.setattr(diagnosis.encoding_assistant, "check_connection", lambda: {"status": "available"})
    monkeypatch.setattr(diagnosis.encoding_assistant, "_http", lambda *a, **k: {
        "model": diagnosis.encoding_assistant.MODEL, "done": True, "message": {"content": reply}})
    result = diagnosis.interpret(report)
    assert result["interpretation"]["status"] == "invalid"
    assert result["findings"] == report["findings"]


def test_ollama_timeout_is_isolated(monkeypatch):
    report = sample_report()
    monkeypatch.setattr(diagnosis.encoding_assistant, "check_connection", lambda: {"status": "available"})
    monkeypatch.setattr(diagnosis.encoding_assistant, "_http", lambda *a, **k: (_ for _ in ()).throw(TimeoutError()))
    result = diagnosis.interpret(report)
    assert result["interpretation"]["status"] == "unavailable"
    assert result["findings"] == report["findings"]


def test_valid_interpretation_references_exact_engine_ids(monkeypatch):
    report = sample_report()
    ids = [item["id"] for item in report["findings"][:5]]
    monkeypatch.setattr(diagnosis.encoding_assistant, "check_connection", lambda: {"status": "available"})
    def local_ollama(path, payload=None, timeout=5):
        assert path == "/api/chat" and payload["model"] == "qwen3.5:9b"
        assert timeout == 300 and payload["options"]["num_predict"] == 650
        prompt = payload["messages"][0]["content"]
        assert "private_customer_name" not in prompt and "secret_category" not in prompt
        assert "at most eight words" in prompt
        return {"model": "qwen3.5:9b", "done": True, "message": {"content": json.dumps({
            "items": [{"finding_id": item, "explanation": "Examen conseillé.",
                       "next_step": "Vérifier la source.", "uncertainty": "Contexte métier inconnu."} for item in ids]})}}
    monkeypatch.setattr(diagnosis.encoding_assistant, "_http", local_ollama)
    result = diagnosis.interpret(report)
    assert result["interpretation"]["status"] == "completed"
    assert [item["finding_id"] for item in result["interpretation"]["items"]] == ids
    assert result["findings"] == report["findings"]


def test_known_feature_reference_in_prose_is_not_a_numeric_claim(monkeypatch):
    report = sample_report()
    ids = [item["id"] for item in report["findings"][:5]]
    monkeypatch.setattr(diagnosis.encoding_assistant, "check_connection", lambda: {"status": "available"})
    def reply(*_args, **_kwargs):
        return {"model": "qwen3.5:9b", "done": True, "message": {"content": json.dumps({"items": [
            {"finding_id": item, "explanation": ("Feature 0 mérite une vérification." if item.endswith("feature_0") else "Examen conseillé."),
             "next_step": "Vérifier la source.", "uncertainty": "Contexte métier inconnu."} for item in ids]})}}
    monkeypatch.setattr(diagnosis.encoding_assistant, "_http", reply)
    assert diagnosis.interpret(report)["interpretation"]["status"] == "completed"


def test_foreign_feature_reference_and_numeric_claim_still_fail(monkeypatch):
    report = sample_report()
    ids = [item["id"] for item in report["findings"][:5]]
    monkeypatch.setattr(diagnosis.encoding_assistant, "check_connection", lambda: {"status": "available"})
    for prose in ("Feature 7 mérite une vérification.", "Feature 0 a 42 cas."):
        monkeypatch.setattr(diagnosis.encoding_assistant, "_http", lambda *a, **k: {
            "model": "qwen3.5:9b", "done": True, "message": {"content": json.dumps({"items": [
                {"finding_id": item, "explanation": prose if item.endswith("feature_0") else "Examen conseillé.",
                 "next_step": "Vérifier la source.", "uncertainty": "Contexte métier inconnu."} for item in ids]})}})
        assert diagnosis.interpret(report)["interpretation"]["status"] == "invalid"


@pytest.mark.parametrize("claim", ["Confirmed leakage.", "Score 0.999 proves leakage."])
def test_llm_cannot_confirm_heuristics_or_introduce_numeric_claims(monkeypatch, claim):
    report = sample_report()
    ids = [item["id"] for item in report["findings"][:5]]
    monkeypatch.setattr(diagnosis.encoding_assistant, "check_connection", lambda: {"status": "available"})
    monkeypatch.setattr(diagnosis.encoding_assistant, "_http", lambda *a, **k: {
        "model": "qwen3.5:9b", "done": True, "message": {"content": json.dumps({"items": [
            {"finding_id": item, "explanation": claim if item == "leakage:feature_0" else "Review advised.",
             "next_step": "Review source.", "uncertainty": "Context unknown."} for item in ids]})}})
    result = diagnosis.interpret(report)
    assert result["interpretation"]["status"] == "invalid"
    assert result["findings"] == report["findings"]
