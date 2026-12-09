"""Strict ordinal contract and opt-in privacy behavior."""

import json

import pandas as pd
import pytest

import ordinal_advisor as ordinal


class Analysis:
    columns = [{"colonne": "education", "type": "CATEGORICAL_LOW_CARD", "action": "ENCODE"},
               {"colonne": "country", "type": "CATEGORICAL_LOW_CARD", "action": "ENCODE"},
               {"colonne": "identifier", "type": "DROP_ID", "action": "DROP"},
               {"colonne": "target", "type": "TARGET", "est_cible": True}]


def metadata(**options):
    frame = pd.DataFrame({"education": ["High School", "Bachelor", "Master", "PhD"] * 3,
                          "country": ["France", "Morocco", "Spain", "France"] * 3,
                          "identifier": [f"key{i}" for i in range(12)], "target": [0, 1] * 6})
    return ordinal.eligibility(Analysis(), frame, "target", options, {},
                               ["education", "country", "identifier"])


def reply(decision, order, column_id="column_0", confidence=.8, ambiguity=""):
    return json.dumps({"items": [{"column_id": column_id, "decision": decision,
        "ordered_categories": order, "confidence": confidence,
        "reasoning": "Education levels progress by qualification." if decision == "ORDINAL" else "No reliable rank.",
        "ambiguity": ambiguity}]})


def test_eligibility_limits_and_manual_protection():
    entries = metadata()
    assert [item["status"] for item in entries] == ["eligible", "eligible", "unsupported"]
    assert entries[2]["reason"] == "unsupported_type"
    assert metadata(ordinal_orders={"education": ["High School", "Bachelor"]})[0]["reason"] == "manual_order"
    assert metadata(keep_columns=["education"])[0]["reason"] == "protected"
    high = type("A", (), {"columns": [{"colonne": "education", "type": "CATEGORICAL_HIGH_CARD", "action": "ENCODE"}]})()
    assert ordinal.eligibility(high, pd.DataFrame({"education": ["a", "b"]}), None,
                               {}, {}, ["education"])[0]["reason"] == "unsupported_type"
    assert ordinal.eligibility(Analysis(), pd.DataFrame({"education": ["a", "b"]}), None,
                               {}, {"education": "encoding:ONEHOT"}, ["education"])[0]["reason"] == "manual_choice"
    frame = pd.DataFrame({"education": ["a", "b", "c"], "target": [0, 1, 0]})
    one = type("A", (), {"columns": Analysis.columns[:1]})()
    assert ordinal.eligibility(one, frame, "target", {}, {}, ["education"], 2)[0]["reason"] == "category_limit"
    frame.loc[0, "education"] = "long"
    assert ordinal.eligibility(one, frame, "target", {}, {}, ["education"], 12, 2)[0]["reason"] == "unsuitable_labels"


def test_strict_ordinal_and_nominal_validation():
    eligible = metadata()[:1]
    labels = eligible[0]["categories"]
    assert ordinal.validate_reply(reply("ORDINAL", labels), eligible)[0]["ordered_categories"] == labels
    assert ordinal.validate_reply(reply("NOMINAL", []), eligible)[0]["decision"] == "NOMINAL"
    assert ordinal.validate_reply(reply("UNCERTAIN", [], ambiguity="Context absent."), eligible)[0]["decision"] == "UNCERTAIN"
    invalid = [reply("ORDINAL", labels[:-1]), reply("ORDINAL", labels[:-1] + ["Invented"]),
               reply("ORDINAL", labels[:-1] + [labels[0]]), reply("NOMINAL", labels),
               reply("UNCERTAIN", []), reply("ORDINAL", labels, column_id="wrong"),
               reply("ORDINAL", labels, confidence=1.2), "not json", "",
               json.dumps({"items": [{"column_id": "column_0", "decision": "ORDINAL",
                   "ordered_categories": labels, "confidence": .8, "reasoning": "x", "ambiguity": "",
                   "unexpected": 1}]})]
    for raw in invalid:
        with pytest.raises(ValueError):
            ordinal.validate_reply(raw, eligible)
    with pytest.raises(ValueError):
        ordinal.validate_order(eligible, "education", labels[:-1])


def test_privacy_unavailable_timeout_and_invalid_response(monkeypatch):
    eligible = metadata()[:1]
    monkeypatch.setattr(ordinal.encoding_assistant, "_http", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("called")))
    assert ordinal.analyze(eligible, False)["status"] == "privacy_disabled"
    monkeypatch.setattr(ordinal.encoding_assistant, "check_connection", lambda: {"status": "unavailable", "message": "offline"})
    assert ordinal.analyze(eligible, True)["status"] == "unavailable"
    monkeypatch.setattr(ordinal.encoding_assistant, "check_connection", lambda: {"status": "available"})
    monkeypatch.setattr(ordinal.encoding_assistant, "_http", lambda *args, **kwargs: (_ for _ in ()).throw(TimeoutError()))
    assert ordinal.analyze(eligible, True)["status"] == "unavailable"
    monkeypatch.setattr(ordinal.encoding_assistant, "_http", lambda *args, **kwargs: {
        "model": ordinal.encoding_assistant.MODEL, "done": True, "message": {"content": reply("ORDINAL", ["Invented"] * 4)}})
    assert ordinal.analyze(eligible, True)["status"] == "invalid"
