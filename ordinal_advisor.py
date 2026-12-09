"""Opt-in, train-only semantic ordinal advice for the existing M8.3 workflow."""

import json
import math

from pydantic import BaseModel, ConfigDict, Field, ValidationError

import encoding_assistant
from auto_preprocessor import DEFAULT_NA_VALUES


class OrdinalItem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    column_id: str
    decision: str
    ordered_categories: list[str]
    confidence: float = Field(ge=0, le=1)
    reasoning: str = Field(min_length=1, max_length=400)
    ambiguity: str = Field(max_length=300)


class OrdinalReply(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    items: list[OrdinalItem]


def eligibility(analysis, frame, target, options, choices, selected, max_categories=12, max_label_length=80):
    """Use the existing Engine classification and the same execution training rows."""
    rows = {row["colonne"]: row for row in analysis.columns if not row.get("est_cible")}
    results = []
    for index, name in enumerate(selected):
        if name not in rows or name not in frame or name == target:
            raise ValueError("Colonne explicative inconnue ou cible sélectionnée.")
        row = rows[name]
        reason = None
        kind = str(row.get("type", ""))
        if (options.get("ordinal_orders") or {}).get(name):
            reason = "manual_order"
        elif name in (options.get("keep_columns") or []) or row.get("fuite_suspectee"):
            reason = "protected"
        elif choices.get(name, "recommended") != "recommended":
            reason = "manual_choice"
        elif kind not in {"CATEGORICAL_LOW_CARD", "ORDINAL"} or row.get("action") == "DROP":
            reason = "unsupported_type"
        elif options.get("clean_string_values", True) and isinstance(choices.get(name), dict) and choices[name].get("clean_variants", {}).get("action") == "MERGE":
            reason = "label_normalization"
        labels = []
        if reason is None:
            raw = frame[name].dropna().unique().tolist()
            if len(raw) < 2 or len(raw) > max_categories:
                reason = "category_limit"
            elif any(not isinstance(value, str) or not value or len(value) > max_label_length or
                     value.strip() != value or any(ord(char) < 32 for char in value) or
                     (options.get("clean_string_values", True) and value.casefold() in DEFAULT_NA_VALUES)
                     for value in raw):
                reason = "unsuitable_labels"
            elif len(set(raw)) != len(raw) or sum(len(value) for value in raw) > 1200:
                reason = "request_limit"
            else:
                labels = raw
        results.append({"column_id": f"column_{index}", "column": name, "status": "eligible" if reason is None else "unsupported",
                        "reason": reason, "type": kind, "categories": labels})
    return results


def validate_reply(raw, eligible):
    try:
        parsed = OrdinalReply.model_validate_json(raw)
    except (ValidationError, ValueError, TypeError) as exc:
        raise ValueError("Invalid structured ordinal response") from exc
    known = {item["column_id"]: item for item in eligible}
    ids = [item.column_id for item in parsed.items]
    if len(ids) != len(known) or len(set(ids)) != len(ids) or set(ids) != set(known):
        raise ValueError("Invalid column IDs")
    result = []
    for item in parsed.items:
        labels = known[item.column_id]["categories"]
        if item.decision not in {"ORDINAL", "NOMINAL", "UNCERTAIN"} or not math.isfinite(item.confidence):
            raise ValueError("Invalid decision or confidence")
        if item.decision == "ORDINAL":
            if len(item.ordered_categories) != len(labels) or len(set(item.ordered_categories)) != len(labels) or set(item.ordered_categories) != set(labels):
                raise ValueError("Invalid category mapping")
            if not item.reasoning.strip():
                raise ValueError("Ordinal semantic justification required")
        elif item.ordered_categories or (item.decision == "UNCERTAIN" and not item.ambiguity.strip()):
            raise ValueError("Nonordinal result contains an order or lacks ambiguity")
        result.append(item.model_dump())
    return result


def analyze(metadata, permitted):
    if not permitted:
        return {"status": "privacy_disabled", "model": encoding_assistant.MODEL,
                "message": "Le partage des libellés avec Ollama local est désactivé.", "columns": [], "items": []}
    eligible = [item for item in metadata if item["status"] == "eligible"]
    public_columns = [dict(item) for item in metadata]
    if not eligible:
        return {"status": "completed", "model": encoding_assistant.MODEL, "message": "Aucune colonne éligible.",
                "columns": public_columns, "items": []}
    connection = encoding_assistant.check_connection()
    if connection["status"] != "available":
        return {"status": "unavailable", "model": encoding_assistant.MODEL,
                "message": connection["message"], "columns": public_columns, "items": []}
    prompt_columns = [{"column_id": item["column_id"], "categories": item["categories"]} for item in eligible]
    prompt = ("Classify each categorical feature as ORDINAL, NOMINAL or UNCERTAIN. "
              "Use ORDINAL only when the labels have a defensible semantic order. "
              "Never infer an order from alphabetical sorting or unexplained numeric codes. "
              "For ORDINAL, return every supplied label exactly once in semantic order and justify it. "
              "For NOMINAL and UNCERTAIN, return no ordered categories. State ambiguity for UNCERTAIN. "
              "Return exactly one item per column ID; confidence must be between 0 and 1. JSON only. "
              "Columns: " + json.dumps(prompt_columns, ensure_ascii=False))
    try:
        reply = encoding_assistant._http("/api/chat", {"model": encoding_assistant.MODEL,
            "messages": [{"role": "user", "content": prompt}], "format": OrdinalReply.model_json_schema(),
            "stream": False, "think": False, "options": {"temperature": 0, "num_predict": 1000}}, timeout=180)
        if reply.get("model") != encoding_assistant.MODEL or not reply.get("done"):
            raise ValueError("Incomplete or incorrect model response")
        items = validate_reply(reply["message"]["content"], eligible)
        return {"status": "completed", "model": encoding_assistant.MODEL,
                "message": "Propositions locales à vérifier manuellement.", "columns": public_columns, "items": items}
    except OSError:
        return {"status": "unavailable", "model": encoding_assistant.MODEL,
                "message": "Ollama local n'a pas répondu ; configuration conservée.",
                "columns": public_columns, "items": []}
    except (ValueError, KeyError, TypeError):
        return {"status": "invalid", "model": encoding_assistant.MODEL,
                "message": "Réponse locale indisponible ou invalide ; configuration conservée.",
                "columns": public_columns, "items": []}


def validate_order(metadata, column, order):
    item = next((entry for entry in metadata if entry["column"] == column), None)
    if item is None or item["status"] != "eligible" or len(order) != len(item["categories"]) or len(set(order)) != len(order) or set(order) != set(item["categories"]):
        raise ValueError("L'ordre doit contenir chaque catégorie éligible exactement une fois.")
    return list(order)
