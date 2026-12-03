"""Advisory explanation of the configured recipe, before any fit or execution."""

import json
import re

from pydantic import BaseModel, ConfigDict, Field, ValidationError

import encoding_assistant


# Order follows AutoPreprocessor.fit and _fit_post_processing, not the web stages.
ORDER = {"clean_missing_tokens": 0, "clean_variants": 0, "clean_numeric_text": 0,
         "clean_dates": 0, "clean_impossible": 0, "duplicates": 0, "type": 1,
         "nettoyage": 0, "target": 1,
         "outliers": 2, "missing": 3, "distribution": 4, "scaling": 5,
         "encoding": 6, "dates": 7, "text": 8, "feature_engineering": 9,
         "selection": 10}
EFFECT = {"clean_missing_tokens": "Normalise les marqueurs de manque avant le typage.",
          "nettoyage": "Applique le nettoyage automatique configuré.",
          "target": "Prépare la cible lorsque la tâche le demande.",
          "clean_variants": "Harmonise les variantes de texte.",
          "clean_numeric_text": "Convertit les nombres représentés en texte si demandé.",
          "clean_dates": "Reconnaît les dates avant la création de variables.",
          "clean_impossible": "Traite les valeurs hors bornes selon le choix explicite.",
          "duplicates": "Conserve ou retire les doublons exacts.",
          "type": "Détermine si la variable est conservée et son type de traitement.",
          "outliers": "Borne, remplace ou conserve les valeurs extrêmes numériques.",
          "missing": "Impute les valeurs manquantes sur le train.",
          "distribution": "Transforme éventuellement la distribution numérique.",
          "scaling": "Met éventuellement les variables numériques à l'échelle.",
          "encoding": "Convertit les catégories en variables numériques.",
          "dates": "Extrait des composantes calendaires.",
          "text": "Vectorise les variables textuelles.",
          "feature_engineering": "Crée une variable après l'encodage et avant la sélection.",
          "selection": "Filtre les sorties après l'ingénierie des variables."}


class AdviceItem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    operation_id: str
    explanation: str = Field(min_length=1, max_length=500)
    limitation: str = Field(min_length=1, max_length=350)


class AdviceSet(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    items: list[AdviceItem] = Field(max_length=12)


def build(options, choices, columns, target, task, fingerprint):
    """Represent explicit recipe values; automatic behavior remains conditional until fit."""
    columns = [name for name in columns if name != target]
    unknown = set(choices) - set(columns)
    if unknown:
        raise ValueError("Choix portant sur une variable absente ou sur la cible.")
    operations = []
    findings = []

    def add(step, action, names, params=None, certainty="configured"):
        operations.append({"id": f"operation_{len(operations)}", "step": step, "action": action,
                           "columns": names, "parameters": params or {}, "certainty": certainty,
                           "effect": EFFECT[step], "position": ORDER[step]})

    for name in columns:
        choice = choices.get(name, "recommended")
        if choice == "none":
            add("type", "PASSTHROUGH", [name])
        elif isinstance(choice, str) and choice not in ("recommended", "none"):
            step, sep, action = choice.partition(":")
            add(step if sep and step in ORDER else "type", action if sep else choice, [name])
        elif isinstance(choice, dict):
            for step, value in choice.items():
                if step not in ORDER:
                    raise ValueError("Étape de traitement inconnue.")
                add(step, value["action"], [name], {"parameter_supplied": bool(value.get("parameters"))})
        else:
            add("type", "AUTO", [name], certainty="fit_dependent")
    if options["outlier_method"] != "none":
        add("outliers", options["outlier_method"].upper(), [], certainty="fit_dependent")
    add("missing", options["imputation_strategy"].upper(), [], certainty="fit_dependent")
    if options["scaler_type"] != "none":
        add("scaling", options["scaler_type"].upper(), [], certainty="fit_dependent")
    for operation in options["feature_engineering"]["operations"]:
        add("feature_engineering", operation["kind"], operation["inputs"],
            {"output": operation["output"], "operation_id": operation["id"]})
    add("selection", options["selection_method"], options.get("selection_include") or [],
        {"count": options.get("selection_count"), "percentile": options["selection_percentile"]},
        certainty="fit_dependent")
    if task != "classification" and options["imbalance_method"] != "none":
        findings.append({"kind": "confirmed", "code": "imbalance_task", "message": "Le rééquilibrage nécessite une classification."})
    if set(options.get("selection_include") or []) & set(options.get("selection_exclude") or []):
        findings.append({"kind": "confirmed", "code": "selection_overlap", "message": "Une variable est incluse et exclue de la sélection."})
    for key in ("selection_include", "selection_exclude", "keep_columns"):
        if set(options.get(key) or []) - set(columns):
            findings.append({"kind": "confirmed", "code": "unknown_" + key,
                             "message": "La configuration référence une variable source absente."})
    if options["selection_method"] in {"chi2", "anova", "mutual_info", "kbest", "rfe", "rfecv", "forward", "backward", "l1", "elastic_net"} and not target:
        findings.append({"kind": "confirmed", "code": "target_required", "message": "La méthode de sélection nécessite une cible."})
    outputs = [op["parameters"].get("output") for op in operations if op["step"] == "feature_engineering"]
    if target in outputs:
        findings.append({"kind": "confirmed", "code": "target_output", "message": "Une sortie créée porte le nom de la cible."})
    if len(outputs) != len(set(outputs)):
        findings.append({"kind": "confirmed", "code": "duplicate_output", "message": "Deux opérations créent le même nom de sortie."})
    if any(op["action"] in {"TARGET_ENCODE", "LOO_ENCODE"} for op in operations) and not target:
        findings.append({"kind": "confirmed", "code": "encoding_target", "message": "L'encodage supervisé nécessite une cible."})
    if any(op["action"] in {"TARGET_ENCODE", "LOO_ENCODE"} for op in operations):
        findings.append({"kind": "contextual", "code": "encoding_leakage", "message": "Vérifier la validation hors pli de l'encodage supervisé."})
    operations.sort(key=lambda op: (op["position"], op["id"]))
    return {"status": "completed", "dataset_fingerprint": fingerprint, "task": task,
            "operations": operations, "findings": findings,
            "interpretation": {"status": "disabled", "model": encoding_assistant.MODEL,
                               "message": "Interprétation locale non demandée.", "items": []}}


def safe_prompt(report):
    """Send only operation IDs, fixed actions/stages and deterministic finding codes."""
    public = {"operations": [{"id": op["id"], "step": op["step"], "action": op["action"],
                               "certainty": op["certainty"]} for op in report["operations"][:12]],
              "findings": [item["code"] for item in report["findings"]]}
    return ("Explain only these configured or fit-dependent operations. Do not invent values, "
            "numeric facts, active transformations, or findings. Refer to exact operation IDs. "
            "Return schema-compliant JSON: " + json.dumps(public, ensure_ascii=False))


def validate_advice(raw, ids):
    parsed = AdviceSet.model_validate_json(raw)
    if [item.operation_id for item in parsed.items] != ids:
        raise ValueError("Identifiants d'opération inconnus, absents ou réordonnés.")
    for item in parsed.items:
        for value in (item.explanation, item.limitation):
            grounded = value
            for identifier in ids:
                grounded = grounded.replace(identifier, "")
            if re.search(r"\d", grounded):
                raise ValueError("Affirmation numérique non fondée.")
    return parsed


def interpret(report):
    report = {**report}
    connection = encoding_assistant.check_connection()
    if connection["status"] != "available":
        report["interpretation"] = {"status": "unavailable", "model": encoding_assistant.MODEL,
                                    "message": connection["message"], "items": []}
        return report
    ids = [op["id"] for op in report["operations"][:12]]
    try:
        reply = encoding_assistant._http("/api/chat", {"model": encoding_assistant.MODEL,
            "messages": [{"role": "user", "content": safe_prompt(report)}],
            "format": AdviceSet.model_json_schema(), "stream": False, "think": False,
            "options": {"temperature": 0, "num_predict": 1600}}, timeout=120)
        if reply.get("model") != encoding_assistant.MODEL or not reply.get("done"):
            raise ValueError("Réponse incomplète ou modèle inattendu.")
        parsed = validate_advice(reply["message"]["content"], ids)
        report["interpretation"] = {"status": "completed", "model": encoding_assistant.MODEL,
                                    "message": "Interprétation locale disponible.", "items": parsed.model_dump()["items"]}
    except OSError:
        report["interpretation"] = {"status": "unavailable", "model": encoding_assistant.MODEL,
                                    "message": "Ollama local ne répond pas ; le plan déterministe reste disponible.", "items": []}
    except (ValueError, KeyError, TypeError, ValidationError):
        report["interpretation"] = {"status": "invalid", "model": encoding_assistant.MODEL,
                                    "message": "Interprétation invalide ou indisponible ; le plan déterministe reste disponible.", "items": []}
    return report
