"""Deterministic, train-scoped advice for the existing web pipeline configuration."""

import hashlib
import json
import math
import re

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import encoding_assistant
from pipeline_dependencies import DependencyReport, build as build_dependencies
from pipeline_explainer import build as explain
from web_contracts import WebOptions


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Recommendation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    operation_ids: list[str]
    kind: str
    title: str
    problem: str
    evidence: dict[str, str | int | float | bool]
    modification: str
    explanation: str
    benefits: str
    risks: str
    confidence: str
    tasks: list[str]
    option: str
    proposed_value: str | list[str]
    column: str | None = None

    @field_validator("evidence")
    @classmethod
    def bounded_evidence(cls, evidence):
        if not evidence or len(evidence) > 8 or any(isinstance(value, float) and not math.isfinite(value)
                                                   for value in evidence.values()):
            raise ValueError("Evidence must be present, bounded and finite")
        return evidence


class AdvisorReport(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: str
    dataset_fingerprint: str
    configuration_fingerprint: str
    recommendations: list[Recommendation]
    execution_order: DependencyReport
    interpretation: dict

    @model_validator(mode="after")
    def unique_ids(self):
        ids = [item.id for item in self.recommendations]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate recommendation IDs")
        return self


def build(options, choices, columns, target, task, fingerprint, analysis):
    """Use engine metadata and its operation order; only propose WebOptions edits."""
    options = WebOptions.model_validate(options).model_dump()
    recipe = explain(options, choices, columns, target, task, fingerprint)
    operations = recipe["operations"]
    execution_order = build_dependencies(options, choices, target, task, operations)
    operation_ids = {step: [op["id"] for op in operations if op["step"] == step]
                     for step in ("scaling", "outliers", "selection", "missing")}
    result = []

    def add(code, step, kind, title, problem, evidence, value, explanation, benefits, risks, confidence, tasks, option):
        if option not in WebOptions.model_fields:
            raise ValueError("Unknown engine option")
        related = operation_ids[step] or [f"export:{'numeric_scaling' if step == 'scaling' else step}"]
        result.append(Recommendation(id=code, operation_ids=related, kind=kind,
            title=title, problem=problem, evidence=evidence, modification=f"{option} → {value}",
            explanation=explanation, benefits=benefits, risks=risks, confidence=confidence,
            tasks=tasks, option=option, proposed_value=value))

    family = options["model_family"]
    scaler = options["scaler_type"]
    if family in {"decision_tree", "random_forest", "gradient_boosting", "xgboost", "lightgbm"} and scaler != "none":
        add("tree_scaling", "scaling", "heuristic", "Échelle probablement superflue",
            "La famille d'arbres choisie est généralement insensible aux transformations monotones d'échelle.",
            {"model_family": family, "scaler_type": scaler}, "none",
            "Le moteur pourra conserver les valeurs numériques dans leur échelle d'origine.",
            "Pipeline plus simple.", "Une autre famille de modèle pourrait nécessiter une échelle.",
            "medium", ["classification", "regression"], "scaler_type")
    if family in {"knn", "svm", "neural_network"} and scaler == "none" and any(
            str(row.get("type", "")).startswith("NUMERIC") for row in analysis.columns if row.get("colonne") != target):
        add("distance_scaling", "scaling", "heuristic", "Envisager une mise à l'échelle",
            "Le modèle choisi dépend des distances ou de l'optimisation numérique.",
            {"model_family": family, "scaler_type": scaler}, "standard",
            "La mise à l'échelle réduit la domination des variables de grande amplitude.",
            "Comparaison des variables plus équilibrée.", "Les valeurs extrêmes peuvent influencer l'échelle standard.",
            "medium", ["classification", "regression"], "scaler_type")
    if options["outlier_method"] != "none" and family in {"decision_tree", "random_forest", "gradient_boosting"}:
        add("tree_outliers", "outliers", "heuristic", "Réexaminer le traitement des extrêmes",
            "Un traitement global des extrêmes est configuré pour une famille d'arbres.",
            {"model_family": family, "outlier_method": options["outlier_method"]}, "none",
            "Les arbres gèrent souvent les valeurs extrêmes sans bornage global.",
            "Préservation des valeurs d'origine.", "Des valeurs erronées peuvent rester présentes.",
            "low", ["classification", "regression"], "outlier_method")
    numeric_with_missing = [row for row in analysis.columns if row.get("colonne") != target
                            and str(row.get("type", "")).startswith("NUMERIC")
                            and isinstance(row.get("manquants_pct"), (int, float))
                            and row["manquants_pct"] > 0]
    outlier_affected = [row for row in numeric_with_missing if isinstance(row.get("outliers_pct"), (int, float))
                        and row["outliers_pct"] > 5]
    if options["imputation_strategy"] == "mean" and outlier_affected:
        add("robust_imputation", "missing", "heuristic", "Imputation robuste à examiner",
            "Des variables numériques avec des manquants présentent aussi des valeurs extrêmes selon l'analyse du moteur.",
            {"affected_features": len(outlier_affected),
             "max_outliers_pct": float(round(max(row["outliers_pct"] for row in outlier_affected), 3))},
            "median", "La médiane est moins sensible aux extrêmes que la moyenne.",
            "Valeurs imputées potentiellement plus robustes.",
            "La médiane peut moins bien représenter une distribution régulière.",
            "medium", ["classification", "regression", "auto"], "imputation_strategy")
    if task == "classification" and options["selection_method"] == "chi2" and scaler == "standard":
        add("chi2_nonnegative", "selection", "heuristic", "Vérifier la non négativité avant Chi-Square",
            "La sélection Chi-Square est configurée avec une mise à l'échelle standard.",
            {"selection_method": "chi2", "scaler_type": scaler}, "minmax",
            "MinMax garde les variables numériques transformées dans un domaine non négatif.",
            "Compatibilité probable avec Chi-Square.",
            "Les valeurs extrêmes peuvent comprimer la plage utile ; d'autres étapes peuvent aussi produire des valeurs négatives.",
            "medium", ["classification"], "scaler_type")
    included = set(options.get("selection_include") or [])
    excluded = options.get("selection_exclude") or []
    overlap = included.intersection(excluded)
    if overlap and included.union(excluded) <= (set(columns) - {target}):
        add("selection_overlap", "selection", "confirmed", "Sélection contradictoire",
            "Des variables sont à la fois incluses et exclues par la configuration.",
            {"overlap_count": len(overlap)}, [name for name in excluded if name not in overlap],
            "La proposition conserve les inclusions explicites et retire leur exclusion contradictoire.",
            "Une règle de sélection cohérente.", "Les variables ne seront plus exclues par cette liste.",
            "high", ["classification", "regression", "auto"], "selection_exclude")
    for index, row in enumerate(analysis.columns):
        name = row.get("colonne")
        if name == target or name not in columns:
            continue
        choice = choices.get(name, "recommended")
        category = str(row.get("type", ""))
        missing_pct = row.get("manquants_pct")
        unique = row.get("uniques")
        if choice == "none" and isinstance(missing_pct, (int, float)) and missing_pct > 0:
            code, title, problem = "missing_bypass", "Imputation contournée", "Cette variable a des manquants et son choix explicite conserve les valeurs brutes."
            evidence = {"missing_pct": float(round(missing_pct, 3)), "choice": "none"}
            step = "type"
        elif choice == "none" and (category.startswith("CATEGORICAL") or category == "ID_LIKE"):
            code, title, problem = "raw_feature", "Traitement de variable contourné", "Le choix brut contourne le traitement conseillé par le moteur pour ce type de variable."
            evidence = {"engine_type": category, "choice": "none"}
            step = "type"
        elif choice == "encoding:ONEHOT" and category.startswith("CATEGORICAL") and isinstance(unique, int) and unique > options["cardinality_threshold"]:
            code, title, problem = "high_cardinality_onehot", "Dimensionnalité de l'encodage à revoir", "Un encodage OneHot explicite est choisi pour une variable dont la cardinalité dépasse le seuil du moteur."
            evidence = {"unique_count": unique, "cardinality_threshold": options["cardinality_threshold"]}
            step = "encoding"
        else:
            continue
        related = [op["id"] for op in operations if op["step"] == step and name in op["columns"]]
        if not related:
            continue
        result.append(Recommendation(id=f"{code}:feature_{index}", operation_ids=related,
            kind="heuristic", title=title, problem=problem, evidence=evidence,
            modification="Revenir à la recommandation du moteur pour cette variable.",
            explanation="La proposition réutilise le choix recommandé par l'analyse du train.",
            benefits="Le traitement adapté au type détecté redevient disponible.",
            risks="Le comportement exact reste conditionnel à l'ajustement du moteur.",
            confidence="medium", tasks=["classification", "regression", "auto"],
            option="choices", proposed_value="recommended", column=name))
    # The actual analysis is deliberately consulted for coverage, never for invented statistics.
    known = {row["colonne"] for row in analysis.columns}
    if known - set(columns):
        raise ValueError("Engine analysis and training columns differ")
    report = {"status": "completed", "dataset_fingerprint": fingerprint,
              "configuration_fingerprint": _digest([options, choices, target, task]),
              "recommendations": [item.model_dump() for item in result],
              "execution_order": execution_order,
              "interpretation": {"status": "disabled", "model": encoding_assistant.MODEL,
                                 "message": "Interprétation locale non demandée.", "items": []}}
    validate_report(report, recipe)
    return report


def validate_report(report, recipe):
    parsed = AdvisorReport.model_validate(report)
    known = {op["id"] for op in recipe["operations"]}
    known.update(node.id for path in parsed.execution_order.paths for node in path.nodes)
    for item in parsed.recommendations:
        if not item.operation_ids or not set(item.operation_ids) <= known:
            raise ValueError("Unknown or missing operation IDs")
        if item.kind not in {"confirmed", "heuristic"} or item.confidence not in {"high", "medium", "low"}:
            raise ValueError("Invalid recommendation category")
        if item.option != "choices" and item.option not in WebOptions.model_fields:
            raise ValueError("Unknown option")
        if item.option == "choices" and item.column is None:
            raise ValueError("Missing feature for choice recommendation")
    return parsed


def preview(report, recommendation_id, options, choices, columns, target, task):
    options = WebOptions.model_validate(options).model_dump()
    if report["configuration_fingerprint"] != _digest([options, choices, target, task]):
        raise ValueError("Configuration changed; refresh advice")
    item = next((rec for rec in report["recommendations"] if rec["id"] == recommendation_id), None)
    if item is None:
        raise ValueError("Unknown recommendation ID")
    proposed = ({**options, item["option"]: item["proposed_value"]}
                if item["option"] != "choices" else options)
    proposed = WebOptions.model_validate(proposed).model_dump()
    proposed_choices = {**choices, item["column"]: item["proposed_value"]} if item["option"] == "choices" else choices
    if item.get("proposed_choices"):
        proposed_choices = {**proposed_choices, **item["proposed_choices"]}
    current_ops = explain(options, choices, columns, target, task, report["dataset_fingerprint"])["operations"]
    proposed_ops = explain(proposed, proposed_choices, columns, target, task, report["dataset_fingerprint"])["operations"]
    key = lambda op: (op["step"], op["action"], tuple(op["columns"]), json.dumps(op["parameters"], sort_keys=True))
    old, new = {key(op) for op in current_ops}, {key(op) for op in proposed_ops}
    changes = ({f"choices.{item['column']}": {"from": choices.get(item["column"], "recommended"),
                                              "to": item["proposed_value"]}} if item["option"] == "choices" else
               {item["option"]: {"from": options[item["option"]], "to": proposed[item["option"]]}})
    changes.update({f"choices.{name}": {"from": choices.get(name, "recommended"), "to": value}
                    for name, value in item.get("proposed_choices", {}).items()})
    return {"recommendation_id": recommendation_id,
            "configuration_fingerprint": report["configuration_fingerprint"],
            "current": {"options": options, "choices": choices},
            "proposed": {"options": proposed, "choices": proposed_choices},
            "operations_added": [op for op in proposed_ops if key(op) in new - old],
            "operations_removed": [op for op in current_ops if key(op) in old - new],
            "parameters_changed": changes,
            "order_before": [f"{op['step']}:{op['action']}" for op in current_ops],
            "order_after": [f"{op['step']}:{op['action']}" for op in proposed_ops],
            "expected_consequences": {"benefits": item["benefits"], "risks": item["risks"]}}


def safe_prompt(report):
    public = [{"id": item["id"], "kind": item["kind"], "operation_ids": item["operation_ids"],
               "option": item["option"],
               "proposed_value": item["proposed_value"] if isinstance(item["proposed_value"], str) else "redacted"}
              for item in report["recommendations"]]
    return ("For each listed recommendation, return exactly one JSON item in the same order with "
            "recommendation_id, explanation, and limitation. Copy recommendation_id exactly. "
            "Explain only the listed deterministic option change and its uncertainty. "
            "Do not invent numeric claims, operations, evidence, feature names, or dataset details. "
            "Do not omit any item or add another item. Recommendations: " + json.dumps(public))


def interpret(report):
    report = {**report}
    connection = encoding_assistant.check_connection()
    if connection["status"] != "available":
        report["interpretation"] = {"status": "unavailable", "model": encoding_assistant.MODEL,
                                    "message": connection["message"], "items": []}
        return report
    ids = [item["id"] for item in report["recommendations"]]
    class Note(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)
        recommendation_id: str
        explanation: str = Field(min_length=1, max_length=500)
        limitation: str = Field(min_length=1, max_length=350)
    class Notes(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)
        items: list[Note]
    try:
        reply = encoding_assistant._http("/api/chat", {"model": encoding_assistant.MODEL,
            "messages": [{"role": "user", "content": safe_prompt(report)}],
            "format": Notes.model_json_schema(), "stream": False, "think": False,
            "options": {"temperature": 0, "num_predict": 1200}}, timeout=120)
        notes = Notes.model_validate_json(reply["message"]["content"])
        if reply.get("model") != encoding_assistant.MODEL or not reply.get("done") or [x.recommendation_id for x in notes.items] != ids:
            raise ValueError("Invalid IDs or model")
        for note in notes.items:
            for value in (note.explanation, note.limitation):
                clean = value
                for identifier in ids:
                    clean = clean.replace(identifier, "")
                if re.search(r"\d", clean):
                    raise ValueError("Unsupported numeric claim")
        report["interpretation"] = {"status": "completed", "model": encoding_assistant.MODEL,
                                    "message": "Interprétation locale disponible.", "items": [x.model_dump() for x in notes.items]}
    except (OSError, ValueError, KeyError, TypeError):
        report["interpretation"] = {"status": "invalid", "model": encoding_assistant.MODEL,
                                    "message": "Interprétation invalide ; recommandations déterministes conservées.", "items": []}
    return report
