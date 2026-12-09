"""Deterministic, train-scoped dataset findings with optional local interpretation."""

import json
import logging
import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

import encoding_assistant


LOG = logging.getLogger(__name__)
Priority = Literal["high", "medium", "low"]
Basis = Literal["computed", "heuristic"]
ORDER = {"high": 0, "medium": 1, "low": 2}


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(pattern=r"^[a-z_]+:(feature_[0-9]+|dataset)$")
    feature_id: str | None = None
    column: str | None = None  # Display only; excluded from the Ollama prompt.
    category: str
    priority: Priority
    basis: Basis
    title: str
    explanation: str
    evidence: dict[str, int | float]
    scope: Literal["training"] = "training"
    certainty: Literal["measured", "review_required"]
    limitation: str
    suggested_action: str

    @field_validator("evidence")
    @classmethod
    def finite_bounded_evidence(cls, values):
        if len(values) > 8 or any(isinstance(value, bool) or not math.isfinite(value) for value in values.values()):
            raise ValueError("Evidence must contain at most eight finite numeric values")
        return values


class InterpretationItem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    finding_id: str
    explanation: str = Field(min_length=1, max_length=600)
    next_step: str = Field(min_length=1, max_length=400)
    uncertainty: str = Field(min_length=1, max_length=300)



def _validate_prose(item):
    """Allow only this finding's opaque feature reference, never new numbers."""
    feature = re.search(r"feature_(\d+)$", item.finding_id)
    for value in (item.explanation, item.next_step, item.uncertainty):
        grounded = value
        if feature:
            grounded = re.sub(rf"\bfeature[_ ]{feature.group(1)}\b", "", grounded, flags=re.I)
        if re.search(r"\d", grounded):
            raise ValueError("LLM text must not introduce numeric claims")


class InterpretationSet(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    items: list[InterpretationItem] = Field(max_length=5)


class Interpretation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["disabled", "completed", "unavailable", "invalid", "error"]
    model: str = encoding_assistant.MODEL
    message: str
    items: list[InterpretationItem] = Field(default_factory=list)


class DiagnosisSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    rows: int = Field(ge=0)
    columns: int = Field(ge=0)
    finding_count: int = Field(ge=0)
    high_priority_count: int = Field(ge=0)
    omitted_count: int = Field(ge=0)
    scope: Literal["training"]


class DiagnosisProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source: Literal["AutoPrépa statistical engine"]
    scope: Literal["training"]
    training_rows: int = Field(ge=0)
    development_rows: int = Field(ge=0)


class Diagnosis(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["completed"] = "completed"
    dataset_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    summary: DiagnosisSummary
    findings: list[Finding]
    coverage: dict[str, Literal["available", "not_applicable", "unavailable"]]
    provenance: DiagnosisProvenance
    interpretation: Interpretation


def _finding(category, priority, basis, title, explanation, evidence, limitation,
             action, *, feature_id=None, column=None):
    return Finding(id=f"{category}:{feature_id or 'dataset'}", feature_id=feature_id,
                   column=column, category=category, priority=priority, basis=basis,
                   title=title, explanation=explanation, evidence=evidence,
                   certainty="measured" if basis == "computed" else "review_required",
                   limitation=limitation, suggested_action=action)


def build_diagnosis(eda, analysis, fingerprint, *, development_rows):
    """Aggregate existing engine output; never calculate new dataset statistics here."""
    rows, columns = map(int, eda["shape"])
    findings = []
    coverage = {name: "available" for name in ("missingness", "duplicates")}
    profiles = eda.get("features", [])
    by_name = {row["colonne"]: row for row in analysis.columns} if analysis is not None else {}
    for index, feature in enumerate(profiles):
        feature_id = f"feature_{index}"
        column = feature["column"]
        missing = float(feature.get("missing_pct", 0))
        if missing > 0:
            priority = "high" if missing >= 40 else "medium" if missing >= 10 else "low"
            findings.append(_finding("missingness", priority, "computed", "Valeurs manquantes",
                "Une partie des valeurs de cette variable est absente.",
                {"missing_pct": missing, "missing_count": int(feature["missing_count"])},
                "Le mécanisme des valeurs manquantes ne peut pas être déduit de ce taux seul.",
                "Examiner la cause et les options d'imputation sur le train.", feature_id=feature_id, column=column))
        outliers = feature.get("iqr") or {}
        count = outliers.get("count")
        observed = rows - int(feature.get("missing_count", 0))
        if isinstance(count, int) and count > 0 and observed > 0:
            pct = 100 * count / observed
            findings.append(_finding("outliers", "high" if pct >= 30 else "medium" if pct >= 10 else "low",
                "heuristic", "Valeurs atypiques selon l'IQR",
                "Le profil existant signale des valeurs hors des bornes IQR.",
                {"outlier_count": count, "observed_count": observed, "outlier_pct": round(pct, 2)},
                "Une valeur atypique n'est pas nécessairement une erreur.",
                "Vérifier le contexte métier avant de borner ou supprimer.", feature_id=feature_id, column=column))
        row = by_name.get(column, {})
        if feature.get("detected_type") == "ID_LIKE" or row.get("alerte_identifiant"):
            findings.append(_finding("identifier", "medium", "heuristic", "Identifiant potentiel",
                "Le moteur a repéré une variable qui pourrait identifier les lignes.",
                {"unique_count": int(feature.get("unique", 0)), "row_count": rows},
                "Une forte unicité ne prouve pas à elle seule qu'une variable est un identifiant.",
                "Vérifier si cette variable sera disponible et utile en production.", feature_id=feature_id, column=column))
        if row.get("fuite_suspectee"):
            score = row.get("score_fuite")
            findings.append(_finding("leakage", "high", "heuristic", "Fuite de cible possible",
                "Le détecteur existant signale une prédiction exceptionnellement forte à partir de cette variable.",
                {"cv_score": float(score)} if isinstance(score, (int, float)) and math.isfinite(score) else {},
                "Une association élevée ne prouve pas une fuite temporelle ou métier.",
                "Vérifier la disponibilité de la variable au moment de la prédiction.", feature_id=feature_id, column=column))
    duplicate_count = int(eda.get("duplicate_count", 0))
    if duplicate_count and rows:
        pct = 100 * duplicate_count / rows
        findings.append(_finding("duplicates", "high" if pct >= 10 else "medium" if pct >= 2 else "low",
            "computed", "Lignes exactement dupliquées", "Le moteur a compté des lignes identiques.",
            {"duplicate_count": duplicate_count, "duplicate_pct": round(pct, 2)},
            "Des répétitions peuvent être légitimes selon la source des données.",
            "Examiner les doublons avant toute suppression."))
    imbalance = eda.get("imbalance")
    coverage["outliers"] = "available" if any("iqr" in p for p in profiles) else "not_applicable"
    coverage["identifier"] = "available" if profiles else "unavailable"
    coverage["leakage"] = "available" if analysis is not None and eda.get("target_relations") is not None else "not_applicable"
    coverage["target_association"] = "available" if eda.get("target_relations") else "not_applicable"
    coverage["class_imbalance"] = "available" if imbalance else "not_applicable"
    if imbalance and isinstance(imbalance.get("minority_ratio"), (int, float)) and math.isfinite(imbalance["minority_ratio"]):
        ratio = float(imbalance["minority_ratio"])
        if ratio < .2:
            findings.append(_finding("class_imbalance", "high" if ratio < .1 else "medium",
                "computed", "Classes déséquilibrées", "La classe minoritaire représente une faible part de la cible.",
                {"minority_ratio": ratio}, "Le seuil dépend du coût des erreurs de prédiction.",
                "Comparer rappel, F1 et PR-AUC lorsque ces métriques s'appliquent."))
    index_by_column = {feature["column"]: index for index, feature in enumerate(profiles)}
    for relation in eda.get("target_relations", []):
        effect, q = relation.get("effect"), relation.get("q_value")
        if (relation.get("column") not in index_by_column or not isinstance(effect, (int, float))
                or not isinstance(q, (int, float)) or not math.isfinite(effect) or not math.isfinite(q)
                or abs(effect) < .5 or q > .05):
            continue
        index = index_by_column[relation["column"]]
        findings.append(_finding("target_association", "medium", "heuristic",
            "Forte relation avec la cible", "Le test de relation existant indique une association à examiner.",
            {"effect": float(effect), "q_value": float(q), "sample_size": int(relation["sample_size"])},
            "Une association statistique ne prouve pas une fuite ni une relation causale.",
            "Vérifier la disponibilité de la variable au moment de la prédiction.",
            feature_id=f"feature_{index}", column=relation["column"]))
    findings.sort(key=lambda item: (ORDER[item.priority], item.category, item.feature_id or ""))
    omitted_count = max(0, len(findings) - 100)
    findings = findings[:100]
    summary = {"rows": rows, "columns": columns, "finding_count": len(findings),
               "high_priority_count": sum(item.priority == "high" for item in findings),
               "omitted_count": omitted_count,
               "scope": "training"}
    return Diagnosis(dataset_fingerprint=fingerprint, summary=summary, findings=findings,
        coverage=coverage, provenance={"source": "AutoPrépa statistical engine", "scope": "training",
                               "training_rows": rows, "development_rows": int(development_rows)},
        interpretation=Interpretation(status="disabled", message="Interprétation locale non demandée.")).model_dump()


def safe_prompt(report):
    """Only opaque IDs, fixed categories and bounded numeric evidence reach Ollama."""
    selected = report["findings"][:5]
    public = {"summary": {k: report["summary"][k] for k in ("rows", "columns", "finding_count", "high_priority_count")},
              "findings": [{k: finding[k] for k in ("id", "feature_id", "category", "priority", "basis", "evidence")}
                           for finding in selected]}
    return ("Explain only these AutoPrépa findings. Do not recalculate statistics, invent findings or change priorities. "
            "Heuristic risks require verification. Give one item per finding ID in the same order. "
            "In explanation, next_step and uncertainty, do not write any numbers, counts, percentages or scores. "
            "You may refer to the current finding's exact opaque feature ID (for example, feature_0), "
            "but do not mention any other feature ID. Each explanation, next_step and uncertainty "
            "must be a short French phrase of at most eight words. No preamble. "
            "Return only schema-compliant JSON. Data: " + json.dumps(public, ensure_ascii=False, allow_nan=False))


def interpret(report):
    """Reuse M7's fixed local Ollama client; preserve engine results on every failure."""
    report = {**report}
    status = encoding_assistant.check_connection()
    if status["status"] != "available":
        report["interpretation"] = Interpretation(status="unavailable", message=status["message"]).model_dump()
        return report
    ids = [item["id"] for item in report["findings"][:5]]
    if not ids:
        report["interpretation"] = Interpretation(status="completed", message="Aucun constat à interpréter.").model_dump()
        return report
    try:
        reply = encoding_assistant._http("/api/chat", {"model": encoding_assistant.MODEL,
            "messages": [{"role": "user", "content": safe_prompt(report)}],
            "format": InterpretationSet.model_json_schema(), "stream": False, "think": False,
            "options": {"temperature": 0, "num_predict": 650}}, timeout=300)
        if reply.get("model") != encoding_assistant.MODEL or not reply.get("done"):
            raise ValueError("Unexpected model or incomplete response")
        parsed = InterpretationSet.model_validate_json(reply["message"]["content"])
        if [item.finding_id for item in parsed.items] != ids:
            raise ValueError("Missing, repeated, reordered or unknown finding IDs")
        for item in parsed.items:
            _validate_prose(item)
        heuristic_ids = {item["id"] for item in report["findings"][:5] if item["basis"] == "heuristic"}
        certainty = re.compile(r"\b(?:confirmed|proven|definite|guaranteed|confirmé|confirmée|prouvé|prouvée|démontré|démontrée|certain|certaine|garanti|garantie)\b", re.I)
        if any(item.finding_id in heuristic_ids and certainty.search(" ".join((
                item.explanation, item.next_step, item.uncertainty))) for item in parsed.items):
            raise ValueError("LLM treated a heuristic finding as confirmed")
        report["interpretation"] = Interpretation(status="completed", message="Interprétation locale disponible.",
                                                   items=parsed.items).model_dump()
    except TimeoutError:
        LOG.exception("Local diagnosis interpretation timed out")
        report["interpretation"] = Interpretation(status="unavailable", message="Le modèle local a dépassé le délai de réponse. Réessayez.").model_dump()
    except OSError:
        LOG.exception("Local diagnosis interpretation unavailable")
        report["interpretation"] = Interpretation(status="unavailable", message="Ollama local ne répond pas sur 127.0.0.1:11434. Démarrez Ollama puis réessayez.").model_dump()
    except (ValueError, KeyError, TypeError, ValidationError):
        LOG.exception("Local diagnosis interpretation failed")
        report["interpretation"] = Interpretation(status="invalid", message="La réponse du modèle local ne respecte pas le format attendu. Réessayez ; les constats statistiques restent disponibles.").model_dump()
    return report
