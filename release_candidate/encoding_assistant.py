"""Optional, local encoding advice. The existing preprocessor remains the executor."""

import json
import os
from urllib import request

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from auto_preprocessor import SUPPORTED_ACTIONS


MODEL = "qwen3.5:9b"
BASE_URL = "http://127.0.0.1:11434"
SAFE_METHODS = frozenset({"BINARY_MAP", "ORDINAL", "ONEHOT", "COUNT_ENCODE",
                          "FREQUENCY_ENCODE", "BINARY_ENCODE", "HASH_ENCODE", "TARGET_ENCODE"})
METHOD_INFO = {
    "BINARY_MAP": ("Compact pour deux modalités.", "Le sens des codes demande une vérification.", "Un ordre artificiel peut influencer certains modèles."),
    "ORDINAL": ("Conserve l'ordre métier fourni.", "Exige un ordre explicite ou reconnu.", "Un ordre incorrect fausse les distances."),
    "ONEHOT": ("N'impose aucun ordre aux modalités.", "Augmente le nombre de colonnes.", "Si la cardinalité augmente, la dimension et la mémoire augmentent aussi."),
    "COUNT_ENCODE": ("Une seule colonne de sortie.", "Même effectif, même code.", "Les effectifs appris peuvent dériver."),
    "FREQUENCY_ENCODE": ("Une seule colonne de sortie.", "Même fréquence, même code.", "Les fréquences apprises peuvent dériver."),
    "BINARY_ENCODE": ("Réduit la largeur face au One-Hot.", "Codes sans sens métier.", "Les bits créent des proximités artificielles."),
    "HASH_ENCODE": ("Largeur fixe et catégories inconnues prises en charge.", "Le code n'est pas interprétable.", "Des collisions peuvent mélanger des modalités."),
    "TARGET_ENCODE": ("Compacte une forte cardinalité.", "Cible supervisée et validation hors pli requises.", "Surapprentissage possible pour les modalités rares."),
}


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    feature_id: str
    method: str
    alternatives: list[str] = Field(max_length=3)
    confidence: str
    human_review: bool


class ProposalSet(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    recommendations: list[Proposal]


def model_name():
    """Permit the project's env configuration, but keep M7 restricted to one model."""
    name = os.environ.get("AUTOPREPA_OLLAMA_MODEL", MODEL).strip()
    if name != MODEL:
        raise ValueError(f"M7 utilise uniquement {MODEL}.")
    return name


def _http(path, payload=None, timeout=5):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = request.Request(BASE_URL + path, data=data,
                          headers={"Content-Type": "application/json"} if data else {},
                          method="POST" if data else "GET")
    with request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def check_connection():
    try:
        name = model_name()
    except ValueError as exc:
        return {"status": "invalid", "model": MODEL, "message": str(exc)}
    try:
        tags = _http("/api/tags")
        available = any(item.get("name") == name for item in tags.get("models", []))
        return {"status": "available" if available else "model_unavailable", "model": name,
                "message": "Modèle local disponible." if available else "Modèle local absent ; aucun téléchargement lancé."}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"status": "unavailable", "model": MODEL, "message": f"Ollama local indisponible : {type(exc).__name__}."}


def prepare_metadata(analysis, frame, target, options, selected):
    """Build an allowlisted train-only profile; no names or raw values enter the prompt."""
    if target and target not in frame:
        raise ValueError("Cible absente des données d'entraînement.")
    rows = {row["colonne"]: row for row in analysis.columns if not row.get("est_cible")}
    if not selected or len(selected) > 5 or len(set(selected)) != len(selected):
        raise ValueError("Sélectionnez entre 1 et 5 variables distinctes.")
    result = []
    for index, name in enumerate(selected):
        if name not in rows or name == target or name not in frame:
            raise ValueError("Variable explicative inconnue ou cible sélectionnée.")
        row = rows[name]
        kind = row["type"]
        if kind not in {"BINARY", "ORDINAL", "CATEGORICAL_LOW_CARD", "CATEGORICAL_HIGH_CARD", "DROP_ID"}:
            raise ValueError("Seules les variables catégorielles sont éligibles.")
        counts = frame[name].value_counts(dropna=True)
        observed = int(counts.sum())
        cardinality = int(len(counts))
        rare_cutoff = float(options.get("rare_category_threshold", .01))
        eligible = set(row.get("steps", {}).get("encoding", {}).get("choices", [])) & SAFE_METHODS
        eligible &= set(SUPPORTED_ACTIONS.get("encoding", {}).get("any", [])) | set().union(
            *(set(v) for v in SUPPORTED_ACTIONS.get("encoding", {}).values()))
        if kind != "ORDINAL" or not (options.get("ordinal_orders") or {}).get(name):
            eligible.discard("ORDINAL")
        if kind != "BINARY":
            eligible.discard("BINARY_MAP")
        if not target or not options.get("supervised_encoding", True) or kind != "CATEGORICAL_HIGH_CARD":
            eligible.discard("TARGET_ENCODE")
        if kind == "DROP_ID" or row.get("fuite_suspectee") or row.get("action") == "DROP":
            eligible.clear()
        result.append({"feature_id": f"feature_{index}", "name": name, "type": kind,
                       "task": "unsupervised" if not target else "supervised",
                       "target_available": bool(target),
                       "target_dtype": ("numeric" if pd.api.types.is_numeric_dtype(frame[target]) else "categorical") if target else None,
                       "rows": int(len(frame)), "observed": observed, "cardinality": cardinality,
                       "cardinality_ratio": round(cardinality / max(observed, 1), 4),
                       "missing_pct": round(float(frame[name].isna().mean() * 100), 2),
                       "frequency_counts": [int(x) for x in counts.head(12).tolist()],
                       "rare_category_pct": round(float((counts / max(observed, 1) < rare_cutoff).mean() * 100), 2) if cardinality else 0,
                       "identifier_like": kind == "DROP_ID" or cardinality / max(observed, 1) >= float(options.get("identifier_unique_threshold", .9)),
                       "ordinal_order_confirmed": bool((options.get("ordinal_orders") or {}).get(name)),
                       "current_encoding": row.get("steps", {}).get("encoding", {}).get("action"),
                       "eligible_methods": sorted(eligible)})
    return result


def validate_proposals(raw, metadata):
    try:
        parsed = ProposalSet.model_validate_json(raw)
    except (ValidationError, ValueError) as exc:
        raise ValueError("Réponse structurée du modèle invalide.") from exc
    by_id = {item["feature_id"]: item for item in metadata}
    if len(parsed.recommendations) != len(metadata) or {p.feature_id for p in parsed.recommendations} != set(by_id):
        raise ValueError("Réponse du modèle : variables manquantes, répétées ou inconnues.")
    result = []
    for proposal in parsed.recommendations:
        meta = by_id[proposal.feature_id]
        allowed = set(meta["eligible_methods"])
        if proposal.confidence not in {"low", "medium", "high"}:
            raise ValueError("Confiance invalide.")
        if proposal.method != "REVIEW" and proposal.method not in allowed:
            raise ValueError("Encodeur non pris en charge pour cette variable.")
        if any(alt not in allowed or alt == proposal.method for alt in proposal.alternatives) or len(set(proposal.alternatives)) != len(proposal.alternatives):
            raise ValueError("Alternative non prise en charge.")
        if (not allowed or meta["identifier_like"]) and (proposal.method != "REVIEW" or not proposal.human_review):
            raise ValueError("Variable à examiner manuellement.")
        method = None if proposal.method == "REVIEW" else proposal.method
        advantage, limitation, risk = METHOD_INFO[method] if method else ("", "Choisir manuellement.", "Identifiant ou variable supprimée par le moteur.")
        result.append({"feature": meta["name"], "method": method,
                       "alternatives": proposal.alternatives, "evidence": {
                           key: meta[key] for key in ("type", "rows", "cardinality", "cardinality_ratio",
                                                  "missing_pct", "frequency_counts", "rare_category_pct", "identifier_like")},
                       "advantages": advantage, "limitations": limitation, "risks": risk,
                       "requires_target": method == "TARGET_ENCODE", "requires_cross_validation": method == "TARGET_ENCODE",
                       "confidence": proposal.confidence, "human_review": proposal.human_review or method is None})
    return result


def recommend(metadata, task):
    status = check_connection()
    if status["status"] != "available":
        return {**status, "recommendations": []}
    public = [{key: value for key, value in item.items() if key != "name"} for item in metadata]
    schema = ProposalSet.model_json_schema()
    prompt = ("Recommend one supported encoder per feature. Use REVIEW for identifiers or no eligible method. "
              "Do not invent facts. Return only schema-compliant JSON. All numeric evidence is supplied by the backend. "
              "Confidence is low, medium, or high. Human review is required for uncertainty or target encoding. "
              f"Task: {task}. Metadata: {json.dumps(public, ensure_ascii=False)}")
    try:
        reply = _http("/api/chat", {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                                    "format": schema, "stream": False, "think": False,
                                    "options": {"temperature": 0, "num_predict": 1500}}, timeout=120)
        if reply.get("model") != MODEL or not reply.get("done"):
            raise ValueError("Réponse Ollama incomplète ou modèle incorrect.")
        content = reply["message"]["content"]
        parsed = ProposalSet.model_validate_json(content)
        requested = {item["feature_id"] for item in metadata}
        returned = [item.feature_id for item in parsed.recommendations]
        if not returned or len(set(returned)) != len(returned) or set(returned) - requested:
            raise ValueError("Réponse du modèle : variables inconnues ou répétées.")
        subset = [item for item in metadata if item["feature_id"] in returned]
        recommendations = validate_proposals(content, subset)
        missing = len(metadata) - len(subset)
        return {"status": "partial_success" if missing else "success", "model": MODEL,
                "message": f"{missing} variable(s) sans recommandation validée." if missing else "",
                "recommendations": recommendations}
    except (OSError, ValueError, KeyError, TypeError, ValidationError) as exc:
        return {"status": "error", "model": MODEL, "message": f"Analyse locale impossible : {type(exc).__name__}.", "recommendations": []}
