"""Best-effort, local-only MLflow logging of completed AutoPrépa results.

This module has no MLflow import until an enabled evaluation is recorded.
Only an explicit manifest of safe scalar metadata leaves the result object.
"""

from __future__ import annotations

import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import re


def _status(value: str, message: str = "", run_id: str | None = None) -> dict:
    return {"status": value, "message": message, "run_id": run_id}


def _local_dir(config: dict) -> Path:
    supplied = config.get("backend_dir")
    if supplied:
        path = Path(supplied)
        if (not path.is_absolute() or supplied.startswith(("\\\\", "//"))
                or "?" in supplied or "#" in supplied):
            raise ValueError("Le dossier MLflow doit être un chemin local absolu.")
    else:
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share")
        path = base / "AutoPrepa" / "mlflow"
    resolved = path.resolve()
    if str(resolved).startswith(("\\\\", "//")):
        raise ValueError("Le suivi MLflow exige un dossier sur un disque local.")
    return resolved


def _label(value: str | None, *, field: str) -> str | None:
    if value is None:
        return None
    if not re.fullmatch(r"[\w .-]{1,80}", value, flags=re.UNICODE) or value.strip() != value:
        raise ValueError(f"{field} MLflow invalide : utilisez 1 à 80 lettres, chiffres, espaces, points ou tirets.")
    return value


def _scalar_metrics(prefix: str, values: dict) -> dict[str, float]:
    metrics = {}
    for key, value in values.items():
        if (re.fullmatch(r"[a-z][a-z0-9_]*", key) and isinstance(value, (int, float))
                and not isinstance(value, bool) and math.isfinite(value)):
            metrics[f"{prefix}.{key}"] = float(value)
    return metrics


def result_manifest(kind: str, result: dict, request: dict) -> tuple[dict, dict, dict, str]:
    """Extract only backend-produced metrics and bounded, non-sensitive metadata."""
    if kind not in {"cv", "nested_cv", "final_holdout"}:
        raise ValueError("Type d'évaluation inconnu.")
    if kind == "final_holdout" and (result.get("status") != "completed"
                                     or result.get("protocol") != "final_holdout_evaluation"):
        raise ValueError("Le résultat final officiel n'est pas terminé.")
    contract = result.get("contract", {})
    dataset_id = result.get("dataset_fingerprint") if kind == "final_holdout" else contract.get("dataset_fingerprint")
    config_id = result.get("configuration_fingerprint") if kind == "final_holdout" else contract.get("configuration_fingerprint")
    if not all(isinstance(item, str) and re.fullmatch(r"[0-9a-f]{64}", item) for item in (dataset_id, config_id)):
        raise ValueError("Empreintes de résultat absentes ou invalides.")
    options = request.get("options", {})
    params = {"dataset_fingerprint": dataset_id, "configuration_fingerprint": config_id,
              "evaluation_kind": kind, "model_family": result.get("family", request.get("family")),
              "task": result.get("task", request.get("task")),
              "random_state": options.get("random_state", 42),
              "selection_method": options.get("selection_method", "auto"),
              "imbalance_method": options.get("imbalance_method", "none"),
              "feature_operation_count": len(options.get("feature_engineering", {}).get("operations", []))}
    for key in ("scaler_type", "outlier_method", "selection_count", "selection_percentile",
                "sparse_output", "imbalance_ratio", "missing_threshold", "correlation_threshold"):
        if key in options:
            params[key] = options[key]
    for package, label in (("scikit-learn", "sklearn_version"), ("pandas", "pandas_version")):
        try:
            params[label] = version(package)
        except PackageNotFoundError:
            pass
    if params["model_family"] == "knn":
        knn = result.get("effective_model_params", {}) if kind == "final_holdout" else result.get("model_params", {})
        if type(knn.get("n_neighbors")) is int and 1 <= knn["n_neighbors"] <= 1000:
            params["model_n_neighbors"] = knn["n_neighbors"]
        if knn.get("metric") in {"euclidean", "manhattan"}:
            params["model_metric"] = knn["metric"]
        if knn.get("weights") in {"uniform", "distance"}:
            params["model_weights"] = knn["weights"]
    if kind == "cv":
        params["folds"] = result["folds"]
        metrics = {f"cv.{item['scaler']}.{metric}": float(item[metric])
                   for item in result["results"] for metric in ("mean", "std")
                   if isinstance(item.get(metric), (int, float)) and math.isfinite(item[metric])}
    elif kind == "nested_cv":
        params.update(outer_folds=request.get("outer_folds"), inner_folds=request.get("inner_folds"),
                      split_mode=result.get("split_mode"),
                      evaluation_row_count=len(result["predicted_row_positions"]) + len(result["unscored_row_positions"]))
        metrics = _scalar_metrics("nested_cv.global", result["global_metrics"])
        for key, summary in result["outer_summary"].items():
            if re.fullmatch(r"[a-z][a-z0-9_]*", key):
                metrics.update(_scalar_metrics(f"nested_cv.outer.{key}", summary))
    else:
        params.update(protocol_fingerprint=result["protocol_fingerprint"],
                      split_mode=result["split"], seed=result["seed"],
                      development_row_count=result["development_row_count"],
                      final_test_row_count=result["final_test_row_count"],
                      outer_folds=result["cv_structure"]["outer_folds"],
                      inner_folds=result["cv_structure"]["inner_folds"])
        metrics = {**_scalar_metrics("development", result["development_cv_metrics"]),
                   **_scalar_metrics("final_holdout", result["final_test_metrics"])}
    # Names and values are restricted to a small schema. No target labels, rows,
    # feature names, predictions, arbitrary model parameters, or environment data.
    params = {key: value for key, value in params.items()
              if value is not None and isinstance(value, (str, int, float, bool))}
    identity = {"kind": kind, "dataset": dataset_id, "configuration": config_id,
                "protocol": params.get("protocol_fingerprint")}
    run_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    summary = {"schema_version": 1, "params": params, "metrics": metrics}
    return params, metrics, summary, run_key


def track_completed(kind: str, result: dict, request: dict, config: dict) -> dict:
    """Record an already completed result. Never raise into evaluation code."""
    if not config.get("enabled", False):
        return _status("disabled")
    try:
        experiment_name = _label(config.get("experiment_name", "AutoPrépa"), field="Expérience")
        run_name = _label(config.get("run_name"), field="Nom du run")
        backend = _local_dir(config)
        params, metrics, summary, run_key = result_manifest(kind, result, request)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        return _status("invalid", str(exc))
    try:
        from mlflow.tracking import MlflowClient
    except ImportError:
        return _status("unavailable", "Installez la dépendance facultative MLflow pour activer le suivi.")
    run_id = None
    client = None
    try:
        backend.mkdir(parents=True, exist_ok=True)
        artifacts = backend / "artifacts"
        artifacts.mkdir(exist_ok=True)
        client = MlflowClient(tracking_uri="sqlite:///" + (backend / "tracking.db").as_posix())
        experiment = client.get_experiment_by_name(experiment_name)
        if experiment and experiment.artifact_location != artifacts.as_uri():
            return _status("invalid", "Cette expérience utilise un emplacement d'artefacts différent du dossier local configuré.")
        experiment_id = (experiment.experiment_id if experiment else
                         client.create_experiment(experiment_name, artifact_location=artifacts.as_uri()))
        existing = client.search_runs([experiment_id],
            filter_string=f"tags.autoprepa_run_key = '{run_key}'", max_results=1)
        if existing and existing[0].info.status == "FINISHED":
            return _status("logged", "Résultat déjà enregistré.", existing[0].info.run_id)
        run = client.create_run(experiment_id, run_name=run_name or kind,
                                tags={"autoprepa_run_key": run_key, "autoprepa_schema_version": "1"})
        run_id = run.info.run_id
        for key, value in params.items():
            client.log_param(run_id, key, value)
        for key, value in metrics.items():
            client.log_metric(run_id, key, value)
        client.log_dict(run_id, summary, "evaluation_summary.json")
        client.set_terminated(run_id, status="FINISHED")
        return _status("logged", "Résultat enregistré dans MLflow.", run_id)
    except Exception:  # noqa: BLE001 - auxiliary storage cannot invalidate evaluation
        if run_id is not None and client is not None:
            try:
                client.set_terminated(run_id, status="FAILED")
            except Exception:  # noqa: BLE001 - report failure even if finalization also fails
                pass
        return _status("failed", "Suivi MLflow impossible ; le résultat AutoPrépa reste disponible.")
