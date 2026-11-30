"""Paired descriptive selection study on pinned real data; never choose from outer scores.

Each method is a separate prespecified pipeline. All methods receive identical
outer folds. The JSONL output is incremental so interrupted work stays visible.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import tempfile
import threading
import time
import warnings
from collections import Counter
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import psutil

from auto_preprocessor import PreprocessConfig
from feature_selection import METHODS
from nested_cv import nested_cross_validate
from prepare_scientific_data import MANIFEST, SEED, prepared

ROOT = Path(__file__).resolve().parent


def jaccard(sets: list[set[str]]) -> float | None:
    if len(sets) < 2:
        return None
    values = [len(a & b) / len(a | b) if a | b else 1.0
              for a, b in itertools.combinations(sets, 2)]
    return float(np.mean(values))


def feasible_folds(frame, protocol, requested_outer: int, requested_inner: int) -> tuple[int, int]:
    """Use the requested folds only when every nested training partition can support them."""
    if protocol["task"] == "classification":
        counts = frame[protocol["target"]].value_counts()
        # A stratified outer train can lose ceil(n / k) observations per class.
        for outer in range(min(5, requested_outer), 1, -1):
            smallest_train = min(int(n - np.ceil(n / outer)) for n in counts)
            inner = min(5, requested_inner, smallest_train)
            if min(counts) >= outer and inner >= 2:
                return outer, inner
        raise ValueError("insufficient class counts for nested stratification")
    return min(5, requested_outer), min(5, requested_inner)


def evaluate(name: str, method: str, *, outer_cv: int = 5, inner_cv: int = 3,
             repetitions: int = 3, scaler_type: str | None = None) -> dict:
    frame, protocol = prepared(name)
    if method == "chi2" and protocol["task"] != "classification":
        return {"dataset": name, "method": method, "status": "incompatible", "reason": "chi2 classification only"}
    if method == "chi2" and scaler_type == "standard":
        return {"dataset": name, "method": method, "status": "incompatible",
                "reason": "chi2 requires nonnegative features; standard scaling is unsuitable"}
    outer_cv, inner_cv = feasible_folds(frame, protocol, outer_cv, inner_cv)
    config = PreprocessConfig(selection_method=method, selection_count=2,
                              selection_folds=2, selection_percentile=50,
                              outlier_method="none",
                              min_features_for_collinearity=2 if method == "correlation" else 100,
                              correlation_threshold=.8 if method == "correlation" else .95,
                              variance_threshold=.01 if method == "variance" else 0.,
                              scaler_type=scaler_type or ("minmax" if method == "chi2" else "standard"),
                              random_state=SEED, verbose=0)
    process = psutil.Process(os.getpid())
    baseline = process.memory_info().rss
    peak = [baseline]
    stop = threading.Event()

    def sample() -> None:
        while not stop.wait(.01):
            peak[0] = max(peak[0], process.memory_info().rss)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    started = time.perf_counter()
    try:
        runs = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for repeat in range(repetitions):
                seed = SEED + repeat
                result = nested_cross_validate(frame, protocol["target"],
                                               "linear" if protocol["task"] == "regression" else "logistic",
                                               config=replace(config, random_state=seed),
                                               task=protocol["task"], outer_cv=outer_cv, inner_cv=inner_cv)
                runs.append(result)
        folds = runs[0]["outer_folds"]
        positions = [[fold["validation_row_positions"] for fold in run["outer_folds"]] for run in runs]
        names = [fold["selected_features"] for run in runs for fold in run["outer_folds"]]
        # Compare the first fitted outer pipeline before and after persistence.
        pipeline = runs[0]["fitted_outer_pipelines"][0]
        validation = frame.drop(columns=[protocol["target"]]).iloc[positions[0][0]]
        original = pipeline.predict(validation)
        with tempfile.TemporaryDirectory(dir=ROOT / "resultats") as folder:
            path = Path(folder) / "pipeline.joblib"
            joblib.dump(pipeline, path)
            loaded = joblib.load(path)
            restored = loaded.predict(validation)
            order_ok = list(pipeline.steps[0][1].final_feature_names_) == list(loaded.steps[0][1].final_feature_names_)
        if not np.array_equal(original, restored) or not order_ok:
            raise AssertionError("serialisation changed prediction or feature order")
        unknown_ok = None
        if name in {"titanic", "hotel"}:
            altered = validation.copy()
            column = "Sex" if name == "titanic" else "meal"
            altered[column] = "__unseen_audit_category__"
            unknown_ok = list(pipeline.steps[0][1].transform(altered).columns) == names[0]
            if not unknown_ok:
                raise AssertionError("unknown category changed feature order")
        metric = "balanced_accuracy" if protocol["task"] == "classification" else "mae"
        score_runs = [[fold["metrics"][metric] for fold in run["outer_folds"]] for run in runs]
        scores = [value for row in score_runs for value in row]
        frequencies = Counter(feature for support in names for feature in set(support))
        numeric = frame.drop(columns=[protocol["target"]]).select_dtypes(include="number")
        correlations = numeric.corr().abs()
        correlated_pairs = []
        for left_index, left in enumerate(correlations.columns):
            for right in correlations.columns[left_index + 1:]:
                value = correlations.loc[left, right]
                if np.isfinite(value) and value >= .8:
                    left_key = re.sub(r"\W+", "_", left).strip("_")
                    right_key = re.sub(r"\W+", "_", right).strip("_")
                    correlated_pairs.append({"features": [left, right], "absolute_pearson": float(value),
                                             "co_selected_frequency": sum(left_key in support and right_key in support
                                                                          for support in names) / len(names)})
        # Overlapping repeated training sets do not justify an iid t interval.
        return {"dataset": name, "method": method, "status": "completed",
                "source_sha256": MANIFEST[name].get("sha256", MANIFEST[name].get("prepared_sha256")), "rows": len(frame),
                "columns": len(frame.columns), "seeds": [SEED + i for i in range(repetitions)],
                "outer_cv": outer_cv, "inner_cv": inner_cv, "preparation": protocol,
                "selection_config": {"variance_threshold": config.variance_threshold,
                                     "selection_folds": config.selection_folds,
                                     "correlation_threshold": config.correlation_threshold,
                                     "min_features_for_collinearity": config.min_features_for_collinearity,
                                     "scaler_type": config.scaler_type},
                "outer_positions": positions, "outer_summary": {
                    metric: {"mean": float(np.mean(scores)),
                             "std": float(np.std(scores, ddof=1)) if len(scores) > 1 else None,
                             "folds": len(scores)}},
                "fold_metrics": [[fold["metrics"] for fold in run["outer_folds"]] for run in runs],
                "repeat_metric_means": [float(np.mean(row)) for row in score_runs],
                "uncertainty_interval": None,
                "uncertainty_reason": "Repeated folds share observations and training sets; no independent-sample CI is justified.",
                "selected_counts": [len(x) for x in names], "selected_features": names,
                "selection_stability_jaccard": jaccard([set(x) for x in names]),
                "selection_frequency": {key: count / len(names) for key, count in sorted(frequencies.items())},
                "strongly_correlated_input_pairs": correlated_pairs,
                "selected_count_std": float(np.std([len(x) for x in names], ddof=1)) if len(names) > 1 else None,
                "elapsed_seconds": time.perf_counter() - started,
                "peak_rss_mib": peak[0] / 2**20,
                "rss_delta_mib": (peak[0] - baseline) / 2**20,
                "roundtrip_prediction_and_order": True, "unknown_category_order": unknown_ok,
                "warnings": sorted({str(item.message) for item in caught})}
    except Exception as exc:
        return {"dataset": name, "method": method, "status": "failed",
                "exception": type(exc).__name__, "reason": str(exc),
                "elapsed_seconds": time.perf_counter() - started,
                "peak_rss_mib": peak[0] / 2**20}
    finally:
        stop.set()
        monitor.join()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["iris", "titanic", "hotel"],
                        choices=["iris", "titanic", "hotel"])
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--out", type=Path, default=ROOT / "resultats/selection_real.jsonl")
    parser.add_argument("--outer-cv", type=int, default=5)
    parser.add_argument("--inner-cv", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--scaler-type", choices=["standard", "minmax"],
                        help="Prespecify a common scaler for controlled selector comparisons")
    args = parser.parse_args()
    if not 2 <= args.outer_cv <= 5 or not 2 <= args.inner_cv <= 5 or args.repetitions < 1:
        parser.error("folds must be 2..5 and repetitions at least 1")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    reference: dict[str, list[list[int]]] = {}
    with args.out.open("w", encoding="utf-8") as stream:
        for name in args.datasets:
            for method in args.methods:
                row = evaluate(name, method, outer_cv=args.outer_cv,
                               inner_cv=args.inner_cv, repetitions=args.repetitions,
                               scaler_type=args.scaler_type)
                if row["status"] == "completed":
                    if name in reference and row["outer_positions"] != reference[name]:
                        row = {"dataset": name, "method": method, "status": "failed",
                               "reason": "outer folds differ from paired reference"}
                    reference.setdefault(name, row["outer_positions"])
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                print(f"{name} {method}: {row['status']}", flush=True)


if __name__ == "__main__":
    main()
