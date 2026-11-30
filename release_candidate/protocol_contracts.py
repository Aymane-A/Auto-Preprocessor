"""Versioned, backend-owned contracts for AutoPrépa data and evaluation protocols."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, is_dataclass
from datetime import date, datetime, time
from decimal import Decimal
from hashlib import sha256
import json
import math
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split


RECIPE_VERSION = 2
PROTOCOL_VERSION = 1
ARTIFACT_VERSION = 3
FIT_SCOPES = frozenset({"train", "inner_train", "outer_train", "final_development", "preview"})


def _plain(value: Any) -> Any:
    """Convert supported configuration values to strict, reproducible JSON values."""
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, dict):
        if any(not isinstance(k, str) for k in value):
            raise ValueError("Configuration keys must be strings.")
        return {k: _plain(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError(f"Unsupported configuration value: {type(value).__name__}.")


def canonical_json(value: Any) -> str:
    return json.dumps(_plain(value), sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))


def configuration_fingerprint(recipe: dict, *, protocol: dict | None = None,
                              model: dict | None = None) -> str:
    validate_recipe(recipe)
    computational = {**recipe, "preprocessing": {k: v for k, v in recipe["preprocessing"].items()
                                               if k != "verbose"}}
    return sha256(canonical_json({"recipe": computational, "protocol": protocol, "model": model}).encode()).hexdigest()


def effective_recipe(config: Any, *, feature_engineering: dict | None = None) -> dict:
    """Snapshot the actual PreprocessConfig, including selection and column overrides."""
    from auto_preprocessor import PreprocessConfig, _override_as_choices
    if not isinstance(config, PreprocessConfig):
        raise TypeError("Expected PreprocessConfig.")
    state = asdict(config)
    state["column_overrides"] = {name: _override_as_choices(choice)
                                 for name, choice in config.column_overrides.items()}
    from feature_engineering import validate_fe_config
    fe = validate_fe_config(feature_engineering if feature_engineering is not None else config.feature_engineering)
    state["feature_engineering"] = _plain(fe)
    recipe = {"schema_version": RECIPE_VERSION, "preprocessing": _plain(state),
              "feature_engineering": _plain(fe)}
    validate_recipe(recipe)
    return recipe


def validate_recipe(recipe: dict) -> dict:
    from auto_preprocessor import PreprocessConfig
    if not isinstance(recipe, dict) or set(recipe) != {"schema_version", "preprocessing", "feature_engineering"}:
        raise ValueError("Recipe requires schema_version, preprocessing, feature_engineering.")
    version = recipe["schema_version"]
    if type(version) is not int or version not in {1, RECIPE_VERSION}:
        raise ValueError(f"Unsupported recipe schema version: {recipe['schema_version']!r}.")
    raw = recipe["preprocessing"]
    required = {field.name for field in fields(PreprocessConfig)} - ({"feature_engineering"} if version == 1 else set())
    if not isinstance(raw, dict) or set(raw) != required:
        raise ValueError("Recipe preprocessing fields do not match PreprocessConfig.")
    fe = recipe["feature_engineering"]
    if version == 1:
        if fe != {"operations": []}:
            raise ValueError("Recipe version 1 supports only an empty Feature Engineering operation list.")
    else:
        from feature_engineering import validate_fe_config
        if raw["feature_engineering"] != fe:
            raise ValueError("Feature Engineering recipe and preprocessing configuration differ.")
        validate_fe_config(fe)
    if not isinstance(raw["column_overrides"], dict):
        raise ValueError("column_overrides must be an object.")
    enums = {
        "scaler_type": {"standard", "robust", "minmax", "none"},
        "outlier_method": {"winsorize", "iqr", "none"},
        "imputation_strategy": {"median", "mean"},
        "noise_guard": {"off", "warn", "drop"},
        "selection_method": {"auto", "variance", "correlation", "kbest", "chi2", "anova",
                             "mutual_info", "percentile", "rfe", "rfecv", "forward", "backward",
                             "l1", "elastic_net", "select_from_model", "random_forest"},
    }
    for name, allowed in enums.items():
        if not isinstance(raw[name], str) or raw[name] not in allowed:
            raise ValueError(f"Unsupported preprocessing value for {name}: {raw[name]!r}.")
    if type(raw["random_state"]) is not int or not 0 <= raw["random_state"] <= 2**32 - 1:
        raise ValueError("random_state must be a nonnegative 32-bit integer.")
    if raw["selection_count"] is not None and (type(raw["selection_count"]) is not int or raw["selection_count"] < 1):
        raise ValueError("selection_count must be positive or null.")
    if type(raw["selection_folds"]) is not int or not 2 <= raw["selection_folds"] <= 5:
        raise ValueError("selection_folds must be between 2 and 5.")
    if any(not isinstance(name, str) or not name or not isinstance(choice, dict)
           for name, choice in raw["column_overrides"].items()):
        raise ValueError("Column overrides need nonempty names and step objects.")
    canonical_json(recipe)
    # Validation of public web options remains in WebOptions; the core config is
    # checked against the actual dataclass fields and its existing constructor.
    PreprocessConfig(**raw)
    return recipe


def serialize_recipe(recipe: dict) -> str:
    return canonical_json(validate_recipe(recipe))


def deserialize_recipe(payload: str) -> dict:
    try:
        value = json.loads(payload)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Malformed recipe JSON.") from exc
    return validate_recipe(value)


def _cell(value: Any) -> list:
    if value is None or value is pd.NA or value is pd.NaT:
        return ["missing"]
    if isinstance(value, np.generic):
        return _cell(value.item())
    if isinstance(value, (float, np.floating)):
        if math.isnan(float(value)):
            return ["missing"]
        return ["float", float(value).hex()]
    if isinstance(value, (bool, np.bool_)):
        return ["bool", bool(value)]
    if isinstance(value, (int, np.integer)):
        return ["int", str(value)]
    if isinstance(value, str):
        return ["str", value]
    if isinstance(value, (pd.Timestamp, datetime, date, time)):
        return [type(value).__name__, value.isoformat()]
    if isinstance(value, (pd.Timedelta,)):
        return ["timedelta_ns", str(value.value)]
    if isinstance(value, Decimal):
        return ["decimal", str(value)]
    if isinstance(value, bytes):
        return ["bytes_hex", value.hex()]
    raise ValueError(f"Unsupported dataset cell type: {type(value).__name__}.")


def dataset_fingerprint(frame: pd.DataFrame) -> str:
    """Hash ordered columns, dtypes and rows; DataFrame index labels are excluded."""
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique or any(not isinstance(c, str) for c in frame.columns):
        raise ValueError("Dataset needs unique string column names.")
    digest = sha256()
    digest.update(canonical_json({"version": 1, "columns": list(frame.columns),
                                  "dtypes": [str(t) for t in frame.dtypes], "rows": len(frame)}).encode())
    for row in frame.itertuples(index=False, name=None):
        digest.update(json.dumps([_cell(v) for v in row], ensure_ascii=False,
                                 separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


@dataclass(frozen=True)
class RowProvenance:
    source_position: int | None
    synthetic: bool = False
    parent_positions: tuple[int, ...] = ()

    def __post_init__(self):
        if self.synthetic:
            if self.source_position is not None or not self.parent_positions:
                raise ValueError("Synthetic rows need parent positions and no source position.")
        elif self.source_position is None or self.source_position < 0 or self.parent_positions:
            raise ValueError("Original rows need one nonnegative source position.")


def original_rows(frame: pd.DataFrame) -> tuple[RowProvenance, ...]:
    return tuple(RowProvenance(i) for i in range(len(frame)))


@dataclass(frozen=True)
class TransformLineage:
    operation: str
    kind: str
    recipe_version: int
    input_features: tuple[str, ...]
    output_features: tuple[str, ...]
    fit_scope: str
    dataset_fingerprint: str
    configuration_fingerprint: str
    training_positions: tuple[int, ...]
    supervised: bool
    uses_target: bool
    effect: Literal["creates", "removes", "modifies"]

    def __post_init__(self):
        if self.fit_scope not in FIT_SCOPES or self.recipe_version not in {1, RECIPE_VERSION}:
            raise ValueError("Invalid fit scope or recipe version.")
        if not self.operation or not self.kind or not self.training_positions:
            raise ValueError("Fitted lineage needs operation, kind and training rows.")
        if len(set(self.training_positions)) != len(self.training_positions) or min(self.training_positions) < 0:
            raise ValueError("Training row positions must be unique and nonnegative.")
        if self.uses_target and not self.supervised:
            raise ValueError("Target use requires a supervised operation.")
        if self.effect not in {"creates", "removes", "modifies"}:
            raise ValueError("Invalid feature effect.")
        for fingerprint in (self.dataset_fingerprint, self.configuration_fingerprint):
            if len(fingerprint) != 64 or any(c not in "0123456789abcdef" for c in fingerprint):
                raise ValueError("Lineage requires SHA-256 fingerprints.")


def attach_preprocessor_lineage(preprocessor: Any, *, source_fingerprint: str,
                                training_positions: tuple[int, ...], fit_scope: str) -> TransformLineage:
    """Attach one bounded pipeline-level record without making source IDs features."""
    recipe = effective_recipe(preprocessor.config)
    lineage = TransformLineage(
        operation="AutoPreprocessor.fit", kind="preprocessing_and_selection",
        recipe_version=RECIPE_VERSION,
        input_features=tuple(preprocessor.input_columns_),
        output_features=tuple(preprocessor.final_feature_names_),
        fit_scope=fit_scope, dataset_fingerprint=source_fingerprint,
        configuration_fingerprint=configuration_fingerprint(recipe),
        training_positions=tuple(training_positions),
        supervised=bool(preprocessor.target_stats_),
        uses_target=bool(preprocessor.target_stats_), effect="modifies")
    preprocessor.fit_lineage_ = lineage
    return lineage


@dataclass(frozen=True)
class EvaluationProtocol:
    mode: Literal["legacy", "final_holdout"] = "legacy"
    split: Literal["row", "group", "time"] = "row"
    seed: int = 42
    stratify: bool = False
    holdout_fraction: float = 0.1
    group_column: str | None = None
    time_column: str | None = None
    time_gap_rows: int = 0
    version: int = PROTOCOL_VERSION

    def __post_init__(self):
        if self.version != PROTOCOL_VERSION or self.mode not in {"legacy", "final_holdout"}:
            raise ValueError("Unsupported evaluation protocol version or mode.")
        if self.split not in {"row", "group", "time"} or type(self.seed) is not int or not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("Invalid split or seed.")
        if not isinstance(self.holdout_fraction, (float, int)) or not 0 < self.holdout_fraction < 0.5:
            raise ValueError("Holdout fraction must be between 0 and 0.5.")
        if (self.split == "group") != (self.group_column is not None) or (self.split == "time") != (self.time_column is not None):
            raise ValueError("Group/time column must match split mode exactly.")
        if self.group_column and self.time_column:
            raise ValueError("Group and temporal splits cannot be combined.")
        if type(self.stratify) is not bool or (self.stratify and self.split != "row"):
            raise ValueError("Stratification is supported only for row splits.")
        if type(self.time_gap_rows) is not int or self.time_gap_rows < 0 or (self.time_gap_rows and self.split != "time"):
            raise ValueError("A nonnegative temporal gap requires a time split.")


def partition_final_holdout(frame: pd.DataFrame, protocol: EvaluationProtocol,
                            *, target: str | None = None) -> dict:
    """Reserve raw source positions. Does not fit, select, resample or evaluate."""
    if protocol.mode != "final_holdout":
        raise ValueError("Final partition requires final_holdout mode.")
    if not isinstance(frame, pd.DataFrame) or len(frame) < 3:
        raise ValueError("At least three raw rows are required.")
    required = [c for c in (target, protocol.group_column, protocol.time_column) if c]
    if any(c not in frame for c in required) or (target is not None and target in {protocol.group_column, protocol.time_column}):
        raise ValueError("Target and split columns must exist and be distinct.")
    if protocol.stratify and target is None:
        raise ValueError("Stratified holdout requires a target.")
    eligible = np.flatnonzero(frame[target].notna().to_numpy()) if target else np.arange(len(frame))
    if len(eligible) < 3:
        raise ValueError("At least three eligible original rows are required.")
    selected = frame.iloc[eligible]
    embargo = ()
    if protocol.split == "row":
        labels = selected[target] if protocol.stratify else None
        if labels is not None and (labels.value_counts().min() < 2 or
                                   math.ceil(len(eligible) * protocol.holdout_fraction) < labels.nunique()):
            raise ValueError("Class support is insufficient for a stratified final holdout.")
        train, test = train_test_split(eligible, test_size=protocol.holdout_fraction,
                                       random_state=protocol.seed, stratify=labels)
    elif protocol.split == "group":
        groups = selected[protocol.group_column]
        if groups.isna().any() or groups.nunique() < 2:
            raise ValueError("Group holdout needs at least two nonmissing groups.")
        splitter = GroupShuffleSplit(n_splits=1, test_size=protocol.holdout_fraction,
                                     random_state=protocol.seed)
        a, b = next(splitter.split(selected, groups=groups))
        train, test = eligible[a], eligible[b]
        if not set(groups.iloc[a]).isdisjoint(groups.iloc[b]):
            raise RuntimeError("Group leakage across holdout.")
    else:
        times = pd.to_datetime(selected[protocol.time_column], errors="coerce", utc=True, format="mixed")
        if times.isna().any() or times.duplicated().any():
            raise ValueError("Temporal holdout needs valid distinct timestamps.")
        ordered = eligible[np.argsort(times.to_numpy(), kind="stable")]
        cut = len(ordered) - math.ceil(len(ordered) * protocol.holdout_fraction)
        if cut - protocol.time_gap_rows < 2:
            raise ValueError("Temporal gap leaves insufficient development rows.")
        train, test = ordered[:cut - protocol.time_gap_rows], ordered[cut:]
        embargo = tuple(int(i) for i in ordered[cut - protocol.time_gap_rows:cut])
    train, test = tuple(int(i) for i in train), tuple(int(i) for i in test)
    if (not train or not test or len(set(train)) != len(train) or len(set(test)) != len(test)
            or not set(train).isdisjoint(test)
            or set(train) | set(test) | set(embargo) != set(int(i) for i in eligible)
            or set(embargo) & (set(train) | set(test))):
        raise RuntimeError("Invalid final holdout partition.")
    fingerprint_payload = asdict(protocol)
    if not protocol.time_gap_rows:
        fingerprint_payload.pop("time_gap_rows")  # Preserve M1 fingerprints for existing protocols.
    return {"protocol_version": protocol.version,
            "protocol_fingerprint": sha256(canonical_json(fingerprint_payload).encode()).hexdigest(),
            "mode": protocol.mode,
            "split": protocol.split, "seed": protocol.seed,
            "development_positions": train, "final_test_positions": test,
            "embargo_positions": embargo if protocol.split == "time" else (),
            "actual_fraction": len(test) / len(eligible)}
