"""Fitted, train-only numeric feature engineering on preprocessed columns."""
from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


KINDS = frozenset({"numeric_bin", "arithmetic", "interaction"})


@dataclass
class FeatureEngineeringConfig:
    version: int = 1
    operations: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        if type(self.version) is not int or self.version != 1:
            raise ValueError(f"Unsupported Feature Engineering version: {self.version!r}.")
        if not isinstance(self.operations, list) or len(self.operations) > 64:
            raise ValueError("Feature Engineering permits at most 64 operations.")
        names = set()
        ids = set()
        signatures = set()
        for op in self.operations:
            if not isinstance(op, dict) or set(op) != {"id", "kind", "inputs", "output", "params"}:
                raise ValueError("Each Feature Engineering operation needs id, kind, inputs, output and params.")
            oid, kind, inputs, output, params = (op[key] for key in ("id", "kind", "inputs", "output", "params"))
            if not isinstance(oid, str) or not oid or oid in ids or not isinstance(output, str) or not output or output in names:
                raise ValueError("Feature Engineering IDs and output names must be unique nonempty strings.")
            if output in {"__synthetic__", "row_index", "source_position"}:
                raise ValueError("Feature Engineering output name is reserved for row provenance.")
            if kind == "group_aggregation":
                raise ValueError("Group aggregation is deferred until cross-row provenance and cross-fitting are available.")
            if kind not in KINDS or not isinstance(inputs, list) or any(not isinstance(c, str) or not c for c in inputs):
                raise ValueError(f"Unsupported Feature Engineering kind or inputs: {kind!r}.")
            if not isinstance(params, dict):
                raise ValueError("Feature Engineering params must be an object.")
            if kind == "numeric_bin":
                if len(inputs) != 1 or params.get("strategy") not in {"quantile", "uniform", "fixed"}:
                    raise ValueError("Numeric binning requires one input and quantile, uniform or fixed strategy.")
                if params["strategy"] == "fixed":
                    edges = params.get("edges")
                    if set(params) != {"strategy", "edges"} or not isinstance(edges, list) or not 1 <= len(edges) <= 31 or any(type(v) not in {int, float} or not math.isfinite(v) for v in edges) or edges != sorted(set(edges)):
                        raise ValueError("Fixed bins require 1–31 finite, strictly increasing edges.")
                elif set(params) != {"strategy", "bins"} or type(params.get("bins")) is not int or not 2 <= params["bins"] <= 32:
                    raise ValueError("Learned bins require an integer bin count between 2 and 32.")
            elif kind == "arithmetic":
                if len(inputs) != 2 or params.get("operator") not in {"add", "subtract", "multiply", "divide"} or set(params) != {"operator", "zero"} or params["zero"] not in {"zero", "error"}:
                    raise ValueError("Arithmetic requires two inputs, a supported operator and zero policy.")
            elif kind == "interaction":
                if len(inputs) < 2 or len(inputs) > 16 or len(set(inputs)) != len(inputs) or set(params) != {"operator"} or params["operator"] != "multiply":
                    raise ValueError("Interaction requires 2–16 distinct inputs and multiply operator.")
                signature = tuple(sorted(inputs))
                if signature in signatures:
                    raise ValueError("Duplicate interaction inputs are not allowed.")
                signatures.add(signature)
            ids.add(oid)
            names.add(output)


def validate_fe_config(value: dict | FeatureEngineeringConfig | None) -> dict:
    if value is None:
        value = {"version": 1, "operations": []}
    if isinstance(value, FeatureEngineeringConfig):
        value = {"version": value.version, "operations": value.operations}
    if not isinstance(value, dict) or set(value) != {"version", "operations"}:
        raise ValueError("Feature Engineering requires version and operations.")
    FeatureEngineeringConfig(**value)
    return value


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Append deterministic numeric features to an intermediate DataFrame."""

    def __init__(self, config: dict | FeatureEngineeringConfig | None = None, max_dense_bytes: int = 512 * 1024 * 1024):
        self.config = config
        self.max_dense_bytes = max_dense_bytes

    def fit(self, X: pd.DataFrame, y=None):
        from auto_preprocessor import check_dense_allocation
        recipe = validate_fe_config(self.config)
        if not isinstance(X, pd.DataFrame) or not X.columns.is_unique:
            raise ValueError("Feature Engineering needs a DataFrame with unique columns.")
        check_dense_allocation(len(X), len(recipe["operations"]), np.float64,
                               self.max_dense_bytes, "Feature Engineering")
        available = set(X.columns)
        names = []
        self.edges_ = {}
        for op in recipe["operations"]:
            output, inputs, kind, params = (op[key] for key in ("output", "inputs", "kind", "params"))
            if output in available or any(c not in X for c in inputs):
                raise ValueError(f"Feature Engineering output collision or unknown input: {output!r}, {inputs!r}.")
            if any(not pd.api.types.is_numeric_dtype(X[c]) for c in inputs):
                raise ValueError(f"Feature Engineering requires numeric intermediate columns: {inputs!r}.")
            if kind == "numeric_bin":
                values = pd.to_numeric(X[inputs[0]], errors="raise").to_numpy(dtype=float)
                finite = values[np.isfinite(values)]
                if params["strategy"] == "fixed":
                    edges = params["edges"]
                elif not len(finite):
                    raise ValueError(f"Cannot fit bins without finite training values: {inputs[0]!r}.")
                elif params["strategy"] == "quantile":
                    edges = np.unique(np.quantile(finite, np.linspace(0, 1, params["bins"] + 1)[1:-1])).tolist()
                else:
                    edges = np.linspace(finite.min(), finite.max(), params["bins"] + 1)[1:-1].tolist()
                self.edges_[output] = edges
            available.add(output)
            names.append(output)
        check_dense_allocation(len(X), len(names), np.float64, self.max_dense_bytes, "Feature Engineering")
        self.input_features_ = list(X.columns)
        self.generated_features_ = names
        self.output_features_ = self.input_features_ + names
        self.recipe_ = deepcopy(recipe)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        from auto_preprocessor import check_dense_allocation
        if not hasattr(self, "recipe_"):
            raise ValueError("FeatureEngineer must be fitted before transform.")
        if list(X.columns) != self.input_features_:
            raise ValueError("Feature Engineering intermediate input schema changed.")
        check_dense_allocation(len(X), len(self.generated_features_), np.float64, self.max_dense_bytes, "Feature Engineering")
        out = X.copy(deep=False)
        for op in self.recipe_["operations"]:
            a = X[op["inputs"][0]].to_numpy(dtype=float, na_value=np.nan)
            kind, params = op["kind"], op["params"]
            if kind == "numeric_bin":
                values = np.searchsorted(self.edges_[op["output"]], a, side="right").astype(float)
                values[~np.isfinite(a)] = -1.0
            elif kind == "interaction":
                values = a.copy()
                for col in op["inputs"][1:]:
                    values *= X[col].to_numpy(dtype=float, na_value=np.nan)
            else:
                b = X[op["inputs"][1]].to_numpy(dtype=float, na_value=np.nan)
                operator = params["operator"]
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    if operator == "add": values = a + b
                    elif operator == "subtract": values = a - b
                    elif operator == "multiply": values = a * b
                    else:
                        if params["zero"] == "error" and np.any(b == 0):
                            raise ValueError(f"Division by zero in {op['output']!r}.")
                        values = np.divide(a, b, out=np.zeros_like(a), where=b != 0)
                        values[b == 0] = 0.0
            if not np.isfinite(values).all():
                raise ValueError(f"Feature Engineering produced nonfinite values in {op['output']!r}.")
            out[op["output"]] = values
        return out[self.output_features_]

    def get_feature_names_out(self, input_features=None):
        if not hasattr(self, "output_features_"):
            raise ValueError("FeatureEngineer must be fitted before reading output names.")
        return np.asarray(self.output_features_, dtype=object)
