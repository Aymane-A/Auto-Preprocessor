"""AutoPrépa-owned exact KNN search, prediction and imputation.

The shared NeighborIndex ranks by (distance, training position). It never stores
an all-query by all-train distance matrix. Joblib may load these classes only
from trusted local artifacts, as with the rest of AutoPrépa.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin


KNN_IMPLEMENTATION_VERSION = 1
METRICS = frozenset({"euclidean", "manhattan"})
WEIGHTS = frozenset({"uniform", "distance"})
DEFAULT_DISTANCE_BYTES = 64 * 1024 * 1024


def validate_knn_model_params(value: dict[str, Any]) -> dict[str, Any]:
    """Bound the public model search surface; memory remains server-controlled."""
    if not isinstance(value, dict) or set(value) - {"n_neighbors", "metric", "weights", "batch_size"}:
        raise ValueError("KNN model parameters allow only n_neighbors, metric, weights and batch_size.")
    _parameters(value.get("n_neighbors", 3), value.get("metric", "euclidean"),
                value.get("weights", "uniform"), value.get("batch_size", 128), DEFAULT_DISTANCE_BYTES)
    return value


def _parameters(n_neighbors: int, metric: str, weights: str, batch_size: int,
                max_distance_bytes: int) -> None:
    if type(n_neighbors) is not int or not 1 <= n_neighbors <= 1000:
        raise ValueError("n_neighbors must be an integer between 1 and 1000.")
    if metric not in METRICS or weights not in WEIGHTS:
        raise ValueError("KNN metric must be euclidean/manhattan and weights uniform/distance.")
    if type(batch_size) is not int or not 1 <= batch_size <= 1024:
        raise ValueError("KNN batch_size must be an integer between 1 and 1024.")
    if type(max_distance_bytes) is not int or max_distance_bytes < 4096:
        raise ValueError("KNN max_distance_bytes must be at least 4096.")


def _numeric_matrix(X: Any, *, allow_nan: bool, max_bytes: int) -> np.ndarray:
    if sparse.issparse(X):
        if X.ndim != 2 or X.shape[0] * X.shape[1] * 8 > max_bytes:
            raise ValueError("Sparse KNN input exceeds the dense-conversion budget.")
        X = X.toarray()
    elif isinstance(X, pd.DataFrame):
        if X.shape[0] * X.shape[1] * 8 > max_bytes:
            raise ValueError("KNN input exceeds the dense-conversion budget.")
        X = X.to_numpy()
    try:
        arr = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("KNN requires numeric input features.") from exc
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("KNN requires a nonempty two-dimensional feature matrix.")
    if arr.nbytes > max_bytes:
        raise ValueError("KNN input exceeds the dense-conversion budget.")
    if np.isinf(arr).any() or (not allow_nan and np.isnan(arr).any()):
        raise ValueError("KNN features must be finite (missing values are allowed only for imputation).")
    return np.array(arr, copy=True)


class NeighborIndex:
    """Exact brute-force search with stable row-position ties and bounded blocks."""

    def __init__(self, X: np.ndarray, *, metric: str = "euclidean", allow_nan: bool = False,
                 categorical_positions: tuple[int, ...] = (), batch_size: int = 128,
                 max_distance_bytes: int = DEFAULT_DISTANCE_BYTES):
        _parameters(1, metric, "uniform", batch_size, max_distance_bytes)
        self.X_ = _numeric_matrix(X, allow_nan=allow_nan, max_bytes=max_distance_bytes)
        self.X_.setflags(write=False)
        self.metric = metric
        self.allow_nan = allow_nan
        self.batch_size = batch_size
        self.max_distance_bytes = max_distance_bytes
        self.categorical_positions = tuple(categorical_positions)
        if len(set(self.categorical_positions)) != len(self.categorical_positions) or any(
                type(i) is not int or i < 0 or i >= self.X_.shape[1] for i in self.categorical_positions):
            raise ValueError("Invalid categorical feature positions.")

    def kneighbors(self, queries: Any, n_neighbors: int, *, donor_mask: np.ndarray | None = None,
                   exclude_positions: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        _parameters(n_neighbors, self.metric, "uniform", self.batch_size, self.max_distance_bytes)
        Q = _numeric_matrix(queries, allow_nan=self.allow_nan, max_bytes=self.max_distance_bytes)
        if Q.shape[1] != self.X_.shape[1]:
            raise ValueError("KNN query feature width differs from the fitted width.")
        n_train, width = self.X_.shape
        if n_neighbors > n_train:
            raise ValueError("n_neighbors cannot exceed training rows.")
        eligible = np.ones(n_train, dtype=bool) if donor_mask is None else np.asarray(donor_mask)
        if eligible.shape != (n_train,) or eligible.dtype != bool:
            raise ValueError("donor_mask must be a boolean mask of training rows.")
        positions = np.flatnonzero(eligible)
        if exclude_positions is not None:
            excluded = np.asarray(exclude_positions)
            if excluded.shape != (len(Q),) or not np.issubdtype(excluded.dtype, np.integer):
                raise ValueError("exclude_positions must match query rows.")
        else:
            excluded = None
        distances = np.full((len(Q), n_neighbors), np.inf)
        indices = np.full((len(Q), n_neighbors), -1, dtype=np.int64)
        if not len(positions):
            return distances, indices

        # Difference, optional validity mask, and reduction temporaries fit in
        # this conservative per-block allocation budget.
        pair_budget = self.max_distance_bytes // max(32 * width, 1)
        if pair_budget < 1:
            raise ValueError("KNN distance budget is too small for one row pair.")
        query_chunk = min(self.batch_size, max(1, int(np.sqrt(pair_budget))))
        for start in range(0, len(Q), query_chunk):
            q = Q[start:start + query_chunk]
            qn = len(q)
            train_chunk = max(1, min(2048, pair_budget // qn))
            best_d = distances[start:start + qn]
            best_i = indices[start:start + qn]
            for offset in range(0, len(positions), train_chunk):
                pos = positions[offset:offset + train_chunk]
                t = self.X_[pos]
                valid = np.isfinite(q[:, None, :]) & np.isfinite(t[None, :, :]) if self.allow_nan else None
                diff = q[:, None, :] - t[None, :, :]
                if self.categorical_positions:
                    cats = list(self.categorical_positions)
                    diff[:, :, cats] = (q[:, None, cats] != t[None, :, cats]).astype(float)
                if valid is not None:
                    diff[~valid] = 0.0
                if self.metric == "euclidean":
                    np.square(diff, out=diff)
                    block = np.sqrt(diff.sum(axis=2))
                else:
                    np.abs(diff, out=diff)
                    block = diff.sum(axis=2)
                if valid is not None:
                    shared = valid.sum(axis=2)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        factor = width / shared
                        block = block * (np.sqrt(factor) if self.metric == "euclidean" else factor)
                    block[shared == 0] = np.inf
                if excluded is not None:
                    block[excluded[start:start + qn, None] == pos[None, :]] = np.inf
                if np.isnan(block).any():
                    raise ValueError("KNN distance calculation produced NaN.")
                block[~np.isfinite(block)] = np.inf
                for row in range(qn):
                    candidate_d = np.concatenate((best_d[row], block[row]))
                    candidate_i = np.concatenate((best_i[row], pos))
                    # The sentinel index -1 sorts after real rows at infinity.
                    ranking = np.lexsort((np.where(candidate_i < 0, n_train, candidate_i), candidate_d))[:n_neighbors]
                    best_d[row] = candidate_d[ranking]
                    best_i[row] = candidate_i[ranking]
            distances[start:start + qn] = best_d
            indices[start:start + qn] = best_i
        return distances, indices


def _neighbor_weights(distances: np.ndarray, mode: str) -> np.ndarray:
    finite = np.isfinite(distances)
    if mode == "uniform":
        return finite.astype(float)
    zero = (distances == 0) & finite
    any_zero = zero.any(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse = np.divide(1.0, distances, out=np.zeros_like(distances), where=finite & ~zero)
    return np.where(any_zero, zero.astype(float), inverse)


class CustomKNNClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, n_neighbors: int = 3, metric: str = "euclidean", weights: str = "uniform",
                 batch_size: int = 128, max_distance_bytes: int = DEFAULT_DISTANCE_BYTES):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights
        self.batch_size = batch_size
        self.max_distance_bytes = max_distance_bytes

    def fit(self, X: Any, y: Any):
        _parameters(self.n_neighbors, self.metric, self.weights, self.batch_size, self.max_distance_bytes)
        self.index_ = NeighborIndex(X, metric=self.metric, batch_size=self.batch_size,
                                    max_distance_bytes=self.max_distance_bytes)
        labels = np.asarray(y)
        if labels.ndim != 1 or len(labels) != len(self.index_.X_) or pd.isna(labels).any():
            raise ValueError("KNN classifier requires one nonmissing label per training row.")
        if self.n_neighbors > len(labels):
            raise ValueError("n_neighbors cannot exceed training rows.")
        try:
            self.classes_, self.codes_ = np.unique(labels, return_inverse=True)
        except TypeError as exc:
            raise ValueError("KNN class labels must have a stable common ordering.") from exc
        self.n_features_in_ = self.index_.X_.shape[1]
        self.implementation_version_ = KNN_IMPLEMENTATION_VERSION
        return self

    def _vote(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        if not hasattr(self, "index_"):
            raise ValueError("CustomKNNClassifier must be fitted before prediction.")
        distances, indices = self.index_.kneighbors(X, self.n_neighbors)
        weights = _neighbor_weights(distances, self.weights)
        scores = np.zeros((len(indices), len(self.classes_)), dtype=float)
        distance_sums = np.zeros_like(scores)
        for j in range(self.n_neighbors):
            np.add.at(scores, (np.arange(len(indices)), self.codes_[indices[:, j]]), weights[:, j])
            np.add.at(distance_sums, (np.arange(len(indices)), self.codes_[indices[:, j]]),
                      np.where(weights[:, j] > 0, distances[:, j], 0.0))
        totals = scores.sum(axis=1, keepdims=True)
        if not np.isfinite(totals).all() or (totals == 0).any():
            raise ValueError("KNN classifier produced invalid vote weights.")
        return scores / totals, distance_sums

    def predict_proba(self, X: Any) -> np.ndarray:
        return self._vote(X)[0]

    def predict(self, X: Any) -> np.ndarray:
        probabilities, distance_sums = self._vote(X)
        best = np.empty(len(probabilities), dtype=int)
        for row, votes in enumerate(probabilities):
            tied = np.flatnonzero(np.isclose(votes, votes.max(), rtol=1e-12, atol=1e-15))
            best[row] = tied[np.argmin(distance_sums[row, tied])]
        return self.classes_[best]


class CustomKNNRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, n_neighbors: int = 3, metric: str = "euclidean", weights: str = "uniform",
                 batch_size: int = 128, max_distance_bytes: int = DEFAULT_DISTANCE_BYTES):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights
        self.batch_size = batch_size
        self.max_distance_bytes = max_distance_bytes

    def fit(self, X: Any, y: Any):
        _parameters(self.n_neighbors, self.metric, self.weights, self.batch_size, self.max_distance_bytes)
        self.index_ = NeighborIndex(X, metric=self.metric, batch_size=self.batch_size,
                                    max_distance_bytes=self.max_distance_bytes)
        targets = np.asarray(y, dtype=float)
        if targets.ndim not in {1, 2} or len(targets) != len(self.index_.X_) or not np.isfinite(targets).all():
            raise ValueError("KNN regression targets must be finite with one row per input.")
        if targets.ndim == 2 and targets.shape[1] == 0:
            raise ValueError("KNN regression requires at least one target column.")
        if self.n_neighbors > len(targets):
            raise ValueError("n_neighbors cannot exceed training rows.")
        self.targets_ = targets.copy()
        self.n_features_in_ = self.index_.X_.shape[1]
        self.implementation_version_ = KNN_IMPLEMENTATION_VERSION
        return self

    def predict(self, X: Any) -> np.ndarray:
        if not hasattr(self, "index_"):
            raise ValueError("CustomKNNRegressor must be fitted before prediction.")
        distances, indices = self.index_.kneighbors(X, self.n_neighbors)
        weights = _neighbor_weights(distances, self.weights)
        denominator = weights.sum(axis=1)
        values = self.targets_[indices]
        result = (values * (weights if values.ndim == 2 else weights[:, :, None])).sum(axis=1) / (
            denominator if values.ndim == 2 else denominator[:, None])
        if not np.isfinite(result).all():
            raise ValueError("KNN regression produced nonfinite predictions.")
        return result


class CustomKNNImputer(TransformerMixin, BaseEstimator):
    """Missing-aware donor lookup using the same exact NeighborIndex.

    Numeric no-overlap fallback is the training median; categorical fallback is
    the training mode, with stable lexical tie ordering. Entirely missing target
    numeric columns raise; entirely missing target categorical columns use the
    explicit token ``__MISSING__``.
    """

    def __init__(self, n_neighbors: int = 5, metric: str = "euclidean", weights: str = "uniform",
                 batch_size: int = 128, max_distance_bytes: int = DEFAULT_DISTANCE_BYTES,
                 target_columns: tuple[str | int, ...] | None = None, scale_numeric: bool = True):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights
        self.batch_size = batch_size
        self.max_distance_bytes = max_distance_bytes
        self.target_columns = target_columns
        self.scale_numeric = scale_numeric

    @staticmethod
    def _frame(X: Any) -> tuple[pd.DataFrame, bool]:
        if isinstance(X, pd.DataFrame):
            return X.copy(), True
        array = np.asarray(X)
        if array.ndim != 2:
            raise ValueError("KNN imputer requires a two-dimensional table.")
        return pd.DataFrame(array), False

    def _encode(self, frame: pd.DataFrame, *, fit: bool) -> np.ndarray:
        matrix = np.full(frame.shape, np.nan, dtype=float)
        if fit:
            self.category_maps_ = {}
            self.means_ = {}
            self.scales_ = {}
        for j, col in enumerate(self.columns_):
            series = frame[col]
            if j in self.categorical_positions_:
                if fit:
                    categories = sorted(series.dropna().unique().tolist(), key=lambda value: (type(value).__name__, str(value)))
                    self.category_maps_[col] = {value: code for code, value in enumerate(categories)}
                mapping = self.category_maps_[col]
                # Unseen categories are valid, distinct from every fitted category.
                matrix[:, j] = series.map(mapping).fillna(len(mapping)).where(series.notna()).to_numpy(dtype=float)
            else:
                values = pd.to_numeric(series, errors="raise").to_numpy(dtype=float)
                if np.isinf(values).any():
                    raise ValueError("KNN imputer rejects infinite numeric values.")
                if fit:
                    self.means_[col] = float(np.nanmean(values)) if np.isfinite(values).any() else 0.0
                    sd = float(np.nanstd(values)) if np.isfinite(values).any() else 1.0
                    self.scales_[col] = sd if sd > 0 else 1.0
                matrix[:, j] = (values - self.means_[col]) / self.scales_[col] if self.scale_numeric else values
        return matrix

    def fit(self, X: Any, y=None):
        _parameters(self.n_neighbors, self.metric, self.weights, self.batch_size, self.max_distance_bytes)
        frame, self.return_frame_ = self._frame(X)
        if frame.empty or not frame.columns.is_unique:
            raise ValueError("KNN imputer requires a nonempty table with unique columns.")
        self.columns_ = list(frame.columns)
        self.categorical_positions_ = tuple(j for j, col in enumerate(self.columns_)
                                            if not pd.api.types.is_numeric_dtype(frame[col]))
        self.targets_ = tuple(self.columns_ if self.target_columns is None else self.target_columns)
        if any(col not in frame for col in self.targets_):
            raise ValueError("KNN imputer target column is unknown.")
        self.training_ = frame.copy()
        self.fallbacks_ = {}
        for col in self.targets_:
            observed = frame[col].dropna()
            if col not in [self.columns_[j] for j in self.categorical_positions_]:
                if observed.empty:
                    raise ValueError(f"KNN imputer numeric column {col!r} has no training donors.")
                self.fallbacks_[col] = float(observed.median())
            elif observed.empty:
                self.fallbacks_[col] = "__MISSING__"
            else:
                counts = observed.value_counts()
                tied = counts[counts == counts.max()].index.tolist()
                self.fallbacks_[col] = min(tied, key=lambda value: (type(value).__name__, str(value)))
        encoded = self._encode(frame, fit=True)
        self.index_ = NeighborIndex(encoded, metric=self.metric, allow_nan=True,
                                    categorical_positions=self.categorical_positions_,
                                    batch_size=self.batch_size,
                                    max_distance_bytes=self.max_distance_bytes)
        self.n_features_in_ = len(self.columns_)
        self.implementation_version_ = KNN_IMPLEMENTATION_VERSION
        return self

    def _transform(self, X: Any, exclude_positions: np.ndarray | None = None):
        if not hasattr(self, "index_"):
            raise ValueError("CustomKNNImputer must be fitted before transform.")
        frame, return_frame = self._frame(X)
        if list(frame.columns) != self.columns_:
            raise ValueError("KNN imputer input schema differs from fitted schema.")
        encoded = self._encode(frame, fit=False)
        result = frame.copy()
        for col in self.targets_:
            missing = frame[col].isna().to_numpy()
            if not missing.any():
                continue
            donors = self.training_[col].notna().to_numpy()
            if not donors.any():
                result.loc[missing, col] = self.fallbacks_[col]
                continue
            query_exclusions = exclude_positions[missing] if exclude_positions is not None else None
            distances, indices = self.index_.kneighbors(encoded[missing],
                min(self.n_neighbors, len(self.training_)), donor_mask=donors,
                exclude_positions=query_exclusions)
            values = []
            for row, (ds, ids) in enumerate(zip(distances, indices)):
                finite = np.isfinite(ds) & (ids >= 0)
                if not finite.any():
                    values.append(self.fallbacks_[col]); continue
                ds, ids = ds[finite], ids[finite]
                weights = _neighbor_weights(ds[None, :], self.weights)[0]
                observed = self.training_[col].iloc[ids]
                if col in [self.columns_[j] for j in self.categorical_positions_]:
                    totals = {}
                    for value, weight in zip(observed, weights):
                        totals[value] = totals.get(value, 0.0) + weight
                    values.append(min(totals, key=lambda value: (-totals[value], type(value).__name__, str(value))))
                else:
                    estimate = float(np.average(observed.to_numpy(dtype=float), weights=weights))
                    if not np.isfinite(estimate):
                        raise ValueError("KNN imputer produced a nonfinite numeric value.")
                    values.append(estimate)
            result.loc[missing, col] = values
        return result if return_frame else result.to_numpy()

    def transform(self, X: Any):
        return self._transform(X)

    def fit_transform(self, X: Any, y=None, **fit_params):
        self.fit(X, y)
        return self._transform(X, exclude_positions=np.arange(len(self.training_)))
