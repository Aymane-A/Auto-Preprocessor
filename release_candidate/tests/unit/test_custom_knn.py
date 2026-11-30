"""Hand-computed and reference checks for AutoPrépa's own neighbor engine."""
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.impute import KNNImputer

from custom_knn import (NeighborIndex, CustomKNNClassifier, CustomKNNRegressor,
                        CustomKNNImputer, validate_knn_model_params)
from auto_preprocessor import AutoPreprocessor, PreprocessConfig
from model_evaluation import _model
from nested_cv import nested_cross_validate
from web_contracts import NestedEvaluation
from app_preprocess import parse_step_parameters


@pytest.mark.parametrize("metric,expected", [("euclidean", 5.0), ("manhattan", 7.0)])
def test_distance_and_position_ties(metric, expected):
    index = NeighborIndex(np.array([[0., 0.], [3., 4.], [-3., -4.]]), metric=metric,
                          batch_size=2, max_distance_bytes=4096)
    distances, positions = index.kneighbors([[0., 0.]], 3)
    assert positions.tolist() == [[0, 1, 2]]
    assert distances[0, 1] == pytest.approx(expected)
    assert distances[0, 2] == pytest.approx(expected)
    d, ids = index.kneighbors([[0., 0.]], 2, exclude_positions=np.array([0]))
    assert ids.tolist() == [[1, 2]]
    assert d[0, 0] == pytest.approx(expected)


def test_chunked_search_matches_large_budget():
    rng = np.random.default_rng(12)
    train, query = rng.normal(size=(47, 5)), rng.normal(size=(9, 5))
    small = NeighborIndex(train, batch_size=2, max_distance_bytes=4096).kneighbors(query, 4)
    large = NeighborIndex(train, batch_size=9).kneighbors(query, 4)
    np.testing.assert_allclose(small[0], large[0])
    np.testing.assert_array_equal(small[1], large[1])


def test_classifier_votes_zeros_and_stable_classes(tmp_path):
    X = np.array([[0.], [0.], [2.]])
    model = CustomKNNClassifier(n_neighbors=3, weights="distance").fit(X, ["b", "a", "b"])
    assert model.classes_.tolist() == ["a", "b"]
    np.testing.assert_allclose(model.predict_proba([[0.]]), [[.5, .5]])
    assert model.predict([[0.]]).tolist() == ["a"]
    path = tmp_path / "classifier.joblib"
    joblib.dump(model, path)
    np.testing.assert_allclose(joblib.load(path).predict_proba([[0.]]), model.predict_proba([[0.]]))


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_model_parity_away_from_ties(metric, weights):
    X = np.array([[0., 1.], [1., .3], [2., 3.], [4., 2.], [7., 1.]])
    q = np.array([[.4, .7], [3.2, 2.4]])
    y = np.array([0, 0, 1, 1, 1])
    ours = CustomKNNClassifier(3, metric, weights).fit(X, y)
    reference = KNeighborsClassifier(n_neighbors=3, metric=metric, weights=weights).fit(X, y)
    np.testing.assert_allclose(ours.predict_proba(q), reference.predict_proba(q))
    np.testing.assert_array_equal(ours.predict(q), reference.predict(q))
    values = np.array([1., 3., 7., 9., 12.])
    ours_reg = CustomKNNRegressor(3, metric, weights).fit(X, values)
    reference_reg = KNeighborsRegressor(n_neighbors=3, metric=metric, weights=weights).fit(X, values)
    np.testing.assert_allclose(ours_reg.predict(q), reference_reg.predict(q))


def test_regression_zero_distance_and_multiple_targets():
    X = [[0.], [0.], [2.]]
    y = [[2., 20.], [4., 40.], [10., 100.]]
    model = CustomKNNRegressor(3, weights="distance").fit(X, y)
    np.testing.assert_allclose(model.predict([[0.]]), [[3., 30.]])
    assert model.predict([[0.]]).shape == (1, 2)


def test_mixed_imputer_preserves_observed_and_uses_training_donors(tmp_path):
    train = pd.DataFrame({"num": [0., 1., 2., 3.], "other": [0., 1., 2., 3.],
                          "category": ["a", "a", "b", "b"]}, index=[7, 7, 8, 8])
    imputer = CustomKNNImputer(2).fit(train)
    incoming = pd.DataFrame({"num": [np.nan, 9.], "other": [1.1, 9.],
                             "category": [None, "unseen"]}, index=[4, 4])
    output = imputer.transform(incoming)
    assert output.index.tolist() == [4, 4]
    assert output.loc[4, "num"].iloc[1] == 9.
    assert output.loc[4, "category"].iloc[1] == "unseen"
    assert output.loc[4, "category"].iloc[0] == "a"
    assert np.isfinite(output.loc[4, "num"].iloc[0])
    path = tmp_path / "imputer.joblib"
    joblib.dump(imputer, path)
    pd.testing.assert_frame_equal(output, joblib.load(path).transform(incoming))


def test_imputer_fallback_empty_column_and_train_only():
    train = pd.DataFrame({"x": [0., 1., 2.], "y": [10., 20., 30.], "cat": ["a", "b", "b"]})
    imp = CustomKNNImputer(2).fit(train)
    query = pd.DataFrame({"x": [np.nan], "y": [np.nan], "cat": [None]})
    result = imp.transform(query)
    assert result["x"].iloc[0] == 1.0  # train median with no shared dimensions
    assert result["cat"].iloc[0] == "b"
    assert imp.training_.equals(train)
    with pytest.raises(ValueError, match="no training donors"):
        CustomKNNImputer().fit(pd.DataFrame({"x": [np.nan, np.nan]}))
    categorical = CustomKNNImputer().fit(pd.DataFrame({"cat": [None, None]}))
    assert categorical.transform(pd.DataFrame({"cat": [None]}))["cat"].iloc[0] == "__MISSING__"


def test_numeric_imputation_reference_and_invalid_inputs():
    train = np.array([[0., 0.], [1., 1.], [2., np.nan], [3., 3.]])
    ours = CustomKNNImputer(2, scale_numeric=False).fit_transform(train)
    reference = KNNImputer(n_neighbors=2, keep_empty_features=True).fit_transform(train)
    np.testing.assert_allclose(ours, reference)
    with pytest.raises(ValueError, match="finite"):
        CustomKNNClassifier().fit([[np.inf]], [0])
    with pytest.raises(ValueError, match="finite"):
        CustomKNNRegressor(1).fit([[0.]], [np.nan])
    with pytest.raises(ValueError, match="only"):
        validate_knn_model_params({"algorithm": "auto"})
    with pytest.raises(ValueError, match="budget"):
        NeighborIndex(np.zeros((1000, 2)), max_distance_bytes=4096)


def test_factory_and_categorical_pipeline_use_project_engine(tmp_path):
    assert isinstance(_model("knn", True, 0), CustomKNNClassifier)
    assert isinstance(_model("knn", False, 0), CustomKNNRegressor)
    train = pd.DataFrame({"signal": [0., .1, 1., 1.1, .05, 1.05],
                          "cat": ["a", "a", "b", "b", None, None]})
    config = PreprocessConfig(verbose=0, noise_guard="off", column_overrides={
        "cat": {"missing": ("KNN", {"n_neighbors": 1, "metric": "manhattan", "weights": "distance"})}})
    prep = AutoPreprocessor(config).fit(train)
    imputer, columns = prep.categorical_knn_imputers_["cat"]
    assert isinstance(imputer, CustomKNNImputer)
    assert columns == ["signal", "cat"]
    incoming = pd.DataFrame({"signal": [.03, 1.03], "cat": [None, None]})
    assert imputer.transform(incoming)["cat"].tolist() == ["a", "b"]
    expected = prep.transform(incoming)
    path = tmp_path / "preprocessor.joblib"
    prep.save(str(path))
    loaded = AutoPreprocessor.load(str(path))
    pd.testing.assert_frame_equal(expected, loaded.transform(incoming))
    assert imputer.training_["cat"].isna().sum() == 2


def test_legacy_numeric_knn_artifact_is_migrated(tmp_path):
    train = pd.DataFrame({"a": [0., 1., 2., 3.], "b": [0., 1., np.nan, 3.]})
    config = PreprocessConfig(verbose=0, noise_guard="off", column_overrides={
        "b": {"missing": ("KNN", {"n_neighbors": 2})}})
    prep = AutoPreprocessor(config).fit(train)
    _, cols, means, scales = prep.multivariate_imputers_["KNN"]
    standardized = (train[prep.num_cols_].to_numpy(dtype=float) - means) / scales
    prep.multivariate_imputers_["KNN"] = (KNNImputer(n_neighbors=2).fit(standardized), cols, means, scales)
    path = tmp_path / "legacy.joblib"
    prep.save(str(path))
    restored = AutoPreprocessor.load(str(path))
    assert isinstance(restored.multivariate_imputers_["KNN"][0], CustomKNNImputer)
    assert np.isfinite(restored.transform(train).to_numpy(dtype=float)).all()


def test_nested_knn_uses_fold_train_and_validated_contract():
    frame = pd.DataFrame({"x": np.linspace(-2., 2., 32),
                          "y": np.tile([0., 1.], 16),
                          "target": np.tile([0, 1], 16)})
    config = PreprocessConfig(verbose=0, noise_guard="off", selection_method="variance",
                              outlier_method="none", min_features_for_collinearity=100)
    result = nested_cross_validate(frame, "target", "knn", config=config,
                                   task="classification", outer_cv=2, inner_cv=2,
                                   candidates=[{}], model_params=[{"n_neighbors": 3, "metric": "manhattan"}])
    assert sorted(result["predicted_row_positions"]) == list(range(32))
    for fold, pipeline in zip(result["outer_folds"], result["fitted_outer_pipelines"]):
        model = pipeline.steps[-1][1]
        assert isinstance(model, CustomKNNClassifier)
        assert len(model.index_.X_) == len(fold["train_row_positions"])
    NestedEvaluation.model_validate({"session_id": "demo", "family": "knn",
                                     "model_params": [{"n_neighbors": 3, "metric": "manhattan"}]})
    with pytest.raises(ValueError):
        NestedEvaluation.model_validate({"session_id": "demo", "family": "knn",
                                         "model_params": [{"algorithm": "auto"}]})
    assert parse_step_parameters("missing", "KNN", "3, manhattan, distance", "NUMERIC_CONTINUOUS") == {
        "n_neighbors": 3, "metric": "manhattan", "weights": "distance"}
