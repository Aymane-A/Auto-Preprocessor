import json
import joblib

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from auto_preprocessor import AutoPreprocessor, PreprocessConfig
from app_preprocess import Options, build_config
from feature_engineering import FeatureEngineer, validate_fe_config
from protocol_contracts import (EvaluationProtocol, configuration_fingerprint, effective_recipe,
                                deserialize_recipe, partition_final_holdout, serialize_recipe)
from web_contracts import WebOptions


def operation(kind, inputs, output, **params):
    return {"id": output, "kind": kind, "inputs": inputs, "output": output, "params": params}


def recipe(*operations):
    return {"version": 1, "operations": list(operations)}


def test_numeric_operations_and_train_only_edges():
    config = recipe(operation("numeric_bin", ["x"], "x_bin", strategy="quantile", bins=3),
                    operation("arithmetic", ["x", "z"], "ratio", operator="divide", zero="zero"),
                    operation("interaction", ["x", "z"], "product", operator="multiply"))
    train = pd.DataFrame({"x": [1., 2., 3., 4.], "z": [1., 0., 2., 2.]}, index=[7] * 4)
    fitted = FeatureEngineer(config).fit(train)
    edges = fitted.edges_["x_bin"].copy()
    test = pd.DataFrame({"x": [999., -10.], "z": [0., 2.]}, index=[9, 9])
    result = fitted.transform(test)
    assert fitted.edges_["x_bin"] == edges
    assert result.columns.tolist() == ["x", "z", "x_bin", "ratio", "product"]
    assert result.index.tolist() == [9, 9]
    assert result["x_bin"].tolist() == [2., 0.]
    assert result["ratio"].tolist() == [0., -5.]
    assert np.isfinite(result.to_numpy()).all()


def test_invalid_recipes_and_resource_guard():
    with pytest.raises(ValueError, match="deferred"):
        validate_fe_config(recipe(operation("group_aggregation", ["group"], "m", operator="mean")))
    with pytest.raises(ValueError, match="unique"):
        validate_fe_config(recipe(operation("numeric_bin", ["x"], "a", strategy="fixed", edges=[1.]),
                                  operation("numeric_bin", ["x"], "a", strategy="fixed", edges=[2.])))
    with pytest.raises(ValueError, match="Duplicate interaction"):
        validate_fe_config(recipe(operation("interaction", ["x", "z"], "a", operator="multiply"),
                                  operation("interaction", ["z", "x"], "b", operator="multiply")))
    with pytest.raises(ValueError, match="unknown input"):
        FeatureEngineer(recipe(operation("numeric_bin", ["target"], "b", strategy="fixed", edges=[2.]))).fit(pd.DataFrame({"x": [1]}))
    with pytest.raises(ValueError, match="trop volumineux"):
        FeatureEngineer(recipe(operation("numeric_bin", ["x"], "b", strategy="fixed", edges=[2.])),
                        max_dense_bytes=1).fit(pd.DataFrame({"x": range(10)}))
    with pytest.raises(ValueError, match="nonfinite"):
        FeatureEngineer(recipe(operation("arithmetic", ["x", "z"], "a", operator="add", zero="zero"))).fit_transform(
            pd.DataFrame({"x": [1., np.nan], "z": [2., 3.]}))
    with pytest.raises(ValueError, match="Division by zero"):
        FeatureEngineer(recipe(operation("arithmetic", ["x", "z"], "a", operator="divide", zero="error"))).fit_transform(
            pd.DataFrame({"x": [1., 2.], "z": [0., 3.]}))


def test_recipe_fingerprint_and_web_validation():
    fe = recipe(operation("numeric_bin", ["x"], "x_bin", strategy="fixed", edges=[1., 2.]))
    parsed = WebOptions.model_validate({"feature_engineering": fe})
    assert parsed.feature_engineering.model_dump() == fe
    with pytest.raises(ValidationError, match="deferred"):
        WebOptions.model_validate({"feature_engineering": recipe(
            operation("group_aggregation", ["group"], "group_mean", operator="mean"))})
    a = effective_recipe(PreprocessConfig(feature_engineering=fe))
    assert deserialize_recipe(serialize_recipe(a)) == a
    assert configuration_fingerprint(a) != configuration_fingerprint(effective_recipe(PreprocessConfig()))
    old = {"schema_version": 1, "preprocessing": {k: v for k, v in effective_recipe(PreprocessConfig())["preprocessing"].items()
                                                  if k != "feature_engineering"}, "feature_engineering": {"operations": []}}
    assert deserialize_recipe(json.dumps(old)) == old
    with pytest.raises(ValueError, match="version"):
        deserialize_recipe(json.dumps({**a, "schema_version": 99}))


def test_tkinter_adapter_uses_the_same_recipe():
    fe = recipe(operation("numeric_bin", ["age"], "age_band", strategy="fixed", edges=[18., 65.]))
    desktop = build_config(Options(engine_options={"feature_engineering": fe}))
    web = WebOptions.model_validate({"feature_engineering": fe})
    assert desktop.feature_engineering == web.feature_engineering.model_dump()


def test_auto_preprocessor_integration_and_reload(tmp_path):
    frame = pd.DataFrame({"x": np.arange(30, dtype=float), "z": [2., 3.] * 15})
    fe = recipe(operation("arithmetic", ["x", "z"], "x_plus_z", operator="add", zero="zero"))
    config = PreprocessConfig(feature_engineering=fe, verbose=0, noise_guard="off",
                              min_features_for_collinearity=100)
    prep = AutoPreprocessor(config).fit(frame.iloc[:24])
    assert "x_plus_z" in prep.feature_engineer_.generated_features_
    transformed = prep.transform(frame.iloc[24:])
    assert "x_plus_z" in transformed
    path = tmp_path / "fe.joblib"
    prep.save(str(path))
    pd.testing.assert_frame_equal(transformed, AutoPreprocessor.load(str(path)).transform(frame.iloc[24:]))


def test_legacy_m1_artifact_loads_with_empty_fe(tmp_path):
    frame = pd.DataFrame({"x": range(20), "z": [2., 3.] * 10})
    prep = AutoPreprocessor(PreprocessConfig(verbose=0, noise_guard="off")).fit(frame)
    baseline = prep.transform(frame.iloc[:3])
    recipe = effective_recipe(prep.config)
    old = {"schema_version": 1,
           "preprocessing": {k: v for k, v in recipe["preprocessing"].items() if k != "feature_engineering"},
           "feature_engineering": {"operations": []}}
    del prep.config.feature_engineering
    del prep.feature_engineer_
    path = tmp_path / "m1.joblib"
    joblib.dump({"artifact_schema_version": 2, "model": prep, "recipe": old,
                 "configuration_fingerprint": configuration_fingerprint(old),
                 "output_features": prep.final_feature_names_}, path)
    loaded = AutoPreprocessor.load(str(path))
    pd.testing.assert_frame_equal(baseline, loaded.transform(frame.iloc[:3]))


def test_empty_fe_preserves_existing_output():
    frame = pd.DataFrame({"x": range(24), "z": [1., 2., 3.] * 8})
    base = PreprocessConfig(verbose=0, noise_guard="off")
    explicit = PreprocessConfig(verbose=0, noise_guard="off", feature_engineering=recipe())
    pd.testing.assert_frame_equal(AutoPreprocessor(base).fit_transform(frame),
                                  AutoPreprocessor(explicit).fit_transform(frame))


def test_final_holdout_sentinel_does_not_fit_fe():
    frame = pd.DataFrame({"x": np.arange(40, dtype=float), "z": [1., 2.] * 20,
                          "target": [0, 1] * 20})
    split = partition_final_holdout(frame, EvaluationProtocol(mode="final_holdout"), target="target")
    test_positions = list(split["final_test_positions"])
    frame.loc[test_positions, "x"] += 100000
    fe = recipe(operation("numeric_bin", ["x"], "x_band", strategy="quantile", bins=4))
    prep = AutoPreprocessor(PreprocessConfig(feature_engineering=fe, verbose=0, noise_guard="off",
                                             outlier_method="none", scaler_type="none",
                                             min_features_for_collinearity=100))
    development = frame.iloc[list(split["development_positions"])]
    prep.fit_transform(development.drop(columns="target"), development.target)
    edges = prep.feature_engineer_.edges_["x_band"]
    assert max(edges) < 100000
    output = prep.transform(frame.iloc[test_positions].drop(columns="target"))
    assert output.index.tolist() == test_positions
    assert list(output.columns) == prep.final_feature_names_


def test_feature_output_cannot_shadow_target_name():
    frame = pd.DataFrame({"x": range(20), "z": [1., 2.] * 10})
    config = PreprocessConfig(feature_engineering=recipe(
        operation("arithmetic", ["x", "z"], "target", operator="add", zero="zero")),
        verbose=0, noise_guard="off")
    with pytest.raises(ValueError, match="target column name"):
        AutoPreprocessor(config).fit(frame, pd.Series([0, 1] * 10, name="target"))
