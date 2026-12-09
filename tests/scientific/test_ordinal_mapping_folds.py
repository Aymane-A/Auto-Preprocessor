"""Explicit semantic mapping stays fixed across fitted folds and unknown values."""

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedKFold

from auto_preprocessor import AutoPreprocessor, PreprocessConfig
from nested_cv import nested_cross_validate


ORDER = ["High School", "Bachelor", "Master", "PhD"]


def frame():
    n = 40
    return pd.DataFrame({"education": ORDER * 10,
                         "signal": np.arange(n, dtype=float) % 7,
                         "target": [(i // 4) % 2 for i in range(n)]})


def config():
    return PreprocessConfig(ordinal_orders={"education": ORDER},
                            column_overrides={"education": {"clean_variants": "KEEP"}},
                            selection_method="variance",
                            outlier_method="none", min_features_for_collinearity=100,
                            random_state=187, verbose=0)


def test_mapping_is_train_fitted_and_unknown_category_is_explicit():
    data = frame()
    X = data.drop(columns="target")
    y = data["target"]
    for train, validation in StratifiedKFold(n_splits=2, shuffle=True, random_state=187).split(X, y):
        prep = AutoPreprocessor(config(), task="classification")
        prep.fit(X.iloc[train], y.iloc[train])
        assert prep.ordinal_encoders_["education"].categories_[0].tolist() == ORDER
        assert prep._preprocess_raw_dataframe(X.iloc[:4], is_fit=False)["education"].tolist() == ORDER
        changed = X.iloc[validation].copy()
        changed.loc[changed.index[0], "education"] = "Unknown"
        prep.transform(changed)
        encoded_unknown = prep.ordinal_encoders_["education"].transform(pd.DataFrame({"education": ["Unknown"]}))
        assert encoded_unknown[0, 0] == -1
        assert prep.ordinal_encoders_["education"].categories_[0].tolist() == ORDER


def test_nested_outer_folds_keep_the_same_mapping(tmp_path):
    data = frame()
    result = nested_cross_validate(data, "target", "logistic", config=config(),
                                   task="classification", outer_cv=2, inner_cv=2,
                                   candidates=[{}])
    assert len(result["fitted_outer_pipelines"]) == 2
    for pipeline in result["fitted_outer_pipelines"]:
        assert pipeline.steps[0][1].ordinal_encoders_["education"].categories_[0].tolist() == ORDER
    artifact = tmp_path / "ordinal_pipeline.joblib"
    joblib.dump(result["fitted_outer_pipelines"][0], artifact)
    restored = joblib.load(artifact)
    assert restored.steps[0][1].ordinal_encoders_["education"].categories_[0].tolist() == ORDER
