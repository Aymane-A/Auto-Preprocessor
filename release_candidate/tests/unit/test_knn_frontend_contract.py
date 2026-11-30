"""Web and desktop configuration checks for the existing custom KNN engine."""
import numpy as np
import pandas as pd
import pytest

from app_preprocess import App, parse_step_parameters
from model_evaluation import compare_preprocessing
from web_contracts import Evaluation
from web_processing import analyze_frame, processing_options, selected_overrides, InputError


def test_exploratory_contract_accepts_only_supported_knn_settings():
    params = {"n_neighbors": 5, "metric": "manhattan", "weights": "distance"}
    request = Evaluation.model_validate({"session_id": "demo", "family": "knn", "model_params": params})
    assert request.model_params == params
    assert Evaluation.model_validate({"session_id": "demo", "family": "knn"}).model_params == {}
    for bad in ({"n_neighbors": 0}, {"metric": "cosine"}, {"weights": "inverse"}, {"algorithm": "auto"}):
        with pytest.raises(ValueError):
            Evaluation.model_validate({"session_id": "demo", "family": "knn", "model_params": bad})
    with pytest.raises(ValueError):
        Evaluation.model_validate({"session_id": "demo", "family": "linear", "model_params": params})


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_exploratory_comparison_reports_effective_knn_configuration(task):
    rng = np.random.default_rng(32)
    frame = pd.DataFrame({"x": rng.normal(size=36), "z": rng.normal(size=36)})
    frame["target"] = (frame.x > 0).astype(int) if task == "classification" else frame.x * 2 + frame.z
    result = compare_preprocessing(frame, "target", "knn", task=task, cv=2,
                                   candidates=("standard",),
                                   model_params={"n_neighbors": 5, "metric": "manhattan", "weights": "distance"})
    assert result["model_params"] == {"n_neighbors": 5, "metric": "manhattan", "weights": "distance"}
    assert len(result["results"][0]["scores"]) == 2
    assert np.isfinite(result["results"][0]["scores"]).all()


def test_desktop_and_web_imputer_settings_share_parser_and_column_rules():
    raw = "3, manhattan, distance"
    parsed = parse_step_parameters("missing", "KNN", raw, "NUMERIC_CONTINUOUS")
    assert parsed == {"n_neighbors": 3, "metric": "manhattan", "weights": "distance"}
    assert App._format_step_parameter("missing", "KNN", parsed, {"type": "NUMERIC_CONTINUOUS"}) == raw
    assert "partagent" in App._step_help("missing", "KNN", {"type": "NUMERIC_CONTINUOUS"}, "")
    assert "indépendants" in App._step_help("missing", "KNN", {"type": "CATEGORICAL_LOW_CARD"}, "")
    for invalid in ("0, euclidean, uniform", "3, cosine, uniform", "3, euclidean, inverse"):
        with pytest.raises(ValueError):
            parse_step_parameters("missing", "KNN", invalid, "NUMERIC_CONTINUOUS")

    rng = np.random.default_rng(8)
    frame = pd.DataFrame({"x": rng.normal(size=60), "z": rng.normal(size=60),
                          "category": ["a", "b", None] * 20, "target": np.arange(60) % 2})
    analysis = analyze_frame(frame, "target", processing_options("classification"))
    def choice(parameters):
        return {"missing": {"action": "KNN", "parameters": parameters}}
    selected_overrides(analysis, "target", {"x": choice(raw), "z": choice(raw)})
    with pytest.raises(InputError, match="partager"):
        selected_overrides(analysis, "target", {"x": choice(raw), "z": choice("5, euclidean, uniform")})
    # A categorical column can keep its own setting while numeric columns share theirs.
    selected_overrides(analysis, "target", {"x": choice(raw), "category": choice("5, euclidean, uniform")})
