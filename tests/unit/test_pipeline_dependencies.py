"""Execution-order metadata is constrained by the actual engine call graph."""

import pytest

from feature_engineering import FeatureEngineer
from pipeline_dependencies import DependencyReport, analyze_order, build, suggest_adjacent_swap
from pipeline_explainer import build as explain
from web_contracts import WebOptions


def dependency_report(values=None, task="classification"):
    options = WebOptions.model_validate(values or {}).model_dump()
    operations = explain(options, {}, ["signal", "target"], "target", task, "f" * 64)["operations"]
    return DependencyReport.model_validate(build(options, {}, "target", task, operations))


def test_real_paths_obey_conditional_dependencies():
    report = dependency_report({"imbalance_method": "smote"})
    paths = {path.id: path for path in report.paths}
    assert all(not analyze_order(path, path.order) for path in report.paths)
    assert "export:resampling" in paths["export"].order
    assert paths["export"].order.index("export:resampling") > paths["export"].order.index("export:test_transform")
    assert "nested_cv:resampling" in paths["nested_cv"].order
    assert paths["nested_cv"].order.index("nested_cv:selection") < paths["nested_cv"].order.index("nested_cv:resampling") < paths["nested_cv"].order.index("nested_cv:model_fit")
    assert "cross_validation:resampling" not in paths["cross_validation"].order
    assert any(finding.id == "ordinary_cv_resampling_scope" and finding.kind == "contextual" for finding in report.findings)
    assert paths["export"].order.index("export:train_oof_encoding") < paths["export"].order.index("export:feature_engineering")


def test_wrong_order_detected_and_only_unique_local_correction_suggested():
    path = dependency_report().paths[0]
    before = list(path.order)
    i = before.index("export:feature_engineering")
    before[i], before[i + 1] = before[i + 1], before[i]
    violations = analyze_order(path, before)
    assert any(item["before"] == "export:feature_engineering" and item["after"] == "export:selection" for item in violations)
    suggestion = suggest_adjacent_swap(path, before)
    assert suggestion and suggestion["after"] == path.order and suggestion["applicable"] is False
    ambiguous = list(path.order)
    ambiguous[0], ambiguous[-1] = ambiguous[-1], ambiguous[0]
    assert suggest_adjacent_swap(path, ambiguous) is None
    with pytest.raises(ValueError):
        analyze_order(path, path.order[:-1])


def test_feature_engineering_generated_input_cannot_be_fixed_by_reordering():
    fe = {"version": 1, "operations": [
        {"id": "bin", "kind": "numeric_bin", "inputs": ["signal"], "output": "bucket",
         "params": {"strategy": "uniform", "bins": 3}},
        {"id": "combine", "kind": "interaction", "inputs": ["bucket", "signal"],
         "output": "combined", "params": {"operator": "multiply"}}]}
    options = WebOptions.model_validate({"feature_engineering": fe}).model_dump()
    operations = explain(options, {}, ["signal", "target"], "target", "classification", "f" * 64)["operations"]
    report = DependencyReport.model_validate(build(options, {}, "target", "classification", operations))
    assert any(item.id == "fe_derived_input:1" and item.kind == "confirmed" for item in report.findings)
    import pandas as pd
    with pytest.raises(ValueError, match="unknown input"):
        FeatureEngineer(fe).fit(pd.DataFrame({"signal": [1., 2., 3.]}))
    fe["operations"].reverse()
    with pytest.raises(ValueError, match="unknown input"):
        FeatureEngineer(fe).fit(pd.DataFrame({"signal": [1., 2., 3.]}))


def test_target_input_and_sparse_resampling_are_confirmed():
    fe = {"version": 1, "operations": [{"id": "bin", "kind": "numeric_bin", "inputs": ["target"],
          "output": "bucket", "params": {"strategy": "uniform", "bins": 3}}]}
    options = WebOptions.model_validate({"feature_engineering": fe, "imbalance_method": "smote",
                                         "sparse_output": True}).model_dump()
    operations = explain(options, {}, ["signal", "target"], "target", "classification", "f" * 64)["operations"]
    result = DependencyReport.model_validate(build(options, {}, "target", "classification", operations))
    assert {item.id for item in result.findings if item.kind == "confirmed"} >= {"fe_target_input:0", "nested_sparse_resampling"}
    with pytest.raises(ValueError, match="sortie dense"):
        from nested_cv import _pipeline
        from auto_preprocessor import PreprocessConfig
        _pipeline(PreprocessConfig(sparse_output=True), "knn", True, {}, {"method": "smote"})
