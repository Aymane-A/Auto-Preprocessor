import json

import joblib
import pandas as pd
import pytest

from auto_preprocessor import AutoPreprocessor, PreprocessConfig
from protocol_contracts import (
    EvaluationProtocol, RowProvenance, TransformLineage, attach_preprocessor_lineage,
    configuration_fingerprint, dataset_fingerprint, deserialize_recipe,
    effective_recipe, original_rows, partition_final_holdout, serialize_recipe,
)


def test_recipe_roundtrip_and_effective_configuration():
    a = effective_recipe(PreprocessConfig(selection_method="variance", random_state=17,
                                         column_overrides={"x": {"missing": "MEAN"}}))
    assert deserialize_recipe(serialize_recipe(a)) == a
    assert configuration_fingerprint(a) == configuration_fingerprint(json.loads(serialize_recipe(a)))
    assert configuration_fingerprint(a) != configuration_fingerprint(
        effective_recipe(PreprocessConfig(selection_method="variance", random_state=18,
                                          column_overrides={"x": {"missing": "MEAN"}})))
    assert configuration_fingerprint(effective_recipe(PreprocessConfig(verbose=0))) == configuration_fingerprint(
        effective_recipe(PreprocessConfig(verbose=2)))
    with pytest.raises(ValueError, match="schema version"):
        deserialize_recipe(serialize_recipe(a).replace('"schema_version":2', '"schema_version":99'))
    with pytest.raises(ValueError, match="requires version and operations"):
        effective_recipe(PreprocessConfig(), feature_engineering={"operations": [{"kind": "ratio"}]})
    with pytest.raises(ValueError, match="Malformed recipe"):
        deserialize_recipe("{")


def test_dataset_fingerprint_content_schema_order_and_duplicate_index():
    frame = pd.DataFrame({"number": [1.0, float("nan"), 3.0], "label": ["a", "b", "c"]}, index=[5, 5, 5])
    assert dataset_fingerprint(frame) == dataset_fingerprint(frame.reset_index(drop=True))
    assert len({r.source_position for r in original_rows(frame)}) == 3
    assert dataset_fingerprint(frame) != dataset_fingerprint(frame.assign(label=["a", "x", "c"]))
    assert dataset_fingerprint(frame) != dataset_fingerprint(frame.iloc[::-1])
    assert dataset_fingerprint(frame) != dataset_fingerprint(frame[["label", "number"]])
    assert dataset_fingerprint(frame) != dataset_fingerprint(frame.assign(number=frame.number.astype("object")))
    with pytest.raises(ValueError, match="Unsupported dataset cell"):
        dataset_fingerprint(pd.DataFrame({"x": [{"secret": 1}]}))


def test_preprocessing_retains_duplicate_index_row_order():
    frame = pd.DataFrame({"x": range(20), "z": [i % 3 for i in range(20)]}, index=[7] * 20)
    source_ids = original_rows(frame)
    transformed = AutoPreprocessor(PreprocessConfig(verbose=0, noise_guard="off")).fit_transform(frame)
    assert len(transformed) == len(source_ids)
    assert transformed.index.tolist() == frame.index.tolist()
    assert tuple(row.source_position for row in source_ids) == tuple(range(len(transformed)))


def test_provenance_and_lineage_validation():
    assert RowProvenance(None, True, (0, 2)).synthetic
    with pytest.raises(ValueError):
        RowProvenance(None)
    data = dict(operation="fit", kind="preprocessing", recipe_version=1,
                input_features=("x",), output_features=("x_scaled",), fit_scope="train",
                dataset_fingerprint="a" * 64, configuration_fingerprint="b" * 64,
                training_positions=(0, 1), supervised=False, uses_target=False,
                effect="modifies")
    assert TransformLineage(**data).training_positions == (0, 1)
    with pytest.raises(ValueError, match="fit scope"):
        TransformLineage(**{**data, "fit_scope": "final_test"})
    with pytest.raises(ValueError, match="unique"):
        TransformLineage(**{**data, "training_positions": (0, 0)})


def test_holdout_row_group_time_and_validation():
    frame = pd.DataFrame({"x": range(40), "target": [0, 1] * 20,
                          "group": [i // 4 for i in range(40)],
                          "time": pd.date_range("2024-01-01", periods=40)})
    row = EvaluationProtocol(mode="final_holdout", stratify=True)
    first = partition_final_holdout(frame, row, target="target")
    assert first == partition_final_holdout(frame, row, target="target")
    from dataclasses import asdict
    from hashlib import sha256
    from protocol_contracts import canonical_json
    legacy_payload = asdict(row)
    legacy_payload.pop("time_gap_rows")
    assert first["protocol_fingerprint"] == sha256(canonical_json(legacy_payload).encode()).hexdigest()
    assert len(first["protocol_fingerprint"]) == 64
    assert len(first["final_test_positions"]) == 4
    assert set(first["development_positions"]).isdisjoint(first["final_test_positions"])
    grouped = partition_final_holdout(frame, EvaluationProtocol(mode="final_holdout", split="group",
                                 group_column="group"), target="target")
    assert set(frame.iloc[list(grouped["development_positions"])]["group"]).isdisjoint(
        frame.iloc[list(grouped["final_test_positions"])]["group"])
    temporal = partition_final_holdout(frame, EvaluationProtocol(mode="final_holdout", split="time",
                                  time_column="time"), target="target")
    assert temporal["final_test_positions"] == (36, 37, 38, 39)
    with pytest.raises(ValueError):
        EvaluationProtocol(mode="final_holdout", split="group", time_column="time")
    with pytest.raises(ValueError):
        partition_final_holdout(frame, EvaluationProtocol(), target="target")


def test_final_test_sentinels_never_fit_and_split_metadata_excluded():
    frame = pd.DataFrame({"measurement": list(range(36)) + [10000] * 4,
                          "category": ["known"] * 36 + ["test_only"] * 4,
                          "entity": [i // 4 for i in range(40)],
                          "target": [0, 1] * 20,
                          "time": pd.date_range("2024-01-01", periods=40)})
    split = partition_final_holdout(frame, EvaluationProtocol(mode="final_holdout", split="time",
                                               time_column="time"), target="target")
    development = frame.iloc[list(split["development_positions"])]
    final_test = frame.iloc[list(split["final_test_positions"])]
    assert set(final_test["category"]) == {"test_only"}
    predictors = ["measurement", "category"]  # target, entity, time are metadata
    prep = AutoPreprocessor(PreprocessConfig(verbose=0, noise_guard="off", outlier_method="none"),
                            task="classification")
    prep.fit_transform(development[predictors], development["target"])
    transformed = prep.transform(final_test[predictors])
    assert "target" not in prep.input_columns_ and "entity" not in prep.input_columns_
    assert "time" not in prep.input_columns_
    assert all("test_only" not in name for name in prep.final_feature_names_)
    assert list(transformed) == prep.final_feature_names_


def test_trusted_artifact_schema_and_reload(tmp_path):
    frame = pd.DataFrame({"x": range(20), "z": [i % 3 for i in range(20)]})
    prep = AutoPreprocessor(PreprocessConfig(verbose=0, noise_guard="off")).fit(frame)
    attach_preprocessor_lineage(prep, source_fingerprint=dataset_fingerprint(frame),
                                training_positions=tuple(range(20)), fit_scope="train")
    path = tmp_path / "prep.joblib"
    prep.save(path)
    loaded = AutoPreprocessor.load(path)
    assert loaded.get_feature_names_out().tolist() == prep.get_feature_names_out().tolist()
    assert loaded.fit_lineage_ == prep.fit_lineage_
    payload = joblib.load(path)
    payload["artifact_schema_version"] = 99
    joblib.dump(payload, path)
    with pytest.raises(ValueError, match="Unsupported preprocessing artifact"):
        AutoPreprocessor.load(path)


def test_web_protocol_contract_and_legacy_export_default():
    from api_server import create_app
    from web_contracts import FinalPartitionRequest, WebOptions
    assert WebOptions().test_size_pct == 20
    assert FinalPartitionRequest(session_id="s").holdout_fraction == .1
    assert FinalPartitionRequest(session_id="s", split="group", group_column="entity").split == "group"
    with pytest.raises(ValueError):
        FinalPartitionRequest(session_id="s", split="group", time_column="when")
    assert "/api/final-partition" in {route.path for route in create_app().routes}
