"""End-to-end consistency test using a generated, general-purpose dataset."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import web_processing as wp
from auto_preprocessor import AutoPreprocessor


def test_complete_workflow_generic_dataset_consistency(tmp_path):
    rng = np.random.default_rng(2026)
    row_count = 120
    source_frame = pd.DataFrame({
        "record_code": [f"R-{index:04d}" for index in range(row_count)],
        "sample_value": rng.normal(size=row_count),
        "cohort": rng.choice(["north", "south", "west"], size=row_count),
        "missing_measure": rng.normal(loc=5, size=row_count),
        "response_flag": np.tile([0, 1], row_count // 2),
    })
    source_frame.loc[::13, "missing_measure"] = np.nan
    source_frame.loc[::17, "cohort"] = None
    source = tmp_path / "independent_mixed.csv"
    source_frame.to_csv(source, index=False)
    limit = 200 * 1024 * 1024
    target = "response_flag"
    task = "classification"

    # 1. Upload summary
    upload = wp.upload_summary(source, limit)
    assert upload["shape"] == [row_count, len(source_frame.columns)]

    # 2. Select target and task
    wp.validate_config(source, limit, target, task)

    # 3. Execute EDA
    eda = wp.eda(source, limit, target, task)
    assert eda["shape"] == [row_count, len(source_frame.columns)]

    # 4. Configure preprocessing & Analyze recommendations
    with tempfile.TemporaryDirectory() as tmp_dir:
        job_path = Path(tmp_dir) / "analysis.joblib"
        analysis = wp.analyze(source, limit, target, task, {}, {}, job_path)
        recs = {r["column"]: r for r in analysis["features"]}
        assert {"sample_value", "cohort", "missing_measure"}.issubset(recs)

    # 5. Request /api/selection-preview
    preview = wp.selection_preview(source, limit, target, task, {"selection_method": "variance"}, {})
    assert preview["status"] == "estimated_train_fit"
    assert preview["target_included"] is True
    assert "note" in preview and "estimé" in preview["note"].lower()

    # 6. Execute pipeline
    with tempfile.TemporaryDirectory(prefix="e2e-run-") as run_dir:
        folder = Path(run_dir)
        actual = wp.execute(source, limit, target, task, {"selection_method": "variance", "test_size_pct": 20}, {}, folder, source.name)

        # 7. Compare preview dimensions with actual execution dimensions
        assert actual["train_shape"][0] + actual["test_shape"][0] == row_count
        assert actual["train_shape"][1] == preview["output_count"]
        assert set(actual["output_columns"]) == set(preview["selected"] + [target])

        # 8. Inspect the selection report
        report_data = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        assert "features" in report_data

        # 9. Export train.csv and test.csv
        train_df = pd.read_csv(folder / "train.csv")
        test_df = pd.read_csv(folder / "test.csv")
        assert len(train_df) == actual["train_shape"][0]
        assert len(test_df) == actual["test_shape"][0]
        assert list(train_df.columns) == list(test_df.columns) == actual["output_columns"]

        # 10. Reload preprocessor
        prep = AutoPreprocessor.load(str(folder / "preprocesseur.joblib"))

        # 11. Transform new data (slice of raw data)
        raw_slice = pd.read_csv(source).iloc[:10].drop(columns=[target])
        new_trans = prep.transform(raw_slice)

        # 12. Compare resulting feature names and order
        expected_feature_cols = [c for c in actual["output_columns"] if c != target]
        assert list(new_trans.columns) == expected_feature_cols
