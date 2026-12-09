import pandas as pd

import web_processing
from protocol_contracts import dataset_fingerprint


def test_development_executor_only_materializes_reserved_development_rows(tmp_path, monkeypatch):
    frame = pd.DataFrame({"signal": range(10), "target": [0, 1] * 5})
    source = tmp_path / "source.csv"
    frame.to_csv(source, index=False)
    reservation = {
        "dataset_fingerprint": dataset_fingerprint(frame),
        "development_positions": [0, 1, 2, 3, 4, 5, 6, 7],
        "final_test_positions": [8, 9],
    }
    seen = {}

    def capture(path, limit, target, task, options, choices, output, name, artifact):
        seen["frame"] = pd.read_csv(path)
        return {"input_shape": [len(seen["frame"]), len(seen["frame"].columns)]}

    monkeypatch.setattr(web_processing, "execute", capture)
    output = tmp_path / "output"
    output.mkdir()
    result = web_processing.execute_development(source, 1_000_000, "target", "classification",
        {}, {}, output, "source.csv", reservation)

    assert len(seen["frame"]) == 8
    assert not set(seen["frame"]["signal"]).intersection({8, 9})
    assert result["scope"] == "development"
    assert result["dataset_fingerprint"] == reservation["dataset_fingerprint"]
    assert result["development_dataset_fingerprint"] == web_processing.dataset_fingerprint(seen["frame"])
    assert result["protected_holdout_rows_in_scope"] == 0
