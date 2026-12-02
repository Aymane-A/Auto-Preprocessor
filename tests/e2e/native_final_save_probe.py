"""Prepare a fresh protected desktop session for native JSON Save As acceptance."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app_preprocess import App


def digest(result: dict) -> str:
    canonical = json.dumps(result, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def main() -> None:
    folder = Path("artifacts/post_release_browser_2026_12_02").resolve()
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "protected_native_source.csv"
    if not source.exists():
        values = np.arange(60)
        pd.DataFrame({"signal": np.sin(values / 5), "second": values % 7 + 1,
                      "target": values % 2}).to_csv(source, index=False)

    app = App()
    app.v_protected.set(True)
    app._load_path(str(source))
    app.v_target.set("target")
    app.v_task.set("classification")
    app.v_model_family.set("Régression logistique")
    if not app._reserve_desktop():
        raise RuntimeError("Protected desktop reservation failed")
    app.notebook.select(app.tab_params)

    def open_final() -> None:
        app._start_final_evaluation()

    def write_expected() -> None:
        if app._desktop_final_result is None:
            app.root.after(250, write_expected)
            return
        result = app._desktop_final_result
        expected = {"status": result["status"],
                    "dataset_fingerprint": result["dataset_fingerprint"],
                    "protocol_fingerprint": result["protocol_fingerprint"],
                    "configuration_fingerprint": result["configuration_fingerprint"],
                    "development_row_count": result["development_row_count"],
                    "final_test_row_count": result["final_test_row_count"],
                    "final_test_metrics": result["final_test_metrics"],
                    "canonical_sha256": digest(result)}
        (folder / "protected_native_expected.json").write_text(
            json.dumps(expected, ensure_ascii=False, indent=2), encoding="utf-8")

    app.root.after(400, open_final)
    app.root.after(500, write_expected)
    app.run()


if __name__ == "__main__":
    main()
