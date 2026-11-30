"""Manual M7 evidence run; requires installed local qwen3.5:9b and Ollama."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from encoding_assistant import recommend
from web_contracts import WebOptions
from web_processing import encoding_assistant_metadata, execute


def main():
    data = Path(__file__).resolve().parents[2] / "data" / "churn_telecom_demo.csv"
    options = WebOptions().model_dump()
    metadata = encoding_assistant_metadata(data, 20_000_000, "churn", "classification", options, {}, ["contrat"])
    advice = recommend(metadata, "classification")
    if advice["status"] != "success" or advice["model"] != "qwen3.5:9b":
        raise RuntimeError(f"Real model advice failed: {advice.get('status')}, {advice.get('message')}")
    chosen = advice["recommendations"][0]["method"]
    if not chosen:
        raise RuntimeError("Model requested human review; no encoder was applied.")
    choices = {"contrat": {"encoding": {"action": chosen, "parameters": ""}}}
    with TemporaryDirectory(prefix="autoprep-m7-real-") as folder:
        result = execute(data, 20_000_000, "churn", "classification", options, choices,
                         Path(folder), "churn_telecom_demo.csv")
        report = json.loads((Path(folder) / "report.json").read_text(encoding="utf-8"))
        feature = next(item for item in report["features"] if item["column"] == "contrat")
        if feature["applied"] != chosen:
            raise RuntimeError(f"Engine reported {feature['applied']}, model chose {chosen}")
        print(json.dumps({"status": advice["status"], "model": advice["model"],
                          "feature": "contrat", "recommended": chosen, "applied": feature["applied"],
                          "train_rows_for_advice": metadata[0]["rows"],
                          "training_shape": result["train_shape"], "test_shape": result["test_shape"]}))


if __name__ == "__main__":
    main()
