"""Verify that bundled demo tables are deterministic project fixtures."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from data.generate_demo_fixtures import generate_demo_fixtures


ROOT = Path(__file__).resolve().parents[2]


def test_demo_fixtures_reproduce_manifest_and_bundled_bytes(tmp_path):
    manifest = json.loads((ROOT / "data/dataset_manifest.json").read_text(encoding="utf-8-sig"))
    generated = generate_demo_fixtures(tmp_path)
    expected = {entry["path"]: entry for entry in manifest["datasets"].values()
                if entry.get("kind") == "project_generated_synthetic"}
    assert {f"data/{name}" for name in generated} == set(expected)
    for name, path in generated.items():
        entry = expected[f"data/{name}"]
        bundled = ROOT / entry["path"]
        assert path.read_bytes() == bundled.read_bytes()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        frame = pd.read_csv(path, sep=entry["separator"])
        assert frame.shape == (entry["rows"], entry["columns"])
