"""Verify local inputs, optionally fetch exact Kaggle snapshots, and prepare audit frames.

No missing input is replaced. Downloads must match the pinned local SHA-256 before use.
Kaggle CLI and credentials are required for --download.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.datasets import load_iris

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "data/dataset_manifest.json").read_text(encoding="utf-8"))["datasets"]
SEED = 20261121


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_exact(name: str, entry: dict) -> None:
    if not entry["kind"].startswith("kaggle"):
        raise ValueError(f"{name}: no authenticated download route is declared")
    destination = ROOT / entry["path"]
    if destination.exists():
        raise FileExistsError(f"{destination} exists; verify it or move it explicitly")
    temporary_root = ROOT / "resultats"
    temporary_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temporary_root) as folder:
        command = ["kaggle", "competitions" if entry["kind"] == "kaggle_competition" else "datasets",
                   "download", "-c" if entry["kind"] == "kaggle_competition" else "-d",
                   entry["slug"], "-p", folder]
        subprocess.run(command, check=True)
        archives = list(Path(folder).glob("*.zip"))
        if len(archives) != 1:
            raise RuntimeError(f"{name}: expected exactly one Kaggle archive")
        with ZipFile(archives[0]) as archive:
            members = [m for m in archive.namelist() if Path(m).name == entry["archive_member"]]
            if len(members) != 1:
                raise RuntimeError(f"{name}: archive member missing or ambiguous")
            staged = Path(folder) / "staged.csv"
            with archive.open(members[0]) as source, staged.open("wb") as target:
                while block := source.read(1024 * 1024):
                    target.write(block)
        observed = sha256(staged)
        if observed != entry["sha256"]:
            raise ValueError(f"{name}: downloaded SHA-256 {observed} differs from pinned local snapshot; file not installed")
        destination.parent.mkdir(parents=True, exist_ok=True)
        staged.replace(destination)


def verify(name: str, entry: dict) -> dict:
    if entry["kind"] == "sklearn":
        frame = load_iris(as_frame=True).frame.rename(columns={"target": "species"})
        actual = hashlib.sha256(frame.to_csv(index=False).encode("utf-8")).hexdigest()
        if sklearn_version != entry["version"].split()[-1] or actual != entry["prepared_sha256"]:
            return {"dataset": name, "status": "bundled_version_or_hash_mismatch",
                    "sklearn_version": sklearn_version, "prepared_sha256": actual}
        return {"dataset": name, "status": "verified_bundled", "rows": len(frame),
                "columns": len(frame.columns), "sklearn_version": sklearn_version,
                "source_bytes_verified": False}
    path = ROOT / entry["path"]
    if not path.is_file():
        return {"dataset": name, "status": "missing", "path": str(path)}
    observed = sha256(path)
    if observed != entry["sha256"]:
        return {"dataset": name, "status": "hash_mismatch", "path": str(path), "sha256": observed}
    frame = pd.read_csv(path, sep=entry.get("separator", ","), low_memory=False)
    if frame.shape != (entry["rows"], entry["columns"]):
        return {"dataset": name, "status": "shape_mismatch", "shape": list(frame.shape)}
    return {"dataset": name, "status": "verified_local", "rows": len(frame),
            "columns": len(frame.columns), "sha256": observed,
            "upstream_identity_verified": False}


def prepared(name: str) -> tuple[pd.DataFrame, dict]:
    source_name = "hotel" if name.startswith("hotel_") else "stroke" if name == "stroke_rare" else name
    entry = MANIFEST[source_name]
    result = verify(source_name, entry)
    if result["status"] not in {"verified_local", "verified_bundled"}:
        raise ValueError(f"{name}: {result['status']}; no substitute permitted")
    if name == "iris":
        frame = load_iris(as_frame=True).frame.rename(columns={"target": "species"})
        return frame, {"target": "species", "task": "classification", "excluded": [], "sampling": "all rows", "seed": None}
    path = ROOT / entry["path"]
    if name == "titanic":
        columns = ["Pclass", "Sex", "Age", "Fare", "Embarked", "Survived"]
        frame = pd.read_csv(path, usecols=columns).iloc[:180]
        return frame, {"target": "Survived", "task": "classification", "excluded": ["PassengerId", "Name", "Ticket", "Cabin", "SibSp", "Parch"], "sampling": "first 180 source rows; order-dependent", "seed": None}
    if name == "hotel":
        columns = ["hotel", "lead_time", "adults", "children", "meal", "adr"]
        frame = pd.read_csv(path, usecols=columns).dropna(subset=["adr"]).iloc[:180]
        return frame, {"target": "adr", "task": "regression", "excluded": "all other 26 source columns; includes cancellation outcome, agent and dates", "sampling": "first 180 nonmissing target rows; order-dependent", "seed": None}
    if name == "hotel_group":
        frame = pd.read_csv(ROOT / MANIFEST["hotel"]["path"], usecols=[
            "hotel", "lead_time", "adr", "meal", "agent", "is_canceled"])
        frame = frame.dropna(subset=["agent"]).sample(n=400, random_state=SEED)
        return frame, {"target": "is_canceled", "task": "classification", "group": "agent",
                       "excluded": "agent from predictors; all other 26 source columns",
                       "sampling": "400 from nonmissing agent rows without replacement", "seed": SEED}
    if name == "hotel_time":
        hotel = pd.read_csv(ROOT / MANIFEST["hotel"]["path"], usecols=[
            "arrival_date_year", "arrival_date_month", "arrival_date_day_of_month",
            "adr", "lead_time"])
        months = {month: index for index, month in enumerate([
            "January", "February", "March", "April", "May", "June", "July",
            "August", "September", "October", "November", "December"], 1)}
        dates = pd.to_datetime(dict(year=hotel["arrival_date_year"],
                                    month=hotel["arrival_date_month"].map(months),
                                    day=hotel["arrival_date_day_of_month"]), errors="coerce")
        daily = hotel.assign(when=dates).dropna(subset=["when"]).groupby("when", as_index=False).agg(
            bookings=("adr", "size"), previous_day_adr=("adr", "mean"),
            mean_lead_time=("lead_time", "mean"))
        daily = daily.sort_values("when").reset_index(drop=True)
        daily["next_day_adr"] = daily["previous_day_adr"].shift(-1)
        daily = daily.dropna(subset=["next_day_adr"]).iloc[:180]
        return daily, {"target": "next_day_adr", "task": "regression", "time": "when",
                       "excluded": "outcomes and identifiers; all other source columns",
                       "sampling": "first 180 sorted arrival days with next-day label", "seed": None,
                       "operational_causality": "NOT VALIDATED; full arrival-day aggregation has no as-of snapshot"}
    if name == "stroke_rare":
        stroke = pd.read_csv(ROOT / MANIFEST["stroke"]["path"])
        frame = pd.concat([stroke.loc[stroke["stroke"] == 1].iloc[:1],
                           stroke.loc[stroke["stroke"] == 0].iloc[:59]], ignore_index=True)
        frame = frame.drop(columns=["id"])
        return frame, {"target": "stroke", "task": "classification", "excluded": ["id"],
                       "sampling": "first 1 positive and first 59 negative source records; deliberately rare-class rejection case", "seed": None}
    raise ValueError(f"{name}: no scientific preparation protocol declared")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", nargs="+", choices=[k for k, v in MANIFEST.items() if v["kind"].startswith("kaggle")])
    parser.add_argument("--prepare", nargs="+", choices=["iris", "titanic", "hotel", "hotel_group", "hotel_time", "stroke_rare"])
    parser.add_argument("--out", type=Path, default=ROOT / "resultats/scientific_data")
    args = parser.parse_args()
    for name in args.download or []:
        download_exact(name, MANIFEST[name])
    results = [verify(name, entry) for name, entry in MANIFEST.items()]
    for result in results:
        print(json.dumps(result, ensure_ascii=False), flush=True)
    if args.prepare:
        args.out.mkdir(parents=True, exist_ok=True)
        for name in args.prepare:
            frame, protocol = prepared(name)
            output = args.out / f"{name}.csv"
            frame.to_csv(output, index=False)
            print(json.dumps({"dataset": name, "prepared": str(output), "rows": len(frame),
                              "columns": len(frame.columns), "sha256": sha256(output),
                              "protocol": protocol}, ensure_ascii=False), flush=True)
    return int(any(item["status"] not in {"verified_local", "verified_bundled"} for item in results))


if __name__ == "__main__":
    raise SystemExit(main())
