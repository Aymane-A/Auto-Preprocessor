"""Check exact grouped and temporal partitions used by the real-data protocols.

This audits split geometry, not predictor availability or operational validity.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from nested_cv import _splits
from prepare_scientific_data import MANIFEST, ROOT, SEED, verify


def checked_hotel() -> pd.DataFrame:
    state = verify("hotel", MANIFEST["hotel"])
    if state["status"] != "verified_local":
        raise ValueError(f"Hotel input unavailable: {state}")
    return pd.read_csv(ROOT / MANIFEST["hotel"]["path"], usecols=[
        "hotel", "is_canceled", "lead_time", "arrival_date_year", "arrival_date_month",
        "arrival_date_day_of_month", "adults", "children", "meal", "agent", "adr",
        "reservation_status_date"])


def grouped_audit(hotel: pd.DataFrame) -> dict:
    sample = hotel[["hotel", "lead_time", "adr", "meal", "agent", "is_canceled"]]
    sample = sample.dropna(subset=["agent"]).sample(n=400, random_state=SEED)
    groups = sample["agent"].to_numpy()
    y = sample["is_canceled"].to_numpy()
    outer = _splits("group", 2, SEED, sample.drop(columns=["agent", "is_canceled"]), y, groups)
    folds = []
    for number, (train, valid) in enumerate(outer, 1):
        shared = set(groups[train]) & set(groups[valid])
        assert not shared, f"outer fold {number} overlaps"
        inner = _splits("group", 2, SEED, sample.iloc[train], y[train], groups[train])
        inner_shared = [len(set(groups[train][a]) & set(groups[train][b])) for a, b in inner]
        assert not any(inner_shared), f"inner fold {number} overlaps"
        folds.append({"fold": number, "outer_train_rows": len(train), "outer_valid_rows": len(valid),
                      "outer_shared_groups": len(shared), "inner_shared_groups": inner_shared})
    return {"protocol": "hotel_grouped_agent", "source_sha256": MANIFEST["hotel"]["sha256"],
            "seed": SEED, "sample_rows": len(sample), "folds": folds,
            "caution": "agent is a booking intermediary, not necessarily an independent customer or hotel"}


def temporal_audit(hotel: pd.DataFrame) -> dict:
    months = {month: index for index, month in enumerate([
        "January", "February", "March", "April", "May", "June", "July", "August",
        "September", "October", "November", "December"], 1)}
    dates = pd.to_datetime(dict(year=hotel["arrival_date_year"],
                                month=hotel["arrival_date_month"].map(months),
                                day=hotel["arrival_date_day_of_month"]), errors="coerce")
    daily = hotel.assign(when=dates).dropna(subset=["when"]).groupby("when", as_index=False).agg(
        bookings=("adr", "size"), previous_day_adr=("adr", "mean"),
        mean_lead_time=("lead_time", "mean"))
    daily = daily.sort_values("when").reset_index(drop=True)
    daily["next_day_adr"] = daily["previous_day_adr"].shift(-1)
    daily["label_day"] = daily["when"].shift(-1)
    daily = daily.dropna(subset=["next_day_adr"]).iloc[:180]
    audited_arrivals = dates.isin(daily["when"])
    status_dates = pd.to_datetime(hotel["reservation_status_date"], errors="coerce")
    later_status_rows = int((status_dates[audited_arrivals] > dates[audited_arrivals]).sum())
    when = daily["when"].to_numpy()
    horizon_days = (daily["label_day"] - daily["when"]).dt.days
    assert pd.Series(when).is_monotonic_increasing and len(set(when)) == len(when)
    outer = _splits("time", 2, SEED, daily, daily["next_day_adr"].to_numpy(), None,
                    time_gap_rows=1)
    folds = []
    for number, (train, valid) in enumerate(outer, 1):
        assert when[train].max() < when[valid].min(), f"outer fold {number} future overlaps"
        inner = _splits("time", 2, SEED, daily.iloc[train],
                        daily["next_day_adr"].to_numpy()[train], None, time_gap_rows=1)
        inner_ok = [bool(when[train][a].max() < when[train][b].min()) for a, b in inner]
        assert all(inner_ok)
        cutoff = daily.iloc[valid]["when"].min()
        label_overlap = int((daily.iloc[train]["label_day"] >= cutoff).sum())
        safe_train = train[daily.iloc[train]["label_day"].to_numpy() < cutoff]
        inner_overlap = []
        for a, b in inner:
            inner_cutoff = daily.iloc[train[b]]["when"].min()
            inner_overlap.append(int((daily.iloc[train[a]]["label_day"] >= inner_cutoff).sum()))
        folds.append({"fold": number, "train_end": str(when[train].max()),
                      "validation_start": str(when[valid].min()),
                      "train_before_validation": True, "inner_train_before_validation": inner_ok,
                      "index_gap_rows": int(valid.min() - train.max() - 1),
                      "outer_train_labels_on_or_after_validation_start": label_overlap,
                      "inner_train_labels_on_or_after_validation_start": inner_overlap,
                      "rows_removed_by_label_horizon_purge": int(len(train) - len(safe_train))})
    return {"protocol": "hotel_arrival_day_next_adr", "source_sha256": MANIFEST["hotel"]["sha256"],
            "rows": len(daily), "horizon_rows": 1, "time_gap_rows": 1,
            "observed_horizon_days": {"min": int(horizon_days.min()), "max": int(horizon_days.max())},
            "source_rows_with_status_after_arrival": later_status_rows,
            "source_rows_in_audited_days": int(audited_arrivals.sum()),
            "folds": folds,
            "predictor_availability_at_prediction": "NOT VALIDATED: no booking snapshot or event timestamp",
            "feature_availability": {
                "when": "arrival date only; not a knowledge timestamp",
                "bookings": "count of all final CSV records with this arrival date; historical as-of count unknown",
                "previous_day_adr": "mean ADR of the SAME arrival day, despite its name; transaction/booking update times unavailable",
                "mean_lead_time": "mean lead time of the SAME arrival-day cohort; cohort membership as of prediction unknown",
                "next_day_adr": "mean ADR of the next observed arrival day; label knowledge time unknown"
            },
            "target_available_at_training_cutoff": "NOT VALIDATED: target refers to following arrival day",
            "purge_or_embargo": "RESTRICTED: one-row gap removes the observed next-day label overlap at every outer and inner split; operational embargo cannot be determined without knowledge timestamps",
            "aggregation_causality": "NOT VALIDATED: full reservation table grouped by arrival date, without as-of snapshot"}


if __name__ == "__main__":
    source = checked_hotel()
    for report in (grouped_audit(source), temporal_audit(source)):
        print(json.dumps(report, ensure_ascii=False))
