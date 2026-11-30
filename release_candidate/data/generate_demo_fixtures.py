"""Generate deterministic, project-created CSV fixtures without external data."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 20261124


def _churn_fixture() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = 3015
    tenure = rng.integers(0, 73, size=rows)
    contracts = rng.choice(["monthly", "annual", "two_year"], size=rows,
                           p=[0.58, 0.27, 0.15])
    monthly = np.clip(rng.normal(68, 24, size=rows), 15, 150)
    churn_probability = np.clip(
        0.12 + (contracts == "monthly") * 0.32 + (tenure < 12) * 0.18,
        0.05, 0.8,
    )
    churn = np.where(rng.random(rows) < churn_probability, "yes", "no")
    dates = pd.Timestamp("2022-01-01") + pd.to_timedelta(
        rng.integers(0, 1200, size=rows), unit="D")
    monthly_text = [f"{value:.2f}".replace(".", ",") + " MAD" for value in monthly]
    monthly_text[::97] = [None] * len(monthly_text[::97])
    return pd.DataFrame({
        "id_client": [f"SYN-{index:06d}" for index in range(rows)],
        "date_inscription": dates.strftime("%d/%m/%Y"),
        "age": rng.integers(18, 81, size=rows),
        "anciennete_mois": tenure,
        "contrat": contracts,
        "internet": rng.choice(["fiber", "dsl", "none"], size=rows),
        "facture_mensuelle": monthly_text,
        "nb_appels_support": rng.poisson(1.4, size=rows),
        "mode_paiement": rng.choice(["card", "transfer", "cash"], size=rows),
        "ville": rng.choice([f"zone_{i:02d}" for i in range(1, 13)], size=rows),
        "newsletter": rng.choice(["yes", "no"], size=rows),
        "churn": churn,
    })


def _fraud_fixture() -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 1)
    rows = 1000
    amount = rng.lognormal(mean=3.0, sigma=1.25, size=rows)
    fraud_score = np.log1p(amount) + rng.normal(0, 0.8, size=rows)
    fraud = np.zeros(rows, dtype=int)
    fraud[np.argsort(fraud_score)[-100:]] = 1
    seconds = rng.integers(0, 24 * 60 * 60, size=rows)
    dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(
        rng.integers(0, 365, size=rows), unit="D")
    return pd.DataFrame({
        "transaction_id": [f"SYN-T{index:06d}" for index in range(rows)],
        "client_id": [f"SYN-C{index % 947:04d}" for index in rng.permutation(rows)],
        "date": dates.strftime("%Y-%m-%d"),
        "heure": [f"{value // 3600:02d}:{value // 60 % 60:02d}:{value % 60:02d}"
                  for value in seconds],
        "montant": amount,
        "devise": rng.choice(["USD", "EUR", "MAD"], size=rows),
        "type_transaction": rng.choice(["online", "in_person", "transfer"], size=rows),
        "lieu": rng.choice([f"zone_{i:02d}" for i in range(1, 21)], size=rows),
        "canal": rng.choice(["web", "mobile", "store"], size=rows),
        "moyen_paiement": rng.choice(["card", "wallet", "bank"], size=rows),
        "categorie_commerce": rng.choice(["food", "travel", "retail", "other"], size=rows),
        "device_utilise": rng.choice(["device_a", "device_b", "device_c"], size=rows),
        "score_risque_client": rng.integers(0, 101, size=rows),
        "is_fraud": fraud,
    })


def _housing_fixture() -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 2)
    rows = 2000
    surface = np.clip(rng.normal(105, 38, size=rows), 22, 320)
    price = rng.lognormal(mean=13.0, sigma=0.72, size=rows)
    floors = rng.integers(0, 21, size=rows).astype(float)
    return pd.DataFrame({
        "surface_m2": surface,
        "nb_pieces": rng.integers(1, 13, size=rows),
        "ville": rng.choice([f"zone_{i:02d}" for i in range(1, 9)], size=rows),
        "etat": rng.choice(["new", "good", "renovation"], size=rows,
                           p=[0.2, 0.6, 0.2]),
        "annee_construction": rng.integers(1950, 2026, size=rows),
        "ascenseur": rng.choice(["yes", "no"], size=rows),
        "parking": rng.integers(0, 4, size=rows),
        "etage": floors,
        "description": [f"synthetic home sample {index:04d}" for index in range(rows)],
        "prix_dh": price,
    })


def generate_demo_fixtures(output_dir: Path | None = None) -> dict[str, Path]:
    """Write all synthetic fixtures and return their paths."""
    destination = Path(output_dir) if output_dir is not None else Path(__file__).parent
    destination.mkdir(parents=True, exist_ok=True)
    fixtures = {
        "churn_telecom_demo.csv": (_churn_fixture(), ";"),
        "fraud_signal_demo.csv": (_fraud_fixture(), ","),
        "immobilier_demo.csv": (_housing_fixture(), ","),
    }
    result: dict[str, Path] = {}
    for filename, (frame, separator) in fixtures.items():
        path = destination / filename
        frame.to_csv(path, sep=separator, index=False, encoding="utf-8",
                     lineterminator="\n", float_format="%.8g")
        result[filename] = path
    return result


if __name__ == "__main__":
    for name, path in generate_demo_fixtures().items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{name}: {path.stat().st_size} bytes, sha256={digest}")
