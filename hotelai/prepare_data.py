"""Préparer les exemples SFT à partir du CSV Hotel Booking Demand."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

SEED = 42
VAL_START = pd.Timestamp("2016-11-01")
TEST_START = pd.Timestamp("2017-02-01")
SYSTEM = (
    "Tu es un assistant d'analyse de réservation hôtelière. "
    "À partir des caractéristiques connues à la réservation, prédis si elle "
    "sera annulée ou non honorée. Réponds exclusivement avec un JSON "
    'de la forme {"is_canceled": 0} ou {"is_canceled": 1}.'
)
FIELDS = (
    "hotel", "arrival_date", "lead_time", "stays_in_weekend_nights",
    "stays_in_week_nights", "adults", "children", "babies", "meal",
    "market_segment", "distribution_channel", "reserved_room_type",
)
INTEGER_FIELDS = {
    "lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
    "adults", "children", "babies",
}
REQUIRED = set(FIELDS) - {"arrival_date"} | {
    "arrival_date_year", "arrival_date_month", "arrival_date_day_of_month",
    "reservation_status_date", "is_canceled",
}


def make_example(row: pd.Series) -> dict:
    """Construire un prompt fixe et un label réel du CSV, jamais une annotation inventée."""
    record = {}
    for name in FIELDS:
        value = row[name]
        if name == "arrival_date":
            value = value.strftime("%Y-%m-%d")
        elif name in INTEGER_FIELDS:
            value = None if pd.isna(value) else int(value)
        record[name] = value
    prompt = "Réservation : " + json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    answer = json.dumps({"is_canceled": int(row["is_canceled"])})
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
    ]}


def prepare(csv_path: Path, output: Path, sizes: dict[str, int]) -> dict:
    df = pd.read_csv(csv_path)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")
    if df["is_canceled"].isna().any() or not set(df["is_canceled"].unique()) <= {0, 1}:
        raise ValueError("La cible doit être complète et binaire.")
    raw_count = len(df)
    exact_duplicate_count = int(df.duplicated().sum())
    # Une seule occurrence des lignes intégralement identiques pour ce pilote.
    # Sans ID de réservation, ce n'est PAS une preuve de doublon métier.
    df = df.drop_duplicates().copy()
    df["arrival_date"] = pd.to_datetime(
        df["arrival_date_year"].astype(str) + " " + df["arrival_date_month"] + " "
        + df["arrival_date_day_of_month"].astype(str),
        format="%Y %B %d", errors="raise",
    )
    df["booking_date_est"] = df["arrival_date"] - pd.to_timedelta(df["lead_time"], unit="D")
    df["outcome_date"] = pd.to_datetime(df["reservation_status_date"], errors="raise")
    if (df["outcome_date"] < df["booking_date_est"]).any():
        raise ValueError("Date d'issue antérieure à la date de réservation estimée.")
    # Les statuts finaux servent au découpage uniquement, jamais au prompt.
    dates, outcomes = df["booking_date_est"], df["outcome_date"]
    partitions = {
        "train": df[(dates < VAL_START) & (outcomes < VAL_START)],
        "validation": df[(dates >= VAL_START) & (dates < TEST_START) & (outcomes < TEST_START)],
        "test": df[dates >= TEST_START],
    }
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "source_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "source_rows": raw_count,
        "exact_duplicate_rows_removed_for_pilot": exact_duplicate_count,
        "seed": SEED,
        "validation_start": str(VAL_START.date()),
        "test_start": str(TEST_START.date()),
        "fields": list(FIELDS),
        "rows_eligible": sum(len(p) for p in partitions.values()),
        "partitions": {},
    }
    for name, part in partitions.items():
        # Échantillon reproductible sans suréchantillonnage des classes.
        selected = part.sample(n=min(sizes[name], len(part)), random_state=SEED)
        path = output / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for _, row in selected.iterrows():
                f.write(json.dumps(make_example(row), ensure_ascii=False) + "\n")
        report["partitions"][name] = {
            "eligible_rows": len(part), "examples": len(selected),
            "label_counts": {str(k): int(v) for k, v in selected["is_canceled"].value_counts().items()},
            "booking_date_min": str(selected["booking_date_est"].min().date()),
            "booking_date_max": str(selected["booking_date_est"].max().date()),
        }
    (output / "manifest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=Path("data/raw/hotel_bookings.csv"))
    p.add_argument("--out", type=Path, default=Path("data/prepared"))
    p.add_argument("--train", type=int, default=3000)
    p.add_argument("--validation", type=int, default=500)
    p.add_argument("--test", type=int, default=500)
    args = p.parse_args()
    sizes = {s: getattr(args, s) for s in ("train", "validation", "test")}
    if min(sizes.values()) <= 0:
        p.error("Les trois tailles doivent être positives.")
    print(json.dumps(prepare(args.csv, args.out, sizes), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
