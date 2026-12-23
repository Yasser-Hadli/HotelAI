"""Essais HTTP sans simulation, avec une réservation fictive et sans journaliser la clé."""
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
BOOKING = dict(hotel="City Hotel", arrival_date="2017-07-15", lead_time=30,
               stays_in_weekend_nights=1, stays_in_week_nights=2, adults=2,
               children=0, babies=0, meal="BB", market_segment="Online TA",
               distribution_channel="TA/TO", reserved_room_type="A")


def main():
    load_dotenv(ROOT / ".env")
    base = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
    key = os.environ["API_KEY"].strip()
    revision = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=ROOT, text=True).strip()
    cases = [
        ("santé", "/health", None, 200),
        ("sans clé", "/predict", BOOKING, 401),
        ("date invalide", "/predict", BOOKING | {"arrival_date": "2026-02-30"}, 422),
        ("question", "/ask", {"question": "Que signifie is_canceled ?"}, 200),
        ("hors corpus", "/ask", {"question": "Quelle sera la météo sur Mars demain ?"}, 200),
        ("V2", "/predict", BOOKING, 200),
    ]
    success = True
    for label, path, body, expected in cases:
        start = monotonic()
        headers = {} if label == "sans clé" or body is None else {"X-API-Key": key}
        try:
            response = requests.request("POST" if body else "GET", base + path, json=body,
                                        headers=headers, timeout=(5, 600), allow_redirects=False)
            result = response.json()
            ok = response.status_code == expected
            if path == "/ask" and ok:
                ok = (result.get("abstained") is (label == "hors corpus")
                      and bool(result.get("sources")) == (label == "question"))
            if label == "V2" and ok:
                ok = type(result.get("is_canceled")) is int and result["is_canceled"] in (0, 1)
            status = response.status_code
        except requests.RequestException as exc:
            status, result, ok = None, type(exc).__name__, False
        print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                              git=revision, case=label, status=status, result=result,
                              seconds=round(monotonic() - start, 2), ok=ok),
                         ensure_ascii=False), flush=True)
        success &= ok
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
