import json
import unittest
from pathlib import Path

from hotelai.prepare_data import FIELDS, SYSTEM

ROOT = Path(__file__).resolve().parents[1] / "data" / "prepared"
FORBIDDEN = {"is_canceled", "reservation_status", "reservation_status_date",
             "assigned_room_type", "booking_changes", "deposit_type",
             "required_car_parking_spaces", "days_in_waiting_list"}


def parse(name):
    return [json.loads(line) for line in (ROOT / (name + ".jsonl")).read_text(encoding="utf-8").splitlines()]


class PreparedDataTests(unittest.TestCase):
    def test_manifest(self):
        manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["source_rows"], 119390)
        for name, expected in [("train", 3000), ("validation", 500), ("test", 500)]:
            rows = parse(name)
            self.assertEqual(len(rows), expected)
            self.assertEqual(len(rows), manifest["partitions"][name]["examples"])

    def test_schema_and_no_leakage(self):
        for name in ("train", "validation", "test"):
            for row in parse(name):
                messages = row["messages"]
                self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant"])
                self.assertEqual(messages[0]["content"], SYSTEM)
                fields = json.loads(messages[1]["content"].removeprefix("Réservation : "))
                self.assertEqual(set(fields), set(FIELDS))
                self.assertFalse(set(fields) & FORBIDDEN)
                label = json.loads(messages[2]["content"])
                self.assertEqual(set(label), {"is_canceled"})
                self.assertIn(label["is_canceled"], [0, 1])

    def test_no_prompt_overlap_between_partitions(self):
        groups = [{r["messages"][1]["content"] for r in parse(name)} for name in ("train", "validation", "test")]
        self.assertFalse(groups[0] & groups[1])
        self.assertFalse(groups[0] & groups[2])
        self.assertFalse(groups[1] & groups[2])

    def test_ordered_booking_dates(self):
        m = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))["partitions"]
        self.assertLess(m["train"]["booking_date_max"], m["validation"]["booking_date_min"])
        self.assertLess(m["validation"]["booking_date_max"], m["test"]["booking_date_min"])


if __name__ == "__main__":
    unittest.main()
