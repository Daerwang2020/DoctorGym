import json
from pathlib import Path
import unittest

from clinicalworld.evidence import list_cases, load_case, SyntheticCase


class EvidenceTests(unittest.TestCase):
    def test_discovery_only_exposes_visible_fields(self):
        cases = list_cases()
        self.assertEqual([c["case_id"] for c in cases], ["routine", "missing", "repeat"])
        for case in cases:
            self.assertEqual(set(case), {"case_id", "case_version", "source", "patient", "title", "brief", "catalog"})
            self.assertEqual(case["source"], "synthetic")
            self.assertTrue(all(set(item) == {"code", "label"} for item in case["catalog"]))
        self.assertNotIn("132", json.dumps(cases))
        self.assertNotIn("131", json.dumps(cases))

    def test_request_windows_and_occurrences(self):
        case = load_case("repeat")
        for minute in [0, 5]:
            self.assertEqual(case.match("HGB", minute, 1)["released_at"], 15)
        for minute in [30, 35]:
            self.assertEqual(case.match("HGB", minute, 2)["released_at"], 45)
        for args in [("HGB", 6, 1), ("HGB", 29, 2), ("HGB", 36, 2), ("HGB", 1, 2),
                     ("HGB", 30, 1), ("HGB", 1, 0), ("PLT", 2, 1), ("HGB", True, 1)]:
            self.assertIsNone(case.match(*args), args)

    def test_missing_has_no_invented_measurement(self):
        self.assertIsNone(load_case("missing").match("HGB", 0, 1))

    def test_ambiguous_rows_are_not_replayed(self):
        fixture = Path(__file__).resolve().parents[1] / "clinicalworld/cases/routine.json"
        record = json.loads(fixture.read_text(encoding="utf-8"))
        record["evidence"].append(record["evidence"][0])
        self.assertIsNone(SyntheticCase(record).match("HGB", 1, 1))

    def test_published_objects_cannot_modify_fixture(self):
        case = load_case("routine")
        case.summary["catalog"].clear()
        case.match("HGB", 0, 1)["value"] = 0
        self.assertTrue(case.summary["catalog"])
        self.assertEqual(case.match("HGB", 0, 1)["value"], 132)

    def test_unknown_names_do_not_resolve_paths(self):
        for case_id in ["../routine", "/routine", "unknown", ["routine"], "routine.json"]:
            with self.assertRaises(KeyError):
                load_case(case_id)


if __name__ == "__main__":
    unittest.main()
