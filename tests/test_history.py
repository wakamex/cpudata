import json
import os
import tempfile
import unittest
from pathlib import Path

import history
from passmark import Chip


def chip(brand, model, score, price):
    return Chip(None, brand, model, score, price)


class HistoryTests(unittest.TestCase):
    def test_the_fastest_chip_within_budget_wins_and_the_cheaper_one_on_a_tie(self):
        chips = [chip("AMD", "slow", 10, 90.0), chip("AMD", "dear", 20, 150.0), chip("AMD", "cheap", 20, 120.0),
                 chip("Intel", "over", 30, 150.01)]
        best = history.budget_entry(chips, "2026-12-04")["best"]
        self.assertEqual({"AMD": {"model": "cheap", "score": 20, "price": 120.0}}, best["150"])
        self.assertEqual("over", best["300"]["Intel"]["model"])

    def test_a_month_with_no_price_change_is_frozen(self):
        june = [chip("AMD", "a", 10, 90.0), chip("Intel", "b", 20, 150.0)]
        self.assertTrue(history.frozen([chip("AMD", "a", 11, 90.0), chip("Intel", "b", 20, 150.0)], june))
        self.assertFalse(history.frozen([chip("AMD", "a", 10, 91.0), chip("Intel", "b", 20, 150.0)], june))
        self.assertFalse(history.frozen(june, []))

    def test_a_repeated_day_replaces_its_score_and_drops_other_methods(self):
        chips = [chip("AMD", "a", 20, 50.0), chip("AMD", "b", 60, 100.0), chip("Intel", "c", 65, 150.0), chip("Intel", "d", 90, 250.0),
                 chip("Intel", "e", 10, 220.0)]
        back = os.getcwd()
        with tempfile.TemporaryDirectory() as folder:
            os.chdir(folder)
            self.addCleanup(os.chdir, back)
            Path("docs").mkdir()
            history.SCORES.write_text(json.dumps([{"date": "2026-12-01", "amd_var": 1, "intel_var": 1, "method": "older"}]))
            history.add_day(chips, "2026-12-22")
            history.add_day(chips, "2026-12-23")
            days = history.add_day(chips, "2026-12-23")
            self.assertEqual(["2026-12-22", "2026-12-23"], [entry["date"] for entry in days])
            self.assertEqual(days, json.loads(history.SCORES.read_text()))
            self.assertEqual(["2026-12-22"], [entry["date"] for entry in json.loads(history.BUDGET_WINNERS.read_text())])
            os.chdir(back)


if __name__ == "__main__":
    unittest.main()
