import unittest
import json
from pathlib import Path
import pandas as pd
from pandas.testing import assert_frame_equal
from drift_replay import COLS, choose, features, recent_rate


def sample():
    return pd.DataFrame([
        [1, 1, "2023-10-01", "Risk 1", "restaurant", "Fail"],
        [2, 1, "2023-12-02", "Risk 2", "restaurant", "Pass"],
        [3, 1, "2024-01-01", "Risk 3", "other", "Pass"],
        [4, 1, "2024-01-15", "Risk 3", "other", "Fail"],
        [5, 2, "2024-01-06", "Risk 1", "restaurant", "Fail"],
        [6, 1, "2024-01-15", "Risk 2", "other", "Pass"],
    ], columns=["inspection_id", "license_", "inspection_date", "risk", "facility_type", "results"])


class DriftTests(unittest.TestCase):
    def test_month_start_cutoff_no_current_data(self):
        d = features(sample(), 30).set_index("inspection_id")
        self.assertEqual(d.loc[3, "risk"], "1")
        self.assertEqual(d.loc[4, "prior_fail"], 1)
        self.assertEqual(d.loc[4, "last_fail"], 1)
        self.assertEqual(d.loc[5, "risk"], "Unknown")
        self.assertEqual(d.loc[5, "has_history"], 0)
        self.assertNotIn(6, d.index)

    def test_future_and_current_changes_do_not_alter_features(self):
        x = sample()
        changed = x.copy()
        dates = changed.inspection_date >= "2023-12-02"
        changed.loc[dates, "risk"] = "Risk 2"
        changed.loc[dates, "results"] = "Fail"
        assert_frame_equal(features(x, 30).set_index("inspection_id").loc[[3, 4, 5], COLS],
                           features(changed, 30).set_index("inspection_id").loc[[3, 4, 5], COLS])

    def test_trigger_choice_ignores_holdout(self):
        rows = [{"month":"2025-12","a":4,"a_update":True,"b":4,"b_update":False},
                {"month":"2026-01","a":900,"a_update":False,"b":0,"b_update":False}]
        self.assertEqual(choose(rows, ["a","b"]), "b")

    def test_small_drift_batch_abstains(self):
        self.assertIsNone(recent_rate(features(sample(),30),pd.Timestamp("2024-02-01")))

    def test_saved_holdout_budget_and_policy_gate(self):
        data = json.loads(Path(__file__).with_name("drift_results.json").read_text())
        selected = f"drift_{data['chosen_threshold']:.3f}"
        for section in ("holdout", "sensitivity"):
            result = data[section]
            self.assertEqual(len(result["monthly"]), 11)
            self.assertEqual(sum(r["slots"] for r in result["monthly"]), 1180)
            for row in result["monthly"]:
                self.assertEqual(row["slots"], int(row["eligible"] * .20))
                self.assertTrue(all(0 <= row[k] <= row["slots"] for k in ("fixed", "monthly", selected)))
            self.assertFalse(result["meets_target"])
