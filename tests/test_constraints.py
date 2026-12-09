"""Constraint, cost, and search invariants."""

import unittest

import numpy as np
import pandas as pd

from src.actionability import load_actionability, top_actionable
from src.data import CATEGORICAL, FEATURES, NUMERIC
from src.lime_eval import aggregate_weights
from src.recourse import MatchedRandomSearch, change_cost, project_to_permitted, sparsity_count

ROOT_CONFIG = __import__("pathlib").Path(__file__).resolve().parents[1] / "config" / "actionability.yaml"


def person(**overrides) -> pd.Series:
    values = {feature: 1.0 for feature in NUMERIC}
    values.update({feature: "none" for feature in CATEGORICAL})
    values.update(
        {
            "checking_status": "<0",
            "savings_status": "<100",
            "employment": "unemployed",
            "own_telephone": "none",
            "housing": "rent",
            "duration": 30.0,
            "credit_amount": 5000.0,
            "installment_commitment": 4.0,
            "age": 40.0,
        }
    )
    values.update(overrides)
    return pd.Series(values)


class MaskTests(unittest.TestCase):
    def setUp(self):
        self.mask = load_actionability(ROOT_CONFIG)
        self.mins = {"duration": 4.0, "credit_amount": 250.0, "installment_commitment": 1.0}

    def test_partition_and_protected_attributes(self):
        actionable = set(self.mask.actionable_features())
        self.assertEqual(len(actionable), 8)
        self.assertTrue({"age", "personal_status", "foreign_worker"} <= set(self.mask.immutable))
        self.assertEqual(actionable | set(self.mask.immutable), set(FEATURES))

    def test_permitted_ranges(self):
        row = person()
        checking = self.mask.permitted("checking_status", row["checking_status"], self.mins)
        self.assertEqual(checking.levels, ("<0", "0<=X<200", ">=200"))
        self.assertNotIn("no checking", checking.levels)
        off = self.mask.permitted("checking_status", "no checking", self.mins)
        self.assertEqual(off.levels, ("no checking",))
        self.assertFalse(off.has_slack)
        savings = self.mask.permitted("savings_status", "no known savings", self.mins)
        self.assertFalse(savings.has_slack)
        employment = self.mask.permitted("employment", "unemployed", self.mins)
        self.assertEqual(employment.levels[0], "unemployed")
        self.assertEqual(employment.levels[-1], ">=7")
        at_floor = self.mask.permitted("duration", 4.0, self.mins)
        self.assertFalse(at_floor.has_slack)
        duration = self.mask.permitted("duration", 30.0, self.mins)
        self.assertEqual((duration.low, duration.high), (4.0, 30.0))
        phone_yes = self.mask.permitted("own_telephone", "yes", self.mins)
        self.assertEqual(phone_yes.levels, ("yes",))
        phone_none = self.mask.permitted("own_telephone", "none", self.mins)
        self.assertEqual(phone_none.levels, ("none", "yes"))
        housing = self.mask.permitted("housing", "rent", self.mins)
        self.assertIn("own", housing.levels)

    def test_full_k_matches_the_actionable_set(self):
        actionable = self.mask.actionable_features()
        ranking = self.mask.immutable + actionable
        chosen = top_actionable(ranking, actionable, len(actionable))
        self.assertEqual(set(chosen), set(actionable))


class CostTests(unittest.TestCase):
    def test_unchanged_row_has_zero_cost_and_sparsity(self):
        row = person()
        mads = {feature: 10.0 for feature in NUMERIC}
        self.assertEqual(change_cost(row, row, mads), 0.0)
        self.assertEqual(sparsity_count(row, row, mads, 0.01), 0)

    def test_categorical_change_and_small_numeric_change(self):
        original = person()
        edited = person(housing="own", duration=30.05)
        mads = {feature: 10.0 for feature in NUMERIC}
        self.assertAlmostEqual(change_cost(original, edited, mads), 1.005)
        self.assertEqual(sparsity_count(original, edited, mads, 0.01), 1)

    def test_projection_removes_illegal_edits(self):
        mask = load_actionability(ROOT_CONFIG)
        original = person()
        illegal = person(duration=50.0, age=18.0, checking_status="no checking")
        vary = ["duration", "checking_status"]
        permitted = mask.permitted_map(original, vary, {"duration": 4.0, "credit_amount": 250.0, "installment_commitment": 1.0})
        projected = project_to_permitted(original, illegal, vary, permitted)
        self.assertEqual(float(projected["duration"]), 30.0)
        self.assertEqual(str(projected["age"]), "40.0")
        self.assertEqual(str(projected["checking_status"]), "<0")
        self.assertEqual(mask.violations(original, projected, vary, {"duration": 4.0, "credit_amount": 250.0, "installment_commitment": 1.0}), [])


class SearchTests(unittest.TestCase):
    def test_search_picks_the_cheaper_feasible_flip_and_leaves_other_features_fixed(self):
        mask = load_actionability(ROOT_CONFIG)
        mins = {"duration": 4.0, "credit_amount": 250.0, "installment_commitment": 1.0}
        original = person()

        class FlipModel:
            def predict(self, frame):
                labels = []
                for _, row in frame.iterrows():
                    if float(row["duration"]) <= 10 or str(row["housing"]) == "own":
                        labels.append("good")
                    else:
                        labels.append("bad")
                return np.array(labels)

        vary = ["duration", "housing"]
        permitted = mask.permitted_map(original, vary, mins)
        search = MatchedRandomSearch(FlipModel(), {feature: 10.0 for feature in NUMERIC}, 30, 0.5, 0.5, 0.01)
        found = search.search(original, vary, permitted, seed=0)
        self.assertIsNotNone(found.counterfactual)
        self.assertEqual(str(found.counterfactual["housing"]), "own")
        self.assertEqual(float(found.counterfactual["duration"]), 30.0)
        self.assertEqual(float(found.counterfactual["age"]), 40.0)
        self.assertEqual(mask.violations(original, found.counterfactual, vary, mins), [])

    def test_aggregation_sums_absolute_weights_by_original_feature(self):
        weights = aggregate_weights(
            [
                ("duration <= 12.00", 0.2),
                ("12.00 < duration <= 20.00", -0.3),
                ("checking_status=<0", 0.5),
                ("age > 40.00", -0.1),
            ]
        )
        self.assertAlmostEqual(weights["duration"], 0.5)
        self.assertAlmostEqual(weights["checking_status"], 0.5)
        self.assertAlmostEqual(weights["age"], 0.1)
        self.assertAlmostEqual(weights["housing"], 0.0)


if __name__ == "__main__":
    unittest.main()
