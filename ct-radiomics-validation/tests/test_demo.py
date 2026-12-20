"""Small checks for leakage, split coverage and matched binary outcomes."""

import unittest

import numpy as np
from sklearn.base import clone

from radiomics_demo.cohorts import FEATURES, aggregate, check_sites, simulate_nodes
from radiomics_demo.model import evaluate, fit_development, make_search
from radiomics_demo.readers import paired_summary, simulate_reads


class PatientTests(unittest.TestCase):
    def setUp(self):
        self.nodes = simulate_nodes("A", 20, seed=7)

    def test_means_keep_one_row_per_case(self):
        self.nodes.loc[:1, FEATURES[0]] = [1, 3]
        X, y = aggregate(self.nodes)
        self.assertEqual(len(y), 20)
        self.assertEqual(X.iloc[0, 0], 2)
        self.assertTrue(X.index.is_unique and X.index.equals(y.index))
        self.assertEqual(list(X), FEATURES)

    def test_inconsistent_labels_are_rejected(self):
        self.nodes.loc[0, "target"] = 1 - self.nodes.loc[0, "target"]
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            aggregate(self.nodes)

    def test_duplicate_node_is_rejected(self):
        self.nodes.loc[1, "node"] = self.nodes.loc[0, "node"]
        with self.assertRaisesRegex(ValueError, "Duplicate node"):
            aggregate(self.nodes)

    def test_overlap_and_schema_checks(self):
        X, _ = aggregate(self.nodes)
        other, _ = aggregate(simulate_nodes("B", 20, seed=8))
        check_sites(X, other)
        with self.assertRaisesRegex(ValueError, "both cohorts"):
            check_sites(X, X)
        with self.assertRaisesRegex(ValueError, "feature names"):
            check_sites(X, other.assign(target=0))


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = aggregate(simulate_nodes("A", 500, seed=2026))
        cls.model, cls.oof, cls.folds = fit_development(cls.X, cls.y)

    def test_one_oof_probability_per_case(self):
        self.assertEqual(sum(f["test_n"] for f in self.folds), len(self.X))
        self.assertEqual(len(self.folds), 5)
        self.assertEqual(self.oof.shape, (len(self.X),))
        self.assertTrue(np.all((self.oof >= 0) & (self.oof <= 1)))

    def test_case_order_must_match(self):
        with self.assertRaisesRegex(ValueError, "aligned"):
            fit_development(self.X, self.y.iloc[::-1])

    def test_preprocessing_is_learned_from_training_rows(self):
        search = make_search(42)
        train, validation = next(search.cv.split(self.X, self.y))
        X = self.X.copy()
        X.iloc[validation, 0] = 1e5
        pipe = clone(search.estimator).fit(X.iloc[train], self.y.iloc[train])
        pipe.predict_proba(X.iloc[validation])
        expected = X.iloc[train].median().to_numpy()
        np.testing.assert_allclose(pipe["impute"].statistics_, expected)
        self.assertLess(abs(pipe["scale"].mean_[0]), 2.0)

    def test_external_scoring_does_not_refit(self):
        external, _ = aggregate(simulate_nodes("B", 180, seed=2027))
        before = self.model.predict_proba(self.X).copy()
        _ = self.model.predict_proba(external * 10 + 3)
        np.testing.assert_allclose(self.model.predict_proba(self.X), before)


class MetricsTests(unittest.TestCase):
    def test_probability_shift_can_leave_ranking_unchanged(self):
        y = [0, 0, 1, 1]
        base = evaluate(y, [0.1, 0.3, 0.7, 0.9])
        shifted = evaluate(y, [0.2, 0.4, 0.8, 1.0])
        self.assertEqual(base["auc"], shifted["auc"])
        self.assertAlmostEqual(shifted["observed_fraction"], 0.5)
        self.assertAlmostEqual(shifted["mean_probability"], 0.6)
        self.assertAlmostEqual(shifted["predicted_minus_observed"], 0.1)
        self.assertGreater(shifted["brier"], base["brier"])

    def test_invalid_inputs_are_rejected(self):
        for y, p in [([1, 1], [0.5, 0.8]), ([0, 1], [0.5]),
                     ([0, 1], [np.nan, 0.8]), ([0, 1], [-0.1, 0.8])]:
            with self.subTest(y=y, p=p), self.assertRaises(ValueError):
                evaluate(y, p)


class ReaderTests(unittest.TestCase):
    def test_direction_and_denominator(self):
        r = paired_summary([1, 0, 0, 1], [0, 1, 0, 1], [1, 0, 1, 1])
        self.assertEqual((r["corrected"], r["reversed"]), (2, 1))
        self.assertEqual(r["delta"], 0.25)
        self.assertAlmostEqual(r["accuracy_after"] - r["accuracy_before"], r["delta"])

    def test_exact_test_counts_only_changed_decisions(self):
        # Four improvements, no reversals and two unchanged decisions.
        r = paired_summary([1] * 6, [0, 0, 0, 0, 1, 0], [1, 1, 1, 1, 1, 0])
        self.assertAlmostEqual(r["mcnemar_p"], 2 / 16)

    def test_no_changes(self):
        self.assertEqual(paired_summary([1, 0], [0, 0], [0, 0])["mcnemar_p"], 1)

    def test_invalid_readings(self):
        with self.assertRaises(ValueError):
            paired_summary([0, 1], [1], [0, 1])
        with self.assertRaises(ValueError):
            simulate_reads([0, 1], [0.4, np.nan])


if __name__ == "__main__":
    unittest.main()
