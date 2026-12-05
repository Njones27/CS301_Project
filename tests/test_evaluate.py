"""Phase 4 metric checks using synthetic labels only."""

import unittest

from routing.evaluate import (
    accuracy,
    confusion_matrix,
    macro_f1,
    most_confused_pairs,
    per_intent_metrics,
)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.actual = ["a", "a", "a", "b", "b"]
        self.predicted = ["a", "b", "b", "a", "b"]
        self.labels = ["b", "a", "c"]

    def test_macro_f1_weights_every_intent_equally(self):
        self.assertAlmostEqual(macro_f1(self.actual, self.predicted, self.labels), 4 / 15)
        self.assertEqual(macro_f1(["a"], ["a"], ["a", "b"]), 0.5)
        self.assertEqual(accuracy(self.actual, self.predicted), 0.4)

    def test_per_intent_metrics_include_missing_intents(self):
        metrics = per_intent_metrics(self.actual, self.predicted, self.labels)
        self.assertEqual(list(metrics), self.labels)
        self.assertEqual(metrics["a"], {"precision": 0.5, "recall": 1 / 3, "f1": 0.4, "support": 3})
        self.assertEqual(metrics["c"], {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0})

    def test_confusion_matrix_keeps_label_order_and_direction(self):
        self.assertEqual(
            confusion_matrix(self.actual, self.predicted, self.labels),
            [[1, 1, 0], [2, 1, 0], [0, 0, 0]],
        )
        self.assertEqual(
            most_confused_pairs(self.actual, self.predicted, self.labels),
            [("a", "b", 2), ("b", "a", 1)],
        )

    def test_confusion_pair_limit_and_ties(self):
        self.assertEqual(most_confused_pairs(["b", "a"], ["a", "b"], self.labels, 1), [("a", "b", 1)])
        self.assertEqual(most_confused_pairs(["a"], ["a"], self.labels), [])

    def test_rejects_bad_inputs(self):
        for actual, predicted, labels in [
            ([], [], self.labels),
            (["a"], [], self.labels),
            (["a"], ["unknown"], self.labels),
            (["a"], ["a"], ["a", "a"]),
        ]:
            with self.subTest(actual=actual, predicted=predicted, labels=labels):
                with self.assertRaises(ValueError):
                    macro_f1(actual, predicted, labels)
