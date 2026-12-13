import unittest
from train import ROOT, FEATURES, evaluate, pd


class EvaluationTests(unittest.TestCase):
    def test_holdout(self):
        data = pd.read_csv(ROOT / "students.csv")
        metrics, actual, predicted = evaluate(data)
        self.assertEqual(len(actual), 20)
        self.assertEqual(len(predicted), len(actual))
        self.assertLess(metrics["mse"], metrics["baseline_mse"])
        self.assertEqual(metrics["classification"]["pass"]["support"], sum(actual >= 60))

    def test_inputs_exclude_target(self):
        self.assertEqual(set(FEATURES), {"Hours_Study", "Activities", "Sleep_Hours"})
