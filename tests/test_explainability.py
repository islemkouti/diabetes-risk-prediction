from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.explainability import explain
from src.prediction import predict
from tests.support import ATOL, COLUMNS, PROFILES, SHAP, models


class Explanations(TestCase):
    def test_order_values_and_additivity(self):
        for (s, i), (base, contributions) in SHAP.items():
            with self.subTest(scenario=s, profile=i):
                bundle = models()[s]
                result = predict(bundle, PROFILES[i])
                exp = explain(bundle, result)
                self.assertEqual(list(result.frame), COLUMNS[s])
                self.assertEqual(exp.values.shape, (len(COLUMNS[s]),))
                self.assertAlmostEqual(exp.base, base, delta=ATOL)
                np.testing.assert_allclose(exp.values, contributions, rtol=0, atol=ATOL)
                np.testing.assert_array_equal(np.sign(exp.values), np.sign(contributions))
                np.testing.assert_array_equal(np.argsort(-abs(exp.values)), np.argsort(-np.abs(contributions)))
                steps = bundle["pipeline"].named_steps
                if s == "A":
                    self.assertEqual(exp.unit, "probabilité brute")
                    target = result.raw_probability
                else:
                    self.assertEqual(exp.unit, "log-odds")
                    target = steps["model"].decision_function(steps["prep"].transform(result.frame))[0]
                self.assertAlmostEqual(exp.base + exp.values.sum(), target, delta=ATOL)

    def test_reject_bad_shape_and_nonadditive_output(self):
        for s, bundle in models().items():
            prediction = predict(bundle, PROFILES[0])
            with patch("src.explainability.shap.TreeExplainer") as factory:
                fake = factory.return_value
                fake.shap_values.return_value = np.zeros((1, 2))
                with self.assertRaises(ValueError):
                    explain(bundle, prediction)
                fake.shap_values.return_value = np.zeros((1, 8, 2) if s == "A" else (1, 6))
                fake.expected_value = [0.]
                with self.assertRaises(AssertionError):
                    explain(bundle, prediction)
