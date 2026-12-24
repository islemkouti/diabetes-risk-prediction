from unittest import TestCase
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.modeling import load_clean_data, prepare_data
from src.prediction import predict
from tests.support import ATOL, COLUMNS, EXPECTED, PROFILES, ROOT, THRESHOLDS, models


class Predictions(TestCase):
    def test_scientific_baselines(self):
        for (s, i), (raw, calibrated, label) in EXPECTED.items():
            with self.subTest(scenario=s, profile=i):
                result = predict(models()[s], dict(reversed(PROFILES[i].items())))
                self.assertEqual(result.scenario, s)
                self.assertEqual(list(result.frame), COLUMNS[s])
                self.assertAlmostEqual(result.raw_probability, raw, delta=ATOL)
                self.assertAlmostEqual(result.calibrated_probability, calibrated, delta=ATOL)
                self.assertEqual(result.threshold, THRESHOLDS[s])
                self.assertEqual(result.predicted_class, label)

    def test_without_labs(self):
        b = models()["B"]
        for profile in PROFILES:
            before = predict(b, profile)
            for labs in [{}, dict(HbA1c_level=8.9, blood_glucose_level=299)]:
                after = predict(b, {**{k: profile[k] for k in COLUMNS["B"]}, **labs})
                self.assertEqual(after.raw_probability, before.raw_probability)
                self.assertEqual(after.calibrated_probability, before.calibrated_probability)

    def test_required_features(self):
        for s, columns in COLUMNS.items():
            for missing in columns:
                with self.subTest(s=s, missing=missing), self.assertRaises(KeyError):
                    predict(models()[s], {k: v for k, v in PROFILES[0].items() if k != missing})

    def test_invalid_scenario_at_selection(self):
        with self.assertRaises(KeyError):
            predict(models()["X"], PROFILES[0])

    def test_invalid_probability(self):
        for stage in ("pipeline", "calibrator"):
            for value in (np.nan, np.inf, -np.inf, -0.1, 1.1):
                fake = Mock()
                fake.predict_proba.return_value = np.array([[0, value]])
                with self.subTest(stage=stage, value=value), self.assertRaises(ValueError):
                    predict({**models()["A"], stage: fake}, PROFILES[0])

    def test_inclusive_threshold(self):
        for s, threshold in THRESHOLDS.items():
            for p, label in [(np.nextafter(threshold, 0), 0), (threshold, 1),
                             (np.nextafter(threshold, 1), 1)]:
                fake = Mock()
                fake.predict_proba.return_value = np.array([[1-p, p]])
                result = predict(dict(models()[s], calibrator=fake), PROFILES[0])
                self.assertEqual(result.predicted_class, label)


class ExportReferences(TestCase):
    """Export reproducibility only. These rows were available during training."""

    def test_corrected_exports(self):
        data = load_clean_data()
        for s, bundle in models().items():
            with self.subTest(scenario=s):
                x, y = prepare_data(data, s)
                ref = pd.read_csv(ROOT / "results" / f"corrected_export_reference_{s}.csv",
                                  dtype={"InputHash": str}, converters={"Raw": float, "Calibrated": float})
                self.assertEqual(len(ref), 96128)
                np.testing.assert_array_equal(ref.Row, np.arange(len(x)))
                np.testing.assert_array_equal(ref.Actual, y)
                hashes = pd.util.hash_pandas_object(x, index=False).astype(str)
                np.testing.assert_array_equal(ref.InputHash, hashes)

                # Equal allocation across actual/predicted strata includes rare errors.
                sample = ref.groupby(["Actual", "Prediction"]).sample(n=32, random_state=202395)
                self.assertEqual(len(sample), 128)
                results = [predict(bundle, row) for row in x.iloc[sample.Row].to_dict("records")]
                self.compare(s, sample, [r.raw_probability for r in results],
                             [r.calibrated_probability for r in results],
                             [r.predicted_class for r in results])

                # The public API is single-row. Exercise the same serialized components
                # in batch for the full export, following notebook 18.
                raw = bundle["pipeline"].predict_proba(x)[:, 1]
                eps = bundle["probability_clip"]
                p = np.clip(raw, eps, 1 - eps)
                logits = np.log(p / (1 - p)).reshape(-1, 1)
                prob = bundle["calibrator"].predict_proba(logits)[:, 1]
                self.compare(s, ref, raw, prob, (prob >= bundle["threshold"]).astype(int))

    def compare(self, scenario, ref, raw, prob, labels):
        raw_error = np.max(np.abs(ref.Raw.to_numpy() - raw))
        prob_error = np.max(np.abs(ref.Calibrated.to_numpy() - prob))
        mismatches = np.count_nonzero(ref.Prediction.to_numpy() != labels)
        print(f"{scenario} n={len(ref)} raw={raw_error} calibrated={prob_error} mismatches={mismatches}")
        self.assertLessEqual(raw_error, ATOL)
        self.assertLessEqual(prob_error, ATOL)
        self.assertEqual(mismatches, 0)
