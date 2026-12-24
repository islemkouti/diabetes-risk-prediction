from unittest import TestCase

from src.input_validation import normalize, calculate_bmi
from tests.support import PROFILES, COLUMNS

FORM = dict(age=40, taille=160, poids=64., sexe="Une femme", tabac="Non",
            coeur="Non", tension="Non", analyses="Oui", hba=5.7, unite="g/L", sucre_gl=1.26)


class Inputs(TestCase):
    def test_supported_ranges_and_nonfinite(self):
        for key, low, high in [
            ("age", 18, 80), ("taille", 120, 220), ("poids", 30, 250),
            ("hba", 3.5, 9), ("sucre_gl", .8, 3), ("sucre_mg", 80, 300)
        ]:
            form = dict(FORM, taille=165, unite="mg/dL" if key == "sucre_mg" else "g/L")
            for value in (low, high):
                with self.subTest(key=key, value=value):
                    self.assertEqual(normalize({**form, key: value})[0], "A")
            for value in (None, low-.01, high+.01, float("nan"), float("inf"), -float("inf")):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    normalize({**form, key: value})

    def test_bmi(self):
        for height, weight, expected in [(160, 64, 25), (180, 113.4, 35),
                                         (200, 40.04, 10.01), (150, 215.3025, 95.69)]:
            self.assertAlmostEqual(calculate_bmi(height, weight), expected, delta=1e-12)
        for height, weight in [(200, 40), (150, 216)]:
            with self.assertRaises(ValueError):
                calculate_bmi(height, weight)

    def test_complete_inputs_and_units(self):
        for form in (FORM, dict(FORM, unite="mg/dL", sucre_mg=126)):
            self.assertEqual(normalize(form), ("A", PROFILES[0]))

    def test_missing_and_invalid_answers(self):
        for key in FORM:
            with self.subTest(key=key), self.assertRaises(ValueError):
                normalize({k: v for k, v in FORM.items() if k != key})
            with self.subTest(invalid=key), self.assertRaises(ValueError):
                normalize({**FORM, key: "?"})

    def test_smoking(self):
        for answer, code in [("Non", 0), ("Oui", 1), ("Je ne sais pas", 1)]:
            self.assertEqual(normalize(dict(FORM, tabac=answer))[1]["smoking_history"], code)

    def test_explicit_without_labs(self):
        expected = {k: PROFILES[0][k] for k in COLUMNS["B"]}
        for data in (FORM, dict(FORM, hba=None), dict(FORM, sucre_gl=None)):
            self.assertEqual(normalize(dict(data, analyses="Non")), ("B", expected))
