from unittest.mock import patch

import numpy as np

from src.prediction import predict
from tests.support import COLUMNS, EXPECTED, Interface, PROFILES, SHAP


class Public(Interface):
    filename = "app.py"

    def fill(self, i, unit):
        a = self.app
        for key, value in {
            "sexe": ("Une femme", "Un homme")[i],
            "coeur": ("Non", "Oui")[i], "tension": ("Non", "Oui")[i],
            "tabac": ("Non", "Oui")[i], "analyses": "Oui" if unit else "Non",
        }.items():
            a.radio(key="q_" + key).set_value(value)
        for key, value in zip(("age", "taille", "poids"), [(40, 160, 64.), (65, 180, 113.4)][i]):
            a.number_input(key="q_" + key).set_value(value)
        self.refresh()
        if unit:
            a.radio(key="q_unite").set_value(unit)
            self.refresh()
            a.number_input(key="q_hba").set_value(PROFILES[i]["HbA1c_level"])
            glucose = PROFILES[i]["blood_glucose_level"]
            if unit == "g/L":
                a.number_input(key="q_sucre_gl").set_value(glucose / 100)
            else:
                a.number_input(key="q_sucre_mg").set_value(glucose)

    def disclaimer(self):
        for phrase in ("profils fictifs", "sans validation clinique", "aucun diagnostic",
                       "ni confirmer ni exclure", "apparition future"):
            self.assertIn(phrase, self.content())

    def test_startup_and_empty_questionnaire(self):
        self.disclaimer()
        self.click()
        self.assertIn("Il manque", self.app.warning[0].value)
        self.assertEqual(self.app.session_state.page, "questions")

    def test_partial_labs(self):
        self.fill(0, "g/L")
        self.app.number_input(key="q_sucre_gl").set_value(None)
        self.click()
        self.assertIn("glycémie", self.app.warning[0].value)
        self.assertIn("scénario B", self.content())
        self.assertEqual(self.app.session_state.page, "questions")

    def check_reasons(self, s, i):
        labels = dict(age="Votre âge", bmi="Votre poids", gender="Le fait",
                      hypertension="hypertension", heart_disease="cœur",
                      smoking_history="réponse sur le tabac", HbA1c_level="Votre taux d'HbA1c",
                      blood_glucose_level="Votre taux de sucre")
        blocks = [m.value for m in self.app.markdown if '<ul class="reasons"' in m.value]
        self.assertEqual(sum(b.count("<li>") for b in blocks), 3)
        weights = SHAP[s, i][1]
        for j in np.argsort(-np.abs(weights))[:3]:
            label = labels[COLUMNS[s][j]]
            direction = "Augmente" if weights[j] > 0 else "Diminue"
            self.assertTrue(any(label in b and direction in b for b in blocks), blocks)

    def check_result(self, i, unit):
        self.fill(i, unit)
        s = "A" if unit else "B"
        with patch("src.prediction.predict", wraps=predict) as spy:
            self.click()
        bundle, values = spy.call_args.args
        self.assertEqual(bundle["scenario"], s)
        self.assertEqual(values, {k: PROFILES[i][k] for k in COLUMNS[s]})
        _, probability, label = EXPECTED[s, i]
        self.disclaimer()
        self.assertEqual(self.app.expander[0].label, "Détails techniques")
        for phrase in (f"{probability:.2%}", f"Classe prédite : {label}", f"Scénario {s}",
                       ("inférieure", "atteint ou dépasse")[label], "SHAP",
                       f"{PROFILES[i]['bmi']:.2f} kg/m²"):
            self.assertIn(phrase, self.content())
        self.assertFalse(self.app.warning)
        self.check_reasons(s, i)

    def test_profile_1_gl(self):
        self.check_result(0, "g/L")

    def test_profile_1_mg(self):
        self.check_result(0, "mg/dL")

    def test_profile_1_without_labs(self):
        self.check_result(0, None)

    def test_profile_2_gl(self):
        self.check_result(1, "g/L")

    def test_profile_2_mg(self):
        self.check_result(1, "mg/dL")

    def test_profile_2_without_labs(self):
        self.check_result(1, None)

    def test_edit_and_restart(self):
        self.fill(1, "mg/dL")
        self.click()
        self.click()
        self.assertEqual(self.app.number_input(key="q_poids").value, 113.4)
        self.assertEqual(self.app.number_input(key="q_sucre_mg").value, 250)
        self.click()
        self.click(1)
        self.assertEqual(self.app.session_state.answers, {})
        self.assertEqual(self.app.session_state.page, "questions")
        self.assertNotIn("Votre résultat", self.content())
        for widget in [*self.app.radio, *self.app.number_input]:
            self.assertIsNone(widget.value)

    def test_unknown_smoking(self):
        self.fill(0, None)
        self.app.radio(key="q_tabac").set_value("Je ne sais pas")
        with patch("src.prediction.predict", wraps=predict) as spy:
            self.click()
        self.assertEqual(spy.call_args.args[1]["smoking_history"], 1)
        self.assertTrue(any("ne signifie pas" in note.value for note in self.app.info))

    def test_shap_failure(self):
        self.fill(0, None)
        with patch("src.explainability.shap.TreeExplainer", side_effect=ValueError):
            self.click()
        self.assertIn("Explication indisponible", self.app.warning[0].value)
        self.assertIn("2.93%", self.content())
        self.assertIn("Classe prédite : 0", self.content())
