import json
from unittest.mock import patch

import numpy as np
import pandas as pd

from tests.support import ATOL, EXPECTED, Interface, ROOT, SHAP, THRESHOLDS


class Scientific(Interface):
    filename = "app_scientific.py"

    def charts(self):
        return [json.loads(c.proto.spec) for c in self.app.get("vega_lite_chart")]

    def test_startup(self):
        self.assertIn("intégrité vérifiée", self.app.sidebar.success[0].value)
        self.assertEqual(self.app.radio(key="mode").value, "A")

    def simulate(self, mode):
        self.app.radio(key="mode").set_value(mode)
        self.refresh()
        self.click()
        expected = []
        for s in mode:
            expected.extend([f"{EXPECTED[s, 0][1]:.2%}", f"{THRESHOLDS[s]:.2%}"])
        self.assertEqual([m.value for m in self.app.metric], expected)
        self.assertEqual(len(self.app.dataframe), len(mode))
        charts = self.charts()
        self.assertEqual(len(charts), 2 * len(mode))
        for j, s in enumerate(mode):
            table = self.app.dataframe[j].value
            weights = SHAP[s, 0][1]
            np.testing.assert_allclose(table.SHAP, sorted(weights, key=abs, reverse=True),
                                       rtol=0, atol=ATOL)
            self.assertEqual(charts[2*j]["layer"][1]["mark"]["type"], "rule")
            self.assertEqual(charts[2*j+1]["encoding"]["x"]["field"], "SHAP")

    def test_scenario_a(self):
        self.simulate("A")

    def test_scenario_b(self):
        self.simulate("B")

    def test_comparison(self):
        self.simulate("AB")

    def navigate(self, page):
        self.app.sidebar.radio[0].set_value(page)
        self.refresh()

    def test_performance_and_age(self):
        self.navigate("Performances et limites")
        self.assertEqual(len(self.app.dataframe), 2)
        for j, suffix in enumerate(("summary", "age")):
            source = pd.read_csv(ROOT / "results" / f"correction_weight_{suffix}.csv")
            expected = source[source.Strategy == "class_age"].reset_index(drop=True)
            pd.testing.assert_frame_equal(self.app.dataframe[j].value.reset_index(drop=True), expected)
        charts = self.charts()
        self.assertEqual(len(charts), 4)
        for matrix in charts[1:3]:
            self.assertEqual(matrix["layer"][0]["mark"]["type"], "rect")
            self.assertEqual(matrix["layer"][1]["encoding"]["text"]["field"], "Effectif")
        self.assertEqual(charts[-1]["encoding"]["x"]["field"], "Age")

    def test_global_shap(self):
        self.navigate("Explicabilité globale")
        source = pd.read_csv(ROOT / "results" / "corrected_shap_global.csv")
        pd.testing.assert_frame_equal(self.app.dataframe[0].value, source)
        self.assertEqual([c["encoding"]["x"]["field"] for c in self.charts()], ["MeanAbsSHAP"] * 2)

    def test_persistence_and_reset(self):
        self.app.number_input(key="_age").set_value(65.)
        self.refresh()
        self.navigate("Performances et limites")
        self.navigate("Simulation")
        self.assertEqual(self.app.number_input(key="_age").value, 65.)
        self.click()
        self.assertTrue(self.app.metric)
        self.click(1)
        self.assertEqual(self.app.number_input(key="_age").value, 40.)
        self.assertFalse(self.app.metric)

    def test_shap_failure(self):
        with patch("src.explainability.shap.TreeExplainer", side_effect=ValueError):
            self.click()
        self.assertIn("Explication SHAP indisponible", self.app.warning[-1].value)
        self.assertEqual(self.app.metric[0].value, "1.17%")
