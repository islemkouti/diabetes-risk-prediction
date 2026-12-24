"""Independent fixtures captured from scientific revision 202395d."""
from functools import cache
from pathlib import Path
from unittest import TestCase

from streamlit.testing.v1 import AppTest
from src.model_loader import load_models

ROOT = Path(__file__).resolve().parents[1]
models = cache(load_models)
# Absolute tolerances allow float64 roundoff only, even near zero.
ATOL = 1e-12
PROFILES = [
    dict(age=40., gender="Female", bmi=25., smoking_history=0, hypertension=0,
         heart_disease=0, HbA1c_level=5.7, blood_glucose_level=126),
    dict(age=65., gender="Male", bmi=35., smoking_history=1, hypertension=1,
         heart_disease=1, HbA1c_level=8.2, blood_glucose_level=250),
]
COLUMNS = {
    "A": "age bmi HbA1c_level blood_glucose_level hypertension heart_disease smoking_history gender".split(),
    "B": "age bmi hypertension heart_disease smoking_history gender".split(),
}
THRESHOLDS = {"A": 0.1770835239259069, "B": 0.06608347424615926}
# (scenario, profile index) -> raw, calibrated, class
EXPECTED = {
    ("A", 0): (0.36558146705361105, 0.011701036137176832, 0),
    ("A", 1): (0.9913244803776484, 0.9991283521111969, 1),
    ("B", 0): (0.373361595674623, 0.029337547562108556, 0),
    ("B", 1): (0.9309689424150447, 0.6199199837960531, 1),
}
# Base value and ordered feature contributions, before calibration.
SHAP = {
    ("A", 0): (0.5741741220039946, [
        -0.0043100963322969576,
        -0.09500044291435791,
        -0.026852415724911705,
        -0.0358041840587351,
        -0.022950589330926956,
        -0.010108126849607733,
        0.002332558288464316,
        -0.0158993580280115,
    ]),
    ("A", 1): (0.5741741220039946, [
        0.0200546129681292,
        0.027882749098385354,
        0.1735057433775242,
        0.1354784106863493,
        0.0338996078043815,
        0.025561357663269776,
        -0.0003146298632563911,
        0.0010825066388703533,
    ]),
    ("B", 0): (0.3416956239901683, [
        -0.055488780837429835,
        -0.49379295097644305,
        -0.1369791775744703,
        -0.07488049641886144,
        0.033765605974965335,
        -0.1321421153603525,
    ]),
    ("B", 1): (0.3416956239901683, [
        0.4908792805386169,
        0.5327756723516484,
        0.5210885449926906,
        0.6110499869300456,
        -0.01820308049728806,
        0.1223833757774103,
    ]),
}


class Interface(TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(ROOT / self.filename), default_timeout=60)
        self.refresh()

    def refresh(self):
        self.app.run()
        self.assertFalse([e.message for e in self.app.exception])
        self.assertFalse([e.value for e in self.app.error])

    def click(self, index=0):
        self.app.button[index].click()
        self.refresh()

    def content(self):
        return " ".join(m.value for m in self.app.markdown)
