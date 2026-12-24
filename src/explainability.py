"""SHAP contributions on the uncalibrated model output."""
from dataclasses import dataclass

import numpy as np
import shap

from .prediction import Prediction


@dataclass(frozen=True)
class Explanation:
    values: np.ndarray
    base: float
    unit: str


def explain(bundle, prediction: Prediction) -> Explanation:
    steps = bundle["pipeline"].named_steps
    z = steps["prep"].transform(prediction.frame)
    model = steps["model"]
    explainer = shap.TreeExplainer(model)
    values = np.asarray(explainer.shap_values(z))
    if prediction.scenario == "A":
        if values.shape != (*z.shape, 2):
            raise ValueError("Dimensions SHAP Random Forest inattendues.")
        values = values[:, :, 1]
        expected = prediction.raw_probability
        unit = "probabilité brute"
    else:
        expected = float(model.decision_function(z)[0])
        unit = "log-odds"
    if values.shape != z.shape or z.shape != prediction.frame.shape:
        raise ValueError("Dimensions SHAP inattendues.")
    base = float(np.asarray(explainer.expected_value).ravel()[-1])
    np.testing.assert_allclose(base + values.sum(), expected, atol=1e-5, rtol=1e-5,
                               equal_nan=False)
    return Explanation(values[0], base, unit)
