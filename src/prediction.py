"""Inference with the exported pipeline and logit-sigmoid calibrator."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Prediction:
    scenario: str
    frame: pd.DataFrame
    raw_probability: float
    calibrated_probability: float
    threshold: float
    predicted_class: int


def predict(bundle, values) -> Prediction:
    frame = pd.DataFrame([values]).loc[:, bundle["feature_columns"]]
    raw = bundle["pipeline"].predict_proba(frame)[:, 1]
    if not 0 <= raw[0] <= 1:
        raise ValueError("Probabilité brute invalide.")
    eps = bundle["probability_clip"]
    p = np.clip(raw, eps, 1 - eps)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    probability = float(bundle["calibrator"].predict_proba(logit)[0, 1])
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Probabilité calibrée invalide.")
    threshold = float(bundle["threshold"])
    return Prediction(bundle["scenario"], frame, float(raw[0]), probability,
                      threshold, int(probability >= threshold))
