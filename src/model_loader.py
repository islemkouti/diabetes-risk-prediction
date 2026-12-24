"""Load the corrected exports only after checking their runtime and integrity."""
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import joblib

MODELS = Path(__file__).resolve().parents[1] / "models" / "corrected"
THRESHOLDS = {"A": 0.1770835239259069, "B": 0.06608347424615926}
COMMON = ["hypertension", "heart_disease", "smoking_history", "gender"]
FEATURES = {
    "A": ["age", "bmi", "HbA1c_level", "blood_glucose_level", *COMMON],
    "B": ["age", "bmi", *COMMON],
}


def load_models():
    manifest = json.loads((MODELS / "model_metadata.json").read_text(encoding="utf-8"))
    if not platform.python_version() == manifest["python"] == "3.14.4":
        raise RuntimeError("Python 3.14.4 requis.")
    packages = manifest["packages"]
    required = {"numpy", "pandas", "scikit-learn", "imbalanced-learn", "joblib",
                "scipy", "shap", "matplotlib", "xgboost"}
    if not required.issubset(packages) or manifest["strategy"] != "class_age":
        raise RuntimeError("Manifeste incompatible.")
    for package, expected in packages.items():
        if version(package) != expected:
            raise RuntimeError(f"{package} {expected} requis.")

    thresholds = {m["scenario"]: m["threshold"] for m in manifest["models"]}
    if thresholds != THRESHOLDS or len(manifest["models"]) != len(THRESHOLDS):
        raise RuntimeError("Seuils du manifeste incompatibles.")
    bundles = {}
    for scenario, threshold in thresholds.items():
        path = MODELS / f"model_{scenario}.joblib"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["sha256"][scenario]:
                raise RuntimeError(f"Empreinte du modèle {scenario} incorrecte.")
            stream.seek(0)
            bundle = joblib.load(stream)
        if (bundle["scenario"] != scenario
                or bundle["strategy"] != "class_age"
                or bundle["calibration_method"] != "logit_sigmoid"
                or list(bundle["feature_columns"]) != FEATURES[scenario]
                or not 0 <= bundle["threshold"] <= 1
                or bundle["threshold"] != threshold
                or not 0 < bundle["probability_clip"] < 0.5):
            raise RuntimeError(f"Métadonnées du modèle {scenario} incompatibles.")
        bundles[scenario] = bundle
    return bundles
