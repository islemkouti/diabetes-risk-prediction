from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "diabetes"

# Scénario A : toutes les variables
NUM_A = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
BIN_A = ["hypertension", "heart_disease"]
CAT_A = ["gender", "smoking_history"]

# Scénario B : sans les tests de laboratoire
NUM_B = ["age", "bmi"]
BIN_B = BIN_A
CAT_B = CAT_A


def get_columns(scenario):
    """Retourne (num, bin, cat) pour le scénario 'A' ou 'B'."""
    if scenario == "A":
        return NUM_A, BIN_A, CAT_A
    if scenario == "B":
        return NUM_B, BIN_B, CAT_B
    raise ValueError("scenario doit être 'A' ou 'B'")


def get_preprocessor(scenario):
    num, binary, cat = get_columns(scenario)
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
            ("bin", "passthrough", binary),
        ]
    )