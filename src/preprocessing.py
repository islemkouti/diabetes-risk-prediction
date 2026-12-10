
"""Prétraitement des données pour les scénarios A et B."""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

TARGET = "diabetes"

# Scénario A : avec les variables de laboratoire
NUM_A = [
    "age",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level"
]

BIN_A = [
    "hypertension",
    "heart_disease",
    "smoking_history"
]

CAT_A = ["gender"]

# Scénario B : sans les variables de laboratoire
NUM_B = ["age", "bmi"]

BIN_B = BIN_A.copy()
CAT_B = CAT_A.copy()


def get_columns(scenario):
    """Retourne les variables numériques, binaires et catégorielles."""

    if scenario == "A":
        return NUM_A, BIN_A, CAT_A

    if scenario == "B":
        return NUM_B, BIN_B, CAT_B

    raise ValueError("scenario doit être 'A' ou 'B'")


def get_preprocessor(scenario):
    """Construit le prétraitement du scénario demandé."""

    num, binary, cat = get_columns(scenario)

    return ColumnTransformer(
        transformers=[
            # Standardisation des variables numériques
            ("num", StandardScaler(), num),

            # Conservation des variables binaires
            ("bin", "passthrough", binary),

            # Encodage du genre : Female = 0, Male = 1
            (
                "cat",
                OrdinalEncoder(
                    categories=[["Female", "Male"]],
                    handle_unknown="error"
                ),
                cat
            ),
        ],
        remainder="drop"
    )


def get_categorical_indices(scenario):
    """Retourne les indices catégoriels nécessaires à SMOTENC."""

    num, binary, cat = get_columns(scenario)

    return list(
        range(
            len(num),
            len(num) + len(binary) + len(cat)
        )
    )
