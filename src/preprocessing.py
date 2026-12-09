from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "diabetes"

# Tabagisme : règle demandée par l'encadrant.
#   a déjà fumé (current, former, not current, ever)  -> never_smoked = 0
#   n'a jamais fumé (never)                            -> never_smoked = 1
# Les patients dont le tabagisme est inconnu ne sont ni supprimés ni inventés :
# ils reçoivent smoking_unknown = 1 (et never_smoked = 0).
SMOKING_NEVER = {"never"}
SMOKING_UNKNOWN = {"unknown", "no info"}

# Scénario A : toutes les variables
NUM_A = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
BIN_A = ["hypertension", "heart_disease", "never_smoked", "smoking_unknown"]
CAT_A = ["gender"]

# Scénario B : sans les tests de laboratoire
NUM_B = ["age", "bmi"]
BIN_B = BIN_A
CAT_B = CAT_A


def encode_smoking(df):
    """Remplace `smoking_history` (6 modalités) par deux colonnes 0/1.

    Règle ligne par ligne, sans rien apprendre sur les données : elle peut donc
    être appliquée avant la validation croisée sans fuite de données, et la
    même fonction servira dans l'application.
    """
    df = df.copy()
    smoking = df["smoking_history"].str.strip().str.lower()
    df["never_smoked"] = smoking.isin(SMOKING_NEVER).astype(int)
    df["smoking_unknown"] = smoking.isin(SMOKING_UNKNOWN).astype(int)
    return df.drop(columns="smoking_history")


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
