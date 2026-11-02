"""Fonctions communes aux scénarios A et B."""
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

from src.preprocessing import TARGET, get_columns, get_preprocessor

RANDOM_STATE = 42
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "diabetes_clean.csv"


def load_clean_data(path=DATA_PATH):
    return pd.read_csv(path)


def get_feature_columns(scenario):
    """Colonnes utilisées par le scénario 'A' ou 'B'."""
    num, binary, cat = get_columns(scenario)
    return num + binary + cat


def split_data(df, test_size=0.2, random_state=RANDOM_STATE):
    """Séparation train/test stratifiée, identique pour tout le monde."""
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


def build_pipeline(model, scenario, use_smote=True):
    """Prétraitement -> (SMOTE) -> modèle, pour le scénario demandé."""
    steps = [("prep", get_preprocessor(scenario))]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    steps.append(("model", model))
    return Pipeline(steps)