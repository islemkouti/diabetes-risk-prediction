"""Fonctions communes aux scénarios A et B."""
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    cross_validate,
    train_test_split,
)

from src.preprocessing import TARGET, encode_smoking, get_columns, get_preprocessor

RANDOM_STATE = 42
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "diabetes_clean.csv"

# Métriques calculées dans chaque pli de la validation croisée.
# zero_division=0 : un modèle qui ne prédit jamais « diabétique » (le modèle
# paresseux) obtient 0 au lieu d'un avertissement.
SCORING = {
    "recall": make_scorer(recall_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def load_clean_data(path=DATA_PATH):
    """Charge diabetes_clean.csv et applique la règle de tabagisme 0/1."""
    return encode_smoking(pd.read_csv(path))


def get_feature_columns(scenario):
    """Colonnes utilisées par le scénario 'A' ou 'B'."""
    num, binary, cat = get_columns(scenario)
    return num + binary + cat


def split_data(df, test_size=0.2, random_state=RANDOM_STATE):
    """Séparation train/test 80/20 stratifiée.

    ANCIENNE MÉTHODE, conservée pour mémoire : un seul découpage dépend trop du
    hasard (un autre random_state donnerait d'autres scores). L'encadrant
    demande la validation croisée : utiliser `cross_validate_scenario`.
    """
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


def get_cv(n_splits=5, n_repeats=3, random_state=RANDOM_STATE):
    """Validation croisée stratifiée à `n_splits` plis, répétée `n_repeats` fois.

    5 plis x 3 répétitions = 15 évaluations par modèle. Chaque patient est
    utilisé 3 fois pour le test (une fois par répétition), et la proportion de
    diabétiques est la même dans tous les plis (stratification).
    """
    return RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )


def cross_validate_scenario(model, scenario, df=None, use_smote=True, cv=None, n_jobs=-1):
    """Évalue `model` par validation croisée sur TOUT le jeu de données.

    SMOTE et le prétraitement sont dans le Pipeline : ils sont refaits sur la
    partie « apprentissage » de chaque pli, et ne voient jamais le pli de test.
    Retourne un DataFrame avec une ligne par pli et une colonne par métrique.
    """
    df = load_clean_data() if df is None else df
    cv = get_cv() if cv is None else cv
    X = df[get_feature_columns(scenario)]
    y = df[TARGET]
    pipe = build_pipeline(model, scenario, use_smote=use_smote)
    res = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, n_jobs=n_jobs)
    return pd.DataFrame({m: res[f"test_{m}"] for m in SCORING})


def summarize(results):
    """Moyenne et écart-type de chaque métrique, sur tous les plis."""
    return pd.DataFrame({"moyenne": results.mean(), "écart-type": results.std()}).round(3)
