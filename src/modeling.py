
"""Fonctions communes de modélisation pour les scénarios A et B."""

from pathlib import Path

import pandas as pd

from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline

from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_validate,
    cross_val_predict
)

from sklearn.metrics import (
    make_scorer,
    recall_score,
    precision_score,
    f1_score
)

from src.preprocessing import (
    TARGET,
    get_columns,
    get_preprocessor,
    get_categorical_indices
)


# Paramètres généraux
RANDOM_STATE = 42
N_SPLITS = 5

DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "diabetes_clean.csv"
)


def load_clean_data(path=DATA_PATH):
    """Charge le dataset nettoyé."""

    return pd.read_csv(path)


def get_feature_columns(scenario):
    """Retourne les variables du scénario demandé."""

    num, binary, cat = get_columns(scenario)

    return num + binary + cat


def prepare_data(df, scenario):
    """Prépare X et y sans séparation fixe train/test."""

    columns = get_feature_columns(scenario)

    X = df[columns].copy()
    y = df[TARGET].copy()

    return X, y


def get_groups(df):
    """Construit les groupes communs aux scénarios A et B."""

    X_B, _ = prepare_data(df, "B")

    return X_B.groupby(
        X_B.columns.tolist(),
        sort=False,
        dropna=False
    ).ngroup().to_numpy()

def get_cv():
    """Construit la validation croisée stratifiée groupée."""

    return StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )


def build_pipeline(model, scenario, use_smote=True):
    """Construit le pipeline de modélisation."""

    steps = [
        ("prep", get_preprocessor(scenario))
    ]

    if use_smote:

        steps.append(
            (
                "smote",
                SMOTENC(
                    categorical_features=get_categorical_indices(
                        scenario
                    ),
                    random_state=RANDOM_STATE
                )
            )
        )

    steps.append(("model", model))

    return Pipeline(steps)


# Métriques d'évaluation
SCORING = {
    "accuracy": "accuracy",

    "recall": make_scorer(
        recall_score,
        zero_division=0
    ),

    "precision": make_scorer(
        precision_score,
        zero_division=0
    ),

    "f1": make_scorer(
        f1_score,
        zero_division=0
    ),

    "roc_auc": "roc_auc",

    "average_precision": "average_precision"
}


def evaluate_model(
    model,
    df,
    scenario,
    use_smote=True,
    n_jobs=-1
):
    """Évalue un modèle par validation croisée groupée."""

    X, y = prepare_data(df, scenario)

    groups = get_groups(df)

    pipeline = build_pipeline(
        model,
        scenario,
        use_smote=use_smote
    )

    splits = list(
        get_cv().split(X, y, groups)
    )

    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=splits,
        scoring=SCORING,
        n_jobs=n_jobs,
        return_train_score=False,
        error_score="raise"
    )

    results = []

    for metric in SCORING:

        values = scores[f"test_{metric}"]

        results.append({
            "Metric": metric,
            "Mean": values.mean(),
            "Std": values.std()
        })

    return pd.DataFrame(results)


def get_oof_predictions(
    model,
    df,
    scenario,
    use_smote=True,
    method="predict",
    n_jobs=-1
):
    """Génère les prédictions OOF par validation groupée."""

    X, y = prepare_data(df, scenario)

    groups = get_groups(df)

    pipeline = build_pipeline(
        model,
        scenario,
        use_smote=use_smote
    )

    splits = list(
        get_cv().split(X, y, groups)
    )

    predictions = cross_val_predict(
        pipeline,
        X,
        y,
        cv=splits,
        method=method,
        n_jobs=n_jobs
    )

    return predictions
