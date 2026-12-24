"""Public questionnaire normalization. Bounds describe model support only."""
from decimal import Decimal
from math import isfinite


def bounded(value, low, high, label):
    if (type(value) not in (int, float) or not isfinite(value)
            or not low <= value <= high):
        raise ValueError(f"{label} doit être compris entre {low} et {high}.")
    return float(value)


def calculate_bmi(height_cm, weight_kg):
    height = bounded(height_cm, 120, 220, "La taille (cm)")
    weight = bounded(weight_kg, 30, 250, "Le poids (kg)")
    # Decimal inputs keep exact endpoints inside the supported interval.
    bmi = Decimal(str(weight)) / (Decimal(str(height)) / 100) ** 2
    return bounded(float(bmi), 10.01, 95.69, "L’IMC (kg/m²)")


def answer(data, key, options):
    value = data.get(key)
    if value not in options:
        raise ValueError("Complétez toutes les réponses demandées.")
    return value


def normalize(data):
    """Return the explicitly selected scenario and only its model inputs."""
    yes_no = ("Non", "Oui")
    values = {
        "age": bounded(data.get("age"), 18, 80, "L’âge"),
        "bmi": calculate_bmi(data.get("taille"), data.get("poids")),
        "gender": {"Une femme": "Female", "Un homme": "Male"}[
            answer(data, "sexe", ("Une femme", "Un homme"))],
        "hypertension": int(answer(data, "tension", yes_no) == "Oui"),
        "heart_disease": int(answer(data, "coeur", yes_no) == "Oui"),
        "smoking_history": int(answer(data, "tabac", (*yes_no, "Je ne sais pas")) != "Non"),
    }
    if answer(data, "analyses", yes_no) == "Non":
        return "B", values
    values["HbA1c_level"] = bounded(data.get("hba"), 3.5, 9.0, "Le taux d’HbA1c (%)")
    if answer(data, "unite", ("g/L", "mg/dL")) == "g/L":
        glucose = bounded(data.get("sucre_gl"), 0.8, 3.0, "Le taux de glucose (g/L)")
        glucose = float(Decimal(str(glucose)) * 100)
    else:
        glucose = bounded(data.get("sucre_mg"), 80, 300, "Le taux de glucose (mg/dL)")
    values["blood_glucose_level"] = glucose
    return "A", values
