"""Test du diabète : interface grand public.

Le modèle n'est pas réentraîné ici : l'application charge les modèles
sauvegardés dans models/corrected et calcule une estimation.
"""
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import streamlit.components.v1 as components
from streamlit import config

MODELS = Path(__file__).resolve().parent / "models" / "corrected"

st.set_page_config(page_title="Test du diabète", page_icon="🔵", layout="centered")

# Thème clair pour tout le monde, même si l'appareil est en mode sombre.
THEME = {
    "theme.base": "light",
    "theme.primaryColor": "#1D5FBF",
    "theme.backgroundColor": "#FFFFFF",
    "theme.secondaryBackgroundColor": "#EDF3FB",
    "theme.textColor": "#14294A",
}
if st.get_option("theme.primaryColor") != THEME["theme.primaryColor"]:
    for option, value in THEME.items():
        config.set_option(option, value)
    st.rerun()

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&display=swap');
.stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp h1, .stApp h2, .stApp h3, .stApp li {
  font-family: 'Atkinson Hyperlegible', Verdana, sans-serif;
}
[data-testid="stHeader"], [data-testid="stToolbar"], footer {display: none;}
.stApp {
  background-color: #D3E4F8;
  background-image:
    radial-gradient(circle at 8% 18%, #BCD5F3 0 150px, transparent 151px),
    radial-gradient(circle at 94% 8%, #E6F0FC 0 210px, transparent 211px),
    radial-gradient(circle at 90% 78%, #BCD5F3 0 190px, transparent 191px),
    radial-gradient(circle at 4% 92%, #E6F0FC 0 230px, transparent 231px);
  background-attachment: fixed;
}
[data-testid="stAppViewContainer"], [data-testid="stMain"] {background: transparent;}
.block-container {
  max-width: 780px; margin: 2.5rem auto; padding: 2.5rem 2.5rem 2rem;
  background: #FFFFFF; border-radius: 20px;
}
.stApp h1 {font-size: 2.5rem; line-height: 1.12; letter-spacing: -0.02em; padding: 0 0 .5rem; color: #14294A;}
.stApp h2 {font-size: 1.4rem; padding: 1.6rem 0 .3rem; color: #14294A;}
.stApp p.intro {font-size: 1.15rem; line-height: 1.5; margin: 0 0 .5rem;}
[data-testid="stWidgetLabel"] p {font-size: 1.05rem; font-weight: 700;}
[data-testid="stNumberInput"] input {font-size: 1.1rem; padding: .7rem .8rem;}
[data-testid="stRadio"] [role="radiogroup"] {gap: .4rem 1.5rem;}
[data-testid="stRadio"] [role="radiogroup"] p {font-size: 1.05rem;}
[data-testid="stRadioOption"] > div > div:first-child {border-color: #5F7EA8;}
.stButton button {min-height: 3.25rem; border-radius: 10px;}
.stButton button p {font-size: 1.1rem; font-weight: 700;}
.verdict {border-radius: 16px; padding: 1.5rem 1.6rem 1.6rem; margin: .4rem 0 1rem;}
.verdict.low {background: #E3EEFB;}
.verdict.high {background: #FFF0CF;}
.stApp .verdict p.big {font-size: 1.9rem; line-height: 1.2; font-weight: 700; margin: 0 0 .5rem; letter-spacing: -0.01em;}
.stApp .verdict p.txt {font-size: 1.1rem; line-height: 1.5; margin: 0;}
.people {display: grid; grid-template-columns: repeat(20, 1fr); gap: 6px; max-width: 470px; margin: 1.3rem 0 0;}
.people i {display: block; aspect-ratio: 1; border-radius: 50%; background: #fff; border: 2px solid #8FA9CB;}
.people i.on {background: #C26A00; border-color: #C26A00;}
.reasons {margin: 0; padding-left: 1.2rem; font-size: 1.08rem; line-height: 1.7;}
.stApp p.small {font-size: .97rem; line-height: 1.5; color: #475A78; margin-top: 1.6rem;}
@media (max-width: 820px) {
  .block-container {margin: 1rem .75rem; width: auto; padding: 1.6rem 1.2rem;}
}
@media (max-width: 560px) {
  .stApp h1 {font-size: 2rem;}
  .people {grid-template-columns: repeat(10, 1fr); max-width: 250px;}
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- Modèles
@st.cache_resource(show_spinner="Préparation du test…")
def load_models():
    manifest = json.loads((MODELS / "model_metadata.json").read_text(encoding="utf-8"))
    if platform.python_version_tuple()[:2] != tuple(manifest["python"].split(".")[:2]):
        raise RuntimeError(f"Python {manifest['python']} attendu.")
    for package in ("numpy", "pandas", "scikit-learn", "imbalanced-learn", "joblib", "scipy", "shap"):
        if version(package) != manifest["packages"][package]:
            raise RuntimeError(f"{package} {manifest['packages'][package]} attendu.")
    bundles = {}
    for name in ("A", "B"):
        path = MODELS / f"model_{name}.joblib"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"][name]:
            raise RuntimeError(f"Le fichier du modèle {name} a été modifié.")
        bundles[name] = joblib.load(path)
    return bundles


def predict(bundle, values):
    """Renvoie (données préparées, probabilité entre 0 et 1)."""
    frame = pd.DataFrame([values]).loc[:, bundle["feature_columns"]]
    raw = bundle["pipeline"].predict_proba(frame)[:, 1]
    eps = bundle["probability_clip"]
    p = np.clip(raw, eps, 1 - eps)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    return frame, float(bundle["calibrator"].predict_proba(logit)[0, 1])


def contributions(bundle, frame):
    """Poids de chaque réponse dans le résultat (SHAP)."""
    z = bundle["pipeline"].named_steps["prep"].transform(frame)
    values = np.asarray(shap.TreeExplainer(bundle["pipeline"].named_steps["model"]).shap_values(z))
    if values.ndim == 3:
        values = values[:, :, 1]
    return dict(zip(bundle["feature_columns"], values[0]))


def reasons(weights, values):
    """Traduit les poids en phrases simples : (ce qui augmente, ce qui baisse)."""
    sentences = {
        "age": f"Votre âge ({values['age']:.0f} ans)",
        "bmi": "Votre poids par rapport à votre taille",
        "gender": "Le fait d'être " + ("un homme" if values["gender"] == "Male" else "une femme"),
        "hypertension": "Votre hypertension" if values["hypertension"] else "Pas d'hypertension",
        "heart_disease": "Votre maladie du cœur" if values["heart_disease"] else "Pas de maladie du cœur",
        "smoking_history": "Le tabac" if values["smoking_history"] else "Vous n'avez jamais fumé",
        "HbA1c_level": "Votre taux d'HbA1c",
        "blood_glucose_level": "Votre taux de sucre dans le sang",
    }
    total = sum(abs(w) for w in weights.values()) or 1
    up, down = [], []
    for name, weight in sorted(weights.items(), key=lambda item: -abs(item[1])):
        if abs(weight) / total < 0.05:
            continue
        # Ne jamais présenter le tabac ou une maladie comme une bonne nouvelle.
        if name in ("smoking_history", "hypertension", "heart_disease") and (weight > 0) != bool(values[name]):
            continue
        # Idem pour des analyses au-dessus de la normale.
        limit = {"HbA1c_level": 5.7, "blood_glucose_level": 100}.get(name)
        if limit is not None and weight < 0 and values[name] >= limit:
            continue
        (up if weight > 0 else down).append(sentences[name])
    return up[:3], down[:3]


# ---------------------------------------------------------------- Questions
YES_NO = ["Non", "Oui"]


def index_of(options, name):
    saved = st.session_state.answers.get(name)
    return options.index(saved) if saved in options else None


def choice(label, options, name, **kwargs):
    return st.radio(label, options, index=index_of(options, name), horizontal=True, key="q_" + name, **kwargs)


def number(label, low, high, name, **kwargs):
    return st.number_input(
        label, low, high, value=st.session_state.answers.get(name), key="q_" + name, **kwargs
    )


def show_questions():
    st.markdown("# Testez votre risque de diabète")
    st.markdown(
        '<p class="intro">Répondez à quelques questions. Vous aurez une estimation tout de suite, '
        "et vos réponses ne sont pas enregistrées.</p>",
        unsafe_allow_html=True,
    )

    a = {}
    st.markdown("## Vous")
    a["sexe"] = choice("Vous êtes", ["Une femme", "Un homme"], "sexe")
    c1, c2, c3 = st.columns(3)
    with c1:
        a["age"] = number("Âge (ans)", 18, 100, "age", step=1, placeholder="Ex. 45")
    with c2:
        a["taille"] = number("Taille (cm)", 120, 220, "taille", step=1, placeholder="Ex. 168")
    with c3:
        a["poids"] = number("Poids (kg)", 30, 250, "poids", step=1, placeholder="Ex. 70")

    st.markdown("## Votre santé")
    a["tension"] = choice("Un médecin vous a-t-il dit que vous faites de l'hypertension ?", YES_NO, "tension")
    a["coeur"] = choice("Avez-vous une maladie du cœur ?", YES_NO, "coeur")
    a["tabac"] = choice("Avez-vous déjà fumé, même par le passé ?", YES_NO, "tabac")

    st.markdown("## Vos analyses de sang")
    a["analyses"] = choice(
        "Avez-vous vos résultats de glycémie et d'HbA1c ?",
        YES_NO,
        "analyses",
        help="Ces deux chiffres sont sur votre feuille de laboratoire. Avec eux, l'estimation est bien plus précise.",
    )
    if a["analyses"] == "Oui":
        units = ["g/L", "mg/dL"]
        c1, c2 = st.columns(2)
        with c1:
            a["hba"] = number("HbA1c (%)", 3.0, 20.0, "hba", step=0.1, format="%.1f", placeholder="Ex. 5,6")
        with c2:
            a["unite"] = st.radio(
                "Unité de la glycémie", units, index=index_of(units, "unite") or 0, horizontal=True, key="q_unite"
            )
            if a["unite"] == "g/L":
                a["sucre_gl"] = number("Glycémie (g/L)", 0.4, 6.0, "sucre_gl", step=0.01, format="%.2f", placeholder="Ex. 0,95")
            else:
                a["sucre_mg"] = number("Glycémie (mg/dL)", 40, 600, "sucre_mg", step=1, placeholder="Ex. 95")

    st.write("")
    if st.button("Voir mon résultat", type="primary", use_container_width=True):
        names = {
            "sexe": "femme ou homme", "age": "âge", "taille": "taille", "poids": "poids",
            "tension": "hypertension", "coeur": "maladie du cœur", "tabac": "tabac",
            "analyses": "analyses de sang", "hba": "HbA1c", "sucre_gl": "glycémie", "sucre_mg": "glycémie",
        }
        missing = [names[k] for k, v in a.items() if v is None]
        if missing:
            st.warning("Il manque encore : " + ", ".join(missing) + ".")
        else:
            st.session_state.answers = a
            st.session_state.page = "result"
            st.rerun()

    st.markdown(
        '<p class="small">Pour les adultes. Ce test n\'est pas fait pour les femmes enceintes ni pour les '
        "personnes qui ont déjà un diabète. C'est un projet étudiant : il ne remplace pas un médecin.</p>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------- Résultat
def back(clear):
    if clear:
        st.session_state.answers = {}
    st.session_state.page = "questions"


def show_result(bundles):
    a = st.session_state.answers
    values = {
        "age": float(a["age"]),
        "bmi": a["poids"] / (a["taille"] / 100) ** 2,
        "gender": "Male" if a["sexe"] == "Un homme" else "Female",
        "hypertension": int(a["tension"] == "Oui"),
        "heart_disease": int(a["coeur"] == "Oui"),
        "smoking_history": int(a["tabac"] == "Oui"),
    }
    with_blood = a["analyses"] == "Oui"
    if with_blood:
        values["HbA1c_level"] = float(a["hba"])
        values["blood_glucose_level"] = float(a["sucre_gl"] * 100 if a["unite"] == "g/L" else a["sucre_mg"])
    bundle = bundles["A" if with_blood else "B"]
    frame, probability = predict(bundle, values)

    # Repères médicaux usuels : ils passent avant l'avis du modèle.
    lab_high = with_blood and (values["HbA1c_level"] >= 6.5 or values["blood_glucose_level"] >= 126)
    lab_urgent = with_blood and (values["blood_glucose_level"] >= 250 or values["blood_glucose_level"] < 70)
    model_high = probability >= bundle["threshold"]
    high = model_high or lab_high or lab_urgent

    count = int(round(probability * 100))
    if count < 1:
        amount = "moins d'une personne aurait"
    elif count == 1:
        amount = "environ 1 personne aurait"
    elif count > 99:
        amount = "presque toutes auraient"
    else:
        amount = f"environ {count} auraient"
    dots = "".join(f'<i class="{"on" if i < count else ""}"></i>' for i in range(100))
    title = "À vérifier avec un médecin" if high else "Peu de signes de diabète"

    st.markdown("# Votre résultat")
    if high and not model_high:
        # Analyses anormales mais modèle rassurant : on ne montre pas son chiffre.
        detail = '<p class="txt">Vos analyses de sang méritent l\'avis d\'un médecin.</p>'
    else:
        detail = (
            f'<p class="txt">Sur 100 personnes avec des réponses proches des vôtres, {amount} un diabète, '
            f'selon notre modèle.</p><div class="people" role="img" '
            f'aria-label="{count} personnes sur 100">{dots}</div>'
        )
    st.markdown(
        f'<div class="verdict {"high" if high else "low"}"><p class="big">{title}</p>{detail}</div>',
        unsafe_allow_html=True,
    )

    if lab_urgent:
        st.error("Votre glycémie est très éloignée des valeurs habituelles. Contactez un médecin sans attendre, surtout si vous ne vous sentez pas bien.")
    elif lab_high:
        st.warning("Vos analyses dépassent les repères habituels (HbA1c 6,5 % ou glycémie à jeun 1,26 g/L). Montrez-les à un médecin.")

    st.markdown("## Que faire maintenant ?")
    if high:
        st.markdown("Ce résultat ne veut pas dire que vous avez un diabète. " + (
            "Parlez-en à un médecin et montrez-lui vos analyses." if with_blood
            else "Une simple prise de sang permet de le savoir : parlez-en à un médecin ou à un pharmacien."))
    else:
        text = "Rien d'inquiétant dans vos réponses, mais ce test peut se tromper."
        if not with_blood and values["age"] <= 45:
            text += " Sans analyses de sang, il passe souvent à côté d'un diabète chez les personnes de moins de 45 ans."
        st.markdown(text + " Si vous avez très soif, urinez souvent ou maigrissez sans raison, consultez un médecin.")

    up, down = reasons(contributions(bundle, frame), values)
    if high and not model_high:
        up = down = []  # on ne rassure pas quand les analyses sont anormales
    if up or down:
        st.markdown("## Ce qui a compté dans l'estimation")
        blocks = [("Augmente le risque estimé", up), ("Baisse le risque estimé", down)]
        blocks = [b for b in blocks if b[1]]
        for column, (label, items) in zip(st.columns(2), blocks):
            with column:
                st.markdown(
                    f'**{label}**\n<ul class="reasons">' + "".join(f"<li>{i}</li>" for i in items) + "</ul>",
                    unsafe_allow_html=True,
                )

    st.write("")
    c1, c2 = st.columns(2)
    c1.button("Modifier mes réponses", on_click=back, args=(False,), use_container_width=True)
    c2.button("Recommencer à zéro", on_click=back, args=(True,), use_container_width=True)
    st.markdown(
        '<p class="small">Projet étudiant d\'Islem Kouti et Wafa Jlassi. Cette estimation vient d\'un modèle '
        "entraîné sur environ 96 000 profils. Il n'a pas été validé par des médecins et ne donne pas de diagnostic.</p>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------- Page
def scroll_to_top():
    """Remonte en haut de l'écran quand on change de page (utile sur téléphone)."""
    components.html(
        """<script>
        const go = () => parent.document.querySelectorAll('[data-testid="stMain"], section.main')
          .forEach(e => e.scrollTo(0, 0));
        go(); setTimeout(go, 150); setTimeout(go, 500);
        </script>""",
        height=0,
    )


st.session_state.setdefault("answers", {})
st.session_state.setdefault("page", "questions")

try:
    models = load_models()
except Exception as error:
    st.error(f"Le test ne peut pas démarrer. Détail pour l'équipe : {error}")
    st.stop()

if st.session_state.page == "result":
    show_result(models)
    scroll_to_top()
else:
    show_questions()
