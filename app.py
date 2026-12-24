"""Test du diabète : interface grand public.

Le modèle n'est pas réentraîné ici : l'application charge les modèles
sauvegardés dans models/corrected et calcule une estimation.
"""
import streamlit as st
import streamlit.components.v1 as components
from streamlit import config

from src.model_loader import load_models
from src.prediction import predict
from src.input_validation import calculate_bmi, normalize
from src.explainability import explain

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
cached_models = st.cache_resource(load_models, show_spinner="Préparation du test…")


def reasons(weights, values):
    """Traduit les poids en phrases simples : (ce qui augmente, ce qui baisse)."""
    sentences = {
        "age": f"Votre âge ({values['age']:.0f} ans)",
        "bmi": "Votre poids par rapport à votre taille",
        "gender": "Le fait d'être " + ("un homme" if values["gender"] == "Male" else "une femme"),
        "hypertension": "Votre hypertension" if values["hypertension"] else "Pas d'hypertension",
        "heart_disease": "Votre maladie du cœur" if values["heart_disease"] else "Pas de maladie du cœur",
        "smoking_history": "La réponse sur le tabac",
        "HbA1c_level": "Votre taux d'HbA1c",
        "blood_glucose_level": "Votre taux de sucre dans le sang",
    }
    up, down = [], []
    for name, weight in sorted(weights.items(), key=lambda item: -abs(item[1]))[:3]:
        if weight:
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


def disclaimer():
    st.markdown(
        "**Prototype universitaire pédagogique, réservé aux profils fictifs de 18 à 80 ans.** "
        "Ce modèle sans validation clinique ne pose aucun diagnostic. Il ne peut ni confirmer "
        "ni exclure un diabète et ne prédit pas son apparition future."
    )


def smoking_note():
    st.info("Le jeu de données regroupe les réponses inconnues avec les autres réponses "
            "codées 1. Cette limite du traitement des données ne signifie pas que la personne fume.")


def show_questions():
    st.markdown("# Diabète : simuler un profil")
    disclaimer()
    st.markdown(
        '<p class="intro">Les réponses sont traitées temporairement pendant la session. '
        'Utilisez uniquement des données fictives.</p>', unsafe_allow_html=True,
    )

    a = {}
    st.markdown("## Vous")
    a["sexe"] = choice("Vous êtes", ["Une femme", "Un homme"], "sexe")
    c1, c2, c3 = st.columns(3)
    with c1:
        a["age"] = number("Âge (ans)", 18, 80, "age", step=1, placeholder="Ex. 45")
    with c2:
        a["taille"] = number("Taille (cm)", 120, 220, "taille", step=1, placeholder="Ex. 168")
    with c3:
        a["poids"] = number("Poids (kg)", 30.0, 250.0, "poids", step=0.1, format="%.1f", placeholder="Ex. 70")

    if a["taille"] is not None and a["poids"] is not None:
        try:
            st.write(f"Indice de masse corporelle (IMC) : {calculate_bmi(a['taille'], a['poids']):.2f} kg/m²")
        except ValueError as error:
            st.warning(str(error))

    st.markdown("## Votre santé")
    a["tension"] = choice("Un médecin vous a-t-il dit que vous faites de l'hypertension ?", YES_NO, "tension")
    a["coeur"] = choice("Avez-vous une maladie du cœur ?", YES_NO, "coeur")
    a["tabac"] = choice("Avez-vous déjà fumé, même par le passé ?", YES_NO + ["Je ne sais pas"], "tabac")
    if a["tabac"] == "Je ne sais pas":
        smoking_note()

    st.markdown("## Vos analyses de sang")
    st.write("Le scénario A nécessite les deux mesures. Si vous n’en avez qu’une ou aucune, "
             "choisissez « Non » pour utiliser le scénario B sans analyses.")
    a["analyses"] = choice("Avez-vous les deux résultats, glycémie et HbA1c ?", YES_NO, "analyses")
    if a["analyses"] == "Oui":
        st.caption("Limites expérimentales du modèle : HbA1c de 3,5 à 9,0 %, glycémie de 0,80 à "
                   "3,00 g/L ou de 80 à 300 mg/dL. Ces limites ne définissent pas les valeurs "
                   "médicales normales. Aucune conclusion médicale hors de ces limites.")
        units = ["g/L", "mg/dL"]
        c1, c2 = st.columns(2)
        with c1:
            a["hba"] = number("HbA1c (%)", 3.5, 9.0, "hba", step=0.1, format="%.1f", placeholder="Ex. 5,6")
        with c2:
            a["unite"] = st.radio(
                "Unité de la glycémie", units, index=index_of(units, "unite") or 0, horizontal=True, key="q_unite"
            )
            if a["unite"] == "g/L":
                a["sucre_gl"] = number("Glycémie (g/L)", 0.8, 3.0, "sucre_gl", step=0.01, format="%.2f", placeholder="Ex. 0,95")
            else:
                a["sucre_mg"] = number("Glycémie (mg/dL)", 80, 300, "sucre_mg", step=1, placeholder="Ex. 95")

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
            try:
                normalize(a)
            except ValueError as error:
                st.warning(str(error))
                return
            st.session_state.answers = a
            st.session_state.page = "result"
            st.rerun()


def back(clear):
    if clear:
        for key in list(st.session_state):
            if key.startswith("q_"):
                del st.session_state[key]
        st.session_state.answers = {}
    st.session_state.page = "questions"


def show_result(bundles):
    a = st.session_state.answers
    scenario, values = normalize(a)
    bundle = bundles[scenario]
    try:
        prediction = predict(bundle, values)
    except Exception:
        st.error("Calcul impossible. Vérifiez vos réponses.")
        st.button("Modifier mes réponses", on_click=back, args=(False,))
        return
    probability = prediction.calibrated_probability
    positive = prediction.predicted_class == 1
    title = ("L’estimation atteint ou dépasse le seuil expérimental du modèle."
             if positive else "L’estimation est inférieure au seuil expérimental du modèle.")
    caution = ("Ce résultat ne constitue pas un diagnostic." if positive
               else "Ce résultat ne permet pas d’exclure un diabète.")
    count = round(probability * 100)
    dots = "".join(f'<i class="{"on" if i < count else ""}"></i>' for i in range(100))
    st.markdown("# Votre résultat")
    disclaimer()
    st.markdown(
        f'<div class="verdict {"high" if positive else "low"}"><p class="big">{title}</p>'
        f'<p class="txt">{caution}</p><p class="txt"><strong>Probabilité calibrée du modèle : '
        f'{probability:.2%}</strong></p><div class="people" role="img" '
        f'aria-label="{count} points colorés sur 100">{dots}</div>'
        '<p class="txt">Ces 100 points illustrent le score arrondi du modèle. '
        'Ils ne représentent pas une fréquence observée chez des personnes comparables.</p></div>',
        unsafe_allow_html=True,
    )
    st.write(f"IMC calculé : {values['bmi']:.2f} kg/m²")
    with st.expander("Détails techniques"):
        st.write(f"Scénario {scenario} · Classe prédite : {prediction.predicted_class} · "
                 f"Seuil expérimental : {prediction.threshold:.2%}")
    if a["tabac"] == "Je ne sais pas":
        smoking_note()
    st.info("Le modèle détecte moins bien les cas chez les profils jeunes, surtout sans analyses de sang.")
    st.markdown("## Pour toute question de santé")
    st.write("En cas de doute ou de symptômes, consultez un professionnel de santé.")

    up, down = [], []
    try:
        explanation = explain(bundle, prediction)
        weights = dict(zip(prediction.frame.columns, explanation.values, strict=True))
        up, down = reasons(weights, values)
    except Exception:
        st.warning("Explication indisponible pour cette estimation.")
    if up or down:
        st.markdown("## Ce qui a compté dans l'estimation")
        st.write("Les contributions SHAP les plus fortes indiquent comment le modèle calcule son "
                 "score brut. Elles ne prouvent aucun lien de cause à effet, ne mesurent pas le "
                 "risque réel et ne sont pas des variations de la probabilité calibrée.")
        blocks = [("Augmente le score brut", up), ("Diminue le score brut", down)]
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
    models = cached_models()
except Exception as error:
    st.error(f"Le test ne peut pas démarrer. Détail pour l'équipe : {error}")
    st.stop()

if st.session_state.page == "result":
    show_result(models)
    scroll_to_top()
else:
    show_questions()
