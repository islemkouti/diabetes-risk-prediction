"""Interface pédagogique V2 — modèles corrigés, sans réentraînement."""
from pathlib import Path
import hashlib
import json
import platform
from importlib.metadata import version
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import shap
import altair as alt

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models' / 'corrected'
LABELS = {'age':'Âge','bmi':'IMC','HbA1c_level':'HbA1c','blood_glucose_level':'Glycémie','hypertension':'Hypertension','heart_disease':'Maladie cardiaque','smoking_history':'Tabagisme','gender':'Genre'}
NAVY, TEAL, ORANGE = '#173451', '#168b91', '#c65d45'
st.set_page_config(page_title='Diabetes Risk Prediction', page_icon='🩺', layout='wide')
st.markdown('''<style>
[data-testid="stSidebar"] {background:#173451;}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] span {color:#eef6fa;}
[data-testid="stMetric"] {border:1px solid #b9cdd5;border-radius:12px;padding:14px;}
.stButton button {border-radius:9px;}
h1,h2,h3 {letter-spacing:-0.025em;}
</style>''', unsafe_allow_html=True)

@st.cache_resource
def load_models():
    manifest = json.loads((MODELS/'model_metadata.json').read_text(encoding='utf-8'))
    if platform.python_version() != manifest['python']:
        raise RuntimeError('Version Python différente de celle de l’export.')
    for package in ['numpy','pandas','scikit-learn','imbalanced-learn','joblib','scipy','shap','matplotlib']:
        if version(package) != manifest['packages'][package]:
            raise RuntimeError(f'Version incompatible : {package}. Attendu : {manifest["packages"][package]}')
    bundles = {}
    for s in ('A','B'):
        path = MODELS/f'model_{s}.joblib'
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['sha256'][s]:
            raise RuntimeError(f'Empreinte du modèle {s} incorrecte.')
        b = joblib.load(path)
        if b['scenario'] != s or b['strategy'] != 'class_age' or b['calibration_method'] != 'logit_sigmoid':
            raise RuntimeError('Métadonnées du modèle inattendues.')
        if not 0 <= b['threshold'] <= 1:
            raise RuntimeError('Seuil invalide.')
        bundles[s] = b
    return bundles

def predict(bundle, values):
    frame = pd.DataFrame([values]).loc[:,bundle['feature_columns']]
    raw = bundle['pipeline'].predict_proba(frame)[:,1]
    eps = bundle['probability_clip']
    p = np.clip(raw,eps,1-eps)
    prob = float(bundle['calibrator'].predict_proba(np.log(p/(1-p)).reshape(-1,1))[0,1])
    if not np.isfinite(prob) or not 0 <= prob <= 1:
        raise ValueError('Probabilité invalide.')
    return frame,float(raw[0]),prob

def explain(s,b,frame,raw):
    z = b['pipeline'].named_steps['prep'].transform(frame)
    model = b['pipeline'].named_steps['model']
    expl = shap.TreeExplainer(model)
    vals = np.asarray(expl.shap_values(z))
    if vals.ndim == 3: vals = vals[:,:,1]
    if vals.shape != z.shape: raise ValueError('Dimensions SHAP inattendues.')
    base = float(np.asarray(expl.expected_value).ravel()[-1])
    expected = raw if s=='A' else float(model.decision_function(z)[0])
    np.testing.assert_allclose(base+vals.sum(),expected,atol=1e-5,rtol=1e-5)
    table = pd.DataFrame({'Variable':[LABELS[k] for k in b['feature_columns']], 'SHAP':vals[0]})
    table['Importance'] = table.SHAP.abs()
    table = table.sort_values('Importance',ascending=False)
    unit = 'probabilité brute' if s=='A' else 'log-odds'
    chart = alt.Chart(table).mark_bar(cornerRadiusEnd=3).encode(y=alt.Y('Variable:N',sort=table.Variable.tolist(),title=None),x=alt.X('SHAP:Q',title='Contribution SHAP — '+unit),color=alt.condition(alt.datum.SHAP>0,alt.value(ORANGE),alt.value(TEAL)),tooltip=['Variable',alt.Tooltip('SHAP:Q',format='.6f')]).properties(height=250)
    st.altair_chart(chart,use_container_width=True)
    st.caption('Orange : augmente la sortie brute ; turquoise : la diminue. Contributions non causales, non exprimées en probabilité calibrée. Les unités A et B diffèrent.')
    with st.expander('Valeurs SHAP détaillées'):
        st.dataframe(table[['Variable','SHAP']],hide_index=True,use_container_width=True)

def result(s,bundle,values):
    st.subheader(f'Scénario {s} — '+('Random Forest' if s=='A' else 'Gradient Boosting'))
    frame,raw,prob = predict(bundle,values)
    threshold = float(bundle['threshold'])
    a,b = st.columns(2)
    a.metric('Probabilité calibrée',f'{prob:.2%}')
    b.metric('Seuil expérimental',f'{threshold:.2%}')
    st.markdown('**Classe prédite : '+('1 — Signal positif' if prob>=threshold else '0 — Signal négatif')+'**')
    bar = alt.Chart(pd.DataFrame({'Score':[prob],'Ligne':['Score']})).mark_bar(color=TEAL,size=18).encode(x=alt.X('Score:Q',scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format='%'),title=None),y=alt.Y('Ligne:N',axis=None),tooltip=[alt.Tooltip('Score:Q',format='.2%')])
    rule = alt.Chart(pd.DataFrame({'Seuil':[threshold]})).mark_rule(color=ORANGE,strokeWidth=3).encode(x='Seuil:Q',tooltip=[alt.Tooltip('Seuil:Q',format='.2%')])
    st.altair_chart((bar+rule).properties(height=48),use_container_width=True)
    st.caption('Trait orange : seuil expérimental. Aucun signal ne constitue un diagnostic.')
    st.markdown('**Explication individuelle SHAP**')
    explain(s,bundle,frame,raw)

DEFAULTS = dict(age=40.,gender='Female',bmi=25.,smoking='never',hypertension=0,heart=0,hba=5.7,glucose=126)
if 'profile' not in st.session_state: st.session_state.profile = DEFAULTS.copy()
def remember(k):
    st.session_state.profile[k] = st.session_state['_'+k]
    st.session_state.pop('submitted_profile',None)
def field(k,widget,label,*args,**kwargs):
    key = '_'+k
    if key not in st.session_state: st.session_state[key]=st.session_state.profile[k]
    return widget(label,*args,key=key,on_change=remember,args=(k,),**kwargs)
def reset():
    st.session_state.profile=DEFAULTS.copy()
    for k,v in DEFAULTS.items(): st.session_state['_'+k]=v
    st.session_state.pop('submitted_profile',None)

def read_results(name,filter_strategy=True):
    path=ROOT/'results'/name
    if not path.exists(): return None
    data=pd.read_csv(path)
    if filter_strategy:
        for col in ('Strategy','Variant'):
            if col in data.columns:
                data=data[data[col]=='class_age']; break
    return data

st.title('Diabetes Risk Prediction')
st.caption('Projet universitaire • Islem Kouti & Wafa Jlassi • Classification explicable')
st.warning('Prototype pédagogique non validé cliniquement. Il estime une classe du dataset, pas le risque futur. Aucun résultat ne confirme ni n’exclut un diabète. Ne pas utiliser pour décider de soins.')
try: bundles=load_models()
except Exception as exc:
    st.error(f'Chargement impossible : {exc}'); st.stop()
st.sidebar.title('Diabetes ML')
st.sidebar.success('Modèles corrigés : intégrité vérifiée')
st.sidebar.caption('Random Forest A • Gradient Boosting B • Pondération class_age')
page=st.sidebar.radio('Navigation',['Simulation','Performances et limites','Explicabilité globale'])
if page=='Simulation':
    mode=st.radio('Scénario',['A','B','AB'],format_func=lambda x:{'A':'A — Avec analyses','B':'B — Sans analyses','AB':'Comparer A et B'}[x],horizontal=True,key='mode')
    st.caption('Profils fictifs uniquement • Adultes de 18 à 80 ans • Plages et catégories du dataset.')
    if mode!='A': st.warning('Scénario B : faible précision et détection insuffisante chez les jeunes adultes. Un signal négatif ne rassure pas sur l’état de santé.')
    with st.container(border=True):
        a,b=st.columns(2)
        with a:
            st.markdown('**Profil général**')
            field('age',st.number_input,'Âge (années)',18.,80.,step=.1)
            field('gender',st.selectbox,'Genre (catégories disponibles)',['Female','Male'],format_func=lambda x:{'Female':'Femme','Male':'Homme'}[x])
            field('bmi',st.number_input,'IMC (kg/m²)',10.01,95.69,step=.01)
            field('smoking',st.selectbox,'Historique du tabagisme',['never','current','former','ever','not current','No Info'],format_func=lambda x:{'never':'Jamais','current':'Actuel','former':'Ancien','ever':'A déjà fumé','not current':'Non actuel','No Info':'Information inconnue'}[x])
        with b:
            st.markdown('**Informations médicales**')
            field('hypertension',st.radio,'Hypertension',[0,1],format_func=lambda x:'Oui' if x else 'Non',horizontal=True)
            field('heart',st.radio,'Maladie cardiaque',[0,1],format_func=lambda x:'Oui' if x else 'Non',horizontal=True)
            if mode!='B':
                field('hba',st.number_input,'HbA1c (%)',3.5,9.,step=.1)
                field('glucose',st.number_input,'Glycémie (mg/dL)',80,300)
        a,b=st.columns(2)
        if a.button('Calculer et expliquer',type='primary',use_container_width=True): st.session_state.submitted_profile=(mode,st.session_state.profile.copy())
        b.button('Réinitialiser le profil',on_click=reset,use_container_width=True)
    saved=st.session_state.get('submitted_profile')
    if saved and saved[0]==mode:
        p=saved[1]
        values=dict(age=p['age'],bmi=p['bmi'],gender=p['gender'],hypertension=p['hypertension'],heart_disease=p['heart'],smoking_history=int(p['smoking']!='never'))
        if mode!='B': values.update(HbA1c_level=p['hba'],blood_glucose_level=p['glucose'])
        if p['smoking']=='No Info': st.info('Information inconnue encodée à 1 selon la consigne du professeur ; cela ne signifie pas que la personne fume.')
        scenarios=('A','B') if mode=='AB' else (mode,)
        for s,col in zip(scenarios,st.columns(len(scenarios))):
            with col:
                try: result(s,bundles[s],values)
                except Exception as exc: st.error(f'Calcul du scénario {s} interrompu : {exc}')
elif page=='Performances et limites':
    st.header('Évaluation expérimentale et limites')
    st.caption('Résultats OOF class_age sur la population complète du dataset ; non spécifiques aux adultes.')
    data=read_results('correction_weight_summary.csv')
    if data is not None and not data.empty:
        metrics=[c for c in ['Recall','Precision','F1','AUC','FPR'] if c in data]
        if metrics and 'Scenario' in data:
            long=data.melt(id_vars='Scenario',value_vars=metrics,var_name='Métrique',value_name='Valeur')
            st.altair_chart(alt.Chart(long).mark_bar().encode(x='Métrique:N',xOffset='Scenario:N',y=alt.Y('Valeur:Q',scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format='%')),color=alt.Color('Scenario:N',scale=alt.Scale(range=[NAVY,TEAL])),tooltip=['Scenario','Métrique',alt.Tooltip('Valeur:Q',format='.2%')]).properties(height=300),use_container_width=True)
        st.dataframe(data,hide_index=True,use_container_width=True)
        if {'Scenario','TN','FP','FN','TP'}.issubset(data.columns):
            st.subheader('Matrices de confusion OOF')
            for (_,r),col in zip(data.iterrows(),st.columns(len(data))):
                with col:
                    st.markdown(f"**Scénario {r['Scenario']}**")
                    cm=pd.DataFrame({'Réel':['0','0','1','1'],'Prédit':['0','1','0','1'],'Effectif':[r.TN,r.FP,r.FN,r.TP]})
                    base=alt.Chart(cm).encode(x='Prédit:O',y='Réel:O')
                    st.altair_chart((base.mark_rect().encode(color=alt.Color('Effectif:Q',scale=alt.Scale(scheme='teals')),tooltip=['Réel','Prédit','Effectif'])+base.mark_text(color='#172d42').encode(text='Effectif:Q')).properties(height=170),use_container_width=True)
    else: st.info('Tableau OOF indisponible.')
    st.subheader('Disparités selon l’âge')
    age=read_results('correction_weight_age.csv')
    if age is not None and not age.empty:
        age_col=next((c for c in ['Age','AgeGroup','Age_group','Group','AgeBand'] if c in age),None)
        if age_col and {'Scenario','Recall','FPR'}.issubset(age.columns):
            long=age.melt(id_vars=['Scenario',age_col],value_vars=['Recall','FPR'],var_name='Métrique',value_name='Valeur')
            st.altair_chart(alt.Chart(long).mark_bar().encode(x=alt.X(f'{age_col}:N',title='Tranche d’âge'),xOffset='Scenario:N',y=alt.Y('Valeur:Q',axis=alt.Axis(format='%'),scale=alt.Scale(domain=[0,1])),color='Scenario:N',column='Métrique:N',tooltip=['Scenario',age_col,'Métrique','Valeur']).properties(width=220,height=220),use_container_width=True)
        st.dataframe(age,hide_index=True,use_container_width=True)
    else: st.info('Résultats par âge indisponibles.')
    st.markdown('**Limites :** sélection exploratoire sur le même dataset, absence de validation clinique indépendante, disparités selon l’âge, catégories de genre limitées et tabagisme inconnu regroupé avec les autres modalités. La restriction aux adultes ne supprime pas les disparités.')
    st.caption('Les modèles ont été vérifiés après exportation ; la reproductibilité ne garantit pas la généralisation.')
else:
    st.header('Explicabilité globale')
    st.caption('Importance SHAP des modèles corrigés exportés. Les unités des deux modèles diffèrent ; ne pas comparer directement les amplitudes.')
    data=read_results('corrected_shap_global.csv',False)
    if data is None or data.empty: st.info('Résultats SHAP globaux indisponibles.')
    else:
        cols={c.lower().replace('_','').replace(' ',''):c for c in data.columns}
        sc=cols.get('scenario'); feat=next((cols[k] for k in ['feature','variable'] if k in cols),None); val=next((cols[k] for k in ['meanabsshap','meanshapabs','importance','meanabsolute shap'.replace(' ','')] if k in cols),None)
        if sc and feat and val:
            for s in ('A','B'):
                q=data[data[sc]==s].copy(); q['Variable']=q[feat].map(lambda x:LABELS.get(x,x))
                st.subheader(f'Scénario {s}')
                st.altair_chart(alt.Chart(q).mark_bar(color=TEAL).encode(y=alt.Y('Variable:N',sort='-x'),x=alt.X(f'{val}:Q',title='Importance SHAP moyenne absolue'),tooltip=['Variable',val]).properties(height=260),use_container_width=True)
        st.dataframe(data,hide_index=True,use_container_width=True)
    st.caption('Les contributions SHAP décrivent le modèle, pas des effets causaux.')
