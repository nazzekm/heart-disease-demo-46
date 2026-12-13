from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Predictor · Data Trio", page_icon="🫀")

@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).with_name("model.joblib"))

model = load_model()
examples = {
    "Example A": [46, 0, 2, 122, 215, 0, 0, 172, 0, 0.0, 1, 0, "normal"],
    "Example B": [62, 1, 4, 145, 275, 0, 2, 118, 1, 2.4, 2, 2, "reversible_defect"],
}
st.html("""
<style>
.stApp{background:#eff6f6;color:#103845;color-scheme:light;--st-text-color:#103845;--st-secondary-background-color:#f3f8f9;--st-background-color:white;--st-primary-color:#007975}
header[data-testid=stHeader]{background:transparent}
.stMainBlockContainer{max-width:1000px;padding:3.7rem 1.3rem 3rem}
.hero{position:relative;overflow:hidden;border-radius:24px;background:linear-gradient(115deg,#082c41 15%,#075360 75%,#087975);padding:32px 36px;color:white}
.hero .pulse{background:center/contain no-repeat url(data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAzMzAgMjIwIiBhcmlhLWhpZGRlbj0idHJ1ZSI+CjxkZWZzPjxwYXR0ZXJuIGlkPSJncmlkNDYiIHdpZHRoPSIxOCIgaGVpZ2h0PSIxOCIgcGF0dGVyblVuaXRzPSJ1c2VyU3BhY2VPblVzZSI+PHBhdGggZD0iTTE4IDBIMFYxOCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjOThmZmVkIiBvcGFjaXR5PSIuMjMiLz48L3BhdHRlcm4+PC9kZWZzPgo8cmVjdCB3aWR0aD0iMzMwIiBoZWlnaHQ9IjIyMCIgZmlsbD0idXJsKCNncmlkNDYpIi8+CjxwYXRoIGQ9Ik0xNjYgMTg2IEMxNDcgMTY1IDc3IDEyNyA3NyA3OCBBNDkgNDkgMCAwIDEgMTY2IDUxIEE0OSA0OSAwIDAgMSAyNTUgNzggQzI1NSAxMjcgMTg1IDE2NSAxNjYgMTg2WiIgc3Ryb2tlPSIjNzllN2NlIiBzdHJva2Utd2lkdGg9IjIiIGZpbGw9IiM2Y2VhY2UiIGZpbGwtb3BhY2l0eT0iLjE2Ii8+CjxwYXRoIGQ9Ik0wIDExMUg4MFE4OCAxMTEgOTQgMTAyVDEwOSAxMTFIMTM2TDE0OCAxMzQgMTYzIDYzIDE3OCAxNTEgMTkyIDExMUgyMDlRMjIwIDg0IDIzMyAxMTFIMzMwIiBmaWxsPSJub25lIiBzdHJva2U9IiNhMWZmZTQiIHN0cm9rZS13aWR0aD0iMy41IiBzdHJva2UtbGluZWpvaW49InJvdW5kIi8+CjxjaXJjbGUgY3g9IjI3MyIgY3k9IjExMSIgcj0iMTAiIGZpbGw9IiM5OGZmZGYiIG9wYWNpdHk9Ii4yNCIvPjxjaXJjbGUgY3g9IjI3MyIgY3k9IjExMSIgcj0iNSIgZmlsbD0iI2JjZmZlYiIvPgo8L3N2Zz4=);position:absolute;right:0;top:0;width:38%;height:100%}
.hero h1{margin:0!important;font:700 clamp(30px,4.4vw,46px)/1.1 system-ui;letter-spacing:-1.8px;color:white;padding:18px 0 12px}
.hero p{color:#d5eeee;max-width:60%;margin:0;line-height:1.5;font-size:16px}
.kicker{display:flex;align-items:center;gap:10px;font:700 11px system-ui;letter-spacing:1.8px;color:#9ef4e2}
.kicker b{background:#96f3da;color:#073a44;border-radius:8px;font-size:21px;line-height:27px;text-align:center;width:27px}
.note{font-size:14px;color:#45626c;padding:0 4px}
.st-key-rest,.st-key-exercise,.st-key-cases{background:white;border:1px solid #dbe7e9;border-radius:18px;padding:22px 25px;box-shadow:0 4px 14px #143c4906}
.st-key-cases{padding:14px 24px}
.section{display:flex;align-items:center;gap:12px;font:650 20px/1.3 system-ui;letter-spacing:-.45px;color:#103845}
.section span{background:#d9f5ee;color:#006b64;font:700 14px system-ui;border-radius:10px;padding:9px}
.stApp label p,.stApp .stRadio p,.stApp details summary p{color:#193f4b;font-weight:500}
.stApp [data-baseweb=select]>div,.stApp [data-baseweb=input],.stApp [data-testid=stNumberInputContainer]{background:#f1f7f8;color:#103845}
.stApp input,.stApp [data-baseweb=select] *,.stApp [data-testid=stNumberInputContainer] button{color:#103845;-webkit-text-fill-color:#103845}
.stApp [data-testid=stBaseButton-primary]{background:#00756e;border:0;min-height:52px;border-radius:14px;color:white;box-shadow:0 5px 12px #00756e22}
.stApp [data-testid=stBaseButton-primary]:hover{background:#005952}
.stApp [data-testid=stBaseButton-primary] p{font-weight:700;font-size:18px}
.outcome{padding:22px;border-radius:16px;background:#d7f4ed;color:#074a47;border-left:5px solid #008478}
.outcome.c1{background:#ffede4;color:#793616;border-color:#d56937}
.outcome strong{display:block;font:700 24px system-ui;margin-bottom:6px}
@media(max-width:720px){.hero{padding:22px}.hero .pulse{opacity:.15;width:70%}.hero p{max-width:100%}.hero h1,.hero p,.kicker{position:relative}.stMainBlockContainer{padding:3.5rem 12px}.st-key-rest,.st-key-exercise,.st-key-cases{padding:16px}.section{font-size:18px}.kicker{letter-spacing:1px}}
.stApp [data-testid=stNumberInput] :is(input,button,[data-baseweb],div:has(>input),div:has(>button)){background-color:#f1f7f8!important;color:#103845!important}
.stApp [data-testid=stNumberInput] svg{fill:currentColor}
.stApp [data-testid=stNumberInput] input{border-radius:0!important}
.stApp .stRadio [role=radiogroup] label:has(input:checked)>div:first-child{background:#00756e}
.stApp .stRadio [role=radiogroup] label>div:first-child:has(input:not(:checked)){background:#8fa8ae}
</style>
<div class="hero">
<div class="pulse"></div>
<div class="kicker"><b>+</b> DATA TRIO &nbsp; / &nbsp; TEAM 46</div>
<h1>Heart Disease Predictor</h1>
<p>Explore how an SVM predicts the heart disease label from 13 clinical features in the UCI Cleveland dataset.</p>
</div>
""")
st.html('<div class="note"><b>Educational demo</b> · Use fictional profiles only. Predictions are not medical diagnoses.</div>')
with st.container(key="cases"):
    case = st.radio("Choose a sample profile, then edit any measurement", list(examples), horizontal=True)
values = dict(zip(model.feature_names_in_, examples[case]))
row = {}

def field(col, name, label, choices=None, bounds=None):
    default = values[name]
    key = case + name
    if choices is not None:
        options = list(choices)
        row[name] = col.selectbox(label, options, index=options.index(default),
                                  format_func=choices.get, key=key)
    else:
        row[name] = col.number_input(label, *bounds, value=default, key=key)

with st.container(key="rest"):
    st.html('<div class="section"><span>01</span>Profile and resting measurements</div>')
    a,b,c = st.columns(3)
    field(a,"age","Age (years)",bounds=(29,77))
    field(b,"sex","Sex in dataset",{0:"Female",1:"Male"})
    field(c,"cp","Chest pain type",{1:"Typical angina",2:"Atypical angina",3:"Non-anginal pain",4:"Asymptomatic"})
    a,b = st.columns(2)
    field(a,"trestbps","Resting blood pressure (mmHg)",bounds=(94,200))
    field(b,"chol","Serum cholesterol (mg/dL)",bounds=(126,564))
    yes_no = {0:"No",1:"Yes"}
    field(a,"fbs","Fasting blood sugar > 120 mg/dL",yes_no)
    field(b,"restecg","Resting ECG",{0:"Normal",1:"ST–T abnormality",2:"Left ventricular hypertrophy"})

with st.container(key="exercise"):
    st.html('<div class="section"><span>02</span>Exercise and imaging</div>')
    a,b = st.columns(2)
    field(a,"thalach","Maximum heart rate (bpm)",bounds=(71,202))
    field(b,"exang","Exercise-induced angina",yes_no)
    field(a,"oldpeak","Exercise ST depression (oldpeak)",bounds=(0.0,6.2))
    field(b,"slope","Peak exercise ST slope",{1:"Upsloping",2:"Flat",3:"Downsloping"})
    field(a,"ca","Major vessels seen on fluoroscopy",{0:"0",1:"1",2:"2",3:"3",-1:"Unknown"})
    field(b,"thal","Thal test result",{"normal":"Normal","fixed_defect":"Fixed defect","reversible_defect":"Reversible defect","unknown":"Unknown"})

if st.button("Predict",type="primary",width="stretch"):
    if row["ca"] == -1:
        row["ca"] = float("nan")
    result = int(model.predict(pd.DataFrame([row], columns=model.feature_names_in_))[0])
    label = "Disease present" if result else "No disease"
    st.html(f'<div class="outcome c{result}" role="status"><strong>Prediction: {label} (class {result})</strong>Predicted dataset label for this fictional profile. For educational use only.</div>')

with st.expander("About the saved model"):
    st.write("RBF support vector machine · 242 training records · 61 test records. The saved pipeline fills missing vessel counts, standardizes six measurements and encodes categories into a total of 19 inputs.")
    st.write("Test accuracy 90.2% (55/61) · Recall 87.5% (28/32) · Five-fold training accuracy 81.8% on average. The small test set limits generalization.")
    st.markdown("[UCI Heart Disease dataset](https://doi.org/10.24432/C52P4X) · Cleveland subset. Numeric inputs use the observed ranges.")

st.html("""
<style>
.team46{border-top:1px solid #c7dede;margin:18px 0 0;padding:24px 6px 10px;text-align:center;font:15px/1.7 system-ui;color:#173e4a}
.team46 strong{display:block;color:#006b64;font-size:15px}
.team46 small{display:block;color:#48626c;font-size:13px;margin-top:5px}
.team46 span{white-space:nowrap}
.team46 i{color:#43857e;padding:0 10px}
@media(max-width:600px){.team46 span{display:block}.team46 i{display:none}}
</style>
<footer class="team46">
<strong>Developed by Data Trio · Team 46</strong>
<span>Moldakhan Nazerke</span><i>·</i><span>Madi Adilet</span><i>·</i><span>Duisenbay Olzhas</span>
<small>Introduction to Machine Learning · Final Project · 2026</small>
</footer>
""")
