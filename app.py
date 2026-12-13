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
st.caption("TEAM 46   /   DATA TRIO     •     INTRO TO MACHINE LEARNING")
st.title("Heart Disease Predictor")
st.write("Explore how an SVM classifies a fictional profile into one of two UCI Cleveland dataset classes using 13 clinical features.")
st.info("Classroom demo only. Use fictional data. This model cannot diagnose heart disease.")
case = st.radio("Start with a profile, then edit any value", list(examples), horizontal=True)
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

with st.container(border=True):
    st.subheader("01  ·  Profile and resting measurements")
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

with st.container(border=True):
    st.subheader("02  ·  Exercise and imaging")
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
    st.subheader(f"Prediction: {label} (class {result})")
    st.caption("This is a predicted dataset label for the fictional profile. It is not a medical assessment.")

with st.expander("About the saved model"):
    st.write("RBF support vector machine · 242 training records · 61 test records. The saved pipeline fills missing vessel counts, standardizes six measurements and encodes categories into a total of 19 inputs.")
    st.write("Test accuracy 90.2% (55/61) · Recall 87.5% (28/32) · Five-fold training accuracy 81.8% on average. The small test set limits generalization.")
    st.markdown("[UCI Heart Disease dataset](https://doi.org/10.24432/C52P4X) · Cleveland subset. Numeric inputs use the observed ranges.")
