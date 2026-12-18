from analysis_tools import explain, frame, report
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
header[data-testid=stHeader]{background:#eff6f6!important}
header[data-testid=stHeader] :is(button,a,svg,span,i){color:#103845!important}
header[data-testid=stHeader] button:hover{background:#d9efec!important}
header[data-testid=stHeader] [data-testid=stToolbarActionButtonIcon]{filter:brightness(0) saturate(100%) invert(19%) sepia(25%) saturate(1270%) hue-rotate(148deg)!important}
.stApp .profile-grid{overflow:auto;border:1px solid #c6deda;border-radius:12px}
.stApp .profile-grid table{width:100%;border-collapse:collapse;margin:0;font-size:14px}
.stApp .profile-grid :is(td,th){padding:10px 12px;text-align:left!important;color:#103845!important;background:white!important;border:0;border-bottom:1px solid #dcebe9}
.stApp .profile-grid tr:nth-child(even) td{background:#f3f9f8!important}
.stApp .profile-grid th{background:#d9f2ee!important;font-weight:700}
.stApp .profile-grid tbody tr:hover td{background:#e1f4ef!important}
@media(max-width:600px){.stApp .profile-grid :is(td,th){padding:8px 5px;font-size:13px;overflow-wrap:anywhere}}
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
.stApp .profile-grid :is(th,td){-webkit-text-fill-color:#103845!important;opacity:1!important}
.stApp .st-key-compare .profile-grid :is(th,td){min-width:clamp(106px,18vw,185px)}
.stApp .st-key-compare .profile-grid tr>:first-child{position:sticky;left:0;z-index:1;font-weight:600;box-shadow:1px 0 #c6deda}
.stApp .profile-grid td:last-child{font-variant-numeric:tabular-nums}
.stApp [data-testid=stCaptionContainer],.stApp [data-testid=stCaptionContainer] *{color:#385762!important;opacity:1!important}
.stApp [data-testid=stNumberInput] input::placeholder{color:#496571!important;-webkit-text-fill-color:#496571!important;opacity:1}
.stApp [data-testid=stAlert]{background:#e4f5f3!important}
.stApp [data-testid=stAlert] *{color:#103845!important}
.stApp [data-testid=stBaseButton-primary]:disabled{opacity:1;background:#526d74!important;color:white!important}
.stApp [data-testid=stBaseButton-primary]:disabled *{color:white!important}
.stApp .st-key-dashboard a{color:#006760!important}
</style>
<div class="hero">
<div class="pulse"></div>
<div class="kicker"><b>+</b> DATA TRIO &nbsp; / &nbsp; TEAM 46</div>
<h1>Heart Disease Predictor</h1>
<p>Explore how an SVM predicts the heart disease label from 13 clinical features in the UCI Cleveland dataset.</p>
</div>
""")
st.html('<div class="note"><b>Educational demo</b> · Use fictional profiles only. Predictions are not medical diagnoses.</div>')
st.html("""
<style>
.st-key-summary,.st-key-details,.st-key-compare,.st-key-dashboard,.st-key-log{
 background:white;padding:clamp(14px,3vw,28px);border:1px solid #dbe7e9;border-radius:20px}
/* Keep controls paired with the light card palette in every Streamlit theme. */
.stApp :is([data-testid=stBaseButton-secondary],[data-testid=stDownloadButton] button){
 min-height:52px;border-radius:14px;background:#e4f5f3!important;border:1px solid #48877f!important}
.stApp :is([data-testid=stBaseButton-secondary],[data-testid=stDownloadButton] button):hover{background:#c9ebe6!important}
.stApp :is([data-testid=stBaseButton-secondary],[data-testid=stDownloadButton] button):focus-visible{outline:3px solid #00756e;outline-offset:2px}
.stApp :is([data-testid=stBaseButton-secondary],[data-testid=stDownloadButton] button,[data-testid=stMetric],[data-testid=stTooltipIcon]),
.stApp :is([data-testid=stBaseButton-secondary],[data-testid=stDownloadButton] button,[data-testid=stMetric],[data-testid=stTooltipIcon]) *{
 color:#103845!important;-webkit-text-fill-color:#103845!important}
.stApp :is([data-testid=stBaseButton-secondary],[data-testid=stDownloadButton] button) p{font-weight:650}
.stApp [data-testid=stCaptionContainer] p{color:#45626c!important}
.stApp [data-testid=stExpander] summary{background:#eff8f7!important;color:#103845!important}
.stApp [data-testid=stExpander] summary *{color:#103845!important}
.stApp [role=tab] p{font-weight:600;color:#153e49}
.stApp [role=tab][aria-selected=true]{border-bottom:3px solid #00756e}
.stApp [data-baseweb=tab-highlight]{background:#00756e}
.track46{height:9px;background:#eaf1f3;border-radius:9px;position:relative;margin:8px 0 16px}
.track46 i{position:absolute;height:100%;border-radius:9px}
.track46 b{position:absolute;height:15px;top:-3px;border-left:1px solid #557482}
.line46{display:flex;justify-content:space-between;gap:10px;font-size:14px;color:#254954}
.line46 strong{white-space:nowrap}
.stApp [data-testid=stMetric]{background:#eff8f7;border-radius:15px;padding:16px}
</style>
""")

tips = {
    "age": "Age in completed years. The Cleveland sample spans 29 to 77.",
    "sex": "Binary sex category recorded in the original dataset.",
    "cp": "Pattern of chest discomfort. Asymptomatic means no reported pain.",
    "trestbps": "Blood pressure recorded at rest on hospital admission.",
    "chol": "Total serum cholesterol in milligrams per deciliter.",
    "fbs": "Whether fasting blood glucose exceeded 120 mg/dL.",
    "restecg": "Electrical activity of the heart recorded at rest.",
    "thalach": "Highest pulse recorded during the exercise test.",
    "exang": "Whether physical exertion triggered chest pain.",
    "oldpeak": "Drop in the ECG ST segment during exercise compared with rest.",
    "slope": "Direction of the ECG ST segment at peak exercise.",
    "ca": "Number of major vessels visible with contrast. Unknown uses the training median.",
    "thal": "Thallium scan of heart blood flow. A reversible defect improves at rest.",
}
labels, choices_by_key, ranges = {}, {}, {}
names = model.feature_names_in_
state = st.session_state
state.setdefault("history", [])
predictions = ["No heart disease predicted", "Heart disease predicted"]
colors = ["#008477", "#c35430"]


custom = "New profile"
state.setdefault("serial", 2)
state.setdefault("generation", 0)


def reset():
    state.profile = custom if state.profile == custom else "Example A"
    state.generation += 1
    state.pop("current", None)


def grid(data):
    html = pd.DataFrame(data).to_html(index=False, border=0, escape=True)
    st.html('<div class="profile-grid" tabindex="0">' + html + '</div>')


def display_values(values):
    return {k: choices_by_key[k][v] if k in choices_by_key else str(v)
            for k, v in values.items()}


def bar(title, value, fraction, signed=False):
    center = 50 if signed else 0
    width = abs(fraction) * (100 - center)
    left = center - width if fraction < 0 else center
    color = colors[int(signed and fraction > 0)]
    tick = '<b style="left:50%"></b>' if signed else ""
    st.html(f"""<div class="line46"><span>{title}</span><strong>{value}</strong></div>
    <div class="track46"><i style="left:{left}%;width:{width}%;background:{color}"></i>{tick}</div>""")


predict, compare, dashboard, history = st.tabs(["Predict", "Compare", "Model", "History"])
with predict:
    with st.container(key="cases"):
        case = st.radio("Start with an example or enter your own fictional data", [*examples, custom], horizontal=True, key="profile")
        st.caption("Predict saves each new or edited profile to Compare and History for this session. Reset clears the form.")
    values = dict(zip(names, examples.get(case, [None] * len(names))))
    row = {}

    def field(col, name, label, choices=None, bounds=None):
        labels[name] = label
        if choices:
            choices_by_key[name] = choices
        else:
            ranges[name] = bounds
        default = values[name]
        key = f"{state.generation}-{case}-{name}"
        if choices is not None:
            options = list(choices)
            row[name] = col.selectbox(label, options, index=None if default is None else options.index(default),
                                      format_func=choices.get, key=key, help=tips[name])
        else:
            row[name] = col.number_input(label, *bounds, value=default, placeholder=f"{bounds[0]}–{bounds[1]}", key=key, help=tips[name])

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

    primary, secondary = st.columns([3, 1])
    secondary.button("Reset", on_click=reset, width="stretch")
    missing = [labels[k] for k, v in row.items() if v is None]
    if missing:
        st.caption(f"Complete all 13 fields to predict. {13-len(missing)} of 13 filled.")
    current = state.get("current")
    if current and (row != current["row"] or case != current.get("source")):
        state.pop("current")

    if primary.button("Predict", type="primary", width="stretch", disabled=bool(missing)):
        data = frame(model, [row])
        result = int(model.predict(data)[0])
        score = model.decision_function(data)[0]
        base, effects = explain(model, row, list(examples.values()))
        profile = case
        if case == custom or row != values:
            state.serial += 1
            profile = f"Profile {state.serial}"
        record = dict(profile=profile, source=case, result=result, prediction=predictions[result],
                      row=row, display=display_values(row), score=score, base=base, effects=effects)
        state.current = record
        state.history = [record, *state.history]

    if "current" in state:
        record = state.current
        result, score = record["result"], record["score"]
        effects = record["effects"]
        with st.container(key="summary"):
            st.html(f"""<div class="outcome c{result}" role="status">
            <small>{record["profile"].upper()} &nbsp; / &nbsp; CLASS {result}</small>
            <strong>{record['prediction']}</strong>
            The SVM placed this profile on the {'positive' if result else 'negative'} side of its
            decision boundary using all 13 inputs. This result cannot confirm or rule out heart disease.</div>""")
            st.markdown("#### SVM decision score")
            scale = max(3, abs(score))
            bar("← No disease  ·  0  ·  Disease present →", f"{score:+.3f}", score / scale, True)
            st.caption(f"Scale ±{scale:.2f}. A score closer to zero means a closer decision. This model does not provide calibrated probabilities.")
            st.download_button("Download PDF report", report(record, labels),
                               "heart-prediction.pdf", "application/pdf", width="stretch", on_click="ignore")

        with st.container(key="details"):
            st.markdown("#### What shaped this prediction?")
            st.caption("SHAP contributions to the SVM score. Teal shifts toward class 0 and orange toward class 1. These effects use the original Examples A and B as references and do not establish medical causes.")
            peak = max(map(abs, effects.values())) or 1
            for i, (key, effect) in enumerate(effects.items()):
                if i < 5:
                    bar(f"{labels[key]} · {record['display'][key]}", f"{effect:+.3f}", effect / peak, True)
            st.caption(f"Reference (mean of A and B) {record['base']:+.3f}  ·  Combined shift {sum(effects.values()):+.3f}  ·  Final score {score:+.3f}")
            with st.expander("All 13 SHAP contributions"):
                grid([{"Feature": labels[k], "Value": record["display"][k], "SHAP": f"{v:+.4f}"}
                          for k, v in effects.items()])
            st.divider()
            st.markdown("#### Your measurements")
            st.caption("Each bar spans the observed dataset range. The endpoints are not clinical thresholds.")
            for k, (low, high) in ranges.items():
                bar(f"{labels[k]} · {low}–{high}", row[k], (row[k] - low) / (high - low))

with compare, st.container(key="compare"):
    st.markdown("### Compare profiles")
    st.caption("Examples A and B are fixed. New and edited profiles appear here after Predict, newest first. Scroll sideways to see more profiles.")
    samples = frame(model, list(examples.values()))
    table = {"Measurement": ["Prediction", "SVM score", *labels.values()]}
    for col, (name, inputs), outcome, score in zip(st.columns(2), examples.items(),
                                                   model.predict(samples), model.decision_function(samples)):
        col.html(f'<div class="outcome c{outcome}">{name}<strong>{predictions[outcome]}</strong>SVM score {score:+.3f}</div>')
        display = display_values(dict(zip(names, inputs)))
        table[name] = [predictions[outcome], f"{score:+.3f}", *display.values()]
    for item in state.history:
        if item["profile"] not in examples:
            table[item["profile"]] = [item["prediction"], f"{item['score']:+.3f}", *item["display"].values()]
    grid(table)
    st.download_button("Download comparison CSV", pd.DataFrame(table).to_csv(index=False),
                       "comparison.csv", "text/csv", on_click="ignore")

with dashboard, st.container(key="dashboard"):
    st.markdown("### Model performance")
    st.caption("Reported project metrics · UCI Cleveland · 303 records")
    for col, item in zip(st.columns(3), [("Test accuracy", "90.2%"), ("Recall", "87.5%"), ("5-fold accuracy", "81.8%")]):
        col.metric(*item)
    st.markdown("#### Test results")
    bar("Correct predictions", "55 / 61", 55 / 61)
    bar("Positive cases identified", "28 / 32", 28 / 32)
    st.write("The RBF support vector machine trained on 242 records. Its pipeline fills missing vessel counts, scales six measurements and encodes categories into 19 model inputs.")
    st.write("Cross-validation averages five training folds. The small test set of 61 records limits how well these results generalize.")
    st.markdown("[UCI Heart Disease dataset](https://doi.org/10.24432/C52P4X)")

with history, st.container(key="log"):
    st.markdown("### Prediction history")
    st.caption("All predictions in this session, newest first. Clear history also removes saved profiles from Compare.")
    if state.history:
        if st.button("Clear history"):
            state.history = []
            state.pop("current", None)
            st.rerun()
        for i, item in enumerate(state.history):
            with st.expander(f"{item['profile']} · {item['prediction']} · {item['score']:+.3f}"):
                grid([{"Input": labels[k], "Value": v} for k, v in item["display"].items()])
                st.download_button("Download PDF", report(item, labels), f"prediction-{i+1}.pdf",
                                   "application/pdf", key=f"pdf{i}", on_click="ignore")
    else:
        st.info("Use Predict to save your first result here.")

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
