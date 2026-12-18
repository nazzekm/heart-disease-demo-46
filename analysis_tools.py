"""Local explanations and printable summaries for the Cleveland demo."""
from io import BytesIO
from math import comb

import numpy as np
import pandas as pd
from reportlab.pdfgen import canvas


def frame(model, rows):
    data = pd.DataFrame(rows, columns=model.feature_names_in_)
    data["ca"] = data.ca.replace(-1, np.nan)
    return data


def explain(model, row, references):
    """Exact interventional SHAP for the decision score, averaged over references."""
    n = len(row)
    ids = np.arange(2**n)
    masks = (ids[:, None] & (1 << np.arange(n))) != 0
    sizes = masks.sum(axis=1)
    values = np.zeros(len(ids))
    for reference in references:
        mixtures = {
            name: np.where(masks[:, i], row[name], reference[i])
            for i, name in enumerate(model.feature_names_in_)
        }
        values += model.decision_function(frame(model, mixtures)) / len(references)

    # Each subset of k other inputs has weight 1 / (n * C(n-1,k)).
    weights = np.array([1 / (n * comb(n - 1, k)) for k in range(n)])
    effects = {}
    for i, name in enumerate(model.feature_names_in_):
        without = ids[~masks[:, i]]
        changes = values[without + (1 << i)] - values[without]
        effects[name] = changes @ weights[sizes[without]]
    return values[0], dict(sorted(effects.items(), key=lambda item: -abs(item[1])))


def report(record, labels):
    buf = BytesIO()
    pdf = canvas.Canvas(buf, pagesize=(595, 842))
    pdf.setTitle("Heart Disease Predictor | Data Trio")

    def line(y, text, size=11, x=42, bold=False, color="#123847"):
        pdf.setFillColor(color)
        pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        pdf.drawString(x, y, str(text))

    line(790, "DATA TRIO    /    TEAM 46                                       UCI CLEVELAND    /    RBF SVM", 10, bold=True)
    line(745, "Heart Disease Predictor", 26, bold=True)
    line(703, record["prediction"], 19, bold=True, color="#aa4326" if record["result"] else "#00756e")
    line(677, f'{record["profile"]}    |    Class {record["result"]}    |    SVM score {record["score"]:+.3f}')
    line(655, "Positive scores favor disease present. Negative scores favor no disease.")
    line(636, "Scores are uncalibrated and cannot be read as probabilities.")
    for x, title in [(42, "INPUT"), (300, "VALUE"), (477, "SHAP")]:
        line(592, title, 10, x, True)
    for i, (key, value) in enumerate(record["display"].items()):
        y = 563 - 25 * i
        line(y, labels[key], 10)
        line(y, value, 10, 300)
        line(y, f'{record["effects"][key]:+.4f}', 10, 477)
    line(210, f'SHAP reference score {record["base"]:+.3f} (mean of Examples A and B).')
    line(190, "Contributions describe changes in the model score, not medical causes.")
    line(120, "Educational use only. This prediction cannot diagnose or rule out disease.", 11, bold=True)
    pdf.save()
    return buf.getvalue()
