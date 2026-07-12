"""
Gradio demo — Roman Urdu + English code-mixed sentiment classifier.

Run:
    pip install gradio scikit-learn scipy pandas
    python app/app.py

Loads the artifacts exported by the notebook (Section 20.2):
    models/word_vectorizer.pkl
    models/char_vectorizer.pkl
    models/best_classical_model.pkl   (soft-voting ensemble: LR + Complement NB + SVM)
"""

import pickle
import sys
from pathlib import Path

import gradio as gr
from scipy.sparse import hstack

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))
from preprocessing import clean_text  # noqa: E402

MODELS_DIR = ROOT / "models"

with open(MODELS_DIR / "word_vectorizer.pkl", "rb") as f:
    word_vec = pickle.load(f)
with open(MODELS_DIR / "char_vectorizer.pkl", "rb") as f:
    char_vec = pickle.load(f)
with open(MODELS_DIR / "best_classical_model.pkl", "rb") as f:
    model = pickle.load(f)

EMOJI = {"Positive": "🟢", "Negative": "🔴", "Neutral": "🟡"}


def featurize(texts):
    Xw = word_vec.transform(texts)
    Xc = char_vec.transform(texts)
    return hstack([Xw, Xc]).tocsr()


def predict(text):
    if not text or not text.strip():
        return {"Positive": 0.0, "Negative": 0.0, "Neutral": 0.0}
    cleaned = clean_text(text)
    X = featurize([cleaned])
    probs = model.predict_proba(X)[0]
    return {label: float(p) for label, p in zip(model.classes_, probs)}


examples = [
    ["Yeh product bohot acha hai, mujhe bohot pasand aya"],
    ["Bilkul bakwas service thi, dobara nahi lunga"],
    ["Theek thak hai, kuch khas nahi"],
    ["It's amazing yaar, best purchase ever!"],
    ["Waqt zaya kiya, buhat bura experience raha"],
]

with gr.Blocks(title="Roman Urdu Sentiment Analyzer") as demo:
    gr.Markdown(
        "# 🇵🇰 Roman Urdu + English Sentiment Analyzer\n"
        "TF-IDF (word + char n-gram) + soft-voting ensemble (Logistic Regression + "
        "Complement Naive Bayes + calibrated Linear SVM), trained on the "
        "[UCI Roman Urdu Data Set](https://archive.ics.uci.edu/ml/datasets/Roman+Urdu+Data+Set) "
        "(20,000+ real reviews/comments). Type a Roman Urdu, English, or mixed sentence below."
    )
    with gr.Row():
        inp = gr.Textbox(label="Your review / comment", placeholder="e.g. Yeh product bohot acha hai...",
                          lines=3)
    out = gr.Label(label="Predicted sentiment", num_top_classes=3)
    btn = gr.Button("Analyze", variant="primary")

    btn.click(fn=predict, inputs=inp, outputs=out)
    inp.submit(fn=predict, inputs=inp, outputs=out)
    gr.Examples(examples=examples, inputs=inp)

if __name__ == "__main__":
    demo.launch()
