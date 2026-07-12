"""
Train and evaluate classical ML baselines for Roman Urdu + English
code-mixed sentiment classification.

Models: Multinomial Naive Bayes, Logistic Regression, Linear SVM
Features: word-level TF-IDF (1-2 grams) + char-level TF-IDF (3-5 grams)
          (char n-grams are important here because Roman Urdu has no fixed
          spelling standard, so char n-grams generalize across variants like
          "acha"/"acha"/"achha")
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from preprocessing import clean_text

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "roman_urdu_dataset.csv"
PROCESSED_CSV = ROOT / "data" / "processed" / "clean_dataset.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def load_and_clean() -> pd.DataFrame:
    df = pd.read_csv(RAW_CSV, header=None, names=["text", "sentiment", "junk"],
                      encoding="utf-8")
    df = df.drop(columns=["junk"])
    df = df.dropna(subset=["text", "sentiment"])

    # fix known label typo in the raw UCI/Sharf dataset
    df["sentiment"] = df["sentiment"].replace({"Neative": "Negative"})
    df = df[df["sentiment"].isin(["Positive", "Negative", "Neutral"])]

    df = df.drop_duplicates(subset=["text"])
    df["clean_text"] = df["text"].apply(clean_text)
    df = df[df["clean_text"].str.strip().str.len() > 0]
    df = df.reset_index(drop=True)

    PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_CSV, index=False)
    return df


def build_features(train_texts, val_texts, test_texts):
    word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000,
                                sublinear_tf=True)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                min_df=2, max_features=20000, sublinear_tf=True)

    Xw_train = word_vec.fit_transform(train_texts)
    Xc_train = char_vec.fit_transform(train_texts)
    X_train = hstack([Xw_train, Xc_train]).tocsr()

    Xw_val = word_vec.transform(val_texts)
    Xc_val = char_vec.transform(val_texts)
    X_val = hstack([Xw_val, Xc_val]).tocsr()

    Xw_test = word_vec.transform(test_texts)
    Xc_test = char_vec.transform(test_texts)
    X_test = hstack([Xw_test, Xc_test]).tocsr()

    return X_train, X_val, X_test, word_vec, char_vec


def evaluate(model, X, y, labels):
    preds = model.predict(X)
    acc = accuracy_score(y, preds)
    f1_macro = f1_score(y, preds, average="macro")
    report = classification_report(y, preds, target_names=labels, output_dict=True)
    cm = confusion_matrix(y, preds, labels=labels)
    return {"accuracy": acc, "f1_macro": f1_macro, "report": report,
            "confusion_matrix": cm.tolist()}


def main():
    df = load_and_clean()
    labels = sorted(df["sentiment"].unique())

    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["sentiment"],
                                          random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.50,
                                        stratify=temp_df["sentiment"], random_state=42)

    X_train, X_val, X_test, word_vec, char_vec = build_features(
        train_df["clean_text"], val_df["clean_text"], test_df["clean_text"])

    y_train, y_val, y_test = train_df["sentiment"], val_df["sentiment"], test_df["sentiment"]

    models = {
        "naive_bayes": MultinomialNB(),
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced",
                                                    C=5.0, n_jobs=-1),
        "linear_svm": LinearSVC(class_weight="balanced", C=1.0, max_iter=5000),
    }

    results = {}
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        model.fit(X_train, y_train)
        val_res = evaluate(model, X_val, y_val, labels)
        test_res = evaluate(model, X_test, y_test, labels)
        results[name] = {"val": val_res, "test": test_res}
        print(f"[{name}] val_acc={val_res['accuracy']:.4f} val_f1_macro={val_res['f1_macro']:.4f} "
              f"| test_acc={test_res['accuracy']:.4f} test_f1_macro={test_res['f1_macro']:.4f}")
        with open(MODELS_DIR / f"{name}.pkl", "wb") as f:
            pickle.dump(model, f)

    with open(MODELS_DIR / "word_vectorizer.pkl", "wb") as f:
        pickle.dump(word_vec, f)
    with open(MODELS_DIR / "char_vectorizer.pkl", "wb") as f:
        pickle.dump(char_vec, f)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)

    return results, (train_df, val_df, test_df), (word_vec, char_vec)


if __name__ == "__main__":
    main()
