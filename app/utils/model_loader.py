import joblib
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report


@st.cache_resource(show_spinner=False)
def load_model():
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    model = joblib.load("models/classifier_model.pkl")
    return vectorizer, model


@st.cache_data(show_spinner=False)
def load_dataset():
    df = pd.read_csv("data/final/final_dataset.csv")
    return df


@st.cache_data(show_spinner=False)
def get_tfidf_matrix():
    vectorizer, _ = load_model()
    df = load_dataset()
    X = vectorizer.transform(df["clean_text"].fillna(""))
    y = df["category"]
    return X, y, vectorizer


@st.cache_data(show_spinner=False)
def get_all_model_results():
    """Hitung hasil semua model (NB, SVM, LR) pada split yang bebas data leakage."""
    vectorizer, model_nb = load_model()
    df = load_dataset()
    X_text = df["clean_text"].fillna("")
    y = df["category"]

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train = vectorizer.transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    results = {}
    labels = sorted(y.unique())

    # Naive Bayes (sudah trained)
    y_pred_nb = model_nb.predict(X_test)
    results["Naive Bayes"] = _build_result(y_test, y_pred_nb, labels, model_nb)

    # Linear SVM
    svm = LinearSVC(max_iter=1000, random_state=42)
    svm.fit(X_train, y_train)
    y_pred_svm = svm.predict(X_test)
    results["Linear SVM"] = _build_result(y_test, y_pred_svm, labels, None)

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42, solver="lbfgs", multi_class="multinomial")
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    results["Logistic Regression"] = _build_result(y_test, y_pred_lr, labels, None)

    return results, labels


def _build_result(y_test, y_pred, labels, model_obj):
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels),
        "report": classification_report(y_test, y_pred, output_dict=True),
        "y_test": list(y_test),
        "y_pred": list(y_pred),
    }
