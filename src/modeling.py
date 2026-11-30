"""Componentes de modelagem e avaliação do projeto de risco de crédito."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

TARGET = "loan_status"
BASE_NUMERIC = [
    "person_age", "person_income", "person_emp_length", "loan_amnt",
    "loan_int_rate", "loan_percent_income", "cb_person_cred_hist_length",
    "comprometimento_renda",
]
CATEGORICAL = [
    "person_home_ownership", "loan_intent", "loan_grade",
    "cb_person_default_on_file",
]


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, BASE_NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])


def make_logistic(C: float) -> Pipeline:
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", LogisticRegression(C=C, class_weight="balanced", max_iter=1200, solver="liblinear", random_state=42)),
    ])


def make_tree(max_depth: int) -> Pipeline:
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=40, class_weight="balanced", random_state=42)),
    ])


def evaluate_model(model: Pipeline, X_train: pd.DataFrame, y_train: pd.Series,
                   X_test: pd.DataFrame, y_test: pd.Series, label: str) -> dict[str, Any]:
    model.fit(X_train, y_train)
    train_proba = model.predict_proba(X_train)[:, 1]
    test_proba = model.predict_proba(X_test)[:, 1]
    train_pred = (train_proba >= 0.5).astype(int)
    test_pred = (test_proba >= 0.5).astype(int)
    return {
        "label": label,
        "model": model,
        "train_roc_auc": roc_auc_score(y_train, train_proba),
        "test_roc_auc": roc_auc_score(y_test, test_proba),
        "train_f1": f1_score(y_train, train_pred),
        "test_f1": f1_score(y_test, test_pred),
        "train_recall": recall_score(y_train, train_pred),
        "test_recall": recall_score(y_test, test_pred),
        "test_precision": precision_score(y_test, test_pred),
        "test_proba": test_proba,
    }


def financial_cost(y_true: pd.Series | np.ndarray, proba: np.ndarray,
                   loan_amount: pd.Series | np.ndarray, threshold: float,
                   fp_rate: float = 0.05, fn_rate: float = 0.50) -> float:
    """Calcula custo esperado simples em reais.

    FP representa rejeitar/reter um bom pagador (5% do valor do empréstimo).
    FN representa aprovar um inadimplente (50% do valor do empréstimo).
    """
    y_true = np.asarray(y_true)
    amount = np.asarray(loan_amount)
    pred = (proba >= threshold).astype(int)
    fp = (pred == 1) & (y_true == 0)
    fn = (pred == 0) & (y_true == 1)
    return float((amount[fp] * fp_rate).sum() + (amount[fn] * fn_rate).sum())


def optimize_threshold(y_true: pd.Series, proba: np.ndarray,
                       loan_amount: pd.Series) -> tuple[float, pd.DataFrame]:
    rows = []
    for threshold in np.arange(0.20, 0.71, 0.01):
        rows.append({
            "threshold": round(float(threshold), 2),
            "custo_total": financial_cost(y_true, proba, loan_amount, float(threshold)),
        })
    table = pd.DataFrame(rows)
    best = float(table.loc[table["custo_total"].idxmin(), "threshold"])
    return best, table


def threshold_metrics(y_true: pd.Series, proba: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": threshold,
        "classification_report": classification_report(y_true, pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
        "f1": f1_score(y_true, pred),
        "recall": recall_score(y_true, pred),
    }


def save_bundle(path: str | Path, model: Pipeline, threshold: float, metadata: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": model, "threshold": threshold, "metadata": metadata}, path)
