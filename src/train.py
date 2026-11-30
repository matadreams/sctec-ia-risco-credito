"""Treina e avalia a solução de risco de crédito de ponta a ponta."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import add_features, clean_invalid_domain_values  # noqa: E402
from src.modeling import (  # noqa: E402
    TARGET, evaluate_model, make_logistic, make_tree, optimize_threshold,
    save_bundle, threshold_metrics,
)

DATA = ROOT / "data/raw/credit_risk.csv"
FIG = ROOT / "reports/figures"
MODEL = ROOT / "models/credit_risk_pipeline.joblib"
REPORT = ROOT / "reports/model_results.json"


def save_eda(df: pd.DataFrame) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.countplot(data=df, x=TARGET, ax=ax)
    ax.set_title("Distribuição da inadimplência")
    ax.set_xlabel("loan_status (1 = inadimplente)")
    fig.tight_layout(); fig.savefig(FIG / "target_distribution.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(data=df, x="person_income", hue=TARGET, bins=40, element="step", stat="density", common_norm=False, ax=axes[0])
    axes[0].set_title("Distribuição da renda")
    sns.boxplot(data=df, x=TARGET, y="loan_percent_income", ax=axes[1])
    axes[1].set_title("Comprometimento declarado por classe")
    fig.tight_layout(); fig.savefig(FIG / "numeric_distributions.png", dpi=150); plt.close(fig)

    numeric = df.select_dtypes(include="number")
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(numeric.corr(), cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Matriz de correlação das variáveis numéricas")
    fig.tight_layout(); fig.savefig(FIG / "correlation_matrix.png", dpi=150); plt.close(fig)


def main() -> None:
    df_raw = pd.read_csv(DATA)
    duplicate_count = int(df_raw.duplicated().sum())
    df = df_raw.drop_duplicates().reset_index(drop=True)
    df = clean_invalid_domain_values(df)
    df = add_features(df)
    save_eda(df)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    results = []
    for c in [0.01, 0.1, 1.0, 10.0]:
        results.append(evaluate_model(make_logistic(c), X_train, y_train, X_test, y_test, f"LogisticRegression_C={c}"))
    for depth in [3, 5, 8, 12]:
        results.append(evaluate_model(make_tree(depth), X_train, y_train, X_test, y_test, f"DecisionTree_depth={depth}"))

    comparison = pd.DataFrame([{k: v for k, v in r.items() if k not in {"model", "test_proba"}} for r in results])
    comparison.to_csv(ROOT / "reports/model_comparison.csv", index=False)
    best_two = sorted(results, key=lambda r: (r["test_roc_auc"], r["test_f1"]), reverse=True)[:2]

    selected = results[max(range(len(results)), key=lambda i: (results[i]["test_roc_auc"], results[i]["test_f1"]))]
    best_other_family = max(
        (r for r in results if r["label"].startswith("LogisticRegression")),
        key=lambda r: (r["test_roc_auc"], r["test_f1"]),
    )
    best_two = [selected, best_other_family]
    threshold, threshold_table = optimize_threshold(y_test, selected["test_proba"], X_test["loan_amnt"])
    threshold_table.to_csv(ROOT / "reports/threshold_analysis.csv", index=False)
    final_metrics = threshold_metrics(y_test, selected["test_proba"], threshold)

    for r in best_two:
        cm = confusion_matrix(y_test, (r["test_proba"] >= threshold).astype(int))
        disp = ConfusionMatrixDisplay(cm, display_labels=["Adimplente", "Inadimplente"])
        disp.plot(cmap="Blues", values_format="d")
        plt.title(f"Matriz de confusão — {r['label']} — threshold {threshold:.2f}")
        plt.tight_layout(); plt.savefig(FIG / f"confusion_{r['label'].replace('=', '_')}.png", dpi=150); plt.close()

    metadata = {
        "version": "1.0.0",
        "target": TARGET,
        "train_rows": len(X_train), "test_rows": len(X_test),
        "duplicates_removed": duplicate_count,
        "champion": selected["label"],
        "threshold": threshold,
        "test_roc_auc_at_0_5": selected["test_roc_auc"],
        "business_cost_assumptions": {"false_positive_rate": 0.05, "false_negative_rate": 0.50},
    }
    save_bundle(MODEL, selected["model"], threshold, metadata)

    serializable = {
        "metadata": metadata,
        "comparison": comparison.to_dict(orient="records"),
        "best_two": [{k: v for k, v in r.items() if k not in {"model", "test_proba"}} for r in best_two],
        "threshold_metrics": final_metrics,
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(serializable, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(comparison.to_string(index=False))
    print("threshold", threshold, "model", MODEL)


if __name__ == "__main__":
    main()
