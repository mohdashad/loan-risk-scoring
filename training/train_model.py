from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

FEATURE_NAMES = [
    "ltv_market",
    "ltv_declared",
    "emi_to_income_ratio",
    "property_value_gap_ratio",
    "income",
    "credit_score",
    "age",
    "payment_stress_index",
    "credit_utilization_ratio",
    "repayment_history_score",
    "transaction_behavior_score",
    "regional_unemployment",
    "regional_inflation",
    "recession_indicator",
    "average_monthly_balance",
    "cash_deposits_pct",
]


def generate_synthetic_dataset(n_samples: int = 5000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    ltv_market = rng.uniform(0.1, 0.95, size=n_samples)
    ltv_declared = ltv_market * rng.uniform(0.9, 1.1, size=n_samples)
    emi_to_income_ratio = rng.uniform(0.02, 0.7, size=n_samples)
    property_value_gap_ratio = rng.uniform(-0.2, 0.5, size=n_samples)
    income = rng.uniform(3e5, 3e7, size=n_samples)
    credit_score = rng.uniform(500, 850, size=n_samples)
    age = rng.uniform(21, 70, size=n_samples)
    payment_stress_index = rng.uniform(0, 10, size=n_samples)
    credit_utilization_ratio = rng.uniform(0.0, 1.0, size=n_samples)
    repayment_history_score = rng.uniform(0.0, 1.0, size=n_samples)
    transaction_behavior_score = rng.uniform(0.0, 1.0, size=n_samples)
    regional_unemployment = rng.uniform(2.0, 15.0, size=n_samples)
    regional_inflation = rng.uniform(1.0, 12.0, size=n_samples)
    recession_indicator = rng.integers(0, 2, size=n_samples)
    average_monthly_balance = rng.uniform(1e4, 2e6, size=n_samples)
    cash_deposits_pct = rng.uniform(0.0, 80.0, size=n_samples)

    df = pd.DataFrame({
        "ltv_market": ltv_market,
        "ltv_declared": ltv_declared,
        "emi_to_income_ratio": emi_to_income_ratio,
        "property_value_gap_ratio": property_value_gap_ratio,
        "income": income,
        "credit_score": credit_score,
        "age": age,
        "payment_stress_index": payment_stress_index,
        "credit_utilization_ratio": credit_utilization_ratio,
        "repayment_history_score": repayment_history_score,
        "transaction_behavior_score": transaction_behavior_score,
        "regional_unemployment": regional_unemployment,
        "regional_inflation": regional_inflation,
        "recession_indicator": recession_indicator,
        "average_monthly_balance": average_monthly_balance,
        "cash_deposits_pct": cash_deposits_pct,
    })

    risk_score = (
        2.5 * df["ltv_market"]
        + 2.0 * df["emi_to_income_ratio"]
        + 1.5 * df["property_value_gap_ratio"].clip(lower=0)
        - 1.8 * (df["credit_score"] - 500) / 350.0
        + 0.8 * (df["payment_stress_index"] / 10.0)
        + 1.0 * df["credit_utilization_ratio"]
        - 1.5 * df["repayment_history_score"]
        - 1.0 * df["transaction_behavior_score"]
        + 0.6 * (df["regional_unemployment"] / 15.0)
        + 0.5 * df["recession_indicator"]
    )

    threshold = np.percentile(risk_score, 80)
    df["default"] = (risk_score >= threshold).astype(int)

    return df


def train_and_save_model():
    df = generate_synthetic_dataset()

    X = df[FEATURE_NAMES]
    y = df["default"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print(f"Accuracy:  {acc:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall:    {rec:.3f}")
    print(f"F1-score:  {f1:.3f}")
    print(f"ROC-AUC:   {auc:.3f}")

    project_root = Path(__file__).resolve().parents[1]
    model_path = project_root / "app" / "model" / "model.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump({"model": model, "feature_names": FEATURE_NAMES}, model_path)
    print(f"Saved model to {model_path}")


if __name__ == "__main__":
    train_and_save_model()
