"""
train_model.py
---------------
Trains two models on the synthetic loan dataset (amounts in INR/Rs):

1. risk_model      (RandomForestClassifier) -> probability of default (0-1)
2. limit_model     (RandomForestRegressor)  -> recommended safe loan limit (Rs)

Both are saved to model/ as .pkl files via joblib, along with the exact
feature-column order (feature_columns.pkl) so the inference engine always
builds feature vectors consistently.

Run: python model/train_model.py
"""

import json
import time

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = [
    "age",
    "annual_income",
    "employment_years",
    "credit_score",
    "existing_debt",
    "credit_utilization",
    "dependents",
    "previous_defaults",
    "loan_amount_requested",
    "loan_term_months",
    "monthly_expenses",
    "debt_to_income",
    "disposable_income",
]


def main():
    print("Loading dataset...")
    df = pd.read_csv("data/loan_data.csv")

    X = df[FEATURE_COLUMNS]
    y_risk = df["default"]
    y_limit = df["safe_limit"]

    X_train, X_test, y_risk_train, y_risk_test, y_limit_train, y_limit_test = train_test_split(
        X, y_risk, y_limit, test_size=0.2, random_state=42, stratify=y_risk
    )

    print("\nTraining risk classifier (RandomForestClassifier)...")
    t0 = time.time()
    risk_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    risk_model.fit(X_train, y_risk_train)
    print(f"  trained in {time.time() - t0:.1f}s")

    risk_pred = risk_model.predict(X_test)
    risk_proba = risk_model.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_risk_test, risk_pred)
    auc = roc_auc_score(y_risk_test, risk_proba)
    print(f"  Accuracy: {acc:.3f}  |  ROC-AUC: {auc:.3f}")
    print(classification_report(y_risk_test, risk_pred, target_names=["No Default", "Default"]))

    print("Training limit regressor (RandomForestRegressor)...")
    t0 = time.time()
    limit_model = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    limit_model.fit(X_train, y_limit_train)
    print(f"  trained in {time.time() - t0:.1f}s")

    limit_pred = limit_model.predict(X_test)
    mae = mean_absolute_error(y_limit_test, limit_pred)
    print(f"  MAE: Rs {mae:,.2f}  (avg safe_limit in test set: Rs {y_limit_test.mean():,.2f})")

    risk_importance = dict(zip(FEATURE_COLUMNS, risk_model.feature_importances_.round(4)))
    risk_importance = dict(sorted(risk_importance.items(), key=lambda x: -x[1]))
    print("\nTop risk drivers:")
    for k, v in list(risk_importance.items())[:6]:
        print(f"  {k:<24} {v:.3f}")

    joblib.dump(risk_model, "model/risk_model.pkl")
    joblib.dump(limit_model, "model/limit_model.pkl")
    joblib.dump(FEATURE_COLUMNS, "model/feature_columns.pkl")

    metrics = {
        "risk_accuracy": round(acc, 4),
        "risk_roc_auc": round(auc, 4),
        "limit_mae": round(mae, 2),
        "feature_importance": risk_importance,
    }
    with open("model/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nSaved: model/risk_model.pkl, model/limit_model.pkl, "
          "model/feature_columns.pkl, model/metrics.json")


if __name__ == "__main__":
    main()