"""
generate_data.py
-----------------
Generates a synthetic loan-applicant dataset (Indian Rupee scale) used to
train the risk model.
Credit score here follows the Indian CIBIL-style scale (300-900).

Run directly to produce data/loan_data.csv
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42


def generate_dataset(n_rows: int = 20000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(21, 60, n_rows)
    income = rng.normal(900000, 400000, n_rows).clip(200000, 5000000)          # annual income, INR
    employment_years = rng.gamma(2.0, 3.0, n_rows).clip(0, 40)
    credit_score = rng.normal(700, 90, n_rows).clip(300, 900)                   # CIBIL-style score
    existing_debt = (rng.beta(2, 5, n_rows) * income * 0.9).clip(0, None)       # INR
    credit_utilization = rng.beta(2, 3, n_rows).clip(0, 1)                      # 0-1 fraction of credit used
    dependents = rng.integers(0, 5, n_rows)
    previous_defaults = rng.poisson(0.25, n_rows).clip(0, 5)
    loan_amount_requested = (rng.gamma(2.0, 150000, n_rows)).clip(20000, 3000000)  # INR
    loan_term_months = rng.choice([12, 24, 36, 48, 60, 84], n_rows)
    monthly_expenses = (income / 12) * rng.uniform(0.25, 0.65, n_rows)

    debt_to_income = existing_debt / (income + 1)
    monthly_income = income / 12
    disposable_income = monthly_income - monthly_expenses - (existing_debt / 60)

    risk_score = (
        0.28 * (1 - (credit_score - 300) / 600)
        + 0.20 * debt_to_income.clip(0, 2) / 2
        + 0.15 * credit_utilization
        + 0.15 * (previous_defaults / 5)
        + 0.10 * (1 - np.clip(employment_years, 0, 15) / 15)
        + 0.07 * (loan_amount_requested / 3000000)
        + 0.05 * (dependents / 4)
    )
    risk_score = risk_score.clip(0, 1)

    center = risk_score.mean() + 1.3 * risk_score.std()
    stretched = 1 / (1 + np.exp(-(risk_score - center) * 20))

    noise = rng.normal(0, 0.02, n_rows)
    risk_score_noisy = (stretched + noise).clip(0, 1)

    default = rng.binomial(1, risk_score_noisy)

    base_capacity = np.clip(disposable_income, 0, None) * 18
    credit_adj = 0.5 + (credit_score - 300) / 600
    risk_adj = 1 - stretched
    safe_limit = (base_capacity * credit_adj * risk_adj).clip(0, 2500000)

    df = pd.DataFrame({
        "age": age,
        "annual_income": income.round(2),
        "employment_years": employment_years.round(1),
        "credit_score": credit_score.round(0),
        "existing_debt": existing_debt.round(2),
        "credit_utilization": credit_utilization.round(3),
        "dependents": dependents,
        "previous_defaults": previous_defaults,
        "loan_amount_requested": loan_amount_requested.round(2),
        "loan_term_months": loan_term_months,
        "monthly_expenses": monthly_expenses.round(2),
        "debt_to_income": debt_to_income.round(3),
        "disposable_income": disposable_income.round(2),
        "default": default,
        "safe_limit": safe_limit.round(2),
    })

    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_path = "data/loan_data.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df):,} rows -> {out_path}")
    print(df.describe().T[["mean", "std", "min", "max"]])
    print("\nDefault rate: {:.2%}".format(df["default"].mean()))