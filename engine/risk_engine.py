"""
risk_engine.py
---------------
The core decision engine. Wraps the two trained ML models and turns their
raw output into a human-readable, actionable verdict (amounts in INR):

  - risk_probability   : model's estimated probability of default (0-1)
  - risk_category       : LOW / MEDIUM / HIGH
  - eligibility          : APPROVED / MANUAL_REVIEW / REJECTED
  - recommended_limit   : model-estimated safe loan ceiling (Rs)
  - advice                : human-readable explanation + suggestion

This module has no dependency on how applications arrive (batch, real-time
stream, web request) -- it just takes an applicant dict and returns a verdict.
"""

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"

# ---- Business-rule thresholds (would normally be set by a bank's credit policy) ----
RISK_LOW_MAX = 0.30       # below this -> LOW risk
RISK_MEDIUM_MAX = 0.55    # below this -> MEDIUM risk, above -> HIGH risk

HARD_REJECT_CREDIT_SCORE = 600     # CIBIL score below this -> auto-reject (RBI treats <600 as poor)
HARD_REJECT_DTI = 0.75             # auto-reject if debt-to-income too extreme
MANUAL_REVIEW_BAND = (0.45, 0.55)  # risk probabilities in this band get manual review


@dataclass
class Verdict:
    applicant_id: str
    risk_probability: float
    risk_category: str
    eligibility: str
    recommended_limit: float
    requested_amount: float
    approved_amount: float
    advice: list = field(default_factory=list)

    def to_dict(self):
        return {
            "applicant_id": self.applicant_id,
            "risk_probability": round(self.risk_probability, 4),
            "risk_category": self.risk_category,
            "eligibility": self.eligibility,
            "recommended_limit": round(self.recommended_limit, 2),
            "requested_amount": round(self.requested_amount, 2),
            "approved_amount": round(self.approved_amount, 2),
            "advice": self.advice,
        }


class RiskEngine:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.risk_model = joblib.load(model_dir / "risk_model.pkl")
        self.limit_model = joblib.load(model_dir / "limit_model.pkl")
        self.feature_columns = joblib.load(model_dir / "feature_columns.pkl")

    # -- feature engineering must mirror train_model.py exactly --
    @staticmethod
    def _derive_features(applicant: dict) -> dict:
        income = applicant["annual_income"]
        existing_debt = applicant["existing_debt"]
        monthly_expenses = applicant.get(
            "monthly_expenses", (income / 12) * 0.4
        )
        debt_to_income = existing_debt / (income + 1)
        disposable_income = (income / 12) - monthly_expenses - (existing_debt / 60)

        row = dict(applicant)
        row["debt_to_income"] = debt_to_income
        row["disposable_income"] = disposable_income
        row["monthly_expenses"] = monthly_expenses
        return row

    def _to_feature_frame(self, applicant: dict) -> pd.DataFrame:
        row = self._derive_features(applicant)
        ordered = {col: row[col] for col in self.feature_columns}
        return pd.DataFrame([ordered])

    def evaluate(self, applicant: dict) -> Verdict:
        """
        applicant must contain at minimum:
          age, annual_income, employment_years, credit_score, existing_debt,
          credit_utilization, dependents, previous_defaults,
          loan_amount_requested, loan_term_months
        optionally: monthly_expenses (else estimated)

        All monetary fields are in INR (Rs).
        credit_score follows the CIBIL-style 300-900 scale.
        """
        X = self._to_feature_frame(applicant)

        risk_prob = float(self.risk_model.predict_proba(X)[0, 1])
        raw_limit = float(self.limit_model.predict(X)[0])

        credit_score = applicant["credit_score"]
        dti = X["debt_to_income"].iloc[0]
        requested = applicant["loan_amount_requested"]

        advice = []

        # ---- Hard business rules override the model for extreme cases ----
        if credit_score < HARD_REJECT_CREDIT_SCORE:
            eligibility = "REJECTED"
            advice.append(
                f"CIBIL score ({credit_score:.0f}) is below the minimum policy "
                f"threshold ({HARD_REJECT_CREDIT_SCORE}). Improve credit score before reapplying."
            )
        elif dti > HARD_REJECT_DTI:
            eligibility = "REJECTED"
            advice.append(
                f"Debt-to-income ratio ({dti:.0%}) exceeds the safe maximum "
                f"({HARD_REJECT_DTI:.0%}). Reduce existing debt before reapplying."
            )
        elif MANUAL_REVIEW_BAND[0] <= risk_prob <= MANUAL_REVIEW_BAND[1]:
            eligibility = "MANUAL_REVIEW"
            advice.append(
                "Risk score falls in the borderline range -- recommend manual "
                "underwriter review rather than automatic decision."
            )
        elif risk_prob >= RISK_MEDIUM_MAX:
            eligibility = "REJECTED"
            advice.append(
                f"Estimated default probability ({risk_prob:.1%}) is too high for approval "
                "under current policy."
            )
        else:
            eligibility = "APPROVED"

        # ---- risk category (informational, independent of eligibility) ----
        if risk_prob < RISK_LOW_MAX:
            risk_category = "LOW"
        elif risk_prob < RISK_MEDIUM_MAX:
            risk_category = "MEDIUM"
        else:
            risk_category = "HIGH"

        # ---- loan amount advice ----
        recommended_limit = max(raw_limit, 0)
        if eligibility == "APPROVED":
            approved_amount = min(requested, recommended_limit)
            if requested > recommended_limit:
                advice.append(
                    f"Requested amount (Rs {requested:,.0f}) exceeds the model's safe limit "
                    f"(Rs {recommended_limit:,.0f}). Recommend capping the approved amount at "
                    f"Rs {recommended_limit:,.0f}, or applicant may reapply for the lower amount."
                )
            else:
                advice.append(
                    f"Requested amount is within the safe limit. Full amount "
                    f"(Rs {requested:,.0f}) can be approved."
                )
            if recommended_limit > requested * 1.3:
                advice.append(
                    f"Applicant qualifies for up to Rs {recommended_limit:,.0f}, "
                    f"comfortably above the requested amount."
                )
        elif eligibility == "MANUAL_REVIEW":
            approved_amount = 0.0
            advice.append(
                f"If approved after review, recommend capping at Rs {recommended_limit:,.0f}."
            )
        else:
            approved_amount = 0.0
            advice.append(
                f"Not eligible at requested amount. If risk factors improve, a lower "
                f"amount (around Rs {recommended_limit:,.0f} or less) would carry acceptable risk."
            )

        return Verdict(
            applicant_id=applicant.get("applicant_id", "N/A"),
            risk_probability=risk_prob,
            risk_category=risk_category,
            eligibility=eligibility,
            recommended_limit=recommended_limit,
            requested_amount=requested,
            approved_amount=approved_amount,
            advice=advice,
        )


if __name__ == "__main__":
    # quick smoke test
    engine = RiskEngine()
    sample = {
        "applicant_id": "TEST-0001",
        "age": 34,
        "annual_income": 900000,
        "employment_years": 5.5,
        "credit_score": 740,
        "existing_debt": 120000,
        "credit_utilization": 0.28,
        "dependents": 1,
        "previous_defaults": 0,
        "loan_amount_requested": 250000,
        "loan_term_months": 36,
    }
    verdict = engine.evaluate(sample)
    import json
    print(json.dumps(verdict.to_dict(), indent=2))