"""
stream_monitor.py
------------------
Simulates a real-time feed of incoming loan applications and scores each
one the moment it arrives using RiskEngine. All monetary values are in
INR (Rs).
"""

import argparse
import json
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
from engine.risk_engine import RiskEngine  # noqa: E402

LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "decisions.jsonl"


class ApplicationStream:
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self._counter = 0

    def _next_id(self) -> str:
        self._counter += 1
        return f"APP-{datetime.now().strftime('%H%M%S')}-{self._counter:04d}"

    def next_applicant(self) -> dict:
        rng = self.rng
        income = float(rng.normal(900000, 400000))
        income = max(income, 200000)
        existing_debt = float(max(rng.beta(2, 5) * income * 0.9, 0))

        return {
            "applicant_id": self._next_id(),
            "age": int(rng.integers(21, 60)),
            "annual_income": round(income, 2),
            "employment_years": round(float(rng.gamma(2.0, 3.0)), 1),
            "credit_score": round(float(np.clip(rng.normal(700, 90), 300, 900))),
            "existing_debt": round(existing_debt, 2),
            "credit_utilization": round(float(rng.beta(2, 3)), 3),
            "dependents": int(rng.integers(0, 5)),
            "previous_defaults": int(min(rng.poisson(0.25), 5)),
            "loan_amount_requested": round(float(max(rng.gamma(2.0, 150000), 20000)), 2),
            "loan_term_months": int(rng.choice([12, 24, 36, 48, 60, 84])),
        }

    def stream(self, n=None, interval: float = 1.0):
        count = 0
        while n is None or count < n:
            yield self.next_applicant()
            count += 1
            if interval > 0:
                time.sleep(interval)


class RollingStats:
    def __init__(self, window: int = 200):
        self.window = window
        self.records = deque(maxlen=window)
        self.total_seen = 0
        self.total_approved = 0
        self.total_rejected = 0
        self.total_review = 0

    def update(self, verdict_dict: dict):
        self.records.append(verdict_dict)
        self.total_seen += 1
        if verdict_dict["eligibility"] == "APPROVED":
            self.total_approved += 1
        elif verdict_dict["eligibility"] == "REJECTED":
            self.total_rejected += 1
        else:
            self.total_review += 1

    def summary(self) -> dict:
        if not self.records:
            return {}
        risks = [r["risk_probability"] for r in self.records]
        approved_amounts = [r["approved_amount"] for r in self.records if r["approved_amount"] > 0]
        return {
            "total_seen": self.total_seen,
            "approval_rate": round(self.total_approved / self.total_seen, 3),
            "rejection_rate": round(self.total_rejected / self.total_seen, 3),
            "review_rate": round(self.total_review / self.total_seen, 3),
            "avg_risk_recent": round(float(np.mean(risks)), 3),
            "high_risk_recent_pct": round(sum(1 for r in risks if r >= 0.55) / len(risks), 3),
            "total_approved_volume": round(sum(approved_amounts), 2),
            "window_size": len(self.records),
        }


class RealTimeMonitor:
    def __init__(self, engine: RiskEngine, log_path: Path = LOG_PATH, window: int = 200,
                 alert_risk_threshold: float = 0.75):
        self.engine = engine
        self.stats = RollingStats(window=window)
        self.log_path = log_path
        self.alert_risk_threshold = alert_risk_threshold
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("")

    def _log(self, verdict_dict: dict):
        with open(self.log_path, "a") as f:
            f.write(json.dumps(verdict_dict) + "\n")

    def _print_line(self, applicant: dict, verdict_dict: dict):
        icon = {"APPROVED": "[APPROVED]", "REJECTED": "[REJECTED]",
                "MANUAL_REVIEW": "[REVIEW]  "}[verdict_dict["eligibility"]]
        alert = " *** HIGH RISK ALERT ***" if verdict_dict["risk_probability"] >= self.alert_risk_threshold else ""
        print(
            f"{icon} {verdict_dict['applicant_id']:<20} "
            f"risk={verdict_dict['risk_probability']:.1%} "
            f"({verdict_dict['risk_category']:<6}) "
            f"requested=Rs{verdict_dict['requested_amount']:>10,.0f} "
            f"approved=Rs{verdict_dict['approved_amount']:>10,.0f} "
            f"limit=Rs{verdict_dict['recommended_limit']:>10,.0f}"
            f"{alert}"
        )

    def process(self, applicant: dict, verbose: bool = True) -> dict:
        verdict = self.engine.evaluate(applicant)
        verdict_dict = verdict.to_dict()
        verdict_dict["timestamp"] = datetime.now().isoformat(timespec="seconds")
        self.stats.update(verdict_dict)
        self._log(verdict_dict)
        if verbose:
            self._print_line(applicant, verdict_dict)
        return verdict_dict

    def run(self, stream: ApplicationStream, n: int = 20, interval: float = 1.0,
            print_summary_every: int = 5):
        print("=" * 100)
        print("REAL-TIME LOAN RISK MONITOR -- live application stream (amounts in Rs)")
        print("=" * 100)
        for i, applicant in enumerate(stream.stream(n=n, interval=interval), start=1):
            self.process(applicant)
            if i % print_summary_every == 0:
                s = self.stats.summary()
                print(
                    f"    -- summary (last {s['window_size']}): "
                    f"approval={s['approval_rate']:.0%} "
                    f"rejection={s['rejection_rate']:.0%} "
                    f"review={s['review_rate']:.0%} "
                    f"avg_risk={s['avg_risk_recent']:.1%} "
                    f"approved_volume=Rs{s['total_approved_volume']:,.0f} --"
                )
        print("=" * 100)
        final = self.stats.summary()
        print("FINAL SUMMARY:", json.dumps(final, indent=2))
        return final


def main():
    parser = argparse.ArgumentParser(description="Real-time loan risk monitor demo")
    parser.add_argument("--n", type=int, default=20, help="number of applications to simulate")
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between applications")
    parser.add_argument("--seed", type=int, default=None, help="random seed for reproducibility")
    args = parser.parse_args()

    engine = RiskEngine()
    stream = ApplicationStream(seed=args.seed)
    monitor = RealTimeMonitor(engine)
    monitor.run(stream, n=args.n, interval=args.interval)


if __name__ == "__main__":
    main()