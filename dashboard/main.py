"""
main.py
-------
Single entry point for the whole Real-Time Loan Risk Analysis system.
All monetary values are in INR (Rs).
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def cmd_setup(args):
    print(">> Generating synthetic training data...")
    subprocess.run([sys.executable, "data/generate_data.py"], check=True, cwd=ROOT)
    print("\n>> Training risk & limit models...")
    subprocess.run([sys.executable, "model/train_model.py"], check=True, cwd=ROOT)
    print("\nSetup complete. You can now run: python main.py monitor")


def cmd_monitor(args):
    from engine.risk_engine import RiskEngine
    from engine.stream_monitor import ApplicationStream, RealTimeMonitor

    engine = RiskEngine()
    stream = ApplicationStream(seed=args.seed)
    monitor = RealTimeMonitor(engine)
    monitor.run(stream, n=args.n, interval=args.interval)


def cmd_dashboard(args):
    subprocess.run([sys.executable, "dashboard/app.py"], check=True, cwd=ROOT)


def cmd_check(args):
    from engine.risk_engine import RiskEngine

    print("Enter applicant details in Rs (press Enter to use the example default shown):\n")

    def ask(prompt, default, cast=float):
        raw = input(f"{prompt} [{default}]: ").strip()
        return cast(raw) if raw else cast(default)

    applicant = {
        "applicant_id": input("Applicant ID [APPLICANT-001]: ").strip() or "APPLICANT-001",
        "age": ask("Age", 35, int),
        "annual_income": ask("Annual income (Rs)", 900000),
        "employment_years": ask("Years employed", 4),
        "credit_score": ask("CIBIL score (300-900)", 700),
        "existing_debt": ask("Existing debt (Rs)", 120000),
        "credit_utilization": ask("Credit utilization (0-1)", 0.35),
        "dependents": ask("Number of dependents", 1, int),
        "previous_defaults": ask("Previous defaults (count)", 0, int),
        "loan_amount_requested": ask("Loan amount requested (Rs)", 250000),
        "loan_term_months": ask("Loan term (months)", 36, int),
    }

    engine = RiskEngine()
    verdict = engine.evaluate(applicant)
    result = verdict.to_dict()

    print("\n" + "=" * 60)
    print("LOAN RISK ASSESSMENT RESULT")
    print("=" * 60)
    print(f"Applicant:           {result['applicant_id']}")
    print(f"Default risk:        {result['risk_probability']:.1%}  ({result['risk_category']})")
    print(f"Eligibility:         {result['eligibility']}")
    print(f"Requested amount:    Rs {result['requested_amount']:,.2f}")
    print(f"Recommended limit:   Rs {result['recommended_limit']:,.2f}")
    print(f"Approved amount:     Rs {result['approved_amount']:,.2f}")
    print("\nAdvice:")
    for line in result["advice"]:
        print(f"  - {line}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Real-Time Loan Risk Analysis System")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("setup", help="Generate data and train models (run this first)")

    p_monitor = sub.add_parser("monitor", help="Run the real-time CLI monitor")
    p_monitor.add_argument("--n", type=int, default=None, help="number of applications (default: infinite)")
    p_monitor.add_argument("--interval", type=float, default=1.0, help="seconds between applications")
    p_monitor.add_argument("--seed", type=int, default=None)

    sub.add_parser("dashboard", help="Launch the live web dashboard")
    sub.add_parser("check", help="Interactively score a single applicant")

    args = parser.parse_args()

    if args.command == "setup":
        cmd_setup(args)
    elif args.command == "monitor":
        cmd_monitor(args)
    elif args.command == "dashboard":
        cmd_dashboard(args)
    elif args.command == "check":
        cmd_check(args)


if __name__ == "__main__":
    main()

