
from pathlib import Path
import argparse
import json
import sys


MINIMUM_MACRO_F1 = 0.90
MINIMUM_CATEGORY_RECALL = 0.80
MINIMUM_CATEGORY_SUPPORT = 20

EXPECTED_CATEGORIES = [
    "Billing",
    "Guest Services",
    "Housekeeping",
    "IT Support",
    "Maintenance",
    "Reservations",
]


def main():
    parser = argparse.ArgumentParser(
        description="HotelOps AI model registration quality gate."
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=Path(
            "ml/cloud_pipeline/local_output/evaluation_report.json"
        ),
    )

    args = parser.parse_args()

    if not args.report.exists():
        print("GATE FAILED: Evaluation report not found.")
        sys.exit(1)

    try:
        report = json.loads(
            args.report.read_text(encoding="utf-8")
        )

        metrics = report["metrics"]
        categories = report["per_category_metrics"]

        if report["template_leakage_check"] != "passed":
            raise ValueError("Template leakage check did not pass.")

        if sorted(categories.keys()) != EXPECTED_CATEGORIES:
            raise ValueError("Missing or unexpected categories.")

        if report["test_samples"] != 120:
            raise ValueError("Unexpected test sample count.")

        failures = []

        macro_f1 = float(metrics["macro_f1"])

        print("=" * 60)
        print("HOTELOPS AI - MODEL QUALITY GATE")
        print("=" * 60)

        print(
            f"\nMacro F1: {macro_f1:.4f} "
            f"(minimum: {MINIMUM_MACRO_F1:.2f})"
        )

        if macro_f1 < MINIMUM_MACRO_F1:
            failures.append("Macro F1 is below the minimum.")

        print("\nCategory recall checks:")

        for category in EXPECTED_CATEGORIES:
            category_metrics = categories[category]

            recall = float(category_metrics["recall"])
            support = int(category_metrics["support"])

            passed = (
                recall >= MINIMUM_CATEGORY_RECALL
                and support >= MINIMUM_CATEGORY_SUPPORT
            )

            print(
                f"{category}: recall={recall:.4f}, "
                f"support={support} -> "
                f"{'PASS' if passed else 'FAIL'}"
            )

            if not passed:
                failures.append(
                    f"{category} failed recall or support requirement."
                )

        print("\nTemplate leakage check: PASSED")

        if failures:
            print("\nGATE FAILED")

            for failure in failures:
                print("-", failure)

            sys.exit(1)

        print("\nGATE PASSED")
        print("Candidate is eligible for model registration.")
        print("Manual approval is still required.")

    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"GATE FAILED: Invalid evaluation report: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
