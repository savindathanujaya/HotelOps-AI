
from pathlib import Path
import argparse
import json


MINIMUM_MACRO_F1 = 0.90
MINIMUM_CATEGORY_RECALL = 0.80
MINIMUM_CATEGORY_SUPPORT = 20
EXPECTED_TEST_SAMPLES = 120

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
        description="HotelOps SageMaker model quality gate."
    )

    parser.add_argument(
        "--report",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "ml/sagemaker_pipeline/gate_output"
        ),
    )

    args = parser.parse_args()

    if not args.report.exists():
        raise FileNotFoundError(
            f"Evaluation report not found: {args.report}"
        )

    report = json.loads(
        args.report.read_text(encoding="utf-8")
    )

    metrics = report["metrics"]
    categories = report["per_category_metrics"]

    failures = []

    # Verify evaluation integrity.
    if report["template_leakage_check"] != "passed":
        failures.append(
            "Template leakage check did not pass."
        )

    if report["test_samples"] != EXPECTED_TEST_SAMPLES:
        failures.append(
            "Unexpected test sample count."
        )

    if sorted(categories.keys()) != EXPECTED_CATEGORIES:
        failures.append(
            "Missing or unexpected categories."
        )

    macro_f1 = float(metrics["macro_f1"])

    if macro_f1 < MINIMUM_MACRO_F1:
        failures.append(
            "Macro F1 is below the minimum threshold."
        )

    category_results = {}

    for category in EXPECTED_CATEGORIES:
        if category not in categories:
            continue

        recall = float(
            categories[category]["recall"]
        )

        support = int(
            categories[category]["support"]
        )

        passed = (
            recall >= MINIMUM_CATEGORY_RECALL
            and support >= MINIMUM_CATEGORY_SUPPORT
        )

        category_results[category] = {
            "recall": recall,
            "support": support,
            "passed": passed,
        }

        if not passed:
            failures.append(
                f"{category} failed recall or support requirement."
            )

    gate_passed = len(failures) == 0

    result = {
        "model_version": report.get("model_version"),
        "gate_passed": gate_passed,
        "quality_gate": (
            "passed" if gate_passed else "failed"
        ),
        "thresholds": {
            "minimum_macro_f1": MINIMUM_MACRO_F1,
            "minimum_category_recall": MINIMUM_CATEGORY_RECALL,
            "minimum_category_support": MINIMUM_CATEGORY_SUPPORT,
            "expected_test_samples": EXPECTED_TEST_SAMPLES,
        },
        "actual_metrics": {
            "macro_f1": macro_f1,
            "test_samples": report["test_samples"],
        },
        "category_results": category_results,
        "failures": failures,
    }

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = args.output_dir / "gate_result.json"

    output_path.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8",
    )

    print("=" * 65)
    print("HOTELOPS AI - SAGEMAKER QUALITY GATE")
    print("=" * 65)

    print(f"\nMacro F1: {macro_f1:.4f}")
    print(
        f"Required minimum: {MINIMUM_MACRO_F1:.2f}"
    )

    print("\nCategory recall checks:")

    for category, values in category_results.items():
        print(
            f"{category}: "
            f"recall={values['recall']:.4f}, "
            f"support={values['support']} -> "
            f"{'PASS' if values['passed'] else 'FAIL'}"
        )

    print("\nTemplate leakage check:",
          report["template_leakage_check"])

    print(
        "\nQUALITY GATE:",
        "PASSED" if gate_passed else "FAILED",
    )

    if failures:
        print("\nFailure reasons:")

        for failure in failures:
            print("-", failure)

    print("\nGate result saved:", output_path.resolve())


if __name__ == "__main__":
    main()
