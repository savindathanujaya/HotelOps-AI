
import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GATE_SCRIPT = (
    PROJECT_ROOT
    / "ml"
    / "sagemaker_pipeline"
    / "gate.py"
)

CATEGORIES = [
    "Billing",
    "Guest Services",
    "Housekeeping",
    "IT Support",
    "Maintenance",
    "Reservations",
]


def create_evaluation_report(macro_f1=0.95, recall=0.90):
    return {
        "model_version": "test-model",
        "template_leakage_check": "passed",
        "test_samples": 120,
        "metrics": {
            "macro_f1": macro_f1
        },
        "per_category_metrics": {
            category: {
                "recall": recall,
                "support": 20
            }
            for category in CATEGORIES
        }
    }


def run_quality_gate(tmp_path, report):
    report_path = tmp_path / "evaluation_report.json"
    output_dir = tmp_path / "gate_output"

    report_path.write_text(
        json.dumps(report),
        encoding="utf-8"
    )

    result = subprocess.run(
        [
            sys.executable,
            str(GATE_SCRIPT),
            "--report",
            str(report_path),
            "--output-dir",
            str(output_dir),
        ],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
    )

    assert result.returncode == 0, result.stderr

    gate_result_path = output_dir / "gate_result.json"

    assert gate_result_path.exists()

    return json.loads(
        gate_result_path.read_text(encoding="utf-8")
    )


def test_quality_gate_passes_for_valid_report(tmp_path):
    report = create_evaluation_report()

    result = run_quality_gate(tmp_path, report)

    assert result["gate_passed"] is True
    assert result["quality_gate"] == "passed"
    assert result["failures"] == []


def test_quality_gate_fails_when_macro_f1_is_too_low(tmp_path):
    report = create_evaluation_report(macro_f1=0.85)

    result = run_quality_gate(tmp_path, report)

    assert result["gate_passed"] is False
    assert result["quality_gate"] == "failed"

    assert any(
        "Macro F1" in failure
        for failure in result["failures"]
    )


def test_quality_gate_fails_when_category_recall_is_too_low(tmp_path):
    report = create_evaluation_report(recall=0.70)

    result = run_quality_gate(tmp_path, report)

    assert result["gate_passed"] is False
    assert result["quality_gate"] == "failed"

    assert any(
        "failed recall or support requirement" in failure
        for failure in result["failures"]
    )
