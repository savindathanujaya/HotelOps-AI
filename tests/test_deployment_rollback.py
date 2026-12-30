
import json
import os
import subprocess
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = PROJECT_ROOT / ".github" / "workflows" / "deploy-model.yml"
GIT_BASH = Path(r"C:\Program Files\Git\bin\bash.exe")


def extract_rollback_script():
    """Extract the actual rollback shell script from the GitHub workflow."""
    import yaml

    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["deploy"]["steps"]

    for step in steps:
        if step.get("name") == "Automatic rollback and failure cleanup":
            return step["run"]

    raise AssertionError("Rollback step was not found in the workflow.")


def run_rollback_simulation(tmp_path, scenario):
    """Run the actual workflow rollback script against a mocked AWS CLI."""
    script = extract_rollback_script()

    mock_bin = tmp_path / "mock-bin"
    mock_bin.mkdir()

    state_file = tmp_path / "aws-state.json"
    log_file = tmp_path / "aws-calls.log"

    state = {
        "status": "InService",
        "config": "new-config",
        "endpoint_exists": True,
        "scenario": scenario,
    }
    state_file.write_text(json.dumps(state), encoding="utf-8")

   
    
    mock_jq = mock_bin / "jq"
    mock_jq.write_text(
        r'''#!/usr/bin/env bash
FIELD=""
for ARG in "$@"; do
    case "$ARG" in
        .EndpointStatus|.EndpointConfigName)
            FIELD="${ARG#.}"
            ;;
    esac
done

python -c 'import json,sys; d=json.load(sys.stdin); print(d.get(sys.argv[1], "null"))' "$FIELD"
''',
        encoding="utf-8",
    )
    mock_jq.chmod(0o755)



    mock_aws = mock_bin / "aws"
    mock_aws.write_text(
        r'''#!/usr/bin/env bash
set -u

STATE_FILE="$MOCK_STATE_FILE"
LOG_FILE="$MOCK_LOG_FILE"

echo "$*" >> "$LOG_FILE"

python - "$STATE_FILE" "$@" <<'PY'
import json
import sys

path = sys.argv[1]
args = sys.argv[2:]

with open(path, encoding="utf-8") as f:
    state = json.load(f)

command = args[:2]

if command == ["sagemaker", "describe-endpoint"]:
    if not state["endpoint_exists"]:
        sys.exit(1)

    print(json.dumps({
        "EndpointStatus": state["status"],
        "EndpointConfigName": state["config"]
    }))

elif command == ["sagemaker", "update-endpoint"]:
    if state["scenario"] == "update_fails":
        sys.exit(1)

    state["config"] = args[args.index("--endpoint-config-name") + 1]
    state["status"] = "InService"

elif command == ["sagemaker", "wait"]:
    if state["scenario"] == "wait_fails":
        sys.exit(1)

elif command == ["sagemaker", "list-endpoints"]:
    print("1" if state["endpoint_exists"] else "0")

elif command == ["sagemaker", "delete-endpoint"]:
    state["endpoint_exists"] = False

elif command == ["sagemaker", "create-endpoint"]:
    state["endpoint_exists"] = True
    state["config"] = args[args.index("--endpoint-config-name") + 1]
    state["status"] = "InService"

elif command == ["sagemaker", "delete-endpoint-config"]:
    pass

elif command == ["sagemaker", "delete-model"]:
    pass

else:
    print("Unsupported mocked AWS command:", args, file=sys.stderr)
    sys.exit(2)

with open(path, "w", encoding="utf-8") as f:
    json.dump(state, f)
PY
''',
        encoding="utf-8",
    )

    mock_aws.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = str(mock_bin) + os.pathsep + env["PATH"]
    env["MOCK_STATE_FILE"] = str(state_file)
    env["MOCK_LOG_FILE"] = str(log_file)
    env["ACTION"] = "update"
    env["ENDPOINT_NAME"] = "hotelops-ai-test"
    env["PREVIOUS_CONFIG"] = "old-config"
    env["CONFIG_NAME"] = "new-config"
    env["MODEL_NAME"] = "new-model"
    env["GITHUB_ENV"] = str(tmp_path / "github-env")

    result = subprocess.run(
        [str(GIT_BASH), "-e", "-c", script],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )

    final_state = json.loads(state_file.read_text(encoding="utf-8"))
    calls = log_file.read_text(encoding="utf-8").splitlines()

    return result, final_state, calls


@pytest.mark.skipif(not GIT_BASH.exists(), reason="Git Bash is required")
def test_successful_rollback_restores_previous_configuration(tmp_path):
    result, state, calls = run_rollback_simulation(tmp_path, "normal")

    assert result.returncode == 0, result.stdout + result.stderr
    assert state["endpoint_exists"] is True
    assert state["config"] == "old-config"
    assert "ROLLBACK VERIFIED" in result.stdout
    assert any("update-endpoint" in call for call in calls)


@pytest.mark.skipif(not GIT_BASH.exists(), reason="Git Bash is required")
def test_failed_rollback_update_uses_recreation_fallback(tmp_path):
    result, state, calls = run_rollback_simulation(tmp_path, "update_fails")

    assert result.returncode == 0, result.stdout + result.stderr
    assert state["endpoint_exists"] is True
    assert state["config"] == "old-config"
    assert "ROLLBACK VERIFIED" in result.stdout
    assert any("delete-endpoint" in call for call in calls)
    assert any("create-endpoint" in call for call in calls)
