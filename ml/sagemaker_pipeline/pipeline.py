
from pathlib import Path
import os

import boto3

from sagemaker.model import Model


from sagemaker.processing import (
    ScriptProcessor,
    ProcessingInput,
    ProcessingOutput,
)
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.parameters import (
    ParameterString,
    ParameterInteger,
)

from sagemaker.workflow.steps import ProcessingStep

from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.conditions import (
    ConditionEquals,
)
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.functions import JsonGet, Join
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.model_metrics import (
    MetricsSource,
    ModelMetrics,
)
from sagemaker.workflow.pipeline_context import PipelineSession


# ---------------------------------------------------------
# AWS CONFIGURATION
# ---------------------------------------------------------

REGION = "ap-south-1"

BUCKET = "hotelops-ai-ml-artifacts-027663356030-2026"

ROLE_ARN = (
    "arn:aws:iam::027663356030:"
    "role/HotelOpsSageMakerExecutionRole"
)

IMAGE_URI = (
    "720646828776.dkr.ecr.ap-south-1.amazonaws.com/"
    "sagemaker-scikit-learn:1.9-0-cpu-py3"
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PIPELINE_NAME = "HotelOps-AI-Training-Pipeline"

MODEL_PACKAGE_GROUP = "HotelOps-AI-Models"


# ---------------------------------------------------------
# SAGEMAKER SESSION
# ---------------------------------------------------------

boto_session = boto3.Session(
    profile_name="hotelops",
    region_name=REGION,
)

sagemaker_session = PipelineSession(
    boto_session=boto_session,
    default_bucket=BUCKET,
)


# ---------------------------------------------------------
# PIPELINE PARAMETERS
# ---------------------------------------------------------

dataset_uri = ParameterString(
    name="DatasetUri",
    default_value=(
        f"s3://{BUCKET}/datasets/v4/"
        "synthetic_tickets_v4.csv"
    ),
)

model_version = ParameterString(
    name="ModelVersion",
    default_value="hotelops-v4-candidate-001",
)



processing_instance_type = ParameterString(
    name="ProcessingInstanceType",
    default_value="ml.t3.large",
)


# ---------------------------------------------------------
# TRAINING STEP
# ---------------------------------------------------------






# ---------------------------------------------------------
# CUSTOM MODEL TRAINING PROCESSING STEP
# ---------------------------------------------------------

training_processor = ScriptProcessor(
    image_uri=IMAGE_URI,
    command=["python3"],
    instance_count=1,
    instance_type="ml.t3.large",
    role=ROLE_ARN,
    sagemaker_session=sagemaker_session,
    max_runtime_in_seconds=3600,
)

training_step_args = training_processor.run(
    code="ml/sagemaker_pipeline/train_processing.py",

    inputs=[
        ProcessingInput(
            source=dataset_uri,
            destination="/opt/ml/processing/input",
            input_name="dataset",
        ),
        ProcessingInput(
            source=(
                f"s3://{BUCKET}/pipeline-code/train.py"
            ),
            destination="/opt/ml/processing/code",
            input_name="training_code",
        ),
    ],

    outputs=[
        ProcessingOutput(
            output_name="model",
            source="/opt/ml/processing/output",
        ),
    ],

    arguments=[
        "--model-version",
        model_version,
    ],
)

training_step = ProcessingStep(
    name="TrainHotelOpsModel",
    step_args=training_step_args,
)


# ---------------------------------------------------------
# EVALUATION PROCESSING STEP
# ---------------------------------------------------------

processor = ScriptProcessor(
    image_uri=IMAGE_URI,
    command=["python3"],
    instance_count=1,
    instance_type=processing_instance_type,
    role=ROLE_ARN,
    sagemaker_session=sagemaker_session,
    max_runtime_in_seconds=3600,
)

evaluation_step_args = processor.run(
    code="ml/sagemaker_pipeline/evaluate.py",

    inputs=[
        ProcessingInput(
            source=dataset_uri,
            destination="/opt/ml/processing/test",
            input_name="test",
        ),
        ProcessingInput(
            source=(
                training_step.properties
                .ProcessingOutputConfig
                .Outputs["model"]
                .S3Output.S3Uri
            ),
            destination="/opt/ml/processing/model",
            input_name="model",
        ),
    ],

    outputs=[
        ProcessingOutput(
            output_name="evaluation",
            source="/opt/ml/processing/evaluation",
        ),
    ],

    arguments=[
        "--data",
        "/opt/ml/processing/test",
        "--model-dir",
        "/opt/ml/processing/model",
        "--output-dir",
        "/opt/ml/processing/evaluation",
    ],
)

evaluation_report = PropertyFile(
    name="EvaluationReport",
    output_name="evaluation",
    path="evaluation_report.json",
)

evaluation_step = ProcessingStep(
    name="EvaluateHotelOpsModel",
    step_args=evaluation_step_args,
    property_files=[evaluation_report],
)


# ---------------------------------------------------------
# QUALITY GATE PROCESSING STEP
# ---------------------------------------------------------

gate_processor = ScriptProcessor(
    image_uri=IMAGE_URI,
    command=["python3"],
    instance_count=1,
    instance_type=processing_instance_type,
    role=ROLE_ARN,
    sagemaker_session=sagemaker_session,
    max_runtime_in_seconds=1800,
)

gate_step_args = gate_processor.run(
    code="ml/sagemaker_pipeline/gate.py",

    inputs=[
        ProcessingInput(
            source=(
                evaluation_step.properties
                .ProcessingOutputConfig
                .Outputs["evaluation"]
                .S3Output.S3Uri
            ),
            destination="/opt/ml/processing/evaluation",
            input_name="evaluation",
        ),
    ],

    outputs=[
        ProcessingOutput(
            output_name="gate",
            source="/opt/ml/processing/gate",
        ),
    ],

    arguments=[
        "--report",
        "/opt/ml/processing/evaluation/evaluation_report.json",
        "--output-dir",
        "/opt/ml/processing/gate",
    ],
)

gate_result = PropertyFile(
    name="GateResult",
    output_name="gate",
    path="gate_result.json",
)

gate_step = ProcessingStep(
    name="HotelOpsQualityGate",
    step_args=gate_step_args,
    property_files=[gate_result],
)



# ---------------------------------------------------------
# MODEL REGISTRATION
# ---------------------------------------------------------

model_metrics = ModelMetrics(
    model_statistics=MetricsSource(
        s3_uri=Join(
            on="/",
            values=[
                evaluation_step.properties
                .ProcessingOutputConfig
                .Outputs["evaluation"]
                .S3Output.S3Uri,
                "evaluation_report.json",
            ],
        ),
        content_type="application/json",
    )
)

inference_model = Model(
    image_uri=IMAGE_URI,
    model_data=Join(
        on="/",
        values=[
            training_step.properties
            .ProcessingOutputConfig
            .Outputs["model"]
            .S3Output.S3Uri,
            "model.tar.gz",
        ],
    ),
    role=ROLE_ARN,
    env={
        "SAGEMAKER_PROGRAM": "inference.py",
        "SAGEMAKER_SUBMIT_DIRECTORY": (
            "s3://hotelops-ai-ml-artifacts-027663356030-2026/"
            "inference/inference_source.tar.gz"
        ),
        "SAGEMAKER_CONTAINER_LOG_LEVEL": "20",
    },
    sagemaker_session=sagemaker_session,
)

register_step = RegisterModel(
    name="RegisterHotelOpsModel",
    model=inference_model,
    content_types=["application/json", "text/plain"],
    response_types=["application/json"],
    inference_instances=["ml.m5.large"],
    transform_instances=["ml.m5.large"],
    model_package_group_name=MODEL_PACKAGE_GROUP,
    approval_status="PendingManualApproval",
    model_metrics=model_metrics,
    depends_on=[gate_step],
)

# ---------------------------------------------------------
# CONDITIONAL REGISTRATION
# ---------------------------------------------------------

condition_step = ConditionStep(
    name="RegisterOnlyIfQualityGatePasses",

    conditions=[
        ConditionEquals(
            left=JsonGet(
                step_name=gate_step.name,
                property_file=gate_result,
                json_path="gate_passed",
            ),
            right=True,
        )
    ],

    if_steps=[register_step],
    else_steps=[],
)


# ---------------------------------------------------------
# PIPELINE
# ---------------------------------------------------------

pipeline = Pipeline(
    name=PIPELINE_NAME,

    parameters=[
        dataset_uri,
        model_version,
        processing_instance_type,
    ],

    steps=[
        training_step,
        evaluation_step,
        gate_step,
        condition_step,
    ],

    sagemaker_session=sagemaker_session,
)


if __name__ == "__main__":
    print("HotelOps AI SageMaker Pipeline")
    print("--------------------------------")
    print("Pipeline:", PIPELINE_NAME)
    print("Region:", REGION)
    print("Bucket:", BUCKET)
    print("Model package group:", MODEL_PACKAGE_GROUP)
    print()
    print("Generating pipeline definition...")

    definition = pipeline.definition()

    output_path = (
        PROJECT_ROOT
        / "ml"
        / "sagemaker_pipeline"
        / "pipeline_definition.json"
    )

    output_path.write_text(
        definition,
        encoding="utf-8",
    )

    print("Pipeline definition generated successfully.")
    print("Saved to:", output_path)
