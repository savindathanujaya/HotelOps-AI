# HotelOps AI
### Cloud-Based Intelligent Hotel IT and Operations Ticket Management System

HotelOps AI is an AI-assisted ticket management system designed to help hotel staff handle IT and operational service requests. It combines a custom machine learning (ML) classifier with a managed Foundation Model (FM) to support ticket categorisation, department routing, summarisation, urgency assessment and resolution recommendations.

The system integrates custom ML model development and deployment with managed cloud AI services. It is designed as a decision-support solution, keeping hotel staff responsible for operational decisions and actions.

---

## 1. Project Objectives

The main objectives of HotelOps AI are to:

- Automatically classify hotel IT and operational support tickets.
- Route tickets to the appropriate hotel department.
- Integrate a managed Foundation Model for ticket summarisation and resolution assistance.
- Protect sensitive information before sending ticket content to an external AI service.
- Implement model evaluation, quality gates, versioning and approval-based deployment.
- Provide authenticated API access.
- Handle Foundation Model failures safely without interrupting custom ML classification.
- Demonstrate a reproducible cloud-based ML lifecycle using AWS services.

## 2. Reused Components and Original Contributions

This project was developed by adapting selected concepts and implementation patterns from the following AWS workshop repositories:

- [AI Signal Insight Action Workshop](https://github.com/rav94/ai-signal-insight-action-workshop)
- [SageMaker AI Signal to Action Workshop](https://github.com/rav94/sagemaker-ai-signal-to-action-workshop)

The workshop materials were used as learning references for AWS-based machine learning workflows and AI service integration. The HotelOps AI application and its hotel operations use case were developed separately.

**Original project contributions include:**

- Designing the hotel ticket classification workflow and six hotel-related ticket categories.
- Generating and auditing a synthetic hotel operations dataset.
- Developing and evaluating the custom TF-IDF and Logistic Regression classification model.
- Implementing the model evaluation quality gate and conditional model registration workflow.
- Integrating authenticated SageMaker inference into the HotelOps AI API.
- Developing the Bedrock-based ticket assistance workflow, including structured output validation, PII masking and safe failure handling.
- Implementing the GitHub Actions deployment workflow with AWS OIDC authentication and rollback handling.

The project-specific application logic, dataset, model evaluation, API integration and deployment configuration were adapted and implemented for the HotelOps AI use case.

## 3. System Architecture

HotelOps AI consists of three main workflows:

1. **Application workflow:** Authenticates incoming requests, classifies tickets, assigns departments and generates AI-assisted ticket information.
2. **Cloud ML lifecycle:** Trains and evaluates the custom ML model, applies a quality gate and registers passing model candidates in Amazon SageMaker Model Registry.
3. **CI/CD deployment workflow:** Uses GitHub Actions and AWS OIDC authentication to deploy approved model versions and verify endpoint health.

### Architecture Diagram

```mermaid
flowchart TB

    STAFF["Hotel Staff"]
    TICKET["Submit Hotel IT / Operations Ticket"]

    subgraph APP["HotelOps AI Application"]
        API["FastAPI REST API"]
        AUTH["API Key Authentication"]
        CLASSIFIER["Custom ML Classification Service"]
        MODEL["TF-IDF + Logistic Regression"]
        ROUTING["Department Routing"]
        SAGEMAKER_API["Authenticated SageMaker Inference Service"]
        AWS_ENDPOINT["Amazon SageMaker Real-Time Endpoint"]

        PII["PII Detection and Masking"]
        BEDROCK["Amazon Bedrock<br/>Claude Haiku 4.5"]
        VALIDATE["Pydantic Structured Output Validation"]
        FALLBACK["Safe FM Failure Handling"]
        REVIEW["Human Review"]

        API --> AUTH
        AUTH --> CLASSIFIER
        CLASSIFIER --> MODEL
        MODEL --> ROUTING
        ROUTING --> REVIEW
        AUTH --> SAGEMAKER_API
        SAGEMAKER_API --> AWS_ENDPOINT

        CLASSIFIER --> PII
        PII --> BEDROCK
        BEDROCK --> VALIDATE
        VALIDATE --> REVIEW
        BEDROCK -.->|"Provider failure"| FALLBACK
        FALLBACK --> REVIEW
    end

    STAFF --> TICKET
    TICKET --> API

    subgraph MLOPS["AWS Custom ML Training and Registry"]
        DATA["Synthetic V4 Dataset"]
        S3["Amazon S3"]
        PIPELINE["Amazon SageMaker Pipeline"]
        TRAIN["ProcessingStep<br/>Training Script"]
        EVALUATE["Model Evaluation"]
        GATE{"Quality Gate"}
        REGISTER["SageMaker Model Registry"]
        APPROVAL["Manual Model Approval"]

        DATA --> S3
        S3 --> PIPELINE
        PIPELINE --> TRAIN
        TRAIN --> EVALUATE
        EVALUATE --> GATE
        GATE -->|"Pass"| REGISTER
        GATE -->|"Fail"| STOP["Stop Registration"]
        REGISTER --> APPROVAL
    end

    subgraph CICD["GitHub Actions CI/CD"]
        CI["Continuous Integration<br/>Automated Tests"]
        OIDC["GitHub OIDC Authentication"]
        VERIFY["Verify Approved Model Package"]
        DEPLOY["Create / Update SageMaker Endpoint"]
        HEALTH["Endpoint Health Verification"]
        ROLLBACK["Restore Previous Endpoint Configuration"]

        CI --> OIDC
        OIDC --> VERIFY
        VERIFY --> DEPLOY
        DEPLOY --> HEALTH
        HEALTH -.->|"Deployment failure"| ROLLBACK
    end

    APPROVAL --> VERIFY

    subgraph INFRA["AWS Infrastructure"]
        S3STORE["Amazon S3<br/>Dataset and Model Artifacts"]
        IAM["AWS IAM Roles"]
    end

    S3 --- S3STORE
    TRAIN --- IAM
    DEPLOY --- IAM

    NOTE["A separate local model registry and deployment simulation is also included for development and testing."]
```

### Architecture Notes

- The application supports both local model classification and authenticated inference through an Amazon SageMaker real-time endpoint.
- The SageMaker inference service invokes the deployed model using the AWS SageMaker Runtime API (Boto3).
- The custom ML classifier predicts the ticket category.
- Department assignment uses a deterministic category-to-department mapping, including after SageMaker inference.
- Personal information is masked before the Foundation Model request.
- Amazon Bedrock generates structured assistance information.
- Pydantic validates the returned response.
- FM failures result in a safe fallback while preserving the custom ML classification result.
- Human staff remain responsible for reviewing AI-generated recommendations.
- AWS model training and registration are separated from the GitHub Actions deployment workflow.

## 4. Ticket Categories and Department Routing

The system supports six hotel ticket categories.

| Ticket Category | Assigned Department |
|---|---|
| Maintenance | Engineering |
| Housekeeping | Housekeeping |
| IT Support | IT |
| Guest Services | Guest Services |
| Billing | Finance |
| Reservations | Reservations |

The department is assigned through a deterministic mapping based on the predicted ticket category.

## 5. Custom Machine Learning Model

The custom ticket classification model uses:

- TF-IDF text feature extraction.
- Logistic Regression classification.
- Joblib for model persistence.

### Dataset

The V4 synthetic dataset contains:

| Property | Value |
|---|---:|
| Total tickets | 600 |
| Categories | 6 |
| Tickets per category | 100 |
| Unique descriptions | 600 |
| Unique template groups | 300 |

The dataset was designed using grouped templates to reduce template leakage between training, validation and testing data.

### Fixed Grouped Evaluation

The fixed grouped evaluation produced the following results:

| Metric | Result |
|---|---:|
| Test Accuracy | 92.50% |
| Macro Precision | 92.94% |
| Macro Recall | 92.50% |
| Macro F1-score | 92.47% |

The evaluation used 120 held-out test samples, with 20 samples per category.

### Five-Fold Grouped Cross-Validation

| Metric | Mean ± Standard Deviation |
|---|---:|
| Accuracy | 87.17% ± 5.02% |
| Macro Precision | 87.88% ± 5.18% |
| Macro Recall | 87.17% ± 5.02% |
| Macro F1-score | 86.81% ± 5.27% |

These results are based on synthetic data. They should not be interpreted as evidence of equivalent performance on real hotel tickets. Evaluation using representative real-world hotel data would be required to establish external generalisation.

## 6. Managed Foundation Model Integration

HotelOps AI integrates Amazon Bedrock with Anthropic Claude Haiku 4.5 using the Bedrock Converse API.

The Foundation Model provides:

- Ticket summarisation.
- Suggested troubleshooting and resolution actions.
- Urgency assessment.
- Staff handover note generation.
- Safety flag generation.

The FM is used as an assistance component rather than as the primary ticket classifier.

### Human Oversight

The FM does not independently:

- Execute operational actions.
- Close tickets.
- Send messages to hotel guests.
- Make financial decisions.
- Perform maintenance or other physical tasks.

AI-generated recommendations must be reviewed by authorised hotel staff before operational action.

## 7. Security, Privacy and Responsible AI

The project implements the following safeguards:

### API Authentication

- API-key authentication using the `X-API-Key` request header.
- Authenticated access to ticket processing endpoints.

### PII Protection

- Detection and masking of email addresses.
- Detection and masking of phone numbers.
- Detection and masking of payment card numbers.

PII protection is performed before ticket content is sent to Amazon Bedrock.

The current implementation uses pattern-based detection and is not a comprehensive PII detection system.

### FM Output Validation

- Structured FM response validation using Pydantic.
- Handling of invalid or malformed FM responses.
- Safe handling of provider configuration and availability errors.

### Failure Handling

When the FM provider is unavailable, the application preserves the custom ML classification result and returns a safe message indicating that AI assistance is unavailable and manual staff review is required.

### Emergency Safety

Critical incidents must follow appropriate hotel emergency procedures. Staff should not perform electrical repairs, operate hazardous equipment or attempt firefighting unless appropriately qualified and authorised. Emergency incidents must be escalated to qualified personnel or emergency services.

## 8. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Backend API | FastAPI |
| ML Framework | Scikit-learn |
| Text Feature Extraction | TF-IDF |
| Classification Algorithm | Logistic Regression |
| Data Processing | Pandas, NumPy |
| Model Persistence | Joblib |
| Foundation Model | Amazon Bedrock |
| Cloud Storage | Amazon S3 |
| Cloud ML Pipeline | Amazon SageMaker |
| Model Registry | SageMaker Model Registry |
| CI/CD | GitHub Actions |
| Cloud Authentication | AWS IAM and GitHub OIDC |
| AWS SDK | Boto3 |
| Testing | Pytest |
| Version Control | Git and GitHub |

## 9. Project Structure

The main project components are organised as follows:

```text
HotelOps-Development/
│
├── .github/
│   └── workflows/
│       ├── ci.yml
│       └── deploy-model.yml
│
├── app/
│   ├── routes/
│   ├── schemas/
│   ├── services/
│   │   ├── auth.py
│   │   ├── classifier.py
│   │   ├── sagemaker_classifier.py
│   │   ├── fm_provider.py
│   │   ├── fm_service.py
│   │   └── pii_protection.py
│   └── main.py
│
├── data/
│   └── synthetic_tickets_v4.csv
│
├── docs/
│   └── evidence/
│
├── ml/
│   ├── cloud_pipeline/
│   ├── sagemaker_pipeline/
│   ├── generate_dataset_v4.py
│   ├── train_v4.py
│   └── evaluate_v4_cv.py
│
├── models/
├── prompts/
├── tests/
├── requirements.txt
└── README.md
```

The repository also contains supporting scripts and configuration files for dataset generation, model evaluation, SageMaker pipeline execution, local model lifecycle simulation and automated testing.

## 10. Local Installation and Execution

### Prerequisites

- Python 3.11
- Git
- pip

### Clone the Repository

```bash
git clone https://github.com/savindathanujaya/HotelOps-AI.git
cd HotelOps-AI
```

### Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv hotelops
.\hotelops\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Configure Environment Variables

Set a development API key:

```powershell
$env:HOTELOPS_API_KEY = "your-development-api-key"
```

For mock Foundation Model testing:

```powershell
$env:HOTELOPS_FM_PROVIDER = "mock"
```

For Amazon Bedrock integration, configure AWS credentials and the following environment variables:

```powershell
$env:AWS_PROFILE = "your-aws-profile"
$env:AWS_DEFAULT_REGION = "ap-south-1"
$env:HOTELOPS_FM_PROVIDER = "bedrock"
$env:BEDROCK_MODEL_ID = "your-bedrock-model-or-inference-profile-id"
$env:BEDROCK_REGION = "ap-south-1"
```

For authenticated SageMaker inference, configure the endpoint separately:

```powershell
$env:AWS_PROFILE = "your-aws-profile"
$env:AWS_REGION = "ap-south-1"
$env:SAGEMAKER_ENDPOINT_NAME = "your-sagemaker-endpoint-name"
```

**AWS Permissions and Security**

The AWS identity used to run the application must have the necessary IAM permissions to invoke the selected Amazon Bedrock model or inference profile and, when using the SageMaker inference route, the configured SageMaker endpoint.

AWS credentials, API keys, access tokens and `.env` files must not be committed to the GitHub repository. Configure credentials securely using environment variables, AWS profiles or an appropriate IAM role.

### Start the API

```powershell
uvicorn app.main:app --reload
```

### Access the API

API documentation:

`http://127.0.0.1:8000/docs`

Health endpoint:

`http://127.0.0.1:8000/health`

The main ticket processing endpoints are:

- `POST /tickets/classify` — classification using the locally deployed custom ML model.
- `POST /tickets/classify-sagemaker` — authenticated classification using the AWS SageMaker real-time inference endpoint.
- `POST /tickets/assist` — custom ML classification combined with Foundation Model assistance.

All ticket-processing endpoints require the configured API key using the `X-API-Key` header. The SageMaker route also requires a reachable endpoint and AWS credentials with permission to invoke it.

## 11. Running Automated Tests

Run the automated test suite:

```powershell
python -m pytest -q
```

### Latest Test Results

| Test Result | Count |
|---|---:|
| Passed | 22 |
| Failed | 0 |
| Warnings | 1 |

The automated tests cover application API behaviour, ticket classification, Foundation Model integration, PII protection, failure handling and deployment rollback simulation. The newly added SageMaker route was manually verified against a live temporary AWS endpoint, including successful authenticated inference and rejection of a request without an API key; a dedicated automated SageMaker-route test is not included in the 19-test suite.

The latest test run reported a Starlette deprecation warning related to the use of `httpx` with `starlette.testclient`. It did not cause any test failures.

### GitHub Actions Continuous Integration

The repository includes a GitHub Actions CI workflow that installs the project dependencies and executes the automated test suite.

The CI workflow was successfully executed following the addition of the deployment rollback tests.

## 12. AWS Cloud ML Pipeline and Model Lifecycle

HotelOps AI implements an AWS SageMaker pipeline for automated model training, evaluation, quality assessment and conditional model registration.

### Pipeline Stages

1. **Training:** Executes the custom model training script using an AWS SageMaker Processing job.
2. **Evaluation:** Evaluates the trained candidate using a held-out test dataset and generates an evaluation report.
3. **Quality Gate:** Checks evaluation metrics, category-level recall, test support, the number of supported categories and template-leakage verification.
4. **Conditional Registration:** Registers the candidate only when the quality gate passes.
5. **Manual Approval:** Requires authorised approval of the registered model before deployment.

### SageMaker ProcessingStep

A SageMaker ProcessingStep was used to execute the training script because the AWS account did not have sufficient SageMaker training-job quota.

The training script was executed using an AWS SageMaker Processing job with an `ml.t3.large` instance.

This allowed the actual AWS-managed pipeline to complete without relying on a local pipeline simulation.

### AWS Pipeline Execution

The SageMaker pipeline completed successfully, with all five pipeline stages succeeding, including conditional model registration.

The registered model is:

| Property | Value |
|---|---|
| Model Package Group | `HotelOps-AI-Models` |
| Model Package Version | 1 |
| Model Version | `hotelops-v4-candidate-002` |
| Package Status | Completed |
| Approval Status | Approved |

### AWS Evaluation Results

| Metric | Result |
|---|---:|
| Test Accuracy | 92.50% |
| Macro Precision | 92.94% |
| Macro Recall | 92.50% |
| Macro F1-score | 92.47% |
| Test Samples | 120 |
| Template Leakage Check | Passed |

The project-defined quality gate required:

- Macro F1-score of at least 0.90.
- Recall of at least 0.80 for every category.
- At least 20 test samples per category.
- Six supported ticket categories.
- A successful template-leakage check.

These thresholds are project-specific acceptance criteria, not general industry standards.

## 13. Model Deployment and Rollback

### GitHub Actions Deployment

A separate GitHub Actions workflow implements model deployment using GitHub OIDC authentication and AWS IAM role assumption.

The deployment workflow:

1. Verifies the selected SageMaker model package.
2. Checks that the model package has an `Approved` status.
3. Creates a SageMaker model and endpoint configuration.
4. Creates a new endpoint or updates an existing endpoint.
5. Waits for the endpoint to reach `InService`.
6. Verifies the active endpoint configuration.
7. Attempts to restore the previous endpoint configuration if deployment fails.

The deployment workflow successfully completed through GitHub Actions.

### Deployed Inference Verification

A deployed SageMaker endpoint was successfully invoked with an example hotel IT support ticket.

The returned prediction was:

```json
{
  "category": "IT Support",
  "confidence": 0.7544175683524437,
  "requires_human_review": false
}
```

This verified that the deployed model artifact and inference script could serve a real-time prediction through SageMaker.

### Authenticated FastAPI-to-SageMaker Inference Verification

In addition to direct SageMaker Runtime invocation, the application was extended with an authenticated FastAPI route:

`POST /tickets/classify-sagemaker`

The integration performs the following steps:

1. A hotel staff member submits a ticket through the FastAPI application.
2. FastAPI validates the `X-API-Key` authentication header.
3. The SageMaker classification service sends the ticket description to the configured SageMaker endpoint using Boto3.
4. The deployed model returns the predicted category, confidence and human-review indicator.
5. The application maps the predicted category to the corresponding hotel department.
6. The API returns the prediction and model package reference.

A room 305 air-conditioning ticket was submitted through Swagger UI while the temporary endpoint was running. The actual response was:

```json
{
  "category": "Maintenance",
  "department": "Engineering",
  "confidence": 0.3214,
  "requires_manual_review": true,
  "model_version": "HotelOps-AI-Models/1"
}
```

The model's confidence was approximately 32.14%, so the response correctly indicated that manual review was required. The category-to-department mapping assigned the ticket to Engineering.

Authentication was also verified through Swagger UI:

| Test | Observed result |
|---|---|
| Valid API key | HTTP 200 OK |
| Missing API key | HTTP 401 Unauthorized |
| Authenticated SageMaker inference | Successful |

The integration was tested against an actual AWS SageMaker endpoint backed by approved Model Package Version 1. The temporary endpoint was subsequently deleted, along with its endpoint configuration and temporary SageMaker model, to avoid ongoing endpoint instance charges. The approved model package and training pipeline were retained.

To use this route, a compatible SageMaker endpoint must be deployed and its name configured using `SAGEMAKER_ENDPOINT_NAME`. The API integration code remains in the repository, but the demonstration endpoint is not currently running.

### Rollback Testing

Two forms of rollback testing were performed.

**1. Local automated rollback simulation**

The deployment workflow's rollback script was tested locally using mocked AWS CLI commands.

The tests covered:

- Restoring the previous endpoint configuration after a failed update.
- Using endpoint deletion and recreation as a fallback when the rollback update fails.

Both automated rollback tests passed.

**2. Live AWS endpoint configuration rollback**

A separate live SageMaker endpoint was created for rollback verification.

The following sequence was completed:

1. Created a temporary endpoint using configuration V1.
2. Verified successful inference.
3. Updated the endpoint to configuration V2.
4. Verified that V2 reached `InService`.
5. Restored the original V1 configuration.
6. Verified that V1 returned to `InService`.
7. Successfully invoked inference after restoring V1.
8. Deleted the temporary endpoint, endpoint configurations and model.

This verified real AWS endpoint configuration restoration and post-rollback inference.

The live test verified configuration rollback using the same model in both configurations. It did not deliberately trigger the GitHub Actions automatic failure-recovery branch against a real AWS failure. That branch was tested using mocked AWS CLI commands.

The temporary rollback-test resources were deleted after verification to avoid ongoing endpoint instance charges.

## 14. Local Model Lifecycle Simulation

In addition to the AWS SageMaker implementation, the project contains a local model lifecycle simulation.

The local implementation demonstrates:

- Model training and evaluation.
- Evaluation-based quality gating.
- Model packaging and checksum verification.
- Local model registry management.
- Manual approval and rejection.
- Deployment history.
- Model deployment and rollback.

These components are intended for local development and testing. They are separate from the actual AWS SageMaker pipeline, Model Registry and GitHub Actions deployment workflow.

## 15. Current Project Limitations

- The training dataset is synthetic and relatively small.
- Real hotel operational data has not been used.
- Generalisation to real-world hotel tickets requires further evaluation.
- The PII detection mechanism uses pattern-based detection and is not comprehensive.
- The AWS pipeline uses a SageMaker ProcessingStep to execute the training script because of account-level SageMaker training-job quota restrictions.
- The SageMaker inference endpoint used for direct and authenticated FastAPI inference verification was subsequently deleted to avoid ongoing endpoint instance charges. The authenticated integration requires a compatible active endpoint to be configured when used.
- The GitHub Actions automatic failure-recovery branches were tested with mocked AWS CLI commands; a real AWS deployment failure was not deliberately injected.
- AI-generated recommendations require human verification before operational action.
- The current system uses synthetic data and does not integrate with a production hotel property management system.

## 16. Responsible AI and Human Oversight

HotelOps AI is designed as a decision-support system rather than an autonomous hotel operations agent.

The custom ML model supports ticket categorisation and department routing. The Foundation Model provides summaries and suggested actions to assist hotel staff.

AI-generated recommendations are not automatically executed. Human staff must review and approve operational decisions.

Critical incidents must follow appropriate hotel emergency procedures and be escalated to qualified personnel or emergency services.

## 17. Repository and Evidence

**GitHub Repository:**

https://github.com/savindathanujaya/HotelOps-AI

The repository contains the application, ML implementation, SageMaker pipeline code, deployment workflows, automated tests and supporting project documentation.

### 17.1 AWS SageMaker Pipeline and Model Registry

The following screenshots document the successful SageMaker pipeline execution and model registration.

- [SageMaker pipeline execution and model registry](docs/evidence/01-sagemaker-pipeline-and-registry.png)
- [SageMaker rollback test setup](docs/evidence/02-sagemaker-rollback-test-setup.png)
- [SageMaker pipeline execution steps](docs/evidence/03-sagemaker-pipeline-steps-success.png)

### 17.2 CI/CD and Deployment Evidence

- [GitHub Actions CI results](docs/evidence/04-github-actions-ci.png)

### 17.3 Live AWS Rollback Verification

The following screenshots document the endpoint configuration update, restoration of the previous configuration and successful inference after rollback.

- [Inference before rollback](docs/evidence/05-rollback-inference-before.png)
- [Rollback endpoint configuration update](docs/evidence/06-rollback-endpoint-update.png)
- [Endpoint update in progress](docs/evidence/07-rollback-endpoint-updating.png)
- [Previous endpoint configuration restored and InService](docs/evidence/08-rollback-restored-inservice.png)
- [Successful inference after rollback](docs/evidence/09-inference-after-rollback.png)
- [Rollback resource cleanup](docs/evidence/10-rollback-cleanup.png)
- [Final rollback verification](docs/evidence/11-rollback-final-verification.png)

### 17.4 Automated Testing Evidence

The complete automated test suite was executed successfully.

- [Automated test results – 22 passed](docs/evidence/12-automated-tests-passed.png)

The test suite covers API endpoints, Foundation Model integration,
PII protection, deployment rollback and SageMaker model quality gates.

Additional API, Foundation Model integration, PII protection, failure-handling and automated testing details are documented in the relevant source files and project documentation.

---

**Project:** HotelOps AI – Cloud-Based Intelligent Hotel IT and Operations Ticket Management System

**Development Approach:** Custom Machine Learning + Managed Foundation Model Integration + AWS Cloud ML Lifecycle Management