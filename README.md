# HotelOps AI
### Cloud-Based Intelligent Hotel IT and Operations Ticket Management System

HotelOps AI is an intelligent ticket management system designed to support hotel staff in handling operational and IT-related service requests. It combines a custom machine learning classifier with a managed Foundation Model (FM) to support ticket categorisation, prioritisation, summarisation and resolution recommendations.

The system aims to improve ticket handling efficiency while keeping hotel staff in control of operational decisions.

## 1. Project Objectives

- Automatically classify hotel operational and IT support tickets.
- Route tickets to the appropriate hotel department.
- Integrate a managed Foundation Model for ticket summarisation and resolution assistance.
- Protect sensitive information before sending ticket content to an external AI service.
- Introduce model evaluation, quality gates, versioning and approval-based deployment.
- Provide authenticated API access and safe failure handling.

## 2. System Architecture

The system consists of the following main components:

1. **FastAPI application:** Provides authenticated REST API endpoints.
2. **Custom ML classifier:** Predicts the category of incoming tickets.
3. **Department routing:** Maps predicted categories to hotel departments.
4. **Managed Foundation Model:** Generates summaries, suggested actions and staff handover notes.
5. **PII protection:** Masks detected personal information before FM requests.
6. **Model lifecycle management:** Supports evaluation, quality gates, model registration, approval and rollback.
7. **AWS integration:** Uses Amazon S3, SageMaker and Amazon Bedrock.

### Architecture Diagram

```mermaid
flowchart TD
    A["Hotel Staff"] --> B["FastAPI REST API"]
    B --> C["API Key Authentication"]
    C --> D["Ticket Classification Service"]

    D --> E["Custom ML Classifier<br/>TF-IDF + Logistic Regression"]
    E --> F["Predicted Category + Confidence"]
    F --> G["Department Routing"]

    F --> H["PII Protection"]
    H --> I["Amazon Bedrock<br/>Claude Haiku"]
    I --> J["Pydantic Output Validation"]
    J --> K["AI Summary + Suggested Actions<br/>+ Handover Note"]
    K --> L["Human Staff Review"]

    subgraph AWS["AWS Model Training and Registry Pipeline"]
        M["Synthetic Training Dataset<br/>Amazon S3"]
        M --> N["Amazon SageMaker Training"]
        N --> O["Model Evaluation"]
        O --> P{"Quality Gate"}
        P -->|Pass| Q["SageMaker Model Registry"]
        P -->|Fail| R["Stop Registration"]
        Q --> S["Pending Manual Approval"]
        S -.-> T["Future Cloud Deployment"]
    end

    subgraph LOCAL["Local Model Lifecycle Demonstration"]
        U["Local Model Registry"]
        U --> V["Approval and Deployment"]
        V --> W["Rollback"]
    end
```

## 3. Ticket Categories

| Ticket Category | Assigned Department |
|---|---|
| Maintenance | Engineering |
| Housekeeping | Housekeeping |
| IT Support | IT |
| Guest Services | Guest Services |
| Billing | Finance |
| Reservations | Reservations |

## 4. Machine Learning Model

The custom classification model uses TF-IDF text features and Logistic Regression.

The current V4 dataset contains 600 synthetic tickets across six categories. It was designed with grouped templates to reduce template leakage between training, validation and testing data.

### Evaluation results

The fixed grouped evaluation produced:

| Metric | Result |
|---|---:|
| Test Accuracy | 92.50% |
| Macro Precision | 92.94% |
| Macro Recall | 92.50% |
| Macro F1-score | 92.47% |

Five-fold grouped cross-validation:

| Metric | Mean ± Standard Deviation |
|---|---:|
| Accuracy | 87.17% ± 5.02% |
| Macro F1-score | 86.81% ± 5.27% |

These results are based on synthetic data and should not be interpreted as evidence of equivalent performance on real hotel tickets.

## 5. Foundation Model Integration

The application integrates Amazon Bedrock with the Claude Haiku model through the Converse API.

The FM supports:
- Ticket summarisation.
- Suggested troubleshooting and resolution actions.
- Urgency assessment.
- Staff handover note generation.
- Safety flag generation.

The FM does not independently execute operational actions, close tickets, send guest messages or make financial decisions. Human review remains required.

## 6. Security and Safety

The project implements:

- API-key authentication using the `X-API-Key` header.
- PII masking for detected email addresses, phone numbers and payment card numbers.
- Structured FM output validation using Pydantic.
- Safe handling of FM provider failures and invalid responses.
- Human review requirements for AI-assisted recommendations.
- Synthetic datasets for development and testing.

The current PII protection uses regular-expression-based detection and is not a comprehensive PII detection system.

## 7. Technology Stack

| Component | Technology |
|---|---|
| Backend API | Python, FastAPI |
| ML Framework | Scikit-learn |
| Text Features | TF-IDF |
| Classification | Logistic Regression |
| Data Processing | Pandas, NumPy |
| Model Persistence | Joblib |
| Foundation Model | Amazon Bedrock |
| Cloud Storage | Amazon S3 |
| ML Pipeline and Registry | Amazon SageMaker |
| Testing | Pytest |
| Version Control | Git and GitHub |

## 8. Project Structure

```text
HotelOps-Development/
├── app/
│   ├── routes/
│   ├── schemas/
│   ├── services/
│   └── main.py
├── data/
│   └── synthetic_tickets_v4.csv
├── ml/
│   ├── cloud_pipeline/
│   └── sagemaker_pipeline/
├── models/
├── prompts/
├── tests/
├── requirements.txt
├── hotelops-s3-policy.json
└── sagemaker-trust-policy.json
```

## 9. Local Installation and Execution

### Prerequisites

- Python 3.11
- Git
- pip

### Clone the repository

```bash
git clone https://github.com/savindathanujaya/HotelOps-AI.git
cd HotelOps-AI
```

### Create a virtual environment

Windows PowerShell:

```powershell
python -m venv hotelops
.\hotelops\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### Configure environment variables

Set the development API key:

```powershell
$env:HOTELOPS_API_KEY = "your-development-api-key"
```

For mock FM testing:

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

Do not commit AWS credentials, API keys or `.env` files to GitHub.

### Start the API

```powershell
uvicorn app.main:app --reload
```

API documentation:

`http://127.0.0.1:8000/docs`

Health endpoint:

`http://127.0.0.1:8000/health`

## 10. Running Tests

Run the automated test suite:

```powershell
python -m pytest -q
```

The current test suite has passed 17 tests covering API behaviour, FM integration and PII protection.

## 11. Cloud ML Pipeline and Model Lifecycle

The project includes an AWS SageMaker pipeline designed to perform:

1. Model training.
2. Model evaluation.
3. Evaluation-based quality gate checks.
4. Conditional model registration.
5. Manual model approval before deployment.

The SageMaker Model Registry package group is `HotelOps-AI-Models`.

**Cloud execution status:** The SageMaker pipeline has been created, but its first execution could not start training because the AWS account's `ml.m5.large` training quota was zero. The required quota requests are pending. A successful cloud training execution and endpoint deployment have therefore not yet been demonstrated.

The local model registry and deployment implementation separately demonstrates versioning, approval, deployment and rollback logic. It is not a substitute for a completed AWS deployment.

## 12. Current Project Limitations

- The training dataset is synthetic and relatively small.
- Real hotel operational data has not been used.
- The classifier's generalisation to real-world hotel tickets requires further evaluation.
- The PII detection mechanism is not comprehensive.
- Cloud training and endpoint deployment remain subject to AWS quota approval.
- AI-generated recommendations require human verification.

## 13. Responsible AI and Human Oversight

HotelOps AI is designed as a decision-support system rather than an autonomous hotel operations agent.

AI-generated recommendations are presented for staff review. Critical incidents must follow appropriate hotel emergency procedures and be escalated to qualified personnel or emergency services.

## 14. Repository

GitHub: https://github.com/savindathanujaya/HotelOps-AI

---

**Project:** HotelOps AI – Cloud-Based Intelligent Hotel IT and Operations Ticket Management System

**Development approach:** Custom Machine Learning + Managed Foundation Model Integration + Cloud-Based ML Lifecycle Management