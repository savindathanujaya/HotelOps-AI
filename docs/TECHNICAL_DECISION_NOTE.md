Technical Decision Note – HotelOps AI - 268095N M.G.S.Thanujaya
1. Architecture and Model Selection
A hybrid cloud architecture was selected, combining a custom machine-learning (ML) classifier with a managed foundation model (FM). The custom model classifies hotel staff tickets into six categories: IT Support, Maintenance, Housekeeping, Guest Services, Billing and Reservations. A deterministic mapping assigns the responsible department, while the FM provides contextual assistance.
2. Custom ML and Evaluation
A text-classification model was trained using 600 synthetic tickets, with template-group separation to reduce data leakage. On the fixed test set of 120 samples, it achieved 92.50% accuracy and 92.47% macro F1-score (92.94% macro precision; 92.50% macro recall).
Amazon SageMaker was selected to orchestrate training, evaluation and model registration. Due to available training-job quota constraints, the implemented pipeline uses a ProcessingStep for model training. A quality gate requires macro F1 ≥ 0.90, per-class recall ≥ 0.80, at least 20 test samples per category, all six categories and a passed template-leakage check. Only passing candidates can be registered, and deployment requires manual model approval.
3. Foundation Model Integration
Amazon Bedrock with Claude Haiku 4.5 generates ticket summaries, urgency information, troubleshooting suggestions and staff handover notes. Structured output validation ensures responses follow the expected schema. PII masking is applied before provider calls. If the FM is unavailable or produces invalid output, the application returns a safe fallback and requires staff review.
4. Security, Deployment and Safety
Application endpoints use API-key authentication, while AWS operations use IAM permissions. GitHub Actions uses OpenID Connect (OIDC) for AWS authentication without storing long-lived access keys. The deployment workflow verifies model approval and endpoint status, with recovery logic to restore the previous endpoint configuration after a failed update. Rollback was tested through automated tests and a separate live AWS endpoint-configuration restoration test.
Human oversight is retained: the FM cannot independently close tickets, contact guests, make financial decisions or execute physical maintenance activities.
5. Limitations and Decision
The dataset is synthetic, so the reported results do not establish performance on real hotel tickets. The prototype does not integrate with a live property management system or autonomously resolve tickets.
Decision: Adopt the hybrid architecture for the assignment prototype, retaining human approval and requiring evaluation on representative real-world data before operational deployment.
