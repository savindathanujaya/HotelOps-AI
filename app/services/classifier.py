
from pathlib import Path
import json
import joblib


# Project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Local deployment manager files
DEPLOYMENT_DIR = BASE_DIR / "ml" / "cloud_pipeline" / "deployments"
ACTIVE_DEPLOYMENT_PATH = DEPLOYMENT_DIR / "active_deployment.json"
DEPLOYED_MODELS_DIR = DEPLOYMENT_DIR / "models"


# Category-to-department mapping
DEPARTMENT_MAPPING = {
    "Maintenance": "Engineering",
    "Housekeeping": "Housekeeping",
    "IT Support": "IT",
    "Guest Services": "Guest Services",
    "Billing": "Finance",
    "Reservations": "Reservations",
}


class HotelTicketClassifier:
    def __init__(self):
        self.model = None
        self.model_version = None
        self.model_path = None

        self.load_active_model()

    def load_active_model(self):
        """Load the model selected by the deployment manager."""

        if not ACTIVE_DEPLOYMENT_PATH.exists():
            raise FileNotFoundError(
                f"Active deployment record not found: "
                f"{ACTIVE_DEPLOYMENT_PATH}"
            )

        with open(ACTIVE_DEPLOYMENT_PATH, "r", encoding="utf-8") as file:
            deployment = json.load(file)

        if deployment.get("deployment_status") != "Deployed":
            raise RuntimeError("The active model is not marked as Deployed.")

        model_version = deployment.get("model_version")

        if not model_version:
            raise RuntimeError("Active deployment has no model version.")

        # Prevent unexpected path components in the model version.
        if Path(model_version).name != model_version:
            raise RuntimeError("Invalid model version in deployment record.")

        model_path = DEPLOYED_MODELS_DIR / f"{model_version}.joblib"

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Deployed model artifact not found: {model_path}"
            )

        self.model = joblib.load(model_path)
        self.model_version = model_version
        self.model_path = model_path

        print(f"Loaded deployed model: {self.model_version}")

    def predict(self, ticket_description: str) -> dict:
        description = ticket_description.strip()

        if not description:
            raise ValueError("Ticket description cannot be empty.")

        # Predict ticket category
        category = self.model.predict([description])[0]

        # Get prediction confidence
        probabilities = self.model.predict_proba([description])[0]
        confidence = float(max(probabilities))

        # Assign department deterministically
        department = DEPARTMENT_MAPPING.get(category)

        if department is None:
            raise ValueError(
                f"No department mapping found for category: {category}"
            )

        # Illustrative threshold only.
        # It must be calibrated and validated before production use.
        review_threshold = 0.60

        return {
            "category": str(category),
            "department": department,
            "confidence": round(confidence, 4),
            "requires_manual_review": confidence < review_threshold,
            "model_version": self.model_version,
        }


# Create one reusable classifier instance
classifier = HotelTicketClassifier()
