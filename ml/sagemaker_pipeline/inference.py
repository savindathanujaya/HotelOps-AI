
import json
import os
import joblib


def model_fn(model_dir):
    """Load the trained HotelOps classifier."""
    model_path = os.path.join(model_dir, "hotelops_model.joblib")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model artifact not found: {model_path}"
        )

    return joblib.load(model_path)


def input_fn(request_body, content_type):
    """Parse an incoming ticket description."""
    if content_type == "text/plain":
        description = (
            request_body.decode("utf-8")
            if isinstance(request_body, bytes)
            else request_body
        )

    elif content_type == "application/json":
        payload = json.loads(request_body)
        description = payload.get("description")

    else:
        raise ValueError(
            f"Unsupported content type: {content_type}"
        )

    if not isinstance(description, str) or not description.strip():
        raise ValueError("A non-empty ticket description is required.")

    return [description.strip()]


def predict_fn(input_data, model):
    """Predict the ticket category and confidence."""
    probabilities = model.predict_proba(input_data)[0]
    predicted_index = probabilities.argmax()

    category = str(model.classes_[predicted_index])
    confidence = float(probabilities[predicted_index])

    return {
        "category": category,
        "confidence": confidence,
        "requires_human_review": confidence < 0.60
    }


def output_fn(prediction, accept):
    """Return the prediction as JSON."""
    if accept not in ("application/json", "*/*"):
        raise ValueError(f"Unsupported accept type: {accept}")

    return json.dumps(prediction), "application/json"
