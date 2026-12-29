
import os


os.environ["HOTELOPS_API_KEY"] = "test-hotelops-key"
os.environ["HOTELOPS_FM_PROVIDER"] = "mock"


os.environ.pop("HOTELOPS_FM_FORCE_FAILURE", None)
os.environ.pop("HOTELOPS_FM_INVALID_OUTPUT", None)

from fastapi.testclient import TestClient
from app.main import app
from app.services import fm_service

client = TestClient(app)

API_KEY = "test-hotelops-key"

AUTH_HEADERS = {"X-API-Key": API_KEY}


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_classification_with_valid_api_key():
    response = client.post(
        "/tickets/classify",
        headers=AUTH_HEADERS,
        json={
            "ticket_description":
                "The air conditioner in room 204 is not working."
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["category"] == "Maintenance"
    assert result["department"] == "Engineering"
    assert 0 <= result["confidence"] <= 1
    assert isinstance(result["requires_manual_review"], bool)


def test_classification_without_api_key():
    response = client.post(
        "/tickets/classify",
        json={
            "ticket_description": "The hotel Wi-Fi is not working."
        },
    )

    assert response.status_code == 401


def test_classification_with_invalid_api_key():
    response = client.post(
        "/tickets/classify",
        headers={"X-API-Key": "wrong-key"},
        json={
            "ticket_description": "The hotel Wi-Fi is not working."
        },
    )

    assert response.status_code == 401


def test_empty_ticket_description():
    response = client.post(
        "/tickets/classify",
        headers=AUTH_HEADERS,
        json={"ticket_description": ""},
    )

    assert response.status_code == 422


def test_ticket_description_too_long():
    response = client.post(
        "/tickets/classify",
        headers=AUTH_HEADERS,
        json={"ticket_description": "A" * 2001},
    )

    assert response.status_code == 422


# --------------------------------------------------
# Combined ML + FM integration tests
# --------------------------------------------------

def test_ticket_assistance_success():
    response = client.post(
        "/tickets/assist",
        headers=AUTH_HEADERS,
        json={
            "ticket_description":
                "The air conditioner in room 204 is not working."
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["classification"]["category"] == "Maintenance"
    assert result["classification"]["department"] == "Engineering"

    assert result["assistance"]["status"] == "success"
    assert result["assistance"]["provider"] in ["mock", "bedrock"]

    assert result["assistance"]["result"]["requiresHumanReview"] is True
    assert result["requires_human_review"] is True


def test_ticket_assistance_fm_failure(monkeypatch):
    def simulate_fm_failure(*args, **kwargs):
        raise fm_service.FMProviderError("Simulated provider failure")

    monkeypatch.setattr(
        fm_service,
        "generate_fm_response",
        simulate_fm_failure,
    )

    response = client.post(
        "/tickets/assist",
        headers=AUTH_HEADERS,
        json={
            "ticket_description":
                "The hotel Wi-Fi is not working."
        },
    )

    assert response.status_code == 200

    result = response.json()

    # ML classification must still work.
    assert result["classification"]["category"] == "IT Support"

    # FM failure must be handled safely.
    assert result["assistance"]["status"] == "unavailable"
    assert result["assistance"]["result"] is None
    assert result["requires_human_review"] is True


def test_ticket_assistance_without_api_key():
    response = client.post(
        "/tickets/assist",
        json={
            "ticket_description":
                "The air conditioner in room 204 is not working."
        },
    )

    assert response.status_code == 401
