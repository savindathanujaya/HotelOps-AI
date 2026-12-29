
import json

from app.services import fm_service


def test_fm_success(monkeypatch):
    monkeypatch.setenv("HOTELOPS_FM_PROVIDER", "mock")
    monkeypatch.delenv("HOTELOPS_FM_FORCE_FAILURE", raising=False)
    monkeypatch.delenv("HOTELOPS_FM_INVALID_OUTPUT", raising=False)

    result = fm_service.generate_ticket_assistance(
        "The air conditioner in room 204 is not working."
    )

    assert result["status"] == "success"
    assert result["provider"] == "mock"
    assert result["result"]["requiresHumanReview"] is True
    assert result["result"]["urgency"] in ["low", "medium", "high"]


def test_fm_masks_pii_before_provider_call(monkeypatch):
    captured = {}

    valid_response = {
        "summary": "A guest reported an operational issue.",
        "urgency": "medium",
        "suggestedActions": ["Refer the issue to hotel staff."],
        "handoverNote": "Please review and update the ticket.",
        "safetyFlags": [],
        "requiresHumanReview": True
    }

    def fake_provider(ticket_description, system_prompt):
        captured["ticket"] = ticket_description
        return json.dumps(valid_response), "mock"

    monkeypatch.setattr(
        fm_service,
        "generate_fm_response",
        fake_provider
    )

    result = fm_service.generate_ticket_assistance(
        "Contact guest@example.com about the broken air conditioner. "
        "Call 0771234567."
    )

    assert result["status"] == "success"
    assert "guest@example.com" not in captured["ticket"]
    assert "0771234567" not in captured["ticket"]
    assert "[EMAIL]" in captured["ticket"]
    assert "[PHONE]" in captured["ticket"]
    assert result["piiDetected"] is True


def test_fm_provider_failure(monkeypatch):
    monkeypatch.setenv("HOTELOPS_FM_PROVIDER", "mock")
    monkeypatch.setenv("HOTELOPS_FM_FORCE_FAILURE", "true")

    result = fm_service.generate_ticket_assistance(
        "The hotel Wi-Fi is not working."
    )

    assert result["status"] == "unavailable"
    assert result["result"] is None
    assert "manual staff review" in result["message"]


def test_fm_invalid_output(monkeypatch):
    monkeypatch.setenv("HOTELOPS_FM_PROVIDER", "mock")
    monkeypatch.delenv("HOTELOPS_FM_FORCE_FAILURE", raising=False)
    monkeypatch.setenv("HOTELOPS_FM_INVALID_OUTPUT", "true")

    result = fm_service.generate_ticket_assistance(
        "The hotel Wi-Fi is not working."
    )

    assert result["status"] == "invalid_response"
    assert result["result"] is None
    assert "manual staff review" in result["message"]
