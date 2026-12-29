
from app.services.pii_protection import mask_pii


def test_email_masking():
    text = "Contact guest@example.com for assistance."

    masked, detected = mask_pii(text)

    assert "guest@example.com" not in masked
    assert "[EMAIL]" in masked
    assert "EMAIL" in detected


def test_phone_masking():
    text = "Guest contact number: 0771234567"

    masked, detected = mask_pii(text)

    assert "0771234567" not in masked
    assert "[PHONE]" in masked
    assert "PHONE" in detected


def test_multiple_pii_types():
    text = (
        "Contact guest@example.com "
        "or call 0771234567."
    )

    masked, detected = mask_pii(text)

    assert "guest@example.com" not in masked
    assert "0771234567" not in masked

    assert "EMAIL" in detected
    assert "PHONE" in detected


def test_no_pii():
    text = "The air conditioner in room 204 is broken."

    masked, detected = mask_pii(text)

    assert masked == text
    assert detected == []
