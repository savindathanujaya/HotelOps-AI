
import json
import logging
from pathlib import Path

from pydantic import ValidationError

from app.schemas.fm_response import FMResponse
from app.services.fm_provider import (
    FMProviderError,
    generate_fm_response,
)
from app.services.pii_protection import mask_pii


logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[2]
PROMPT_PATH = BASE_DIR / "prompts" / "hotelops_fm_prompt.txt"


class FMServiceError(Exception):
    pass


def load_system_prompt() -> str:
    if not PROMPT_PATH.exists():
        raise FMServiceError("HotelOps FM prompt file was not found.")

    prompt = PROMPT_PATH.read_text(encoding="utf-8").strip()

    if not prompt:
        raise FMServiceError("HotelOps FM prompt is empty.")

    return prompt


def parse_fm_json(raw_response: str) -> dict:
    """Parse JSON, allowing an optional Markdown code fence."""

    if not isinstance(raw_response, str) or not raw_response.strip():
        raise ValueError("FM response is empty or not text.")

    text = raw_response.strip()

    # Handle optional Markdown code fences.
    if text.startswith("```"):
        lines = text.splitlines()

        if len(lines) < 3 or not lines[-1].strip() == "```":
            raise ValueError("FM response has an incomplete code fence.")

        text = "\n".join(lines[1:-1]).strip()

    parsed = json.loads(text)

    if not isinstance(parsed, dict):
        raise ValueError("FM output must be a JSON object.")

    return parsed


def generate_ticket_assistance(ticket_description: str) -> dict:
    masked_text, detected_pii = mask_pii(ticket_description)
    provider = None

    try:
        system_prompt = load_system_prompt()

        raw_response, provider = generate_fm_response(
            masked_text,
            system_prompt
        )


        try:
            parsed_response = parse_fm_json(raw_response)
        except json.JSONDecodeError as error:
            logger.error(
                "FM JSON parsing failed. Provider=%s, error=%s, position=%s",
                provider,
                error.msg,
                error.pos
            )
            raise

        if not isinstance(parsed_response, dict):
            raise ValueError("FM output must be a JSON object.")

        try:
            validated_response = FMResponse.model_validate(
                parsed_response
            )
        except ValidationError as error:
            logger.error(
                "FM schema validation failed. Provider=%s, errors=%s",
                provider,
                error.errors(include_input=False)
            )
            raise

        return {
            "status": "success",
            "provider": provider,
            "piiDetected": bool(detected_pii),
            "maskedPiiTypes": detected_pii,
            "result": validated_response.model_dump()
        }

    except FMProviderError as error:
        logger.error("FM provider unavailable: %s", str(error))

        return {
            "status": "unavailable",
            "provider": None,
            "piiDetected": bool(detected_pii),
            "maskedPiiTypes": detected_pii,
            "result": None,
            "message": (
                "The AI assistance service is currently unavailable. "
                "Please continue with manual staff review."
            )
        }

    except (json.JSONDecodeError, ValidationError, ValueError) as error:
        logger.error(
            "FM response rejected. Provider=%s, error=%s",
            provider,
            str(error)
        )

        return {
            "status": "invalid_response",
            "provider": provider,
            "piiDetected": bool(detected_pii),
            "maskedPiiTypes": detected_pii,
            "result": None,
            "message": (
                "The AI response could not be validated. "
                "Please continue with manual staff review."
            )
        }

    except FMServiceError as error:
        logger.error("FM configuration error: %s", str(error))

        return {
            "status": "configuration_error",
            "provider": None,
            "piiDetected": bool(detected_pii),
            "maskedPiiTypes": detected_pii,
            "result": None,
            "message": (
                "AI assistance is not configured correctly. "
                "Please continue with manual staff review."
            )
        }
