
import json
import os

import boto3


class FMProviderError(Exception):
    """Raised when the Foundation Model provider is unavailable."""


def generate_mock_response(ticket_description: str) -> str:
    if os.getenv("HOTELOPS_FM_FORCE_FAILURE", "false").lower() == "true":
        raise FMProviderError("Simulated FM provider failure.")

    if os.getenv("HOTELOPS_FM_INVALID_OUTPUT", "false").lower() == "true":
        return "This is not valid JSON."

    text = ticket_description.lower()

    if any(word in text for word in ["fire", "smoke", "emergency"]):
        urgency = "high"
        actions = [
            "Immediately notify the hotel's emergency response personnel.",
            "Follow the hotel's emergency procedures."
        ]
        flags = ["Potential immediate safety risk"]

    elif any(word in text for word in ["electric", "sparking", "exposed wire"]):
        urgency = "high"
        actions = [
            "Keep guests and staff away from the affected equipment.",
            "Notify qualified engineering personnel immediately."
        ]
        flags = ["Potential electrical safety risk"]

    elif any(word in text for word in [
        "not working", "broken", "failed", "cannot access"
    ]):
        urgency = "medium"
        actions = [
            "Verify the reported issue and affected room or service.",
            "Assign the issue to the responsible hotel department.",
            "Record the troubleshooting outcome for staff review."
        ]
        flags = []

    else:
        urgency = "low"
        actions = [
            "Review the request and confirm the relevant details.",
            "Forward the request to the responsible hotel department."
        ]
        flags = []

    response = {
        "summary": "Hotel staff reported an operational issue requiring review.",
        "urgency": urgency,
        "suggestedActions": actions,
        "handoverNote": (
            "Please review the reported issue, verify the details, "
            "and update the ticket with the outcome."
        ),
        "safetyFlags": flags,
        "requiresHumanReview": True
    }

    return json.dumps(response)


def generate_bedrock_response(
    ticket_description: str,
    system_prompt: str
) -> str:
    model_id = os.getenv("BEDROCK_MODEL_ID", "").strip()
    region = os.getenv("BEDROCK_REGION", "").strip()
    profile = os.getenv("AWS_PROFILE", "").strip()

    if not model_id:
        raise FMProviderError("BEDROCK_MODEL_ID is not configured.")

    if not system_prompt:
        raise FMProviderError("The Bedrock system prompt is empty.")

    try:
        # Use the configured local AWS profile when supplied.
        # In AWS deployments, the default credential chain can use an IAM role.
        session = boto3.Session(
            profile_name=profile or None,
            region_name=region or None
        )

        client = session.client("bedrock-runtime")

        request = {
            "modelId": model_id,
            "system": [{"text": system_prompt}],
            "messages": [
                {
                    "role": "user",
                    "content": [{"text": ticket_description}]
                }
            ],
            "inferenceConfig": {
                "maxTokens": 500,
                "temperature": 0.0
            }
        }

        guardrail_id = os.getenv("BEDROCK_GUARDRAIL_ID", "").strip()
        guardrail_version = os.getenv(
            "BEDROCK_GUARDRAIL_VERSION", ""
        ).strip()

        if guardrail_id and guardrail_version:
            request["guardrailConfig"] = {
                "guardrailIdentifier": guardrail_id,
                "guardrailVersion": guardrail_version,
                "trace": "enabled"
            }

        response = client.converse(**request)

        content = response["output"]["message"]["content"]

        text_parts = [
            item["text"]
            for item in content
            if isinstance(item, dict)
            and isinstance(item.get("text"), str)
        ]

        if not text_parts:
            raise FMProviderError(
                "Bedrock returned no text response."
            )

        return "".join(text_parts).strip()

    except FMProviderError:
        raise

    except Exception as error:
        raise FMProviderError(
            "Amazon Bedrock request failed."
        ) from error


def generate_fm_response(
    ticket_description: str,
    system_prompt: str
) -> tuple[str, str]:

    provider = os.getenv(
        "HOTELOPS_FM_PROVIDER", "mock"
    ).strip().lower()

    if provider == "mock":
        return (
            generate_mock_response(ticket_description),
            "mock"
        )

    if provider == "bedrock":
        return (
            generate_bedrock_response(
                ticket_description,
                system_prompt
            ),
            "bedrock"
        )

    raise FMProviderError(
        f"Unsupported FM provider: {provider}"
    )
