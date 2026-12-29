
from fastapi import APIRouter, Depends, HTTPException

from app.schemas.ticket import (
    TicketRequest,
    TicketPredictionResponse,
)
from app.services.classifier import classifier
from app.services.auth import verify_api_key
from app.services.fm_service import generate_ticket_assistance


router = APIRouter(
    prefix="/tickets",
    tags=["Tickets"]
)


@router.post(
    "/classify",
    response_model=TicketPredictionResponse
)
def classify_ticket(
    request: TicketRequest,
    authenticated: bool = Depends(verify_api_key),
):
    try:
        result = classifier.predict(request.ticket_description)
        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Ticket classification failed."
        )


@router.post("/assist")
def assist_with_ticket(
    request: TicketRequest,
    authenticated: bool = Depends(verify_api_key),
):
    # Step 1: Custom ML classification
    try:
        classification = classifier.predict(
            request.ticket_description
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Ticket classification failed."
        )

    # Step 2: FM assistance
    try:
        assistance = generate_ticket_assistance(
            request.ticket_description
        )

    except Exception:
        # Safe fallback: retain classification and require manual review.
        assistance = {
            "status": "unavailable",
            "provider": None,
            "piiDetected": False,
            "maskedPiiTypes": [],
            "result": None,
            "message": (
                "The AI assistance service is currently unavailable. "
                "Please continue with manual staff review."
            ),
        }

    # Step 3: Return both results
    return {
        "classification": classification,
        "assistance": assistance,
        "requires_human_review": True,
    }
