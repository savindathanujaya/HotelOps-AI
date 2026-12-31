from fastapi import APIRouter, Depends, HTTPException

from app.schemas.ticket import (
    TicketRequest,
    TicketPredictionResponse,
)
from app.services.classifier import classifier
from app.services.sagemaker_classifier import sagemaker_classifier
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
        return classifier.predict(request.ticket_description)

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Ticket classification failed."
        )


@router.post(
    "/classify-sagemaker",
    response_model=TicketPredictionResponse
)
def classify_ticket_sagemaker(
    request: TicketRequest,
    authenticated: bool = Depends(verify_api_key),
):
    try:
        return sagemaker_classifier.predict(
            request.ticket_description
        )

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception:
        raise HTTPException(
            status_code=503,
            detail=(
                "The cloud classification service is currently "
                "unavailable. Please continue with manual staff review."
            )
        )


@router.post("/assist")
def assist_with_ticket(
    request: TicketRequest,
    authenticated: bool = Depends(verify_api_key),
):
    try:
        classification = classifier.predict(
            request.ticket_description
        )

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Ticket classification failed."
        )

    try:
        assistance = generate_ticket_assistance(
            request.ticket_description
        )

    except Exception:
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

    return {
        "classification": classification,
        "assistance": assistance,
        "requires_human_review": True,
    }
