
from fastapi import FastAPI

from app.routes.tickets import router as tickets_router
from app.services.classifier import classifier


app = FastAPI(
    title="HotelOps AI API",
    description=(
        "AI-powered hotel ticket classification "
        "and department assignment system."
    ),
    version="1.0.0",
)


app.include_router(tickets_router)


@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "service": "HotelOps AI",
        "model": "hotel_ticket_classifier_v4",
        "model_loaded": classifier.model is not None,
    }
