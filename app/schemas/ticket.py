
from pydantic import BaseModel, Field


class TicketRequest(BaseModel):
    ticket_description: str = Field(
        ...,
        min_length=5,
        max_length=2000,
        description="Description of the hotel operational issue"
    )



class TicketPredictionResponse(BaseModel):
    category: str
    department: str
    confidence: float
    requires_manual_review: bool
    model_version: str
