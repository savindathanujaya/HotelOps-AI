
from typing import List, Literal

from pydantic import BaseModel, Field


class FMResponse(BaseModel):
    summary: str = Field(
        min_length=5,
        max_length=500
    )

    urgency: Literal["low", "medium", "high"]

    suggestedActions: List[str] = Field(
        min_length=1,
        max_length=5
    )

    handoverNote: str = Field(
        min_length=5,
        max_length=500
    )

    safetyFlags: List[str] = Field(
        default_factory=list,
        max_length=10
    )

    requiresHumanReview: Literal[True] = True
