
import os
import secrets

from fastapi import Depends, HTTPException, status
from fastapi.security import APIKeyHeader


api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
)


def verify_api_key(
    x_api_key: str = Depends(api_key_header)
):
    expected_api_key = os.getenv("HOTELOPS_API_KEY")

    if not expected_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API authentication is not configured."
        )

    if x_api_key is None or not secrets.compare_digest(
        x_api_key, expected_api_key
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key."
        )

    return True
