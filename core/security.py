from fastapi.security import APIKeyHeader
from fastapi import Depends, HTTPException
from .config import settings

header_scheme = APIKeyHeader(name="x-passkey", auto_error=False)


async def verify_passkey(x_passkey: str = Depends(header_scheme)):
    expected = str(settings.API_SECRET_KEY).strip()
    received = str(x_passkey).strip() if x_passkey else ""

    if not received or received != expected:
        raise HTTPException(status_code=401, detail=f"Incorrect passkey")
    return received
