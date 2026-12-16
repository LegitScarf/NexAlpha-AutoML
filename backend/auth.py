from fastapi import Header, HTTPException


def get_token_id(x_token_id: str | None = Header(default=None, alias="X-Token-Id")) -> str:
    """
    Lightweight multi-user session token extractor for v1 testing (no Clerk).
    Swap this dependency with JWT / Clerk verification in v2 without changing route logic.
    """
    token = (x_token_id or "default-user").strip()
    if len(token) > 128 or not token:
        raise HTTPException(status_code=400, detail="Invalid X-Token-Id header.")
    return token
