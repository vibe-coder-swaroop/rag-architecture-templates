from __future__ import annotations

from fastapi import Header, HTTPException

from ..tenancy.auth import Principal, decode_token


def principal_dependency(secret: str):
    def dependency(authorization: str | None = Header(default=None)) -> Principal:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(401, "Bearer token required")
        try:
            return decode_token(authorization[7:], secret)
        except Exception as exc:
            raise HTTPException(401, f"invalid token: {exc}") from exc

    return dependency


def optional_principal_dependency(secret: str):
    """Resolve a principal when a token is present, otherwise return None.

    Used when tenancy is disabled. It must still be a real dependency rather
    than a plain ``None`` default: a Pydantic-typed parameter with a plain
    default is treated by FastAPI as a request-body field, which forces the
    whole body to be nested under that parameter's name.
    """

    def dependency(authorization: str | None = Header(default=None)) -> Principal | None:
        if not authorization or not authorization.startswith("Bearer "):
            return None
        try:
            return decode_token(authorization[7:], secret)
        except Exception:
            return None

    return dependency
