from __future__ import annotations

import time
from dataclasses import dataclass

import jwt


@dataclass
class Principal:
    user_id: str
    tenant_id: str
    roles: list[str]


def create_token(principal: Principal, secret: str, expires_seconds: int = 3600) -> str:
    return jwt.encode(
        {
            "sub": principal.user_id,
            "tenant_id": principal.tenant_id,
            "roles": principal.roles,
            "exp": int(time.time()) + expires_seconds,
        },
        secret,
        algorithm="HS256",
    )


def decode_token(token: str, secret: str) -> Principal:
    data = jwt.decode(token, secret, algorithms=["HS256"])
    tenant = data.get("tenant_id")
    if not tenant:
        raise ValueError("token has no tenant_id")
    return Principal(
        user_id=data["sub"],
        tenant_id=tenant,
        roles=list(data.get("roles", [])),
    )
