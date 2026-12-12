"""HMAC-SHA256 signed server-side session tokens for ReimburseIQ.

Provides lightweight, stateless bearer-token authentication for the demo
ID/PIN login flow so employee identity and role are always derived from a
server-verified cryptographic signature rather than client-supplied IDs.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from typing import Literal

from config.settings import get_settings

_EPHEMERAL_SECRET = secrets.token_urlsafe(32)


def _get_signing_key() -> bytes:
    raw = (get_settings().AUTH_SECRET or "").strip() or _EPHEMERAL_SECRET
    return raw.encode("utf-8")


@dataclass(frozen=True)
class AuthSession:
    """Verified server-side identity extracted from a signed bearer token."""

    user_id: str
    role: Literal["EMPLOYEE", "HR_ADMIN"]
    exp: int


def create_access_token(
    user_id: str,
    role: Literal["EMPLOYEE", "HR_ADMIN"],
    ttl_seconds: int = 86400,
) -> str:
    """Issue a signed `header.payload.signature` bearer token."""
    payload = {
        "sub": user_id.strip().upper(),
        "role": role,
        "exp": int(time.time()) + ttl_seconds,
    }
    body = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("ascii").rstrip("=")
    sig = hmac.new(_get_signing_key(), body.encode("ascii"), hashlib.sha256).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return f"{body}.{sig_b64}"


def verify_access_token(token: str) -> AuthSession | None:
    """Verify token signature and expiration; return `AuthSession` or `None`."""
    if not token or "." not in token:
        return None
    parts = token.strip().split(".")
    if len(parts) != 2:
        return None
    body, sig_b64 = parts
    expected_sig = hmac.new(_get_signing_key(), body.encode("ascii"), hashlib.sha256).digest()
    expected_b64 = base64.urlsafe_b64encode(expected_sig).decode("ascii").rstrip("=")
    if not hmac.compare_digest(sig_b64, expected_b64):
        return None

    try:
        padded = body + "=" * (-len(body) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        role = payload.get("role")
        sub = str(payload.get("sub") or "").strip().upper()
        if role not in ("EMPLOYEE", "HR_ADMIN") or not sub:
            return None
        return AuthSession(user_id=sub, role=role, exp=int(payload["exp"]))
    except Exception:
        return None
