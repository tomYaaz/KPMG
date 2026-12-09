"""One screen message for a service the page could not use.

A dropped connection is tried again. A refused key, a missing deployment,
and a used-up quota are not, because another call would get the same answer.
The page shows the same sentence for all of them. The process log records
which one it was.
"""

from __future__ import annotations

import logging
import re

from phase1.errors import UpstreamFailure
from phase1.redact import public_error, redact_text

logger = logging.getLogger("phase1.services")

# The first call, then up to three more when the connection fails.
CONNECTION_RETRIES = 3
SCREEN_CODE = "connection"
SCREEN_MESSAGE = "Connection could not be established. Try again later."

_STATUS_KIND = {
    401: "credentials",
    403: "credentials",
    404: "not_found",
    408: "connection",
    429: "quota",
    500: "connection",
    502: "connection",
    503: "connection",
    504: "connection",
}
_CONNECTION_TYPES = (
    "apiconnectionerror",
    "connecterror",
    "connectionerror",
    "connectionreseterror",
    "timeout",
    "timeouterror",
    "readtimeout",
    "connecttimeout",
    "servicerequesterror",
)
_QUOTA_HINTS = ("insufficient_quota", "exceeded your current quota", "rate limit", "too many requests", "quota")
_CREDENTIAL_HINTS = ("unauthorized", "forbidden", "invalid key", "access denied", "permission denied", "authentication")
_CONNECTION_HINTS = (
    "connection",
    "timed out",
    "timeout",
    "temporarily unavailable",
    "service unavailable",
    "bad gateway",
    "gateway",
    "name or service not known",
    "nodename nor servname",
    "network is unreachable",
    "connection reset",
    "broken pipe",
    "certificate",
    "ssl",
)


def classify(exc: BaseException) -> str | None:
    """connection, credentials, quota, or not_found. None keeps the error's own message."""
    status = _status(exc)
    if status in _STATUS_KIND:
        return _STATUS_KIND[status]
    text = _describe(exc).lower()
    if any(hint in text for hint in _QUOTA_HINTS):
        return "quota"
    if any(hint in text for hint in _CREDENTIAL_HINTS):
        return "credentials"
    type_name = type(exc).__name__.lower()
    if any(name in type_name for name in _CONNECTION_TYPES):
        return "connection"
    if any(hint in text for hint in _CONNECTION_HINTS):
        return "connection"
    return None


def log_failure(service: str, kind: str, exc: BaseException) -> None:
    logger.error("service=%s kind=%s %s", service, kind, _describe(exc))


def screen_failure() -> UpstreamFailure:
    return UpstreamFailure(SCREEN_CODE, SCREEN_MESSAGE)


def _describe(exc: BaseException) -> str:
    if isinstance(exc, UpstreamFailure):
        return redact_text(exc.details or str(exc))
    return public_error(exc)


def _status(exc: BaseException) -> int | None:
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for name in ("status_code", "status"):
            value = getattr(current, name, None)
            if isinstance(value, int):
                return value
        response = getattr(current, "response", None)
        code = getattr(response, "status_code", None) if response is not None else None
        if isinstance(code, int):
            return code
        current = current.__cause__
    if isinstance(exc, UpstreamFailure):
        match = re.search(r"\b(401|403|404|408|429|500|502|503|504)\b", exc.details or "")
        if match:
            return int(match.group(1))
    return None
