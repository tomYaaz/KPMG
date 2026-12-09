"""Turn an exception into text that is safe to show in the debug panel."""

from __future__ import annotations

import re

_SECRET = re.compile(
    r"(?i)(api[_-]?key|subscription[_-]?key|authorization)(['\"\s:=]+)[^\s'\",}]+"
)


def public_error(exc: BaseException) -> str:
    return redact_text(f"{type(exc).__name__}: {exc}")


def redact_text(text: str) -> str:
    return _SECRET.sub(r"\1\2[redacted]", text)[:4000]
