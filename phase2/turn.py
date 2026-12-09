"""Shared turn types. Collection and answering both use these, and neither imports the other."""

from __future__ import annotations

import inspect
import json
import re
from dataclasses import dataclass, field

TURN_LIMIT = 6
MESSAGE_LIMIT = TURN_LIMIT * 2
MINI_DEPLOYMENT = "gpt-4o-mini"
GPT_DEPLOYMENT = "gpt-4o"


class UpstreamError(Exception):
    """Network, authentication, or quota. Not retried."""


async def report_stage(progress, stage: str) -> None:
    """Tell the caller which model step is running. A missing callback does nothing."""
    if progress is None or not stage:
        return
    outcome = progress(stage)
    if inspect.isawaitable(outcome):
        await outcome


@dataclass
class ChatResult:
    request_id: str
    phase: str
    assistant_message: str
    profile: dict
    confirmed: bool
    missing: list[str]
    citations: list[dict] = field(default_factory=list)
    passages: list[dict] = field(default_factory=list)
    supported: bool | None = None
    outcome: str = "collected"
    pending_question: str = ""
    rejected_field: str = ""
    rejected_reason: str = ""

    def as_dict(self) -> dict:
        return {
            "requestId": self.request_id,
            "phase": self.phase,
            "assistantMessage": self.assistant_message,
            "profile": self.profile,
            "confirmed": self.confirmed,
            "missing": self.missing,
            "citations": self.citations,
            "supported": self.supported,
            "outcome": self.outcome,
            "pendingQuestion": self.pending_question,
        }


def take_message(item) -> dict | None:
    if not isinstance(item, dict):
        return None
    role = item.get("role")
    content = item.get("content")
    if role not in {"user", "assistant"} or not isinstance(content, str):
        return None
    return {"role": role, "content": content}


def latest_user(history: list[dict]) -> str:
    for item in reversed(history):
        if item["role"] == "user":
            return item["content"]
    return ""


def recent_turns(history: list[dict]) -> list[dict]:
    return history[-MESSAGE_LIMIT:]


def details_are_final(history: list[dict], details_set: bool) -> bool:
    """Q&A stays once the details are saved, even after older messages leave the model window.

    The saved detailsFinal flag is the signal. The invite sentence is only the fallback for a chat saved before that flag existed.
    """
    if details_set:
        return True
    for item in history:
        if not isinstance(item, dict) or item.get("role") != "assistant":
            continue
        if item.get("detailsFinal") is True:
            return True
        content = str(item.get("content") or "").casefold()
        if any(phrase in content for phrase in _final_phrases()):
            return True
    return False


def _final_phrases() -> tuple[str, ...]:
    from phase2.prompts import FINAL_PHRASES

    return FINAL_PHRASES


def qa_history(history: list[dict], details_set: bool, qa_start: int) -> list[dict]:
    """Benefit questions start after the details are saved, so confirmation is not one of the last 6 turns."""
    if not details_set:
        return history
    start = qa_start if isinstance(qa_start, int) and qa_start > 0 else _confirmation_end(history)
    if start > len(history):
        start = len(history)
    return history[start:]


def _confirmation_end(history: list[dict]) -> int:
    from phase2.prompts import CONFIRM_PHRASES

    cut = 0
    for index, item in enumerate(history):
        if not isinstance(item, dict):
            continue
        if item.get("role") == "assistant" and item.get("detailsFinal") is True:
            cut = index + 1
            continue
        content = str(item.get("content") or "").casefold()
        if item.get("role") == "assistant" and any(marker in content for marker in CONFIRM_PHRASES):
            cut = index + 1
    return cut


def redact_history(history: list[dict], profile: dict) -> list[dict]:
    identity = profile.get("idNumber") or ""
    card = profile.get("cardNumber") or ""
    cleaned = []
    for item in history:
        content = item["content"]
        if identity:
            content = content.replace(identity, "[id-on-file]")
        if card and card != identity:
            content = content.replace(card, "[card-on-file]")
        content = re.sub(r"(?<!\d)\d{9}(?!\d)", "[number]", content)
        cleaned.append({"role": item["role"], "content": content})
    return cleaned


def parse_json(raw) -> dict | None:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


async def json_turn(chat, messages, deployment: str):
    last_error = "The reply was not a JSON object."
    for _ in range(3):
        try:
            raw = await chat.complete(messages, deployment)
        except UpstreamError:
            raise
        except Exception as exc:
            raise UpstreamError(str(exc)) from exc
        parsed = raw if isinstance(raw, dict) else parse_json(raw)
        if isinstance(parsed, dict):
            return parsed
        messages = [*messages, {"role": "user", "content": last_error + " Return only the JSON object."}]
    return None
