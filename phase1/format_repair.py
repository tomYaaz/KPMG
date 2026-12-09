"""One more model call when a printed value has an illegal format.

A changed value is kept only when the new characters are in the transcription.
The same value is kept and reported as a non-standard format.
"""

from __future__ import annotations

import re

from phase1.grounding import _validation_reason, match_confidence
from phase1.layout_types import LayoutDocument, OcrWord
from phase1.schema import get_path, normalize_fields, set_path

FORMAT_REASONS = {
    "phone_prefix",
    "phone_shape",
    "impossible_date",
    "id_checksum",
    "time_shape",
    "postal_shape",
    "not_in_ocr",
}

REASON_TEXT = {
    "phone_prefix": "does not start with 0. 03 and 05 are both legal",
    "phone_shape": "is not 9 or 10 digits",
    "impossible_date": "is not a possible date",
    "id_checksum": "fails the 9-digit identity checksum",
    "time_shape": "is not HH:MM",
    "postal_shape": "is not 5 to 7 digits",
    "not_in_ocr": "was not parsed by OCR as one number",
}


def irregular_from(assessments) -> list:
    return [
        item
        for item in assessments
        if item.source == "validation" and item.reason in FORMAT_REASONS and item.value
    ]


PHONE_FIELDS = ("mobilePhone", "landlinePhone")
LEADING_DIGIT_CONFIDENCE = 80


def leading_phone_items(assessments) -> list:
    return [
        item
        for item in assessments
        if item.path in PHONE_FIELDS and item.reason == "phone_prefix" and item.value
    ]


def leading_digit_instruction(items) -> str:
    names = ", ".join(item.path for item in items)
    lines = [
        "The first digit of a phone number on this form is 0. A capped 0 is often read by OCR as 6 or 8.",
        "For each field below, decide which single digit was written first.",
        "Return one JSON object and nothing else, with this shape:",
        '{"phones": {"mobilePhone": {"digit": "0", "confidence": 90}}}',
        "confidence is an integer from 0 to 100.",
        "Include only these fields: " + names + ".",
        "The program replaces the first digit only when confidence is above 80. Otherwise it keeps the OCR digit and checks the phone number again.",
        "Fields:",
    ]
    for item in items:
        lines.append(f"- {item.path} = {item.value!r}. OCR read the first digit as {item.value.strip()[:1]!r}.")
    return "\n".join(lines)


def apply_leading_digit(fields: dict, items, reply: dict, layout: LayoutDocument) -> list[dict]:
    """Replace the first phone digit only when the LLM confidence is above 80."""
    phones = reply.get("phones") if isinstance(reply, dict) else None
    if not isinstance(phones, dict):
        phones = {}
    decisions = []
    for item in items:
        parsed = _leading_choice(phones.get(item.path))
        if parsed is None or parsed[1] <= LEADING_DIGIT_CONFIDENCE:
            decisions.append(
                {
                    "field": item.path,
                    "action": "kept",
                    "value": item.value,
                    "digit": None if parsed is None else parsed[0],
                    "confidence": None if parsed is None else parsed[1],
                }
            )
            continue
        digit, confidence = parsed
        updated = _replace_first_digit(item.value, digit)
        if updated == item.value:
            decisions.append(
                {
                    "field": item.path,
                    "action": "kept",
                    "value": item.value,
                    "digit": digit,
                    "confidence": confidence,
                }
            )
            continue
        set_path(fields, item.path, updated)
        _keep_visible_at(layout, updated, item.confidence if item.confidence is not None else 0.9)
        decisions.append(
            {
                "field": item.path,
                "action": "replaced",
                "value": updated,
                "ocr_value": item.value,
                "digit": digit,
                "confidence": confidence,
            }
        )
    return decisions


def _leading_choice(entry) -> tuple[str, float] | None:
    if not isinstance(entry, dict):
        return None
    digit = str(entry.get("digit", "")).strip()
    if not re.fullmatch(r"\d", digit):
        return None
    raw = str(entry.get("confidence", "")).strip().rstrip("%")
    try:
        confidence = float(raw)
    except ValueError:
        return None
    return digit, confidence


def _replace_first_digit(value: str, digit: str) -> str:
    for index, char in enumerate(value):
        if char.isdigit():
            return value[:index] + digit + value[index + 1 :]
    return digit + value


def _keep_visible_at(layout: LayoutDocument, proposed: str, confidence: float) -> None:
    if match_confidence(layout, proposed) is not None:
        return
    layout.words.append(OcrWord(proposed, confidence, page=1, synthetic=True))
    if proposed not in (layout.markdown or ""):
        layout.markdown = (layout.markdown or "") + "\n" + proposed


def repair_instruction(items) -> str:
    lines = [
        "Review the fields below. Return one JSON object with the same keys as before.",
        "A number may be written with spaces between the digits. Read those digits as one number.",
        "A writer may bar one wrong digit and write the correction beside it or just above it. Use the corrected digits.",
        "For each field below, return the same value when the transcription has no other legal reading.",
        "Return a different value only when that value's digits appear in the transcription.",
        "Do not invent a digit. Do not drop a digit from a 10-digit identity number.",
        "Fields:",
    ]
    for item in items:
        reason = REASON_TEXT.get(item.reason, item.reason)
        lines.append(f"- {item.path} = {item.value!r}. Reason: {reason}.")
    return "\n".join(lines)


def appears_in_layout(value: str, layout: LayoutDocument) -> bool:
    digits = re.sub(r"\D", "", value)
    blob = re.sub(r"\D", "", (layout.markdown or "") + "".join(word.text for word in layout.words))
    if digits and digits in blob:
        return True
    compact = re.sub(r"\s+", "", value)
    text = re.sub(r"\s+", "", (layout.markdown or "") + "".join(word.text for word in layout.words))
    return bool(compact) and compact in text


def apply_format_reply(fields: dict, items, reply: dict, layout: LayoutDocument) -> list[dict]:
    """Return the values that are still non-standard after the repair reply."""
    repaired = normalize_fields((reply or {}).get("fields"))
    still: list[dict] = []
    for item in items:
        proposed = get_path(repaired, item.path)
        if not proposed or proposed == item.value:
            still.append(_notice(item.path, item.value, item.reason))
            continue
        if item.path == "idNumber" and _shorter_id(item.value, proposed):
            still.append(_notice(item.path, item.value, item.reason))
            continue
        candidate = normalize_fields(fields)
        set_path(candidate, item.path, proposed)
        if _validation_reason(item.path, candidate) is None and appears_in_layout(proposed, layout):
            set_path(fields, item.path, proposed)
            _keep_visible(layout, proposed)
            continue
        still.append(_notice(item.path, item.value, item.reason))
    return still


def _keep_visible(layout: LayoutDocument, proposed: str) -> None:
    """A legal value already in the transcription has to stay visible to the later check."""
    if match_confidence(layout, proposed) is not None:
        return
    confidence = min((word.confidence for word in layout.words if word.text.strip()), default=0.9)
    layout.words.append(OcrWord(proposed, confidence, page=1, synthetic=True))
    if proposed not in (layout.markdown or ""):
        layout.markdown = (layout.markdown or "") + "\n" + proposed


def _shorter_id(current: str, proposed: str) -> bool:
    current_digits = re.sub(r"\D", "", current)
    proposed_digits = re.sub(r"\D", "", proposed)
    return len(current_digits) == 10 and len(proposed_digits) < 10


def _notice(path: str, value: str, reason: str) -> dict:
    return {"field": path, "value": value, "reason": reason}
