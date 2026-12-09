"""One document in, schema JSON out. Document Intelligence runs once on the file.

The LLM may be asked again when its JSON does not match the schema, once for
the first digit of a phone that does not start with 0, and once when a number
needs review. Document Intelligence (OCR) is not called again.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from phase1.format_repair import (
    apply_format_reply,
    apply_leading_digit,
    irregular_from,
    leading_digit_instruction,
    leading_phone_items,
    repair_instruction,
)
from phase1.credentials import AzureCredentials
from phase1.errors import MissingCredentials, UpstreamFailure
from phase1.grounding import assess, drop_low_confidence_numbers
from phase1.layout_types import LayoutDocument
from phase1.prompt import build_messages, system_prompt
from phase1.reconcile import reconcile_fields
from phase1.reply_schema import ReplyRejected, accept_reply
from phase1.schema import apply_output_language, get_path, normalize_evidence, normalize_fields
from phase1.scoring import advice, finalize, grade_handwriting
from phase1.service_errors import CONNECTION_RETRIES, classify, log_failure, screen_failure
from phase1.upload import content_type_for, validate_upload


@dataclass
class ExtractionResult:
    canonical_fields: dict
    detected_language: str
    completeness: float
    accuracy: float
    filled_fields: int = 0
    grade_notes: list[dict] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)
    irregular: list[dict] = field(default_factory=list)
    model_json: dict = field(default_factory=dict)
    ocr_calls: int = 0
    page_confidence: float | None = None

    def display_fields(self, language: str) -> dict:
        return apply_output_language(self.canonical_fields, language)

    def display_advice(self, language: str) -> list[str]:
        return advice(language, self.completeness, self.accuracy, self.failures, self.page_confidence)


def extract_document(
    file_bytes: bytes,
    filename: str,
    output_language: str,
    credentials: AzureCredentials | None = None,
    *,
    layout_client=None,
    chat_client=None,
    trace: list | None = None,
    on_step=None,
) -> ExtractionResult:
    if output_language not in {"en", "he"}:
        raise ValueError("Output language must be English or Hebrew.")
    steps = _RecordingSteps(trace if trace is not None else [], on_step)
    suffix = validate_upload(filename, file_bytes)
    steps.append({"step": "accept the uploaded file", "suffix": suffix, "bytes": len(file_bytes)})
    if credentials is not None:
        steps.append({"step": "check that credentials are present", "redacted": credentials.redacted()})
    layout_client, chat_client = _clients(credentials, layout_client, chat_client)
    content_type = content_type_for(suffix)

    layout = _read(layout_client, file_bytes, content_type, high_resolution=False, locale=None, steps=steps)
    ocr_calls = 1
    parsed = _ask(chat_client, layout, steps, output_language)
    fields, evidence = _accept(parsed, layout)
    detected = _language(layout, parsed.get("detectedLanguage"))
    assessments = assess(fields, evidence, layout)
    steps.append(
        {
            "step": "run checks on the LLM output against the Document Intelligence (OCR) transcription",
            "detected_language": detected,
            "fields": _brief(assessments),
        }
    )

    model_json = normalize_fields(parsed.get("fields"))
    phone_decisions: list[dict] = []
    assessments = _ask_leading_phone_digit(
        chat_client, layout, fields, assessments, steps, output_language, phone_decisions
    )
    irregular = _repair_formats(chat_client, layout, fields, evidence, assessments, steps, output_language)
    ten_digits = _ten_digit_notice(fields)
    if ten_digits is not None:
        irregular = [*irregular, ten_digits]
    assessments = assess(fields, evidence, layout)

    published, failures, _published_assessments = finalize(fields, assessments, layout.readable)
    grade = grade_handwriting(layout, published, phone_decisions)
    page_confidence = _page_confidence(layout)
    steps.append(
        {
            "step": "publish the JSON",
            "completeness": round(grade.completeness, 4),
            "accuracy": round(grade.accuracy, 4),
            "filled_fields": grade.filled_fields,
            "grade_notes": grade.notes,
            "ocr_calls": ocr_calls,
            "failures": failures,
            "json": published,
        }
    )
    return ExtractionResult(
        canonical_fields=published,
        detected_language=detected,
        completeness=grade.completeness,
        accuracy=grade.accuracy,
        filled_fields=grade.filled_fields,
        grade_notes=grade.notes,
        failures=failures,
        irregular=irregular,
        model_json=model_json,
        ocr_calls=ocr_calls,
        page_confidence=page_confidence,
    )


def _ask_leading_phone_digit(chat_client, layout, fields, assessments, steps, output_language: str, phone_decisions: list):
    items = leading_phone_items(assessments)
    if not items:
        return assessments
    messages = build_messages(layout, output_language)
    messages.append({"role": "user", "content": leading_digit_instruction(items)})
    steps.append(
        {
            "step": "optional: ask the LLM which digit was written first on the phone",
            "fields": [item.path for item in items],
        }
    )
    try:
        reply = _service_call(
            "openai",
            lambda: chat_client.complete(messages),
            steps,
            "optional: the phone-digit question failed",
        )
    except UpstreamFailure as exc:
        if exc.code == "connection":
            raise
        steps.append({"step": "optional: the phone-digit question failed", "details": exc.details or str(exc)})
        return assessments
    steps.append({"step": "optional: receive the first phone digit from the LLM", "body": reply})
    decisions = apply_leading_digit(fields, items, reply if isinstance(reply, dict) else {}, layout)
    phone_decisions.extend(decisions)
    for decision in decisions:
        if decision["action"] == "replaced":
            steps.append({"step": "optional: replace the first phone digit", **decision})
        else:
            steps.append({"step": "optional: keep the OCR first digit of the phone", **decision})
    checked = assess(fields, {}, layout)
    steps.append(
        {
            "step": "optional: run the phone check again",
            "fields": _brief([item for item in checked if item.path in {decision["field"] for decision in decisions}]),
        }
    )
    return checked


def _ten_digit_notice(fields: dict) -> dict | None:
    """A tenth identity digit stays. There is no way to know which digit is the extra one."""
    value = get_path(fields, "idNumber")
    digits = "".join(char for char in value if char.isdigit())
    if len(digits) != 10:
        return None
    return {"field": "idNumber", "value": value, "reason": "id_ten_digits"}


def _repair_formats(chat_client, layout, fields, evidence, assessments, steps, output_language: str) -> list[dict]:
    items = irregular_from(assessments)
    if not items:
        return []
    messages = build_messages(layout, output_language)
    messages.append({"role": "user", "content": repair_instruction(items)})
    steps.append(
        {
            "step": "optional: send flagged fields back to the LLM for review",
            "fields": [{"field": item.path, "value": item.value, "reason": item.reason} for item in items],
        }
    )
    try:
        reply = _service_call(
            "openai",
            lambda: chat_client.complete(messages),
            steps,
            "optional: the LLM review failed",
        )
    except UpstreamFailure as exc:
        if exc.code == "connection":
            raise
        steps.append({"step": "optional: the LLM review failed", "details": exc.details or str(exc)})
        return apply_format_reply(fields, items, {"fields": fields}, layout)
    steps.append({"step": "optional: receive the LLM review", "body": reply})
    still = apply_format_reply(fields, items, reply if isinstance(reply, dict) else {}, layout)
    for item in items:
        evidence[item.path] = get_path(fields, item.path)
    steps.append({"step": "optional: record values the review left unchanged", "items": still})
    return still


def _page_confidence(layout: LayoutDocument) -> float | None:
    values = [word.confidence for word in layout.words if word.text.strip()]
    if not values:
        return None
    return sum(values) / len(values)


def _accept(parsed: dict, layout: LayoutDocument) -> tuple[dict, dict]:
    fields = reconcile_fields(normalize_fields(parsed.get("fields")), layout)
    return fields, normalize_evidence(parsed.get("evidence"))


class _RecordingSteps:
    """Appends trace rows and tells the page which step is running."""

    def __init__(self, target: list, on_step):
        self._target = target
        self._on_step = on_step

    def append(self, payload: dict) -> None:
        self._target.append(payload)
        if self._on_step is not None:
            self._on_step(payload)


def _clients(credentials, layout_client, chat_client):
    if layout_client is not None and chat_client is not None:
        return layout_client, chat_client
    if credentials is None or credentials.missing():
        raise MissingCredentials()
    from phase1.clients import AzureChat, DocumentIntelligenceReader

    return (
        layout_client or DocumentIntelligenceReader(credentials),
        chat_client or AzureChat(credentials),
    )


def _read(
    client,
    file_bytes: bytes,
    content_type: str,
    *,
    high_resolution: bool,
    locale: str | None,
    steps: list,
    scope: str = "page",
) -> LayoutDocument:
    steps.append(
        {
            "step": "send the file to Document Intelligence (OCR)",
            "model": "prebuilt-layout",
            "high_resolution": high_resolution,
            "locale": locale or "auto",
            "content_type": content_type,
            "scope": scope,
        }
    )
    try:
        layout = _service_call(
            "document_intelligence",
            lambda: client.analyze(
                file_bytes,
                high_resolution=high_resolution,
                locale=locale,
                content_type=content_type,
                scope=scope,
            ),
            steps,
            "Document Intelligence (OCR) failed",
        )
    except UpstreamFailure:
        raise
    except Exception as exc:
        from phase1.redact import public_error

        details = public_error(exc)
        steps.append({"step": "Document Intelligence (OCR) failed", "details": details})
        raise UpstreamFailure(
            "document_intelligence",
            "Document Intelligence could not read this file.",
            details=details,
        ) from exc
    layout = drop_low_confidence_numbers(layout)
    steps.append(
        {
            "step": "receive the Document Intelligence (OCR) transcription",
            "words": len(layout.words),
            "languages": layout.languages,
            "selection_marks": [
                {"state": mark.state, "nearby": mark.nearby_text, "confidence": round(mark.confidence, 3)}
                for mark in layout.selection_marks
            ],
            "transcription": (layout.markdown or "")[:8000],
        }
    )
    return layout


MODEL_ATTEMPTS = 3


def _ask(chat_client, layout: LayoutDocument, steps: list, output_language: str) -> dict:
    messages = build_messages(layout, output_language)
    steps.append({"step": "prepare the LLM instructions", "output_language": output_language, "text": system_prompt(output_language)})
    steps.append({"step": "send the transcription to the LLM", "messages": messages})
    last_error: Exception | None = None
    for attempt in range(1, MODEL_ATTEMPTS + 1):
        try:
            parsed = _service_call(
                "openai",
                lambda: chat_client.complete(messages),
                steps,
                "the LLM call failed",
            )
        except UpstreamFailure as exc:
            if exc.code != "connection":
                steps.append(
                    {
                        "step": "the LLM call failed",
                        "attempt": attempt,
                        "details": exc.details or str(exc),
                    }
                )
            raise
        except Exception as exc:
            from phase1.redact import public_error

            last_error = exc
            detail = public_error(exc)
            _reject(messages, steps, attempt, detail, output_language)
            continue
        try:
            accepted = accept_reply(parsed)
        except ReplyRejected as exc:
            last_error = exc
            _reject(messages, steps, attempt, exc.message, output_language, rejected=parsed)
            continue
        steps.append({"step": "receive the LLM JSON", "attempt": attempt, "body": accepted})
        return accepted
    if isinstance(last_error, ReplyRejected):
        raise UpstreamFailure(
            "schema",
            "Azure OpenAI returned JSON that does not match the form schema.",
            details=last_error.message,
        ) from last_error
    raise UpstreamFailure(
        "openai",
        "Azure OpenAI did not return JSON for this document.",
        details=str(last_error) if last_error else "",
    ) from last_error


def _service_call(service: str, action, steps: list, failure_step: str):
    """Retry a dropped connection. Show one message for connection, access, and quota."""
    for attempt in range(1, CONNECTION_RETRIES + 2):
        try:
            return action()
        except Exception as exc:
            kind = classify(exc)
            if kind is None:
                raise
            log_failure(service, kind, exc)
            retry = kind == "connection" and attempt <= CONNECTION_RETRIES
            steps.append(
                {
                    "step": failure_step,
                    "attempt": attempt,
                    "next": "try again" if retry else "stop",
                }
            )
            if not retry:
                raise screen_failure() from exc
    raise screen_failure()


def _reject(messages: list, steps: list, attempt: int, detail: str, output_language: str, rejected=None) -> None:
    will_retry = attempt < MODEL_ATTEMPTS
    steps.append(
        {
            "step": "optional: reject the LLM JSON and ask again" if will_retry else "optional: reject the LLM JSON and stop",
            "attempt": attempt,
            "details": detail,
            "next": "ask the LLM again" if will_retry else "stop",
        }
    )
    if not will_retry:
        return
    if isinstance(rejected, dict):
        messages.append(
            {"role": "assistant", "content": json.dumps(rejected, ensure_ascii=False)}
        )
    messages.append(
        {
            "role": "user",
            "content": f"{detail}\n{_repair_instruction(output_language)}",
        }
    )


def _repair_instruction(output_language: str) -> str:
    if output_language == "he":
        return (
            "החזר אובייקט JSON אחד בלבד. שמור כל ערך שכבר תאם את התמלול. "
            "תקן רק את הבעיות שלמעלה. המפתחות נשארים בעברית, והתאריכים נשארים מחולקים ליום, חודש ושנה."
        )
    return (
        "Return one JSON object only. Keep every value that already matched the transcription. "
        "Fix only the problems above. Keys stay in English, dates stay split into day, month, and year."
    )


def _brief(assessments) -> list[dict]:
    rows = []
    for item in assessments:
        if item.reason == "empty" and item.source is None:
            continue
        rows.append(
            {
                "field": item.path,
                "value": item.value,
                "confidence": None if item.confidence is None else round(item.confidence, 3),
                "source": item.source,
                "reason": item.reason,
            }
        )
    return rows


def _language(layout: LayoutDocument, claim) -> str:
    text = str(claim or "").strip().lower()
    if text in {"he", "en"}:
        return text
    locales = " ".join(layout.languages).lower()
    if "he" in locales or "iw" in locales:
        return "he"
    if "en" in locales:
        return "en"
    hebrew = 0
    latin = 0
    for word in layout.words:
        for char in word.text:
            if "\u0590" <= char <= "\u05FF":
                hebrew += 1
            elif char.isascii() and char.isalpha():
                latin += 1
    if hebrew > latin:
        return "he"
    if latin > hebrew:
        return "en"
    return "unknown"
