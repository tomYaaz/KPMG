"""Scripted runs that check pipeline behavior without calling Azure."""

from __future__ import annotations

import fitz

from phase1.credentials import AzureCredentials
from phase1.errors import UnsupportedFile
from phase1.layout_types import LayoutDocument, OcrWord, SelectionMark
from phase1.pipeline import extract_document
from phase1.samples import HEBREW_COMPLETE, materialize
from phase1.schema import get_path, leaf_paths
from phase1.scoring import CLEAR_IMAGE
from phase1.upload import validate_upload

SECRET_DI = "super-secret-di-key"
SECRET_OA = "super-secret-oa-key"


class ScriptedLayout:
    def __init__(self, first: LayoutDocument, second: LayoutDocument | None = None):
        self.first = first
        self.second = second or first
        self.calls: list[dict] = []

    def analyze(self, file_bytes: bytes, *, high_resolution: bool, locale: str | None, content_type: str, scope: str = "page"):
        self.calls.append(
            {
                "high_resolution": high_resolution,
                "locale": locale,
                "content_type": content_type,
                "size": len(file_bytes),
                "scope": scope,
            }
        )
        return self.second if high_resolution else self.first


class ScriptedChat:
    def __init__(self, payload: dict):
        self.payload = payload
        self.calls: list[list[dict]] = []

    def complete(self, messages: list[dict]) -> dict:
        self.calls.append(messages)
        return self.payload


def run_offline() -> list[dict]:
    document = _tiny_pdf()
    reports = [
        _clear(document),
        _faint_id_is_blanked_without_a_second_read(document),
        _bad_checksum_is_not_an_ocr_problem(document),
        _value_missing_from_the_page(document),
        _unreadable_page(document),
        _hebrew_keys(document),
        _rejects_other_file_types(),
    ]
    return reports


def _clear(document: bytes) -> dict:
    fields = materialize(HEBREW_COMPLETE)
    result, layout_client, chat = _run(document, fields, confidence=0.96)
    assert result.ocr_calls == 1
    assert layout_client.calls[0]["high_resolution"] is False
    assert result.failures == []
    assert result.completeness == 1
    assert result.accuracy > 0.9
    assert result.display_advice("en") == []
    assert get_path(result.canonical_fields, "idNumber") == fields["idNumber"]
    assert result.detected_language == "he"
    _assert_secrets_absent(chat)
    return {"name": "clear_hebrew", "ocr_calls": result.ocr_calls, "failures": 0}


def _faint_id_is_blanked_without_a_second_read(document: bytes) -> dict:
    fields = materialize(HEBREW_COMPLETE)
    faint = _layout(fields, 0.96, overrides={"idNumber": 0.30})
    trace: list = []
    result, layout_client, chat = _run(document, fields, first=faint, trace=trace)
    assert result.ocr_calls == 1
    assert len(layout_client.calls) == 1
    assert layout_client.calls[0]["high_resolution"] is False
    transcription = next(
        step["transcription"]
        for step in trace
        if step["step"] == "receive the Document Intelligence (OCR) transcription"
    )
    assert "123456782" not in transcription
    assert get_path(result.canonical_fields, "idNumber") == fields["idNumber"]
    assert result.failures == []
    _assert_secrets_absent(chat)
    return {"name": "faint_id_dropped_from_ocr"}


def _bad_checksum_is_not_an_ocr_problem(document: bytes) -> dict:
    fields = materialize(HEBREW_COMPLETE)
    fields["idNumber"] = "123456789"
    result, layout_client, _chat = _run(document, fields, confidence=0.97)
    assert result.ocr_calls == 1
    assert len(layout_client.calls) == 1
    assert get_path(result.canonical_fields, "idNumber") == "123456789"
    assert result.failures == [{"field": "idNumber", "source": "validation", "reason": "id_checksum"}]
    assert result.completeness == 1
    assert result.accuracy > 0.9
    return {"name": "invalid_id_kept_and_reported"}


def _value_missing_from_the_page(document: bytes) -> dict:
    fields = materialize(HEBREW_COMPLETE)
    layout = _layout(fields, 0.96)
    forged = materialize(HEBREW_COMPLETE)
    forged["lastName"] = "NotOnPage"
    result, layout_client, _chat = _run(document, forged, first=layout, confidence=0.96, fields_for_payload=forged)
    assert result.ocr_calls == 1
    assert get_path(result.canonical_fields, "lastName") == ""
    assert any(item["source"] == "match" and item["field"] == "lastName" for item in result.failures)
    return {"name": "unmatched_value_blanked"}


def _unreadable_page(document: bytes) -> dict:
    empty = LayoutDocument(markdown="", words=[], selection_marks=[], languages=[])
    fields = materialize(HEBREW_COMPLETE)
    result, layout_client, _chat = _run(document, fields, first=empty)
    assert result.ocr_calls == 1
    assert len(layout_client.calls) == 1
    assert layout_client.calls[0]["high_resolution"] is False
    assert result.completeness == 0
    assert result.accuracy == 0
    assert CLEAR_IMAGE["en"] in result.display_advice("en")
    assert all(item["source"] == "ocr" and item["reason"] == "unreadable" for item in result.failures)
    return {"name": "unreadable_page_asks_for_a_clearer_image"}


def _hebrew_keys(document: bytes) -> dict:
    fields = materialize(HEBREW_COMPLETE)
    result, _layout_client, _chat = _run(document, fields, output_language="he")
    displayed = result.display_fields("he")
    assert displayed["שם משפחה"] == fields["lastName"]
    assert displayed["תאריך לידה"]["יום"] == "02"
    assert "lastName" not in displayed
    assert result.canonical_fields["lastName"] == fields["lastName"]
    return {"name": "hebrew_output_keys"}


def _rejects_other_file_types() -> dict:
    try:
        validate_upload("scan.png", b"\x89PNG\r\n\x1a\n" + b"0" * 20)
    except UnsupportedFile as exc:
        assert exc.code in {"unsupported_type", "bad_signature"}
    else:
        raise AssertionError("png was accepted")
    try:
        validate_upload("scan.jpg", b"\x89PNG\r\n\x1a\n" + b"0" * 20)
    except UnsupportedFile as exc:
        assert exc.code == "bad_signature"
    else:
        raise AssertionError("png renamed to jpg was accepted")
    return {"name": "only_pdf_and_jpg"}


def _run(
    document: bytes,
    fields: dict,
    *,
    confidence: float = 0.96,
    overrides: dict | None = None,
    first: LayoutDocument | None = None,
    second: LayoutDocument | None = None,
    output_language: str = "en",
    fields_for_payload: dict | None = None,
    trace: list | None = None,
):
    payload_fields = fields_for_payload or fields
    layout = first or _layout(fields, confidence, overrides)
    client = ScriptedLayout(layout, second)
    chat = ScriptedChat(_payload(payload_fields, "he"))
    result = extract_document(
        document,
        "sample.pdf",
        output_language,
        _credentials(),
        layout_client=client,
        chat_client=chat,
        trace=trace,
    )
    return result, client, chat


def _layout(fields: dict, confidence: float, overrides: dict | None = None) -> LayoutDocument:
    words = []
    y = 0.0
    for token in "שם משפחה שם פרטי מין כתובת טלפון תאריך חתימה".split():
        y += 4
        words.append(OcrWord(token, 0.99, 1, 10, y))
    for path in leaf_paths():
        value = get_path(fields, path)
        if not value or value == "present":
            continue
        y += 6
        used = overrides.get(path, confidence) if overrides else confidence
        words.append(OcrWord(value, used, 1, 30, y))
    marks = []
    if fields.get("signature") == "present":
        # On the underline, and clear of the X printed beside חתימה.
        marks.append(SelectionMark("selected", confidence, "חתימה", 1, x=1.5, y=9.05))
    return LayoutDocument(
        markdown="\n".join(word.text for word in words),
        words=words,
        selection_marks=marks,
        languages=["he"],
    )


def _payload(fields: dict, language: str) -> dict:
    evidence = {}
    for path in leaf_paths():
        value = get_path(fields, path)
        evidence[path] = "" if value in {"", "present"} else value
    return {"detectedLanguage": language, "fields": fields, "evidence": evidence}


def _credentials() -> AzureCredentials:
    return AzureCredentials(
        document_intelligence_endpoint="https://example.cognitiveservices.azure.com/",
        document_intelligence_key=SECRET_DI,
        openai_endpoint="https://example.openai.azure.com/",
        openai_key=SECRET_OA,
        gpt_deployment="gpt-4o",
    )


def _assert_secrets_absent(chat: ScriptedChat) -> None:
    blob = str(chat.calls)
    assert SECRET_DI not in blob
    assert SECRET_OA not in blob


def _tiny_pdf() -> bytes:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "synthetic form")
    return document.tobytes()


def main() -> None:
    for report in run_offline():
        print(f"ok  {report['name']}")


if __name__ == "__main__":
    main()
