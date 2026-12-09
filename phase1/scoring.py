"""Completeness and accuracy for one document, counted from handwriting words.

Handwriting is an OCR word whose text is not printed on the blank form
`assignment/phase1_data/283_raw.pdf`. Checkbox marks, the X printed beside חתימה, a label
with that X glued on such as חתימהx, and a digit token removed from the מהות
התאונה line are left out of both grades. The same word listed twice is one miss.

Accuracy is the share of handwriting words that were copied into a field and
read at 60% or above. A word under 60% that was copied into a field lowers
accuracy. A word at 60% or above that was left out of every field lowers
accuracy. That second group is writing the page saw and did not place.

Completeness counts a number or a letter only at 60% or above. It is the share
of those words that were copied into a field. A word under 60% is not counted,
whether or not it was copied. A word at 60% or above that was left out of every
field lowers completeness as well as accuracy. A readable page with no
handwriting scores 100% on both grades. A page with fewer than 8 words was not
read, so both grades are 0.

A phone whose first digit was replaced by 0, with review confidence above 80,
counts as the OCR word. The change is listed and left out of both grades.

Neither number is a comparison to a hand-labeled answer. The filled-field
count is reported beside completeness and is not a third grade.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from phase1.form_text import is_form_text
from phase1.grounding import LOW_CONFIDENCE, Assessment, _PRINTED_SIGNATURE_WORDS, _words_for, norm
from phase1.layout_types import LayoutDocument, OcrWord
from phase1.schema import get_path, leaf_paths, set_path

# A word at this confidence was read clearly enough to count. Below it, copying
# the word into a field lowers accuracy, and the word is left out of
# completeness. Leaving a word at this confidence out of every field lowers
# both grades.
HANDWRITING_CONFIDENCE = 0.60

CLEAR_IMAGE = {
    "en": "Completeness and accuracy can be improved by submitting a clearer image.",
    "he": "ניתן לשפר את השלמות ואת הדיוק על ידי העלאת תמונה חדה יותר.",
}
DIGITS = {
    "en": "Write the ID, dates, and phone numbers as dark, separate digits.",
    "he": "כתבו את מספר הזהות, התאריכים ומספרי הטלפון כספרות כהות ומופרדות.",
}
FRAMING = {
    "en": "Scan the page flat, with all four corners visible.",
    "he": "סרקו את הדף ישר, כך שכל ארבע הפינות נראות.",
}


def finalize(fields: dict, assessments: list[Assessment], readable: bool) -> tuple[dict, list[dict], list[Assessment]]:
    from copy import deepcopy

    published = deepcopy(fields)
    failures: list[dict] = []
    published_assessments: list[Assessment] = []
    if not readable:
        for path in leaf_paths():
            set_path(published, path, "")
            failure = {"field": path, "source": "ocr", "reason": "unreadable"}
            failures.append(failure)
            published_assessments.append(Assessment(path, "", 0.0, "ocr", "unreadable"))
        return published, failures, published_assessments

    for item in assessments:
        source = item.source
        reason = item.reason
        if item.value and item.confidence is not None and item.confidence < LOW_CONFIDENCE:
            source = "ocr"
            reason = "low_confidence"
        keep_printed = source == "validation"
        if source and not keep_printed:
            set_path(published, item.path, "")
        if source:
            failures.append({"field": item.path, "source": source, "reason": reason})
            published_assessments.append(
                Assessment(
                    item.path,
                    item.value if keep_printed else "",
                    item.confidence if keep_printed else 0.0,
                    source,
                    reason,
                )
            )
        else:
            published_assessments.append(item)
    return published, failures, published_assessments


@dataclass
class PageGrade:
    completeness: float
    accuracy: float
    filled_fields: int
    notes: list[dict] = field(default_factory=list)


def grade_handwriting(layout: LayoutDocument, fields: dict, phone_decisions: list | None = None) -> PageGrade:
    """Score the published JSON against handwriting on this page."""
    filled = _filled_count(fields)
    if not layout.readable:
        return PageGrade(0.0, 0.0, filled, [])
    words = _handwriting(layout)
    used = _used_words(fields, words, phone_decisions or [])
    return _grade(words, used, filled, phone_decisions or [])


def _filled_count(fields: dict) -> int:
    return sum(1 for path in leaf_paths() if get_path(fields, path) != "")


def _handwriting(layout: LayoutDocument) -> list[OcrWord]:
    pool = [word for word in layout.words if not word.synthetic] + list(layout.dropped_digits)
    counted = [word for word in pool if _counts_as_handwriting(word)]
    return _one_reading_each(counted)


def _one_reading_each(words: list[OcrWord]) -> list[OcrWord]:
    """One ink spot that the reader returned twice is one word."""
    kept: list[OcrWord] = []
    for word in words:
        twin = next((earlier for earlier in kept if _same_reading(word, earlier)), None)
        if twin is None:
            kept.append(word)
            continue
        if word.confidence > twin.confidence:
            kept[kept.index(twin)] = word
    return kept


def _same_reading(left: OcrWord, right: OcrWord) -> bool:
    if left.page != right.page or norm(left.text) != norm(right.text):
        return False
    if left.has_box and right.has_box:
        return _overlaps(left, right) or _close(left, right)
    if left.has_box or right.has_box:
        if (left.x or left.y) and (right.x or right.y):
            return _close(left, right)
        return True
    return abs(left.x - right.x) <= 0.45 and abs(left.y - right.y) <= 0.35


def _overlaps(left: OcrWord, right: OcrWord) -> bool:
    return min(left.x1, right.x1) > max(left.x0, right.x0) and min(left.y1, right.y1) > max(left.y0, right.y0)


def _close(left: OcrWord, right: OcrWord) -> bool:
    return abs(left.x - right.x) <= 0.45 and abs(left.y - right.y) <= 0.35


def _counts_as_handwriting(word: OcrWord) -> bool:
    text = word.text.strip()
    if not text or text in _PRINTED_SIGNATURE_WORDS:
        return False
    if not any(char.isalnum() for char in text):
        return False
    return not is_form_text(text)


def _used_words(fields: dict, words: list[OcrWord], phone_decisions: list) -> dict[int, str]:
    used: dict[int, str] = {}
    for path in leaf_paths():
        value = get_path(fields, path)
        if value in {"", "present"}:
            continue
        for word in _words_for(norm(value), words):
            used.setdefault(id(word), path)
    for decision in phone_decisions:
        if decision.get("action") != "replaced":
            continue
        original = str(decision.get("ocr_value") or "")
        field_name = str(decision.get("field") or "")
        for word in _words_for(norm(original), words):
            used[id(word)] = field_name
    return used


def _grade(words: list[OcrWord], used: dict[int, str], filled: int, phone_decisions: list) -> PageGrade:
    support = 0
    used_low = 0
    unused_clear = 0
    notes: list[dict] = []
    for decision in phone_decisions:
        if decision.get("action") != "replaced":
            continue
        original = str(decision.get("ocr_value") or "")
        notes.append(
            {
                "kind": "authorized",
                "field": str(decision.get("field") or ""),
                "from_digit": _first_digit(original),
                "to_digit": str(decision.get("digit") or ""),
            }
        )
    for word in words:
        text = word.text.strip()
        confidence = float(word.confidence)
        field_name = used.get(id(word))
        if field_name is not None and confidence >= HANDWRITING_CONFIDENCE:
            support += 1
            continue
        if field_name is not None:
            used_low += 1
            notes.append({"kind": "used_low", "text": text, "confidence": confidence, "field": field_name})
            continue
        if confidence >= HANDWRITING_CONFIDENCE:
            unused_clear += 1
            notes.append({"kind": "unused_clear", "text": text, "confidence": confidence, "field": ""})
    notes = _one_note_each(notes)
    used_low = sum(1 for note in notes if note["kind"] == "used_low")
    unused_clear = sum(1 for note in notes if note["kind"] == "unused_clear")
    denominator = support + used_low + unused_clear
    accuracy = 1.0 if denominator == 0 else support / denominator
    counted = support + unused_clear
    completeness = 1.0 if counted == 0 else support / counted
    notes.sort(key=lambda note: (_NOTE_ORDER.get(note["kind"], 9), note.get("field", ""), note.get("text", "")))
    return PageGrade(completeness, accuracy, filled, notes)


def _one_note_each(notes: list[dict]) -> list[dict]:
    """The same unused word is one line, even when the reader returned it twice."""
    kept: list[dict] = []
    index: dict[tuple, int] = {}
    for note in notes:
        if note["kind"] == "authorized":
            key = ("authorized", note.get("field", ""), note.get("from_digit", ""), note.get("to_digit", ""))
        else:
            key = (note["kind"], norm(note.get("text", "")), note.get("field", ""))
        prior = index.get(key)
        if prior is None:
            index[key] = len(kept)
            kept.append(note)
            continue
        if float(note.get("confidence") or 0) > float(kept[prior].get("confidence") or 0):
            kept[prior] = note
    return kept


_NOTE_ORDER = {"authorized": 0, "used_low": 1, "unused_clear": 2, "unused_low": 3}


def _first_digit(value: str) -> str:
    for char in value:
        if char.isdigit():
            return char
    return ""


def compare_to_expected(predicted: dict, expected: dict) -> dict:
    """Accuracy and precision of an extraction against an expected JSON.

    The expected JSON is the gold file written next to a generated form.
    Accuracy is the share of the 35 leaves that equal the expected value.
    An empty string matches an empty string. Precision is the share of
    non-empty predicted leaves that equal the expected value. Recall is
    the share of non-empty expected leaves that were predicted correctly.
    A day or month may match with or without a leading zero. A longer
    number, such as an ID or a phone, has to match character for character.
    """
    from phase1.schema import get_path

    mismatches = []
    matches = 0
    predicted_filled = 0
    predicted_correct = 0
    expected_filled = 0
    expected_found = 0
    paths = leaf_paths()
    for path in paths:
        got = get_path(predicted, path)
        wanted = get_path(expected, path)
        same = _same_value(got, wanted)
        if same:
            matches += 1
        else:
            mismatches.append({"field": path, "expected": wanted, "predicted": got})
        if got != "":
            predicted_filled += 1
            if same:
                predicted_correct += 1
        if wanted != "":
            expected_filled += 1
            if same:
                expected_found += 1
    total = len(paths) or 1
    return {
        "accuracy": matches / total,
        "precision": predicted_correct / predicted_filled if predicted_filled else 1.0,
        "recall": expected_found / expected_filled if expected_filled else 1.0,
        "matches": matches,
        "total": len(paths),
        "mismatches": mismatches,
    }


def _same_value(predicted: str, expected: str) -> bool:
    if predicted == expected:
        return True
    if predicted.casefold().strip() == expected.casefold().strip():
        return True
    if predicted.isdigit() and expected.isdigit() and len(predicted) <= 2 and len(expected) <= 2:
        return int(predicted) == int(expected)
    return False


def advice(
    language: str,
    completeness: float,
    accuracy: float,
    failures: list[dict],
    page_confidence: float | None = None,
) -> list[str]:
    low_page = page_confidence is not None and page_confidence < 0.75
    if completeness >= 0.90 and accuracy >= 0.90 and not low_page:
        return []
    language = language if language in CLEAR_IMAGE else "en"
    messages = [CLEAR_IMAGE[language]]
    sources = [item["source"] for item in failures]
    if sources.count("validation") > sources.count("ocr") and "validation" in sources:
        messages.append(DIGITS[language])
    elif "match" in sources and sources.count("match") >= sources.count("ocr"):
        messages.append(FRAMING[language])
    return messages
