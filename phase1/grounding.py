"""Decide whether a JSON value is actually on the page, and whether OCR should be repeated."""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass

from checksum import israeli_id_checksum
from phase1.layout_types import LayoutDocument, OcrWord
from phase1.schema import DATE_GROUPS, DIGIT_FIELDS, get_path, leaf_paths

LOW_CONFIDENCE = 0.45
# Drop a digit token below this, wherever it sits. Real phones on these forms
# were read at 0.69 to 0.83. The נפילה misread 7719 was 0.80, inside that band,
# so a higher cutoff would remove the phones. A digit on the מהות התאונה line
# is removed at any confidence: those boxes hold one Hebrew letter each, and
# Document Intelligence reads the letter as a digit.
NUMBER_CONFIDENCE = 0.65
# Inches. A normal label is about 0.15 tall. A broken polygon must not reach
# the affidavit, which sits about two inches higher on בל/283.
_SECTION5_BAND = 0.45
# Four boxes. Laceration is 10 letters. The affidavit join is far longer.
SECTION5_MAX_LETTERS = 12
# The two box groups together span about 2 inches. A line wider than this is
# the affidavit, which runs across the page. 3.6 still covers both box groups
# when OCR boxes them a little loosely.
_SECTION5_MAX_SPAN = 3.6
# Inches on בל/283. The underline is left of the X printed beside חתימה.
_SIGNATURE_LINE = (0.85, 2.45, 8.80, 9.40)
_PRINTED_X = (2.45, 3.10, 8.70, 9.55)
_PRINTED_SIGNATURE_WORDS = {"חתימה", "X", "x", ""}


@dataclass
class Assessment:
    path: str
    value: str
    confidence: float | None
    source: str | None
    reason: str


def drop_low_confidence_numbers(layout: LayoutDocument) -> LayoutDocument:
    """Remove faint digit tokens, and any digit token on the section 5 box line.

    A digit under 0.65 is removed wherever it sits. A token at exactly 0.65
    stays, unless it is on the מהות התאונה line. A digit there is a Hebrew
    letter read as a number, including 7719 at 0.80, so confidence does not
    keep it. The word is removed from the word list and one matching token is
    removed from the transcription. Phones and the identity number are not on
    that line, so they stay.
    """
    band = _section5_band(layout.words)
    kept: list[OcrWord] = []
    dropped: list[str] = []
    layout.dropped_digits = []
    for word in layout.words:
        text = word.text.strip()
        on_boxes = band is not None and text.isdigit() and _on_section5_line(word, band)
        if text.isdigit() and (word.confidence < NUMBER_CONFIDENCE or on_boxes):
            dropped.append(text)
            # A digit on the מהות התאונה line is a Hebrew letter read as a number.
            # It stays out of the accuracy and completeness grades. A faint digit
            # anywhere else was read and then removed, so the grade can still see it.
            if not on_boxes:
                layout.dropped_digits.append(word)
            continue
        kept.append(word)
    markdown = layout.markdown or ""
    for text in sorted(dropped, key=len, reverse=True):
        markdown = re.sub(rf"(?<!\d){re.escape(text)}(?!\d)", "", markdown, count=1)
    layout.words = kept
    layout.markdown = markdown
    return layout


# The blank form draws ״ as a straight ". OCR often returns the Hebrew gershayim.
_QUOTE_MARKS = str.maketrans(
    {
        "\u05f4": '"',
        "\u05f3": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u00ab": '"',
        "\u00bb": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u2032": "'",
        "\u2033": '"',
    }
)


def norm(text: str) -> str:
    collapsed = re.sub(r"\s+", "", text.casefold()).translate(_QUOTE_MARKS)
    return collapsed.replace("\u200f", "").replace("\u200e", "")


def match_confidence(layout: LayoutDocument, snippet: str) -> float | None:
    target = norm(snippet)
    if not target:
        return None
    hits = _words_for(target, layout.words)
    if not hits:
        return None
    return min(word.confidence for word in hits)


def _words_for(target: str, words: list[OcrWord]) -> list[OcrWord]:
    exact = [word for word in words if norm(word.text) == target]
    if exact:
        return exact
    joined = _digit_run(target, words)
    if joined:
        return joined
    letters = _letter_run(target, words)
    if letters:
        return letters
    if len(target) <= 2:
        if target.isdigit():
            pattern = re.compile(rf"(?<!\d){re.escape(target)}(?!\d)")
            bounded = [word for word in words if pattern.search(norm(word.text))]
            sliced = [word for word in words if _date_part(target, word.text)]
            return bounded or sliced
        return []
    contained = [
        word
        for word in words
        if len(norm(word.text)) >= 2 and norm(word.text) in target
    ]
    holders = [word for word in words if target and target in norm(word.text)]
    return contained or holders


def _digit_run(target: str, words: list[OcrWord]) -> list[OcrWord]:
    """Join neighboring glyphs of one number, including one extra space or one barred digit.

    The run stays on one line. The gap may be a few character widths, which is an
    extra space inside the number. One single-digit glyph may be ignored: a writer
    bars one mistake and writes the correction in the same run, or just above it.
    A digit in another field is too far away, so it is not part of the run.
    """
    wanted = _wanted_digits(target)
    if not wanted:
        return []
    boxed = [word for word in words if word.has_box and word.text.strip()]
    for start in range(len(boxed)):
        if not _digits_of(boxed[start].text):
            continue
        run = [boxed[start]]
        chosen = {start}
        grew = True
        while grew:
            grew = False
            for index, word in enumerate(boxed):
                if index in chosen or not _can_extend(run, word, boxed, chosen):
                    continue
                if not _digits_of(word.text) and not _is_stroke(word.text):
                    continue
                if not _still_possible(wanted, _found_digits([*run, word])):
                    continue
                run.append(word)
                chosen.add(index)
                grew = True
                break
        kept = _keepers(run, wanted)
        if kept:
            return kept
    return []


def _wanted_digits(target: str) -> str:
    if target.isdigit():
        return target
    if re.fullmatch(r"\d{1,2}:\d{2}", target):
        return re.sub(r"\D", "", target)
    return ""


def _digits_of(text: str) -> str:
    return re.sub(r"\D", "", text)


def _is_stroke(text: str) -> bool:
    return text.strip() in {"-", "–", "—", "_", "|", "/", "\\"}


def _can_extend(run: list[OcrWord], word: OcrWord, boxed: list[OcrWord], chosen: set[int]) -> bool:
    for item in run:
        if not _close_enough(item, word):
            continue
        if not _glyph_between(item, word, boxed, chosen):
            return True
    return False


def _glyph_between(left: OcrWord, right: OcrWord, boxed: list[OcrWord], chosen: set[int]) -> bool:
    """A glyph sitting between the two boxes has to join the run before the gap is crossed."""
    lo = min(left.x1, right.x1)
    hi = max(left.x0, right.x0)
    if hi <= lo:
        return False
    for index, word in enumerate(boxed):
        if index in chosen or word is left or word is right:
            continue
        if word.page != left.page or not word.has_box:
            continue
        overlap = min(left.y1, word.y1) - max(left.y0, word.y0)
        height = max(left.y1 - left.y0, word.y1 - word.y0, 0.001)
        if overlap < 0.35 * height:
            continue
        center = (word.x0 + word.x1) / 2
        if lo < center < hi:
            return True
    return False


def _close_enough(left: OcrWord, right: OcrWord) -> bool:
    if left.page != right.page or not left.has_box or not right.has_box:
        return False
    height = max(left.y1 - left.y0, right.y1 - right.y0, 0.001)
    overlap = min(left.y1, right.y1) - max(left.y0, right.y0)
    same_line = overlap >= 0.35 * height
    above = False
    if not same_line:
        vertical = max(left.y0, right.y0) - min(left.y1, right.y1)
        horizontal = min(left.x1, right.x1) - max(left.x0, right.x0)
        above = 0 <= vertical <= height and horizontal > 0
    if not same_line and not above:
        return False
    gap = _horizontal_gap(left, right)
    limit = 2.5 * height if same_line else height
    return gap <= limit


def _horizontal_gap(left: OcrWord, right: OcrWord) -> float:
    if min(left.x1, right.x1) > max(left.x0, right.x0):
        return 0.0
    return min(abs(right.x0 - left.x1), abs(left.x0 - right.x1))


def _still_possible(wanted: str, found: str) -> bool:
    if len(found) > len(wanted) + 1:
        return False
    if found == wanted or wanted.startswith(found):
        return True
    for index in range(len(found)):
        trimmed = found[:index] + found[index + 1 :]
        if trimmed == wanted or wanted.startswith(trimmed):
            return True
    return False


def _found_digits(run: list[OcrWord]) -> str:
    ordered = sorted(run, key=lambda word: (word.page, word.x0, word.y0))
    return "".join(_digits_of(word.text) for word in ordered)


def _keepers(run: list[OcrWord], wanted: str) -> list[OcrWord]:
    found = _found_digits(run)
    digits = [word for word in run if _digits_of(word.text)]
    if found == wanted:
        return digits
    if len(found) != len(wanted) + 1:
        return []
    for index, word in enumerate(digits):
        if len(_digits_of(word.text)) != 1:
            continue
        rest = "".join(_digits_of(item.text) for item in digits if item is not word)
        if rest == wanted:
            return [item for item in digits if item is not word]
    return []


def _letter_run(target: str, words: list[OcrWord]) -> list[OcrWord]:
    """Join letter glyphs in neighboring boxes when they spell the value.

    Hebrew is read from the right. A glyph between two letters belongs to the
    run, so letters from another field are not pulled across it.
    """
    wanted = _wanted_letters(target)
    if not wanted:
        return []
    rtl = any("\u0590" <= char <= "\u05FF" for char in wanted)
    boxed = [word for word in words if word.has_box and word.text.strip()]
    letters = [word for word in boxed if _short_letters(word.text)]
    for start in range(len(letters)):
        run = [letters[start]]
        chosen = {id(letters[start])}
        grew = True
        while grew:
            grew = False
            for word in letters:
                if id(word) in chosen or not _can_extend(run, word, boxed, {index for index, item in enumerate(boxed) if id(item) in chosen}):
                    continue
                run.append(word)
                chosen.add(id(word))
                grew = True
                break
        if _spell(run, rtl).casefold() == wanted.casefold():
            return run
    return []


def _wanted_letters(target: str) -> str:
    compact = re.sub(r"\s+", "", target)
    if len(compact) < 2 or any(char.isdigit() for char in compact):
        return ""
    if not all(char.isalpha() for char in compact):
        return ""
    return compact


def _short_letters(text: str) -> bool:
    stripped = text.strip()
    return 1 <= len(stripped) <= 3 and stripped.isalpha()


def collapse_spaced_letters(text: str) -> str:
    """Join letters OCR separated with spaces inside one box row. A real sentence is unchanged."""
    tokens = text.split()
    if len(tokens) >= 2 and all(token.isalpha() and 1 <= len(token) <= 3 for token in tokens):
        return "".join(tokens)
    return text


def _spell(run: list[OcrWord], rtl: bool) -> str:
    ordered = sorted(run, key=lambda word: (word.page, -word.x0 if rtl else word.x0, word.y0))
    return re.sub(r"\s+", "", "".join(word.text for word in ordered))


_SECTION5_LABELS = {"מהות", "התאונה", "אבחנות", "רפואיות"}


def reject_box_value(text: str) -> bool:
    """True when a section-5 value is a digit misread or longer than the boxes."""
    compact = re.sub(r"\s+", "", collapse_spaced_letters(text.strip()))
    if not compact:
        return False
    return compact.isdigit() or len(compact) > SECTION5_MAX_LETTERS


def medical_box_words(layout: LayoutDocument) -> tuple[str, str] | None:
    """Read one short word from each of the מהות התאונה boxes.

    The right-hand word is the nature and the left-hand word is the diagnosis.
    Returns None when that label is not on the page. A digit on this line is a
    Hebrew letter the OCR could not read: it is not a value, and it splits a
    run. A line wide enough to be the printed affidavit is left out, and so is
    a run longer than the boxes. The next printed line, such as the footer, is
    a different height and is left out.
    """
    boxed = [word for word in layout.words if word.has_box and word.text.strip()]
    band = _section5_band(boxed)
    if band is None:
        return None
    _line_center, height = band
    tokens = []
    for word in boxed:
        if _is_section5_label(word.text) or not _on_section5_line(word, band):
            continue
        if word.text.strip().isdigit() or _box_token(word.text):
            tokens.append(word)
    if not tokens or _spans_the_page(tokens):
        return "", ""
    runs = [run for run in _split_box_runs(tokens, height * 1.3) if _short_box_run(run)]
    if not runs:
        return "", ""
    width = float(layout.pages[0].get("width") or 0) if layout.pages else 0.0
    nature = ""
    diagnosis = ""
    if width:
        for run in runs:
            center = sum((word.x0 + word.x1) / 2 for word in run) / len(run)
            spelled = _spell(run, _run_is_hebrew(run))
            if center >= width * 0.5:
                nature = spelled
            else:
                diagnosis = spelled
        return nature, diagnosis
    runs.sort(key=lambda run: min(word.x0 for word in run))
    if len(runs) == 1:
        return "", ""
    return _spell(runs[-1], _run_is_hebrew(runs[-1])), _spell(runs[0], _run_is_hebrew(runs[0]))


def _section5_band(words: list[OcrWord]) -> tuple[float, float] | None:
    labels = [word for word in words if word.has_box and _is_section5_label(word.text)]
    if not labels:
        return None
    line_center = sum((word.y0 + word.y1) / 2 for word in labels) / len(labels)
    glyph = min(max(word.y1 - word.y0 for word in labels), _SECTION5_BAND)
    return line_center, max(glyph, 0.05)


def _on_section5_line(word: OcrWord, band: tuple[float, float]) -> bool:
    if not word.has_box:
        return False
    center = (word.y0 + word.y1) / 2
    return abs(center - band[0]) <= band[1]


def _spans_the_page(tokens: list[OcrWord]) -> bool:
    letters = [word for word in tokens if _box_token(word.text)]
    if len(letters) < 2:
        return False
    return max(word.x1 for word in letters) - min(word.x0 for word in letters) > _SECTION5_MAX_SPAN


def _split_box_runs(tokens: list[OcrWord], limit: float) -> list[list[OcrWord]]:
    """Split the box line. A digit is a wall, not part of the word."""
    ordered = sorted(tokens, key=lambda word: (word.page, word.x0))
    runs: list[list[OcrWord]] = []
    current: list[OcrWord] = []
    for word in ordered:
        if word.text.strip().isdigit() or not _box_token(word.text):
            if current:
                runs.append(current)
                current = []
            continue
        if current and _horizontal_gap(current[-1], word) > limit:
            runs.append(current)
            current = []
        current.append(word)
    if current:
        runs.append(current)
    return runs


def _short_box_run(run: list[OcrWord]) -> bool:
    spelled = _spell(run, _run_is_hebrew(run))
    if not spelled.isalpha() or not 2 <= len(spelled) <= SECTION5_MAX_LETTERS:
        return False
    width = max(word.x1 for word in run) - min(word.x0 for word in run)
    return width <= 2.0


def _is_section5_label(text: str) -> bool:
    token = text.strip(" :()")
    return token in _SECTION5_LABELS or "מהות" in token


def _box_token(text: str) -> bool:
    collapsed = collapse_spaced_letters(text.strip())
    return collapsed.isalpha() and 1 <= len(collapsed) <= SECTION5_MAX_LETTERS


def _run_is_hebrew(run: list[OcrWord]) -> bool:
    return any("\u0590" <= char <= "\u05FF" for word in run for char in word.text)


def _split_line(line: list[OcrWord], boxed: list[OcrWord]) -> list[list[OcrWord]]:
    ordered = sorted(line, key=lambda word: (word.page, word.x0))
    runs: list[list[OcrWord]] = [[ordered[0]]]
    for word in ordered[1:]:
        previous = runs[-1][-1]
        chosen = {index for index, item in enumerate(boxed) if any(item is kept for kept in runs[-1])}
        if _close_enough(previous, word) and not _glyph_between(previous, word, boxed, chosen):
            runs[-1].append(word)
        else:
            runs.append([word])
    return runs


def _date_part(target: str, text: str) -> bool:
    """A day or month printed inside 12082005 or 12.08.2005 is on the page."""
    compact = re.sub(r"\D", "", text)
    if len(compact) == 8 and target in {compact[0:2], compact[2:4]}:
        return True
    dotted = re.fullmatch(r"(\d{2})[./](\d{2})[./](\d{4})", text.strip())
    return bool(dotted and target in {dotted.group(1), dotted.group(2)})


def signature_from_layout(layout: LayoutDocument) -> str | None:
    """present when the underline has ink. None when the page has no boxes to judge.

    The X printed beside חתימה is part of the blank form. A scribble or a name
    on the underline is a signature. A checkbox elsewhere is not.
    """
    boxed = [word for word in layout.words if word.has_box]
    placed = [mark for mark in layout.selection_marks if mark.x or mark.y]
    if not boxed and not placed:
        return None
    if _ink_on_signature_line(boxed, layout.selection_marks):
        return "present"
    return ""


def _ink_on_signature_line(words: list[OcrWord], marks: list) -> bool:
    for word in words:
        if word.text.strip() in _PRINTED_SIGNATURE_WORDS:
            continue
        if _inside(_SIGNATURE_LINE, word.x, word.y):
            return True
    for mark in marks:
        if mark.state != "selected" or not (mark.x or mark.y):
            continue
        if _inside(_SIGNATURE_LINE, mark.x, mark.y) and not _inside(_PRINTED_X, mark.x, mark.y):
            return True
    return False


def _inside(box: tuple[float, float, float, float], x: float, y: float) -> bool:
    return box[0] <= x <= box[1] and box[2] <= y <= box[3]


def assess(fields: dict, evidence: dict, layout: LayoutDocument) -> list[Assessment]:
    assessments: list[Assessment] = []
    for path in leaf_paths():
        value = get_path(fields, path)
        if value == "":
            assessments.append(Assessment(path, "", None, None, "empty"))
            continue
        if path == "signature":
            assessments.append(_assess_signature(value, layout))
            continue
        snippet = str(evidence.get(path, "") or value)
        confidence = match_confidence(layout, snippet)
        if confidence is None:
            if path in DIGIT_FIELDS:
                assessments.append(Assessment(path, value, None, "validation", "not_in_ocr"))
            else:
                assessments.append(Assessment(path, value, None, "match", "value_not_in_ocr"))
            continue
        reason = _validation_reason(path, fields)
        source = "validation" if reason else None
        assessments.append(Assessment(path, value, confidence, source, reason or "ok"))
    return assessments


def _assess_signature(value: str, layout: LayoutDocument) -> Assessment:
    if value != "present":
        return Assessment("signature", value, None, "match", "value_not_in_ocr")
    judged = signature_from_layout(layout)
    if judged == "present":
        return Assessment("signature", value, 0.9, None, "ok")
    # No geometry, or geometry that shows an empty line. A selected box
    # somewhere else on the page is not a signature.
    return Assessment("signature", value, None, "match", "no_handwriting_on_the_line")


def _validation_reason(path: str, fields: dict) -> str | None:
    value = get_path(fields, path)
    if path == "idNumber":
        return _id_reason(value)
    if path in {"mobilePhone", "landlinePhone"}:
        return _phone_reason(value)
    if path == "address.postalCode":
        digits = re.sub(r"\D", "", value)
        if not 5 <= len(digits) <= 7:
            return "postal_shape"
        return None
    if path == "timeOfInjury":
        if not re.fullmatch(r"\d{1,2}:\d{2}", value):
            return "time_shape"
        return None
    for group in DATE_GROUPS:
        if path.startswith(group + "."):
            return _date_reason(fields, group)
    return None


def _phone_reason(value: str) -> str | None:
    digits = re.sub(r"\D", "", value)
    if not digits:
        return None
    if not 9 <= len(digits) <= 10:
        return "phone_shape"
    if not digits.startswith("0"):
        return "phone_prefix"
    return None


def _id_reason(value: str) -> str | None:
    digits = re.sub(r"\D", "", value)
    if len(digits) == 10:
        return "id_ten_digits"
    if len(digits) != 9:
        return "id_length"
    if not israeli_id_checksum(digits):
        return "id_checksum"
    return None


def _date_reason(fields: dict, group: str) -> str | None:
    parts = [get_path(fields, f"{group}.{name}") for name in ("day", "month", "year")]
    if any(part == "" for part in parts):
        return "incomplete_date"
    try:
        year, month, day = (int(parts[2]), int(parts[1]), int(parts[0]))
        calendar.monthrange(year, month)
        if not 1900 <= year <= 2100:
            return "impossible_date"
        import datetime

        datetime.date(year, month, day)
    except (ValueError, OverflowError):
        return "impossible_date"
    return None

