"""Fill values the transcription already shows when the model left them blank or followed the wrong checkbox.

The assignment JSON uses an empty string only when a field is not on the page.
Document Intelligence's ☒ and ☐ marks are the checkbox reading. The nearby-word
list is a distance hint and, on this form, often names the neighboring option.
"""

from __future__ import annotations

import datetime
import re

from phase1.form_text import is_form_text
from phase1.grounding import (
    collapse_spaced_letters,
    medical_box_words,
    reject_box_value,
    signature_from_layout,
)
from phase1.layout_types import LayoutDocument
from phase1.schema import get_path, set_path

_DATE_LABELS = (
    ("formReceiptDateAtClinic", "תאריך קבלת הטופס בקופה"),
    ("formFillingDate", "תאריך מילוי הטופס"),
    ("dateOfInjury", "תאריך הפגיעה"),
)
_DATE_STOPS = {
    "formReceiptDateAtClinic": ("תאריך מילוי הטופס",),
    "formFillingDate": ("תאריך הפגיעה",),
    "dateOfInjury": ("שעת הפגיעה", "מקום התאונה", "פרטי התובע", "סוג העבודה"),
}
_ACCIDENT_OPTIONS = (
    "תאונה בדרך ללא רכב",
    "ת. דרכים בדרך לעבודה/מהעבודה",
    "ת. דרכים בעבודה",
    "במפעל",
    "אחר",
)
_FUNDS = ("מאוחדת", "לאומית", "מכבי", "כללית")
# The checkbox on the right of this line means "is a fund member". It is not one of the four funds.
_MEMBER_LINE = "הנפגע חבר בקופת חולים"
_GENDERS = ("זכר", "נקבה")
_MARKS = {"☐", "☒", "☑"}


def reconcile_fields(fields: dict, layout: LayoutDocument) -> dict:
    text = _page_one(layout.markdown or "")
    if not text.strip():
        return fields
    _fill_dates(fields, text)
    _fill_labeled_digits(fields, text, "ת.ז.", "idNumber", 9, 10, ("מין", "טלפון קווי"))
    _apply_phones(fields, text)
    _set_checked(fields, text, "gender", _GENDERS, layout)
    _fill_accident_location(fields, layout)
    _set_checked(
        fields,
        text,
        "medicalInstitutionFields.healthFundMember",
        (*_FUNDS, _MEMBER_LINE),
        layout,
        empty_values=(_MEMBER_LINE,),
    )
    nature = get_path(fields, "medicalInstitutionFields.natureOfAccident")
    if nature in _ACCIDENT_OPTIONS or nature in _FUNDS:
        set_path(fields, "medicalInstitutionFields.natureOfAccident", "")
    _fill_medical_boxes(fields, layout)
    _fill_description(fields, text)
    judged = signature_from_layout(layout)
    if judged is not None:
        set_path(fields, "signature", judged)
    return fields


def _page_one(markdown: str) -> str:
    for marker in ("<!-- PageBreak -->", "עמוד 2 מתוך 2"):
        if marker in markdown:
            markdown = markdown.split(marker)[0]
    return markdown


def _fill_dates(fields: dict, text: str) -> None:
    tokens = _date_tokens(text)
    used: set[int] = set()
    for path, label in _DATE_LABELS:
        at = text.find(label)
        if at < 0:
            continue
        end = len(text)
        for stop in _DATE_STOPS[path]:
            pos = text.find(stop, at + len(label))
            if 0 <= pos < end:
                end = pos
        chosen = _first_after(tokens, at + len(label), used, end)
        if chosen is None:
            continue
        used.add(chosen.start)
        if _date_empty(fields, path):
            _write_date(fields, path, chosen)
    if _date_empty(fields, "dateOfBirth"):
        label_at = text.find("תאריך לידה")
        remaining = [
            token
            for token in tokens
            if token.start not in used and "שנה" in text[token.start : token.start + 40]
        ]
        if label_at >= 0 and remaining:
            remaining.sort(key=lambda token: abs(token.start - label_at))
            _write_date(fields, "dateOfBirth", remaining[0])


def _apply_phones(fields: dict, text: str) -> None:
    """A printed 0 in an empty box is not a phone. The mobile number must not fill the landline."""
    land = _phone_in_span(text, "טלפון קווי", ("טלפון נייד",))
    mobile = _phone_in_span(text, "טלפון נייד", ("סוג העבודה", "פרטי התאונה", "אני מבקש", "מקום התאונה"))
    if land is not None:
        set_path(fields, "landlinePhone", land)
    if mobile is not None:
        set_path(fields, "mobilePhone", mobile)
    if land == "" and get_path(fields, "landlinePhone") == get_path(fields, "mobilePhone"):
        set_path(fields, "landlinePhone", "")


def _phone_in_span(text: str, label: str, stops: tuple[str, ...]) -> str | None:
    window = _span(text, label, stops)
    if window is None:
        return None
    compact = re.sub(r"(?<=\d)\s+(?=\d)", "", window)
    match = re.search(r"(?<!\d)(\d{9,10})(?!\d)", compact)
    return match.group(1) if match else ""


def _span(text: str, label: str, stops: tuple[str, ...]) -> str | None:
    at = text.find(label)
    if at < 0:
        return None
    start = at + len(label)
    end = len(text)
    for stop in stops:
        pos = text.find(stop, start)
        if 0 <= pos < end:
            end = pos
    return text[start:end]


def _fill_labeled_digits(
    fields: dict, text: str, label: str, path: str, low: int, high: int, stops: tuple[str, ...]
) -> None:
    window = _span(text, label, stops)
    if window is None:
        return
    compact = re.sub(r"(?<=\d)\s+(?=\d)", "", window)
    match = re.search(rf"(?<!\d)(\d{{{low},{high}}})(?!\d)", compact)
    if not match:
        return
    found = match.group(1)
    current = re.sub(r"\D", "", get_path(fields, path))
    if len(found) > len(current):
        set_path(fields, path, found)


def _fill_accident_location(fields: dict, layout: LayoutDocument) -> None:
    """The place is the handwriting in the כאשר עבדתי ב blank, above the checkboxes."""
    place = _place_on_worked_at_line(layout) or _place_from_job(fields, layout)
    current = get_path(fields, "accidentLocation")
    if place:
        set_path(fields, "accidentLocation", place)
    elif current in _ACCIDENT_OPTIONS:
        set_path(fields, "accidentLocation", "")


def _place_on_worked_at_line(layout: LayoutDocument) -> str:
    anchor = _worked_at_anchor(layout.words)
    if anchor is None:
        return ""
    mid = _mid_y(anchor)
    chosen = []
    for word in layout.words:
        if not word.has_box or word.page != anchor.page:
            continue
        if abs(_mid_y(word) - mid) > _ROW_BAND:
            continue
        if word.x1 > anchor.x0 + 0.05:
            continue
        token = word.text.strip()
        if not token or is_form_text(token) or token in _ACCIDENT_OPTIONS or _is_time_or_date(token):
            continue
        chosen.append(word)
    if not chosen:
        return ""
    chosen.sort(key=lambda word: -word.x0)
    return " ".join(word.text.strip() for word in chosen)


def _worked_at_anchor(words: list):
    worked = [word for word in words if word.has_box and word.text.strip(".:") == "עבדתי"]
    if worked:
        return worked[0]
    when = [word for word in words if word.has_box and word.text.strip(".:") == "כאשר"]
    return when[0] if when else None


def _place_from_job(fields: dict, layout: LayoutDocument) -> str:
    job = str(get_path(fields, "jobType") or "").strip()
    if not job or job in _ACCIDENT_OPTIONS or is_form_text(job):
        return ""
    compact_job = re.sub(r"\s+", "", job)
    page = layout.markdown or ""
    if job in page or compact_job in re.sub(r"\s+", "", page):
        return job
    heard = " ".join(word.text for word in layout.words)
    if job in heard or compact_job in re.sub(r"\s+", "", heard):
        return job
    return ""


def _is_time_or_date(text: str) -> bool:
    token = text.strip()
    if re.fullmatch(r"\d{1,2}:\d{2}", token):
        return True
    if re.fullmatch(r"\d{1,2}[./]\d{1,2}[./]\d{2,4}", token):
        return True
    return bool(re.fullmatch(r"\d{6,8}", token))


# Inches. Words of one option sit close together. The next option is past its box.
_PHRASE_GAP = 0.22
_ROW_BAND = 0.18
_MARK_BAND = 0.20
_OWNER_GAP = 0.45


def _set_checked(
    fields: dict,
    text: str,
    path: str,
    options: tuple[str, ...],
    layout: LayoutDocument,
    empty_values: tuple[str, ...] = (),
) -> None:
    placed = _checked_by_position(layout, options)
    if placed in empty_values:
        set_path(fields, path, "")
        return
    if placed is not None:
        set_path(fields, path, placed)
        return
    selected = _selected(text, options)
    if len(selected) == 1:
        set_path(fields, path, selected[0])
    elif len(selected) > 1:
        set_path(fields, path, "")


_DESCRIPTION_LABELS = ("תיאור התאונה", "תאור התאונה", "נסיבות הפגיעה")
_DESCRIPTION_STOPS = ("האיבר שנפגע", "אני החתום", "חתימה")


def _fill_description(fields: dict, text: str) -> None:
    """Copy the sentence under תאור התאונה when the model left the field empty."""
    if get_path(fields, "accidentDescription"):
        return
    window = None
    for label in _DESCRIPTION_LABELS:
        window = _span(text, label, _DESCRIPTION_STOPS)
        if window:
            break
    if not window:
        return
    sentence = _description_sentence(window)
    if sentence:
        set_path(fields, "accidentDescription", sentence)


def _description_sentence(window: str) -> str:
    lines = []
    for raw in window.splitlines():
        line = raw.strip().strip("_").strip()
        if not line or set(line) <= set("_-–— .:/" ):
            continue
        if any(label in line for label in _DESCRIPTION_LABELS):
            continue
        letters = [char for char in line if char.isalpha()]
        if len(letters) < 4:
            continue
        lines.append(line)
    sentence = " ".join(lines).strip()
    if not sentence or len(sentence) > 400:
        return ""
    return sentence


def _fill_medical_boxes(fields: dict, layout: LayoutDocument) -> None:
    for path in ("medicalInstitutionFields.natureOfAccident", "medicalInstitutionFields.medicalDiagnoses"):
        current = get_path(fields, path)
        if reject_box_value(current):
            set_path(fields, path, "")
            continue
        collapsed = collapse_spaced_letters(current)
        if collapsed != current:
            set_path(fields, path, collapsed)
    read = medical_box_words(layout)
    if read is None:
        nature, diagnosis = _doctor_words_from_text(layout.markdown or "")
        if nature and not get_path(fields, "medicalInstitutionFields.natureOfAccident"):
            set_path(fields, "medicalInstitutionFields.natureOfAccident", nature)
        if diagnosis and not get_path(fields, "medicalInstitutionFields.medicalDiagnoses"):
            set_path(fields, "medicalInstitutionFields.medicalDiagnoses", diagnosis)
        return
    nature, diagnosis = read
    set_path(fields, "medicalInstitutionFields.natureOfAccident", nature)
    set_path(fields, "medicalInstitutionFields.medicalDiagnoses", diagnosis)


def _doctor_words_from_text(text: str) -> tuple[str, str]:
    """Join spaced letters under the section 5 label when the boxes were not separate words."""
    at = text.find("מהות התאונה")
    if at < 0:
        return "", ""
    start = at + len("מהות התאונה")
    end = len(text)
    for stop in ("תאריך מילוי הטופס", "תאריך קבלת הטופס בקופה"):
        pos = text.find(stop, start)
        if 0 <= pos < end:
            end = pos
    window = text[start:end]
    window = re.sub(r"^\s*\(אבחנות רפואיות\)\s*:?", "", window)
    found = []
    for part in re.split(r"\n+|\s{2,}", window):
        part = part.strip(" :()")
        collapsed = collapse_spaced_letters(part)
        if collapsed != part and collapsed.isalpha():
            found.append(collapsed)
    if len(found) >= 2:
        return found[0], found[1]
    return "", ""


class _Token:
    def __init__(self, start: int, day: str, month: str, year: str):
        self.start = start
        self.day = day
        self.month = month
        self.year = year


def _date_tokens(text: str) -> list[_Token]:
    tokens = []
    for match in re.finditer(r"(?<!\d)(\d{2})[./](\d{2})[./](\d{4})(?!\d)", text):
        token = _verified(match.start(), match.group(1), match.group(2), match.group(3))
        if token:
            tokens.append(token)
    for match in re.finditer(r"(?<!\d)(\d{8})(?!\d)", text):
        raw = match.group(1)
        token = _verified(match.start(), raw[0:2], raw[2:4], raw[4:8])
        if token:
            tokens.append(token)
    tokens.sort(key=lambda token: token.start)
    return tokens


def _verified(start: int, day: str, month: str, year: str) -> _Token | None:
    try:
        datetime.date(int(year), int(month), int(day))
    except ValueError:
        return None
    if not 1900 <= int(year) <= 2100:
        return None
    return _Token(start, day, month, year)


def _first_after(tokens: list[_Token], origin: int, used: set[int], end: int) -> _Token | None:
    for token in tokens:
        if token.start in used:
            continue
        if origin <= token.start < end and token.start - origin <= 80:
            return token
    return None


def _date_empty(fields: dict, path: str) -> bool:
    return all(get_path(fields, f"{path}.{part}") == "" for part in ("day", "month", "year"))


def _write_date(fields: dict, path: str, token: _Token) -> None:
    set_path(fields, f"{path}.day", token.day)
    set_path(fields, f"{path}.month", token.month)
    set_path(fields, f"{path}.year", token.year)


def _checked_by_position(layout: LayoutDocument, options: tuple[str, ...]) -> str | None:
    """The label to the left of each selected box on that label's row.

    Returns None when the words or the marks have no position, or when a
    selected box on the row has no label beside it. The transcription order
    is used in those cases. No selected box on a row we can see is "".
    Two different labels are also "".
    """
    labels = _option_labels(layout.words, options)
    placed = [mark for mark in layout.selection_marks if mark.x or mark.y]
    if not labels or not placed:
        return None
    chosen: list[str] = []
    saw_row = False
    for mark in placed:
        row = [label for label in labels if abs(label["y"] - mark.y) <= _MARK_BAND]
        if not row:
            continue
        saw_row = True
        if mark.state != "selected":
            continue
        name = _owner_label(mark, row)
        if not name:
            return None
        if name not in chosen:
            chosen.append(name)
    if not saw_row:
        return None
    if len(chosen) == 1:
        return chosen[0]
    return ""


def _option_labels(words: list, options: tuple[str, ...]) -> list[dict]:
    pieces = [word for word in words if word.has_box and _option_piece(word.text, options)]
    if not pieces:
        return []
    pieces.sort(key=lambda word: (word.page, _mid_y(word), word.x0))
    rows: list[list] = [[pieces[0]]]
    for word in pieces[1:]:
        row = rows[-1]
        same_row = word.page == row[0].page and abs(_mid_y(word) - _mid_y(row[0])) <= _ROW_BAND
        if same_row:
            row.append(word)
        else:
            rows.append([word])
    known = {_compact(option): option for option in options}
    found = []
    for row in rows:
        row.sort(key=lambda word: word.x0)
        runs: list[list] = [[row[0]]]
        for word in row[1:]:
            previous = runs[-1][-1]
            gap = word.x0 - previous.x1
            if -0.02 <= gap <= _PHRASE_GAP:
                runs[-1].append(word)
            else:
                runs.append([word])
        for run in runs:
            ordered = sorted(run, key=lambda word: -word.x0)
            name = known.get(_compact("".join(word.text for word in ordered)))
            if not name:
                continue
            found.append(
                {
                    "name": name,
                    "x1": max(word.x1 for word in run),
                    "y": sum(_mid_y(word) for word in run) / len(run),
                }
            )
    return found


def _option_piece(text: str, options: tuple[str, ...]) -> bool:
    token = text.strip().strip(".:/")
    if not token:
        return False
    return any(token in option for option in options)


def _owner_label(mark, labels: list[dict]) -> str | None:
    best = None
    best_gap = _OWNER_GAP
    for label in labels:
        if abs(label["y"] - mark.y) > _MARK_BAND:
            continue
        gap = mark.x - label["x1"]
        if -0.05 <= gap < best_gap:
            best_gap = gap
            best = label["name"]
    return best


def _mid_y(word) -> float:
    return (word.y0 + word.y1) / 2


def _compact(text: str) -> str:
    return re.sub(r"[\s./]+", "", text)


def _selected(text: str, options: tuple[str, ...]) -> list[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("<!--")]
    known = set(options)
    found: list[str] = []
    for index, line in enumerate(lines):
        if line not in _MARKS and "☒" not in line and "☑" not in line and "☐" not in line:
            continue
        if "☒" not in line and "☑" not in line:
            continue
        previous = _neighbor(lines, index, -1, known)
        following = _neighbor(lines, index, 1, known)
        label = following or previous
        if label and label not in found:
            found.append(label)
    return found


def _neighbor(lines: list[str], index: int, step: int, known: set[str]) -> str | None:
    cursor = index + step
    if cursor < 0 or cursor >= len(lines):
        return None
    line = lines[cursor]
    if line in _MARKS or "☒" in line or "☐" in line:
        return None
    return line if line in known else None
