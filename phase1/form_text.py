"""Words printed on the blank בל/283 form.

The blank PDF is the stencil. An OCR word is printed form text when its
characters are already on that PDF: the same token, a short run of tokens
that sit next to each other, or a longer string that appears in the page
text. Handwriting is everything else.
"""

from __future__ import annotations

from pathlib import Path

from phase1.grounding import norm

ROOT = Path(__file__).resolve().parents[1]
RAW_PDF = ROOT / "assignment" / "phase1_data" / "283_raw.pdf"
_PHRASE_TOKENS = 12

_cache: tuple[set[str], set[str], str] | None = None


# OCR often glues the printed X, a checkbox, or an underline onto the label.
# חתימה and the X beside it are separate on the blank PDF, and the reader
# returns them as one token such as חתימהx.
_END_MARKS = set("x×✕✖✗✘✓✔☑☒☐_—–-‾") | {"\uf0fb", "\uf071", "\uf0c3", ""}


def is_form_text(text: str) -> bool:
    token = norm(text)
    if not token:
        return True
    if _matches(token):
        return True
    peeled = _peel_marks(token)
    return bool(peeled) and peeled != token and _matches(peeled)


def _matches(token: str) -> bool:
    exact, phrases, blob = _blank_form()
    if token in exact or token in phrases:
        return True
    return len(token) >= 4 and token in blob


def _peel_marks(token: str) -> str:
    while token and token[0] in _END_MARKS:
        token = token[1:]
    while token and token[-1] in _END_MARKS:
        token = token[:-1]
    return token


def _blank_form() -> tuple[set[str], set[str], str]:
    global _cache
    if _cache is None:
        _cache = _load()
    return _cache


def _load() -> tuple[set[str], set[str], str]:
    import fitz

    tokens: list[str] = []
    pages: list[str] = []
    document = fitz.open(RAW_PDF)
    try:
        for page in document:
            pages.append(norm(page.get_text("text")))
            for word in page.get_text("words"):
                token = norm(str(word[4]))
                if token:
                    tokens.append(token)
    finally:
        document.close()
    phrases: set[str] = set()
    for start in range(len(tokens)):
        piece = ""
        for token in tokens[start : start + _PHRASE_TOKENS]:
            piece += token
            if len(piece) >= 2:
                phrases.add(piece)
    return set(tokens), phrases, "".join(pages)
