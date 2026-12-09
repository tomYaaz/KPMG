"""Profile checks. The model asks the questions. These rules accept or reject the values."""

from __future__ import annotations

import re

from checksum import israeli_id_checksum

FIELDS = (
    "firstName",
    "lastName",
    "idNumber",
    "gender",
    "age",
    "hmo",
    "cardNumber",
    "tier",
)

PAIRS = {
    "hmo": (("מכבי", "Maccabi"), ("מאוחדת", "Meuhedet"), ("כללית", "Clalit")),
    "tier": (("זהב", "gold"), ("כסף", "silver"), ("ארד", "bronze")),
    "gender": (("זכר", "male"), ("נקבה", "female"), ("אחר", "other")),
}


def _aliases(pairs: tuple[tuple[str, str], ...], extras: tuple[tuple[str, str], ...] = ()) -> dict[str, str]:
    aliases = {}
    for hebrew, english in pairs:
        aliases[hebrew] = hebrew
        aliases[english.casefold()] = hebrew
    for alias, hebrew in extras:
        aliases[alias] = hebrew
        aliases[alias.casefold()] = hebrew
    return aliases


FUND_ALIASES = _aliases(PAIRS["hmo"])
TIER_ALIASES = _aliases(PAIRS["tier"])
GENDER_ALIASES = _aliases(
    PAIRS["gender"],
    (("man", "זכר"), ("woman", "נקבה"), ("אישה", "נקבה"), ("אשה", "נקבה"), ("גבר", "זכר"), ("איש", "זכר")),
)


def read_gender(text: str) -> str:
    """The gender named in the text. An unrelated sentence does not match."""
    if not text:
        return ""
    for alias, hebrew in sorted(GENDER_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
        if re.search(rf"(?<![A-Za-z\u0590-\u05FF]){re.escape(alias)}(?![A-Za-z\u0590-\u05FF])", text, flags=re.IGNORECASE):
            return hebrew
    return ""


def exact_gender(text: str) -> str:
    """The whole reply is one accepted gender, ignoring surrounding punctuation."""
    token = re.sub(r"[^0-9A-Za-z\u0590-\u05FF]+", "", text or "")
    if not token:
        return ""
    for alias, hebrew in GENDER_ALIASES.items():
        if token.casefold() == alias.casefold():
            return hebrew
    return ""


def read_fund(text: str) -> str:
    """The health fund named in the text. Anything else, including לאומית, is not a match."""
    if not text:
        return ""
    for alias, hebrew in sorted(FUND_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
        if re.search(
            rf"(?<![A-Za-z\u0590-\u05FF])(?:[בהלמו])?{re.escape(alias)}(?![A-Za-z\u0590-\u05FF])",
            text,
            flags=re.IGNORECASE,
        ):
            return hebrew
    return ""


def read_age(text: str) -> tuple[str, str]:
    """Return the age and an error of '' or 'range'. A decimal or a number outside 0–120 is a range error."""
    if re.search(r"\d+\.\d+", text or ""):
        return "", "range"
    numbers = [int(item) for item in re.findall(r"(?<!\d)(\d{1,3})(?!\d)", text or "")]
    if len(numbers) != 1:
        return "", "range"
    age = numbers[0]
    if 0 <= age <= 120:
        return str(age), ""
    return "", "range"


def read_id(text: str) -> tuple[str, str]:
    """Return the 9-digit identity number and an error of '', 'length', or 'checksum'."""
    chunks = re.findall(r"\d+", text or "")
    if not chunks:
        return "", "length"
    nines = [chunk for chunk in chunks if len(chunk) == 9]
    if not nines and len("".join(chunks)) == 9:
        nines = ["".join(chunks)]
    if not nines:
        return "", "length"
    digits = nines[-1]
    if not israeli_id_ok(digits):
        return "", "checksum"
    return digits, ""


def digits_only(value) -> str:
    return re.sub(r"\D", "", "" if value is None else str(value))


def israeli_id_ok(digits: str) -> bool:
    """Nine digits, then the shared Israeli checksum. A 10-digit value stays a phase 1 rule."""
    if len(digits) != 9 or not digits.isdigit():
        return False
    return israeli_id_checksum(digits)


def empty_profile() -> dict:
    return {field: "" for field in FIELDS}


def merge_profile(base: dict | None, incoming: dict | None) -> dict:
    """Keep a stored value when the model returns a blank."""
    merged = empty_profile()
    for source in (base or {}, incoming or {}):
        if not isinstance(source, dict):
            continue
        for field in FIELDS:
            if field not in source:
                continue
            value = source[field]
            if value is None or str(value).strip() == "":
                continue
            merged[field] = value
    return merged


def normalize_profile(raw: dict | None) -> tuple[dict, list[str]]:
    """Check each saved field. Pydantic accepts the value or returns the same error token as before."""
    from phase2.fields import parse_field

    source = merge_profile({}, raw)
    profile = empty_profile()
    errors: list[str] = []
    for field in FIELDS:
        profile[field], error = parse_field(field, source[field])
        if error:
            errors.append(error)
    return profile, errors


def public_profile(profile: dict, *, include_identity: bool) -> dict:
    """QA prompts receive the membership, not the name, identity number, or card."""
    if include_identity:
        return dict(profile)
    return {
        "hmo": profile.get("hmo", ""),
        "tier": profile.get("tier", ""),
        "age": profile.get("age", ""),
        "gender": profile.get("gender", ""),
    }


def retain_profile(stored: dict | None, returned: dict | None) -> dict:
    """A benefit reply lists membership only. The browser keeps every field that reply omits."""
    kept = dict(stored or {})
    if isinstance(returned, dict):
        kept.update(returned)
    return with_english_names(kept)


def english_for(field: str, hebrew: str) -> str:
    for stored, english in PAIRS.get(field, ()):
        if stored == str(hebrew):
            return english
    return ""


def with_english_names(profile: dict | None) -> dict:
    """Save one English name beside each Hebrew fund, tier, and gender."""
    saved = dict(profile or {})
    for field in PAIRS:
        english = english_for(field, str(saved.get(field) or ""))
        key = f"{field}English"
        if english:
            saved[key] = english
        else:
            saved.pop(key, None)
    return saved


_FIELD_LABELS = {
    "en": {
        "firstName": "First name",
        "lastName": "Last name",
        "idNumber": "Identity number",
        "gender": "Gender",
        "age": "Age",
        "hmo": "Health fund",
        "cardNumber": "HMO card",
        "tier": "Tier",
    },
    "he": {
        "firstName": "שם פרטי",
        "lastName": "שם משפחה",
        "idNumber": "מספר זהות",
        "gender": "מין",
        "age": "גיל",
        "hmo": "קופת חולים",
        "cardNumber": "כרטיס קופה",
        "tier": "רובד",
    },
}


def detail_lines(profile: dict, language: str) -> str:
    """Each saved field, labeled in the selected language."""
    language = "he" if language == "he" else "en"
    labels = _FIELD_LABELS[language]
    return "\n".join(
        f"{labels[field]}: {value}" for field, value in confirmation_rows(with_english_names(profile), language)
    )


def confirmation_message(profile: dict, language: str) -> str:
    """Repeat every saved detail in the selected language and ask the person to confirm."""
    language = "he" if language == "he" else "en"
    lead = "אשר את הפרטים האלה, או ציין מה לשנות." if language == "he" else "Please confirm these details, or name a correction."
    return lead + "\n" + detail_lines(profile, language)


def details_were_requested(history: list[dict]) -> bool:
    """The detail list was already shown, so a later clear yes can accept it."""
    for item in history:
        if not isinstance(item, dict) or item.get("role") != "assistant":
            continue
        text = str(item.get("content") or "")
        if "Please confirm these details" in text or "אשר את הפרטים האלה" in text:
            return True
    return False


def confirmation_rows(profile: dict, language: str) -> list[tuple[str, str]]:
    rows = []
    for field in FIELDS:
        if field not in profile:
            continue
        value = str(profile.get(field) or "")
        if language == "en":
            value = str(profile.get(f"{field}English") or english_for(field, value) or value)
        rows.append((field, value))
    return rows


def speak_english(text: str) -> str:
    """Use the saved English name wherever a chat message repeats the Hebrew fund, tier, or gender."""
    pairs = sorted(((hebrew, english) for group in PAIRS.values() for hebrew, english in group), key=lambda item: len(item[0]), reverse=True)
    spoken = text or ""
    for hebrew, english in pairs:
        spoken = re.sub(rf"(?<![\u0590-\u05FF]){re.escape(hebrew)}(?![\u0590-\u05FF])", english, spoken)
    return spoken


def _age(value) -> tuple[str, bool]:
    if isinstance(value, bool) or value is None or str(value).strip() == "":
        return "", False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value).strip(), False
    if not number.is_integer():
        return str(value).strip(), False
    age = int(number)
    if 0 <= age <= 120:
        return str(age), True
    return str(age), False
