"""Canonical English schema, and the Hebrew key names from the assignment."""

from __future__ import annotations

import copy

ENGLISH_TEMPLATE: dict = {
    "lastName": "",
    "firstName": "",
    "idNumber": "",
    "gender": "",
    "dateOfBirth": {"day": "", "month": "", "year": ""},
    "address": {
        "street": "",
        "houseNumber": "",
        "entrance": "",
        "apartment": "",
        "city": "",
        "postalCode": "",
        "poBox": "",
    },
    "landlinePhone": "",
    "mobilePhone": "",
    "jobType": "",
    "dateOfInjury": {"day": "", "month": "", "year": ""},
    "timeOfInjury": "",
    "accidentLocation": "",
    "accidentAddress": "",
    "accidentDescription": "",
    "injuredBodyPart": "",
    "signature": "",
    "formFillingDate": {"day": "", "month": "", "year": ""},
    "formReceiptDateAtClinic": {"day": "", "month": "", "year": ""},
    "medicalInstitutionFields": {
        "healthFundMember": "",
        "natureOfAccident": "",
        "medicalDiagnoses": "",
    },
}

HEBREW_KEY = {
    "lastName": "שם משפחה",
    "firstName": "שם פרטי",
    "idNumber": "מספר זהות",
    "gender": "מין",
    "dateOfBirth": "תאריך לידה",
    "address": "כתובת",
    "street": "רחוב",
    "houseNumber": "מספר בית",
    "entrance": "כניסה",
    "apartment": "דירה",
    "city": "ישוב",
    "postalCode": "מיקוד",
    "poBox": "תא דואר",
    "landlinePhone": "טלפון קווי",
    "mobilePhone": "טלפון נייד",
    "jobType": "סוג העבודה",
    "dateOfInjury": "תאריך הפגיעה",
    "timeOfInjury": "שעת הפגיעה",
    "accidentLocation": "מקום התאונה",
    "accidentAddress": "כתובת מקום התאונה",
    "accidentDescription": "תיאור התאונה",
    "injuredBodyPart": "האיבר שנפגע",
    "signature": "חתימה",
    "formFillingDate": "תאריך מילוי הטופס",
    "formReceiptDateAtClinic": "תאריך קבלת הטופס בקופה",
    "medicalInstitutionFields": 'למילוי ע"י המוסד הרפואי',
    "healthFundMember": "חבר בקופת חולים",
    "natureOfAccident": "מהות התאונה",
    "medicalDiagnoses": "אבחנות רפואיות",
    "day": "יום",
    "month": "חודש",
    "year": "שנה",
}

ENGLISH_KEY = {hebrew: english for english, hebrew in HEBREW_KEY.items()}

DATE_GROUPS = (
    "dateOfBirth",
    "dateOfInjury",
    "formFillingDate",
    "formReceiptDateAtClinic",
)

DIGIT_FIELDS = {
    "idNumber",
    "landlinePhone",
    "mobilePhone",
    "address.postalCode",
    "timeOfInjury",
    *(f"{group}.{part}" for group in DATE_GROUPS for part in ("day", "month", "year")),
}


def empty_fields() -> dict:
    return copy.deepcopy(ENGLISH_TEMPLATE)


def leaf_paths(node: dict | None = None, prefix: str = "") -> list[str]:
    node = ENGLISH_TEMPLATE if node is None else node
    paths: list[str] = []
    for key, value in node.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            paths.extend(leaf_paths(value, path))
        else:
            paths.append(path)
    return paths


def get_path(node: dict, path: str) -> str:
    current = node
    for part in path.split("."):
        current = current[part]
    return "" if current is None else str(current)


def set_path(node: dict, path: str, value: str) -> None:
    parts = path.split(".")
    current = node
    for part in parts[:-1]:
        current = current[part]
    current[parts[-1]] = value


def translate_keys(node: dict) -> dict:
    translated = {}
    for key, value in node.items():
        hebrew = HEBREW_KEY.get(key, key)
        if isinstance(value, dict):
            translated[hebrew] = translate_keys(value)
        elif key == "signature" and value == "present":
            translated[hebrew] = "קיימת"
        else:
            translated[hebrew] = value
    return translated


def translate_path(path: str, language: str) -> str:
    if language != "he":
        return path
    return ".".join(HEBREW_KEY.get(part, part) for part in path.split("."))


def normalize_evidence(raw) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, str] = {}
    for key, value in raw.items():
        parts = [ENGLISH_KEY.get(part, part) for part in str(key).split(".")]
        cleaned[".".join(parts)] = "" if value is None else str(value).strip()
    return cleaned


def apply_output_language(fields: dict, language: str) -> dict:
    if language == "en":
        return copy.deepcopy(fields)
    if language == "he":
        return translate_keys(fields)
    raise ValueError(f"Unsupported output language: {language}")


def _canonicalize(node):
    if not isinstance(node, dict):
        return node
    renamed = {}
    for key, value in node.items():
        english = ENGLISH_KEY.get(key, key)
        renamed[english] = _canonicalize(value)
    return renamed


def _as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)
    return str(value).strip()


def normalize_fields(raw) -> dict:
    """Force the English schema. Missing leaves become empty strings."""
    source = _canonicalize(raw) if isinstance(raw, dict) else {}
    normalized = empty_fields()

    def walk(template: dict, incoming: dict) -> None:
        for key, default in template.items():
            if key not in incoming:
                continue
            value = incoming[key]
            if isinstance(default, dict):
                if isinstance(value, dict):
                    walk(default, _canonicalize(value))
            else:
                template[key] = _as_text(value)

    walk(normalized, source)
    if normalized["signature"].casefold() in {"yes", "signed", "true", "חתום", "נחתם", "קיימת"}:
        normalized["signature"] = "present"
    return normalized
