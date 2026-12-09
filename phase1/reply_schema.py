"""The JSON object Azure OpenAI must return. One model, checked after every call."""

from __future__ import annotations

import difflib
import re
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError

from phase1.schema import ENGLISH_KEY, ENGLISH_TEMPLATE, HEBREW_KEY, leaf_paths

# Orthographic variants only. Ambiguous words such as "phone" or "name" are not here.
_ALIASES = {
    "surname": "lastName",
    "familyname": "lastName",
    "givenname": "firstName",
    "identitynumber": "idNumber",
    "idno": "idNumber",
    "mobilenumber": "mobilePhone",
    "cell": "mobilePhone",
    "cellphone": "mobilePhone",
}

_LEAVES = set(leaf_paths())


def _text(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        raise ValueError("expected a string, received a boolean")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        raise ValueError("expected a string, received a number")
    if isinstance(value, str):
        return value.strip()
    raise ValueError("expected a string")


Text = Annotated[str, BeforeValidator(_text)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DateParts(_Strict):
    day: Text = ""
    month: Text = ""
    year: Text = ""


class Address(_Strict):
    street: Text = ""
    houseNumber: Text = ""
    entrance: Text = ""
    apartment: Text = ""
    city: Text = ""
    postalCode: Text = ""
    poBox: Text = ""


class MedicalInstitutionFields(_Strict):
    healthFundMember: Text = ""
    natureOfAccident: Text = ""
    medicalDiagnoses: Text = ""


class FormFields(_Strict):
    lastName: Text = ""
    firstName: Text = ""
    idNumber: Text = ""
    gender: Text = ""
    dateOfBirth: DateParts = Field(default_factory=DateParts)
    address: Address = Field(default_factory=Address)
    landlinePhone: Text = ""
    mobilePhone: Text = ""
    jobType: Text = ""
    dateOfInjury: DateParts = Field(default_factory=DateParts)
    timeOfInjury: Text = ""
    accidentLocation: Text = ""
    accidentAddress: Text = ""
    accidentDescription: Text = ""
    injuredBodyPart: Text = ""
    signature: Text = ""
    formFillingDate: DateParts = Field(default_factory=DateParts)
    formReceiptDateAtClinic: DateParts = Field(default_factory=DateParts)
    medicalInstitutionFields: MedicalInstitutionFields = Field(default_factory=MedicalInstitutionFields)


def _language(value):
    text = str(value or "").strip().lower()
    if text in {"he", "iw", "hebrew", "עברית"}:
        return "he"
    if text in {"en", "english"}:
        return "en"
    return value


def _evidence(value):
    if not isinstance(value, dict):
        return value
    cleaned = {}
    for key, item in value.items():
        parts = [ENGLISH_KEY.get(part, part) for part in str(key).split(".")]
        path = ".".join(parts)
        if path in _LEAVES:
            cleaned[path] = item
    return cleaned


class ModelReply(_Strict):
    detectedLanguage: Annotated[str, BeforeValidator(_language)]
    fields: FormFields
    evidence: Annotated[dict[str, Text], BeforeValidator(_evidence)] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid")


class ReplyRejected(Exception):
    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


def schema_error_text(exc: ValidationError) -> str:
    lines = []
    errors = exc.errors()
    for err in errors[:20]:
        loc = ".".join(str(part) for part in err["loc"]) or "(root)"
        lines.append(f"- {loc}: {err['msg']}")
    remaining = len(errors) - len(lines)
    if remaining:
        lines.append(f"- {remaining} more problems")
    return "Schema validation failed:\n" + "\n".join(lines)


def _fold(key: str) -> str:
    return re.sub(r"[\s_\-]+", "", str(key)).casefold()


def _pool(template: dict) -> dict[str, str]:
    pool: dict[str, str] = {}
    for key in template:
        pool[_fold(key)] = key
        hebrew = HEBREW_KEY.get(key)
        if hebrew:
            pool.setdefault(_fold(hebrew), key)
    for folded, target in _ALIASES.items():
        if target in template:
            pool.setdefault(folded, target)
    return pool


def _resolve(raw_key: str, template: dict, pool: dict[str, str]) -> tuple[str | None, str]:
    if raw_key in template:
        return raw_key, "official"
    mapped = ENGLISH_KEY.get(raw_key)
    if mapped in template:
        return mapped, "official"
    folded = _fold(raw_key)
    if folded in pool:
        target = pool[folded]
        if raw_key == target or raw_key == HEBREW_KEY.get(target):
            return target, "official"
        return target, "renamed"
    hits = difflib.get_close_matches(folded, list(pool), n=2, cutoff=0.92)
    if len(hits) == 1:
        return pool[hits[0]], "renamed"
    return None, ""


def align_to_template(node, template: dict, prefix: str = "") -> tuple[dict, list[dict]]:
    """Keep known keys, rename a close key, and drop a key that belongs to no field."""
    notes: list[dict] = []
    if not isinstance(node, dict):
        return {}, notes
    pool = _pool(template)
    grouped: dict[str, list] = {}
    for raw_key, value in node.items():
        target, how = _resolve(str(raw_key), template, pool)
        if target is None:
            notes.append({"path": f"{prefix}{raw_key}", "action": "dropped"})
            continue
        grouped.setdefault(target, []).append((raw_key, value, how))
    aligned: dict = {}
    for target, items in grouped.items():
        official = [item for item in items if item[2] == "official"]
        chosen = official[0] if official else items[0]
        raw_key, value, how = chosen
        if how == "renamed":
            notes.append({"path": f"{prefix}{raw_key}", "action": "renamed", "to": f"{prefix}{target}"})
        for other_key, _other_value, _other_how in items:
            if other_key != raw_key:
                notes.append({"path": f"{prefix}{other_key}", "action": "dropped", "kept": f"{prefix}{target}"})
        default = template[target]
        if isinstance(default, dict) and isinstance(value, dict):
            value, child_notes = align_to_template(value, default, f"{prefix}{target}.")
            notes.extend(child_notes)
        aligned[target] = value
    return aligned, notes


def accept_reply(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ReplyRejected("Schema validation failed:\n- (root): the reply is not a JSON object")
    prepared = dict(payload)
    notes: list[dict] = []
    if isinstance(prepared.get("fields"), dict):
        prepared["fields"], notes = align_to_template(prepared["fields"], ENGLISH_TEMPLATE)
    try:
        reply = ModelReply.model_validate(prepared)
    except ValidationError as exc:
        raise ReplyRejected(schema_error_text(exc)) from exc
    data = reply.model_dump()
    if notes:
        data["schemaNotes"] = notes
    if data["detectedLanguage"] not in {"he", "en"}:
        raise ReplyRejected(
            "Schema validation failed:\n- detectedLanguage: must be \"he\" or \"en\""
        )
    return data
