"""Profile collection and the confirmation check. Benefit lookup stays in the answer module."""

from __future__ import annotations

import json
import re

from phase2.answer import answer_turn
from phase2.fields import parse_field
from phase2.profile import (
    FIELDS,
    confirmation_message,
    detail_lines,
    details_were_requested,
    exact_gender,
    israeli_id_ok,
    merge_profile,
    normalize_profile,
    public_profile,
    read_age,
    read_fund,
    read_gender,
    read_id,
)
from phase2.prompts import FIELD_ASK, FIELD_RETRY, GENDER_CHOICE, GENDER_REJECT, INVITE, collection_messages
from phase2.turn import GPT_DEPLOYMENT, MINI_DEPLOYMENT, ChatResult, UpstreamError, json_turn, recent_turns, report_stage

_ID_CLAIM = ("checksum", "identity number", "מספר זהות", "תעודת זהות")


def _claims_id_problem(text: str) -> bool:
    folded = text.casefold()
    return any(token in folded for token in _ID_CLAIM)


def _accepted_invite(text: str, language: str, profile: dict | None = None) -> str:
    """The acceptance sentence, then the saved details, so a Hebrew yes still shows what was stored."""
    spoken = text.strip()
    floor = INVITE.get(language, INVITE["en"])
    if language == "he":
        lead = spoken if "אושרו" in spoken else floor
    elif spoken and "confirmed" in spoken.casefold() and not re.search(r"[\u0590-\u05FF]", spoken):
        lead = spoken
    else:
        lead = floor
    if not profile:
        return lead
    return lead + "\n" + detail_lines(profile, language)


def _asks_to_confirm(text: str) -> bool:
    folded = " ".join((text or "").casefold().split())
    if re.search(r"\bconfirm\b", folded):
        return True
    return any(token in (text or "") for token in ("אשר", "אישור"))


_ACCEPTANCE = (
    "yes",
    "yeah",
    "yep",
    "ok",
    "okay",
    "correct",
    "confirmed",
    "confirm",
    "that's right",
    "that is right",
    "looks good",
    "כן",
    "נכון",
    "מאשר",
    "מאשרת",
    "אישור",
    "בסדר",
    "אשר",
    "זה נכון",
    "זה אני",
    "הפרטים נכונים",
    "אוקי",
    "אוקיי",
    "תקין",
    "הכל נכון",
    "הכל בסדר",
    "אני מאשר",
    "אני מאשרת",
    "מאשר את הפרטים",
    "כן מאשר",
    "כן זה נכון",
)


_YES_WORDS = {
    "yes",
    "yeah",
    "yep",
    "ok",
    "okay",
    "correct",
    "confirmed",
    "confirm",
    "כן",
    "נכון",
    "מאשר",
    "מאשרת",
    "אישור",
    "בסדר",
    "אשר",
    "אוקי",
    "אוקיי",
    "תקין",
    "סבבה",
    "יאללה",
    "מעולה",
    "בהחלט",
    "כמובן",
    "אכן",
    "ודאי",
    "בטח",
}
_YES_FILLER = {
    "that",
    "thats",
    "is",
    "right",
    "looks",
    "good",
    "please",
    "thanks",
    "thank",
    "you",
    "the",
    "these",
    "details",
    "my",
    "all",
    "a",
    "to",
    "too",
    "very",
    "really",
    "אני",
    "את",
    "של",
    "כל",
    "הפרטים",
    "נכונים",
    "זה",
    "גם",
    "תודה",
    "לך",
    "רבה",
    "בבקשה",
    "מאוד",
    "מאד",
    "ו",
    "הם",
    "הן",
    "לי",
    "שלי",
}


def _clear_acceptance(text: str) -> bool:
    """A short yes. A benefit question, a digit, or a correction is not an acceptance."""
    if "?" in (text or "") or re.search(r"\d", text or ""):
        return False
    raw = (text or "").casefold().replace("'", "").replace("’", "")
    raw = re.sub(r"[\u0591-\u05C7]", "", raw)
    folded = " ".join(re.sub(r"[^\w\u0590-\u05FF\s]", " ", raw, flags=re.UNICODE).split())
    if not folded:
        return False
    if folded in {item.casefold().replace("'", "") for item in _ACCEPTANCE}:
        return True
    words = folded.split()
    if len(words) > 6:
        return False
    return any(word in _YES_WORDS for word in words) and all(word in _YES_WORDS or word in _YES_FILLER for word in words)


def _asks_gender(text: str) -> bool:
    """The confirmation summary names gender as a saved field. That is not a gender question."""
    if "Please confirm these details" in (text or "") or "אשר את הפרטים האלה" in (text or ""):
        return False
    folded = (text or "").casefold()
    if "gender" in folded or "מין" in (text or ""):
        return True
    if all(word in folded for word in ("male", "female", "other")):
        return True
    return all(word in (text or "") for word in ("זכר", "נקבה", "אחר"))


def _last_assistant_asked_gender(history: list[dict]) -> bool:
    for item in reversed(history):
        if item.get("role") != "assistant":
            continue
        return _asks_gender(str(item.get("content") or ""))
    return False


def _volunteered_gender(text: str) -> str:
    """A gender offered while another field was being asked. 'other' alone is not enough unless the reply is that word."""
    exact = exact_gender(text)
    if exact:
        return exact
    folded = (text or "").casefold()
    if "gender" not in folded and "מין" not in (text or ""):
        return ""
    return read_gender(text)


def _ensure_gender_choices(assistant: str, language: str, errors: list[str]) -> str:
    if "gender" not in errors or not _asks_gender(assistant):
        return assistant
    choice = GENDER_CHOICE.get(language, GENDER_CHOICE["en"])
    if language == "he":
        listed = all(word in assistant for word in ("זכר", "נקבה", "אחר"))
    else:
        folded = assistant.casefold()
        listed = all(word in folded for word in ("male", "female", "other"))
    if listed:
        return assistant
    return assistant.rstrip() + " " + choice


def _settle_gender(previous: dict, merged: dict, errors: list[str], assistant: str, history: list[dict], incoming: str, language: str):
    """Keep זכר, נקבה, or אחר. A gender question that gets another reply is asked again, with the three choices."""
    asked = _last_assistant_asked_gender(history)
    stated = read_gender(incoming) if asked else _volunteered_gender(incoming)
    merged = dict(merged)
    rejected = False
    if asked and incoming.strip() and not stated:
        merged["gender"] = previous.get("gender") or ""
        merged, errors = normalize_profile(merged)
        assistant = GENDER_REJECT.get(language, GENDER_REJECT["en"])
        rejected = True
    elif stated:
        merged["gender"] = stated
        merged, errors = normalize_profile(merged)
    elif (merged.get("gender") or "") != (previous.get("gender") or ""):
        merged["gender"] = previous.get("gender") or ""
        merged, errors = normalize_profile(merged)
    return merged, errors, assistant, rejected


def _is_review(text: str) -> bool:
    return "Please confirm these details" in (text or "") or "אשר את הפרטים האלה" in (text or "")


def _last_assistant(history: list[dict]) -> str:
    for item in reversed(history):
        if item.get("role") == "assistant":
            return str(item.get("content") or "")
    return ""


def _edit_field(history: list[dict]) -> str:
    """The one detail a confirmation reply is replacing. The full detail list is not that question."""
    text = _last_assistant(history)
    if not text or _is_review(text):
        return ""
    folded = text.casefold()
    if "card number" in folded or "hmo card" in folded or "כרטיס" in text:
        return "cardNumber"
    if "identity number" in folded or "id number" in folded or any(
        marker in text for marker in ("תעודת זהות", "מספר זהות", "ת.ז", "זהות")
    ):
        return "idNumber"
    if "first name" in folded or "given name" in folded or "שם הפרטי" in text or "שם פרטי" in text:
        return "firstName"
    if (
        "last name" in folded
        or "family name" in folded
        or "surname" in folded
        or "שם המשפחה" in text
        or "שם משפחה" in text
        or "משפחה" in text
    ):
        return "lastName"
    if "health fund" in folded or "hmo" in folded or "קופ" in text:
        return "hmo"
    if _asks_gender(text):
        return "gender"
    if "tier" in folded or "רובד" in text:
        return "tier"
    if "age" in folded or "גיל" in text or "בן כמה" in text:
        return "age"
    return ""


def _asked_field(history: list[dict]) -> str:
    """The id, fund, or age question just asked. The confirmation summary names all three and is not one of them."""
    text = ""
    for item in reversed(history):
        if item.get("role") == "assistant":
            text = str(item.get("content") or "")
            break
    if not text or _is_review(text):
        return ""
    folded = text.casefold()
    if any(marker in folded for marker in ("card number", "hmo card")) or "כרטיס" in text:
        return ""
    if any(marker in folded for marker in ("identity number", "id number", "identity")) or any(
        marker in text for marker in ("תעודת זהות", "מספר זהות", "ת.ז", "זהות")
    ):
        return "idNumber"
    if any(marker in folded for marker in ("health fund", "hmo")) or "קופ" in text:
        return "hmo"
    if "age" in folded or "גיל" in text or "בן כמה" in text:
        return "age"
    return ""


def _settle_checked_field(previous: dict, merged: dict, errors: list[str], assistant: str, history: list[dict], incoming: str, language: str, raw: dict | None = None):
    """A bad id, fund, or age is dropped and that same question is asked again. Another field's reply is left alone."""
    named = _edit_field(history)
    if named and named not in {"idNumber", "hmo", "age"}:
        return merged, errors, assistant, ()
    asked = _asked_field(history)
    raw = raw if isinstance(raw, dict) else {}
    missing = _first_missing(normalize_profile(previous)[1])
    if not asked and not named and missing == "idNumber" and not previous.get("idNumber") and re.fullmatch(r"[\d\s-]+", (incoming or "").strip() or ""):
        asked = "idNumber"
    if not asked and not named and missing == "hmo" and not previous.get("hmo") and str(raw.get("hmo") or "").strip() and not read_fund(incoming):
        asked = "hmo"
    if not asked and not named and missing == "age" and not previous.get("age") and str(raw.get("age") or "").strip() and read_age(incoming)[1]:
        asked = "age"
    if not asked and not named and missing == "idNumber" and not previous.get("idNumber") and str(raw.get("idNumber") or "").strip() and read_id(incoming)[1]:
        asked = "idNumber"
    if not asked:
        return merged, errors, assistant, ()
    language = "he" if language == "he" else "en"
    merged = dict(merged)
    if asked == "idNumber":
        digits, problem = read_id(incoming)
        if problem:
            merged["idNumber"] = ""
            merged, errors = normalize_profile(merged)
            reason = "checksum" if problem == "checksum" else "length"
            key = "id-checksum" if reason == "checksum" else "id-length"
            return merged, errors, FIELD_RETRY[key][language], ("idNumber", reason)
        merged["idNumber"] = digits
        merged, errors = normalize_profile(merged)
        return merged, errors, assistant, ()
    if asked == "hmo":
        fund = read_fund(incoming)
        if not fund:
            merged["hmo"] = ""
            merged, errors = normalize_profile(merged)
            return merged, errors, FIELD_RETRY["hmo"][language], ("hmo", "not_a_choice")
        merged["hmo"] = fund
        merged, errors = normalize_profile(merged)
        return merged, errors, assistant, ()
    age, problem = read_age(incoming)
    if problem:
        merged["age"] = ""
        merged, errors = normalize_profile(merged)
        return merged, errors, FIELD_RETRY["age"][language], ("age", "out_of_range")
    merged["age"] = age
    merged, errors = normalize_profile(merged)
    return merged, errors, assistant, ()


_CLOSED = {"gender", "idNumber", "hmo", "age", "tier", "cardNumber"}


def _first_missing(errors: list[str]) -> str:
    for field in FIELDS:
        if any(item == field or item.startswith(field + ":") for item in errors):
            return field
    return ""


def _model_claims(parsed: dict) -> dict:
    """The latest value the model returned, either as field/value or as one profile entry."""
    claimed = {}
    profile = parsed.get("profile") if isinstance(parsed, dict) and isinstance(parsed.get("profile"), dict) else {}
    for field in FIELDS:
        if field in profile and str(profile.get(field) or "").strip():
            claimed[field] = profile.get(field)
    if not isinstance(parsed, dict):
        return claimed
    field = str(parsed.get("field") or "")
    if field in FIELDS and str(parsed.get("value") or "").strip():
        claimed[field] = parsed.get("value")
    return claimed


def _prepare(field: str, raw) -> str:
    """Turn the chat text into the value Pydantic checks. A sentence that names a fund or an age still counts."""
    text = "" if raw is None else str(raw)
    if field == "gender":
        return exact_gender(text) or read_gender(text) or text
    if field == "hmo":
        return read_fund(text) or text
    if field == "tier":
        from phase2.profile import TIER_ALIASES

        token = text.strip()
        found = TIER_ALIASES.get(token.casefold()) or TIER_ALIASES.get(token, "")
        if found:
            return found
        for alias, hebrew in sorted(TIER_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
            if re.search(rf"(?<![A-Za-z\u0590-\u05FF]){re.escape(alias)}(?![A-Za-z\u0590-\u05FF])", text, flags=re.IGNORECASE):
                return hebrew
        return text
    if field == "age":
        found, problem = read_age(text)
        return found if not problem else text
    if field == "idNumber":
        digits, problem = read_id(text)
        return digits if not problem else text
    return text


def _rejection(field: str, error: str) -> tuple[str, str]:
    """The field and why its value was rejected. The value itself is not kept."""
    text = error or ""
    if "checksum" in text:
        return field, "checksum"
    if "9 digits" in text or field == "cardNumber":
        return field, "length"
    if field == "age":
        return field, "out_of_range"
    if field in {"hmo", "gender", "tier"}:
        return field, "not_a_choice"
    return field, "empty"


def _retry(field: str, error: str, language: str) -> str:
    language = "he" if language == "he" else "en"
    if field == "gender":
        return GENDER_REJECT[language]
    if field == "idNumber":
        key = "id-checksum" if "checksum" in error else "id-length"
        return FIELD_RETRY[key][language]
    if field in {"hmo", "age"}:
        return FIELD_RETRY[field][language]
    if field == "cardNumber":
        return FIELD_RETRY["card"][language]
    if field == "tier":
        return FIELD_RETRY["tier"][language]
    return FIELD_ASK[field][language]


def _reply_asks(text: str, field: str) -> bool:
    if field == "gender":
        return _asks_gender(text)
    if field == "cardNumber":
        folded = (text or "").casefold()
        return "card" in folded or "כרטיס" in (text or "")
    if field in {"firstName", "lastName"}:
        folded = (text or "").casefold()
        if field == "firstName":
            return "first name" in folded or "שם פרטי" in (text or "")
        return "last name" in folded or "שם משפחה" in (text or "") or "משפחה" in (text or "")
    return _asked_field([{"role": "assistant", "content": text or ""}]) == field


_CORRECTION_MARKERS = (
    ("lastName", ("last name", "family name", "surname", "שם המשפחה", "שם משפחה")),
    ("firstName", ("first name", "given name", "שם הפרטי", "שם פרטי")),
    ("idNumber", ("identity number", "id number", "תעודת הזהות", "תעודת זהות", "מספר הזהות", "מספר זהות", "ת.ז")),
    ("cardNumber", ("card number", "hmo card", "כרטיס הקופה", "כרטיס קופה", "מספר הכרטיס")),
    ("hmo", ("health fund", "קופת החולים", "קופת חולים", "hmo")),
    ("gender", ("gender", "מין")),
    ("tier", ("tier", "רובד")),
    ("age", ("years old", "age", "גיל")),
)


def _marker_at(folded: str, marker: str) -> int:
    if re.search(r"[\u0590-\u05FF]", marker):
        return folded.find(marker)
    match = re.search(rf"(?<![a-z]){re.escape(marker.casefold())}(?![a-z])", folded)
    return match.start() if match else -1


_NO_VALUE = {
    "please",
    "thanks",
    "thank",
    "you",
    "my",
    "the",
    "change",
    "תודה",
    "בבקשה",
    "שלי",
    "שלך",
    "שלו",
    "שלה",
    "את",
    "אני",
    "רוצה",
    "לשנות",
    "תשנה",
}


def _marked_field(text: str) -> tuple[str, list[str]] | None:
    """The field named in a review reply, and any words that follow the name."""
    cleaned = " ".join((text or "").replace(":", " ").split())
    if not cleaned:
        return None
    folded = cleaned.casefold()
    for field, markers in _CORRECTION_MARKERS:
        for marker in markers:
            start = _marker_at(folded, marker)
            if start < 0:
                continue
            tail = cleaned[start + len(marker) :].strip(" .,:;-")
            tail_folded = folded[start + len(marker) :].strip(" .,:;-")
            cut = len(tail)
            for _other, other_markers in _CORRECTION_MARKERS:
                for other in other_markers:
                    if other.casefold() == marker.casefold():
                        continue
                    found = _marker_at(tail_folded, other)
                    if found > 0:
                        cut = min(cut, found)
            tail = tail[:cut].strip(" .,:;-")
            tail = re.sub(r"^(?:(?:is|to|be|should be|הוא|היא|ל|יהיה|תהיה)\s+)+", "", tail, flags=re.IGNORECASE).strip()
            words = [word for word in tail.split() if word.casefold() not in _NO_VALUE and word not in _NO_VALUE]
            return field, words[:4]
    return None


def _field_named(text: str) -> str:
    """A review reply that names one detail, such as גיל, and does not yet give the new value."""
    if "?" in (text or ""):
        return ""
    marked = _marked_field(text)
    if not marked or marked[1]:
        return ""
    return marked[0]


def _read_correction(text: str) -> tuple[str, str] | None:
    """The field a review reply is changing, and the new text. A question or a plain yes is not a change."""
    marked = _marked_field(text)
    if marked and marked[1]:
        return marked[0], " ".join(marked[1])
    cleaned = " ".join((text or "").replace(":", " ").split())
    if not cleaned or "?" in (text or ""):
        return None
    fund = read_fund(cleaned)
    if fund and len(cleaned.split()) <= 4:
        return "hmo", cleaned
    if exact_gender(cleaned):
        return "gender", cleaned
    from phase2.profile import TIER_ALIASES

    token = re.sub(r"[^0-9A-Za-z\u0590-\u05FF]+", "", cleaned)
    if TIER_ALIASES.get(token.casefold()) or TIER_ALIASES.get(token):
        return "tier", cleaned
    if re.fullmatch(r"\d{1,3}", cleaned):
        return "age", cleaned
    if re.fullmatch(r"\d{9}", cleaned):
        return "idNumber", cleaned
    return None


def _apply_validated(previous: dict, parsed: dict, incoming: str, history: list[dict], only_target: bool):
    """Write the latest value into the saved profile only when Pydantic accepts it."""
    asked = _asked_field(history)
    named = _edit_field(history) if only_target else ""
    claimed = _model_claims(parsed)
    if not only_target:
        hinted = _read_correction(incoming)
        if hinted:
            claimed[hinted[0]] = hinted[1]
        elif asked in _CLOSED:
            claimed[asked] = incoming
    target = named or asked or _first_missing(normalize_profile(previous)[1])
    if only_target:
        fields = [target] if target else []
    else:
        fields = [
            field
            for field in FIELDS
            if field in claimed and str(claimed[field]).strip() != str(previous.get(field) or "")
        ]
    merged = dict(previous)
    rejected = ""
    rejected_error = ""
    for field in fields:
        raw = incoming if field in _CLOSED and field in {asked, named} else claimed.get(field, "")
        if not str(raw).strip():
            continue
        _stored, err = parse_field(field, _prepare(field, raw))
        if err:
            rejected, rejected_error = field, err
            continue
        merged[field] = _stored
    merged, errors = normalize_profile(merged)
    if rejected_error and rejected_error not in errors:
        errors = [rejected_error, *errors]
    return merged, errors, rejected, rejected_error


def _passing_id(text: str) -> str:
    for match in re.findall(r"(?<!\d)(\d{9})(?!\d)", text or ""):
        if israeli_id_ok(match):
            return match
    return ""


def _for_model(history: list[dict]) -> list[dict]:
    """Earlier false checksum replies stay on screen. The model does not see them again."""
    return [
        item
        for item in history
        if item.get("role") != "assistant" or not _claims_id_problem(str(item.get("content") or ""))
    ]


async def _repair_rejected(chat, window, parsed, assistant, merged, merged_errors, supplied, language, progress):
    """A second call only when a submitted value was rejected and the reply does not yet say so."""
    rejected = [item for item in merged_errors if ":" in item]
    if not rejected:
        return assistant, merged, merged_errors
    await report_stage(progress, "validate")
    retry = collection_messages(window, public_profile(merged, include_identity=True), merged_errors, language)
    retry.append({"role": "assistant", "content": json.dumps(parsed, ensure_ascii=False)})
    retry.append(
        {
            "role": "user",
            "content": "A submitted value was rejected. Ask again and include the validation reason in assistantMessage. Return only the JSON object.",
        }
    )
    second = await json_turn(chat, retry, MINI_DEPLOYMENT)
    if second:
        assistant = str(second.get("assistantMessage") or assistant).strip()
        merged, merged_errors = normalize_profile(merge_profile(merged, second.get("profile")))
        merged, merged_errors = _keep_passing_id(merged, merged_errors, supplied)
    return assistant, merged, merged_errors


async def _repair_checksum_claim(chat, window, assistant, merged, merged_errors, supplied, language, progress):
    """A second call only when the reply still calls a saved identity number a checksum failure."""
    if not (supplied and israeli_id_ok(str(merged.get("idNumber") or "")) and _claims_id_problem(assistant)):
        return assistant, merged, merged_errors
    await report_stage(progress, "validate")
    needed = [item for item in merged_errors if ":" not in item]
    follow = collection_messages(window, public_profile(merged, include_identity=True), merged_errors, language)
    follow.append(
        {
            "role": "user",
            "content": "The identity number is saved and passed the service check. Ask for the next still-needed field"
            + (f" ({needed[0]})" if needed else "")
            + ". Do not mention the identity number or a checksum. Return only the JSON object.",
        }
    )
    corrected = await json_turn(chat, follow, MINI_DEPLOYMENT)
    if corrected:
        candidate = str(corrected.get("assistantMessage") or "").strip()
        if not _claims_id_problem(candidate):
            assistant = candidate
        merged, merged_errors = normalize_profile(merge_profile(merged, corrected.get("profile")))
        merged, merged_errors = _keep_passing_id(merged, merged_errors, supplied)
    return assistant, merged, merged_errors


async def _ask_confirmation(chat, window, assistant, merged, merged_errors, language, progress):
    """A second call only when every field is saved and the reply does not yet ask for confirmation."""
    if merged_errors or _asks_to_confirm(assistant):
        return assistant, merged, merged_errors
    await report_stage(progress, "confirm")
    asked = await json_turn(
        chat,
        [
            *collection_messages(window, public_profile(merged, include_identity=True), [], language),
            {
                "role": "user",
                "content": "All fields are saved. Ask the person to confirm the saved details or name a correction. Leave confirmed false. Do not answer a benefit question. Return only the JSON object.",
            },
        ],
        MINI_DEPLOYMENT,
    )
    if asked:
        candidate = str(asked.get("assistantMessage") or "").strip()
        if candidate:
            assistant = candidate
        checked, check_errors = normalize_profile(merge_profile(merged, asked.get("profile")))
        if check_errors:
            merged, merged_errors = checked, check_errors
        elif checked != merged:
            merged = checked
    return assistant, merged, merged_errors


def _keep_passing_id(profile: dict, errors: list[str], supplied: str) -> tuple[dict, list[str]]:
    if supplied and not israeli_id_ok(str(profile.get("idNumber") or "")):
        profile = dict(profile)
        profile["idNumber"] = supplied
        profile, errors = normalize_profile(profile)
    return profile, errors


async def collect_turn(chat, history, profile, errors, language, request_id, already_complete: bool, incoming: str, held_question: str, progress=None) -> ChatResult:
    window = _for_model(recent_turns(history))
    supplied = _passing_id(incoming)
    messages = collection_messages(window, public_profile(profile, include_identity=True), errors, language)
    parsed = await json_turn(chat, messages, MINI_DEPLOYMENT)
    if parsed is None:
        raise UpstreamError("collection reply was not JSON")
    merged, merged_errors, rejected_field, field_error = _apply_validated(profile, parsed, incoming, history, True)
    merged, merged_errors = _keep_passing_id(merged, merged_errors, supplied)
    assistant = str(parsed.get("assistantMessage") or "").strip()
    merged, merged_errors, assistant, gender_rejected = _settle_gender(
        profile, merged, merged_errors, assistant, history, incoming, language
    )
    assistant, merged, merged_errors = await _repair_rejected(
        chat, window, parsed, assistant, merged, merged_errors, supplied, language, progress
    )
    assistant, merged, merged_errors = await _repair_checksum_claim(
        chat, window, assistant, merged, merged_errors, supplied, language, progress
    )
    if not gender_rejected and not merged_errors:
        assistant = confirmation_message(merged, language)
    assistant, merged, merged_errors = await _ask_confirmation(
        chat, window, assistant, merged, merged_errors, language, progress
    )
    if gender_rejected:
        assistant = GENDER_REJECT.get(language, GENDER_REJECT["en"])
    else:
        assistant = _ensure_gender_choices(assistant, language, merged_errors)
    raw_profile = parsed.get("profile") if isinstance(parsed.get("profile"), dict) else {}
    merged, merged_errors, assistant, settled = _settle_checked_field(
        profile, merged, merged_errors, assistant, history, incoming, language, raw_profile
    )
    field_rejected = bool(settled)
    complete = not merged_errors
    if rejected_field and field_error and not gender_rejected:
        assistant = _retry(rejected_field, field_error, language)
    elif not field_rejected and complete and not gender_rejected:
        assistant = confirmation_message(merged, language)
    elif not complete and not gender_rejected and not field_rejected:
        nxt = _first_missing(merged_errors)
        if nxt and not _reply_asks(assistant, nxt):
            assistant = FIELD_ASK[nxt]["he" if language == "he" else "en"]
    if merged_errors or not already_complete:
        kept = ""
    elif incoming:
        kept = incoming
    else:
        kept = held_question
    shown = public_profile(merged, include_identity=True)
    if gender_rejected:
        note = ("gender", "not_a_choice")
    elif rejected_field and field_error:
        note = _rejection(rejected_field, field_error)
    else:
        note = settled
    return ChatResult(
        request_id=request_id,
        phase="confirm" if complete else "collect",
        assistant_message=assistant,
        profile=shown,
        confirmed=False,
        missing=merged_errors,
        outcome="confirmed" if complete else "collected",
        pending_question=kept,
        rejected_field=note[0] if note else "",
        rejected_reason=note[1] if note else "",
    )


def _save_replacement(field: str, incoming: str, profile: dict, language: str, request_id: str, pending: str) -> ChatResult:
    """Check the replacement. A valid one is shown again for confirmation. An invalid one is asked again."""
    language_code = "he" if language == "he" else "en"
    shown = public_profile(profile, include_identity=True)
    if _clear_acceptance(incoming):
        return ChatResult(
            request_id=request_id,
            phase="confirm",
            assistant_message=FIELD_ASK[field][language_code],
            profile=shown,
            confirmed=False,
            missing=[],
            outcome="collected",
            pending_question=pending,
        )
    hinted = _read_correction(incoming)
    raw = hinted[1] if hinted and hinted[0] == field else incoming
    stored, err = parse_field(field, _prepare(field, raw))
    if err or not str(stored).strip():
        rejected_field, rejected_reason = _rejection(field, err or field)
        return ChatResult(
            request_id=request_id,
            phase="confirm",
            assistant_message=_retry(field, err or field, language),
            profile=shown,
            confirmed=False,
            missing=[],
            outcome="collected",
            pending_question=pending,
            rejected_field=rejected_field,
            rejected_reason=rejected_reason,
        )
    merged = dict(profile)
    merged[field] = stored
    merged, errors = normalize_profile(merged)
    if errors:
        return ChatResult(
            request_id=request_id,
            phase="confirm",
            assistant_message=_retry(field, errors[0], language),
            profile=shown,
            confirmed=False,
            missing=[],
            outcome="collected",
            pending_question=pending,
        )
    return ChatResult(
        request_id=request_id,
        phase="confirm",
        assistant_message=confirmation_message(merged, language),
        profile=public_profile(merged, include_identity=True),
        confirmed=False,
        missing=[],
        outcome="collected",
        pending_question=pending,
    )


async def confirm_or_answer(chat, embedder, catalog, history, profile, language, request_id, cache, noted: dict, trace: dict, pending: str, remember=None, progress=None) -> ChatResult:
    incoming = ""
    for item in reversed(history):
        if item.get("role") == "user":
            incoming = str(item.get("content") or "")
            break
    editing = _edit_field(history)
    if editing:
        return _save_replacement(editing, incoming, profile, language, request_id, pending)
    named = _field_named(incoming)
    if named and _read_correction(incoming) is None and not normalize_profile(profile)[1]:
        language_code = "he" if language == "he" else "en"
        return ChatResult(
            request_id=request_id,
            phase="confirm",
            assistant_message=FIELD_ASK[named][language_code],
            profile=public_profile(profile, include_identity=True),
            confirmed=False,
            missing=[],
            outcome="collected",
            pending_question=pending,
        )
    if _clear_acceptance(incoming) and not normalize_profile(profile)[1]:
        if not pending:
            return ChatResult(
                request_id=request_id,
                phase="qa",
                assistant_message=_accepted_invite("", language, profile),
                profile=public_profile(profile, include_identity=False),
                confirmed=True,
                missing=[],
                outcome="confirmed",
            )
        noted["deployment"] = GPT_DEPLOYMENT
        return await answer_turn(
            chat, embedder, catalog, history, profile, language, request_id, cache, trace, pending, pending, remember, progress=progress
        )
    window = recent_turns(history)
    messages = collection_messages(window, public_profile(profile, include_identity=True), [], language)
    parsed = await json_turn(chat, messages, MINI_DEPLOYMENT)
    if parsed is None:
        raise UpstreamError("collection reply was not JSON")
    merged, errors, rejected_field, field_error = _apply_validated(profile, parsed, incoming, history, False)
    if rejected_field and field_error:
        noted_field, noted_reason = _rejection(rejected_field, field_error)
        return ChatResult(
            request_id=request_id,
            phase="confirm",
            assistant_message=_retry(rejected_field, field_error, language) + "\n" + confirmation_message(profile, language),
            profile=public_profile(profile, include_identity=True),
            confirmed=False,
            missing=[],
            outcome="collected",
            pending_question=pending,
            rejected_field=noted_field,
            rejected_reason=noted_reason,
        )
    incoming = ""
    for item in reversed(history):
        if item.get("role") == "user":
            incoming = str(item.get("content") or "")
            break
    assistant = str(parsed.get("assistantMessage") or "").strip()
    merged, errors, assistant, gender_rejected = _settle_gender(profile, merged, errors, assistant, history, incoming, language)
    if gender_rejected:
        assistant = GENDER_REJECT.get(language, GENDER_REJECT["en"])
    else:
        assistant = _ensure_gender_choices(assistant, language, errors)
    if not gender_rejected and not errors:
        assistant = confirmation_message(merged, language)
    if gender_rejected or errors or merged != profile:
        noted_field, noted_reason = ("gender", "not_a_choice") if gender_rejected else ("", "")
        return ChatResult(
            request_id=request_id,
            phase="confirm" if not errors else "collect",
            assistant_message=assistant,
            profile=public_profile(merged, include_identity=True),
            confirmed=False,
            missing=errors,
            outcome="collected",
            pending_question="" if errors else pending,
            rejected_field=noted_field,
            rejected_reason=noted_reason,
        )
    accepted = parsed.get("confirmed") is True or _clear_acceptance(incoming)
    if not accepted or not details_were_requested(history):
        if not gender_rejected:
            assistant = confirmation_message(profile, language)
        return ChatResult(
            request_id=request_id,
            phase="confirm",
            assistant_message=assistant,
            profile=public_profile(profile, include_identity=True),
            confirmed=False,
            missing=[],
            outcome="collected",
            pending_question=pending,
        )
    if not pending:
        return ChatResult(
            request_id=request_id,
            phase="qa",
            assistant_message=_accepted_invite(str(parsed.get("assistantMessage") or ""), language, profile),
            profile=public_profile(profile, include_identity=False),
            confirmed=True,
            missing=[],
            outcome="confirmed",
        )
    noted["deployment"] = GPT_DEPLOYMENT
    return await answer_turn(
        chat, embedder, catalog, history, profile, language, request_id, cache, trace, pending, pending, remember, progress=progress
    )
