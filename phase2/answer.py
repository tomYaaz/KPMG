"""Answer a confirmed member from the selected cells, then check the figures."""

from __future__ import annotations

import re

from phase2.figures import figure_tokens, figures_supported, quotes_from_passages
from phase2.ops_log import error_class
from phase2.profile import public_profile, speak_english
from phase2.prompts import MEMBERSHIP_HOLD, MEMBERSHIP_LOCKED, NO_FIGURE, PROVIDER_HOLD, QUOTE_INTRO, phrase_messages, qa_messages, translate_messages
from phase2.retrieve import DOMAIN_ALIASES, SERVICE_ALIASES, add_service_context, nearest_member_service, order_passages, select_passages
from phase2.turn import GPT_DEPLOYMENT, ChatResult, UpstreamError, json_turn, recent_turns, redact_history, report_stage


async def answer_turn(chat, embedder, catalog, history, profile, language, request_id, cache, trace: dict, question: str = "", focus: str = "", remember=None, locked: bool = False, progress=None) -> ChatResult:
    if not question:
        question = history[-1]["content"] if history else ""
    trace["question"] = question
    explain = _is_explanatory(question)
    selected, mode = select_passages(catalog, question, profile["hmo"], profile["tier"])
    if mode == "fallback" and not _is_overview(question):
        narrowed = await nearest_member_service(
            catalog, question, profile["hmo"], profile["tier"], embedder, cache, remember
        )
        if narrowed:
            selected, mode = narrowed, "nearest"
    if explain and mode in {"named", "nearest"}:
        selected = add_service_context(catalog, selected)
    trace["mode"] = mode
    trace["passageCount"] = len(selected)
    try:
        if len(selected) >= 2:
            await report_stage(progress, "order")
        ordered = await order_passages(selected, question, embedder, cache, remember)
    except Exception as exc:
        if mode == "fallback":
            trace["passageCount"] = 0
            trace["errorClass"] = error_class(exc)
            return ChatResult(
                request_id=request_id,
                phase="qa",
                assistant_message=PROVIDER_HOLD.get(language, PROVIDER_HOLD["en"]),
                profile=public_profile(profile, include_identity=False),
                confirmed=True,
                missing=[],
                outcome="error",
            )
        ordered = selected
    trace["passageCount"] = len(ordered)
    passages = [_passage(record) for record in ordered]
    window = recent_turns(redact_history(history, profile))
    await report_stage(progress, "answer")
    parsed = await _qa_once(chat, window, profile, passages, language, "", focus, explain)
    if parsed is None:
        raise UpstreamError("answer reply was not JSON")
    if _wants_every_benefit(parsed, question) and mode != "named" and not explain:
        listed = [
            record
            for record in selected
            if record.kind == "benefit" and record.fund == profile["hmo"] and record.tier == profile["tier"]
        ]
        if listed:
            return await _listed_benefits(chat, listed, profile, language, request_id, trace, mode, progress)
    if parsed.get("membershipChangeRequested"):
        if not locked:
            return ChatResult(
                request_id=request_id,
                phase="collect",
                assistant_message=_membership_reply(str(parsed.get("answer") or ""), catalog, profile["hmo"], language, locked=False),
                profile=public_profile(profile, include_identity=True),
                confirmed=False,
                missing=[],
                outcome="collected",
            )
        if mode == "fallback" or mode == "nearest":
            return ChatResult(
                request_id=request_id,
                phase="qa",
                assistant_message=_membership_reply(str(parsed.get("answer") or ""), catalog, profile["hmo"], language, locked=True),
                profile=public_profile(profile, include_identity=False),
                confirmed=True,
                missing=[],
                outcome="answered",
            )
    parsed, citations = await _repair_ungrounded(chat, window, profile, passages, language, focus, parsed, explain)
    grounded = _grounded(parsed, citations, passages)
    answer = _visible_answer(str(parsed.get("answer") or "").strip(), citations, passages, grounded, language, mode)
    if explain:
        opened = _open_answer(answer, passages)
        if opened != answer:
            answer = opened
            grounded = True
    if language == "en":
        answer = await to_english(chat, answer, trace, progress)
    outcome = "refused" if not grounded else "fallback" if mode == "fallback" else "answered"
    return ChatResult(
        request_id=request_id,
        phase="qa",
        assistant_message=answer,
        profile=public_profile(profile, include_identity=False),
        confirmed=True,
        missing=[],
        citations=citations,
        passages=passages,
        supported=grounded,
        outcome=outcome,
    )


_OVERVIEW_MARKERS = (
    "benefit",
    "הטב",
    "coverage",
    "כיסוי",
    "discount",
    "הנח",
    "what do i get",
    "מה מגיע",
    "options",
    "אפשרו",
    "אופצי",
)
_EXPLAIN_MARKERS = (
    "what can you say",
    "what can you tell",
    "what do you know",
    "tell me about",
    "explain",
    "describe",
    "what is ",
    "what's ",
    "מה אפשר לומר",
    "מה אתה יכול",
    "מה את יכולה",
    "מה ידוע",
    "ספר לי",
    "ספרי לי",
    "תסביר",
    "מה זה",
    "מהי ",
    "מהו ",
    "מה ניתן לומר",
)
_PRICE_MARKERS = (
    "discount",
    "הנח",
    "how much",
    "כמה",
    "price",
    "מחיר",
    "cost",
    "coverage",
    "כיסוי",
    "what do i get",
    "מה מגיע",
    "benefit",
    "הטב",
)
_EXPLAIN_LIMIT = "מעבר לתיאור ולהטבה האלה, הקובץ אינו כולל ייעוץ כללי בנושא."


def _is_explanatory(question: str) -> bool:
    """An open question about a topic. A price or coverage question stays on the benefit cell."""
    folded = " ".join((question or "").casefold().split())
    if any(marker in folded for marker in _PRICE_MARKERS):
        return False
    return any(marker in folded for marker in _EXPLAIN_MARKERS)


def _is_overview(question: str) -> bool:
    folded = " ".join(question.casefold().split())
    return any(marker in folded for marker in _OVERVIEW_MARKERS)


async def _repair_ungrounded(chat, window, profile, passages, language, focus, parsed, explain: bool = False):
    """A second answer call only when the first figure is not in the quoted cell."""
    citations = _citations(parsed)
    if _grounded(parsed, citations, passages):
        return parsed, citations
    mismatch = ", ".join(figure_tokens(str(parsed.get("answer") or "")))
    second = await _qa_once(chat, window, profile, passages, language, mismatch or "the quote does not contain the figure", focus, explain)
    if second and not second.get("membershipChangeRequested"):
        return second, _citations(second)
    return parsed, citations


def _wants_every_benefit(parsed: dict, question: str) -> bool:
    """Coverage, benefits, or discounts list every cell. A false flag does not hide those words."""
    if _is_overview(question):
        return True
    return parsed.get("listBenefits") is True


async def _listed_benefits(chat, records, profile, language, request_id, trace: dict, mode: str, progress=None) -> ChatResult:
    """The member asked for their benefits. The cells are the answer, before any translation."""
    trace["passageCount"] = len(records)
    lines = []
    citations = []
    for record in records:
        text = record.text.strip()
        lines.append(f"{record.service}: {text}" if record.service and record.service not in text else text)
        citations.append({"file": record.file, "service": record.service, "tier": record.tier, "quote": record.text})
    intro = _QUOTE_INTRO.get(language, _QUOTE_INTRO["en"])
    answer = intro + "\n" + "\n".join(lines)
    if language == "en":
        answer = await to_english(chat, answer, trace, progress)
    passages = [_passage(record) for record in records]
    return ChatResult(
        request_id=request_id,
        phase="qa",
        assistant_message=answer,
        profile=public_profile(profile, include_identity=False),
        confirmed=True,
        missing=[],
        citations=citations,
        passages=passages,
        supported=True,
        outcome="fallback" if mode == "fallback" else "answered",
    )


async def _qa_once(chat, history, profile, passages, language, mismatch: str, focus: str = "", explain: bool = False):
    messages = qa_messages(
        history,
        public_profile(profile, include_identity=False),
        passages,
        language,
        mismatch,
        focus,
        explain,
    )
    return await json_turn(chat, messages, GPT_DEPLOYMENT)


def _open_answer(answer: str, passages: list[dict]) -> str:
    """Use the service description when the model answered an open question with only the discount."""
    if not _benefit_only(answer, passages):
        return answer
    described = [
        passage
        for passage in passages
        if passage.get("kind") == "description" and str(passage.get("text") or "").strip()
    ]
    if not described:
        return answer
    lines = []
    for passage in described:
        text = str(passage.get("text") or "").strip()
        service = str(passage.get("service") or "").strip()
        line = f"{service}: {text}" if service and service not in text else text
        if line not in lines:
            lines.append(line)
    services = {str(passage.get("service") or "") for passage in described}
    for passage in passages:
        if passage.get("kind") != "benefit" or str(passage.get("service") or "") not in services:
            continue
        text = str(passage.get("text") or "").strip()
        service = str(passage.get("service") or "").strip()
        line = f"{service}: {text}" if service and service not in text else text
        if text and line not in lines:
            lines.append(line)
    if not lines:
        return answer
    return "\n".join(lines) + "\n" + _EXPLAIN_LIMIT


def _benefit_only(answer: str, passages: list[dict]) -> bool:
    descriptions = [
        str(passage.get("text") or "").strip()
        for passage in passages
        if passage.get("kind") == "description" and str(passage.get("text") or "").strip()
    ]
    if not descriptions or any(text in answer for text in descriptions):
        return False
    if any(label in answer for label in _QUOTE_INTRO.values()):
        return True
    benefits = [
        str(passage.get("text") or "").strip()
        for passage in passages
        if passage.get("kind") == "benefit" and str(passage.get("text") or "").strip()
    ]
    return any(text in answer for text in benefits)


def _grounded(parsed: dict, citations: list[dict], passages: list[dict]) -> bool:
    answer = str(parsed.get("answer") or "")
    if _is_refusal(answer):
        return False
    if parsed.get("supported") is False and not figure_tokens(answer):
        return False
    if not quotes_from_passages(citations, passages):
        return False
    return figures_supported(answer, citations)


def _membership_reply(answer: str, catalog, fund: str, language: str, *, locked: bool) -> str:
    """Use the model's sentence when it does not quote another fund. Otherwise use the prompt sentence."""
    text = answer.strip()
    floor = MEMBERSHIP_LOCKED.get(language, MEMBERSHIP_LOCKED["en"]) if locked else MEMBERSHIP_HOLD.get(language, MEMBERSHIP_HOLD["en"])
    if not text or (_HEBREW.search(text) and language == "en") or (language == "he" and not _HEBREW.search(text)):
        return floor
    for record in catalog.benefits:
        if record.fund != fund and record.text and record.text in text:
            return floor
    return text


_NO_FIGURE = NO_FIGURE
_QUOTE_INTRO = QUOTE_INTRO


def _is_refusal(answer: str) -> bool:
    folded = " ".join(answer.casefold().split())
    if "does not support that figure" in folded or "אינו כולל את הנתון" in folded:
        return True
    return any(phrase.casefold() in folded for phrase in _NO_FIGURE.values())


def _visible_answer(answer: str, citations: list[dict], passages: list[dict], grounded: bool, language: str, mode: str) -> str:
    """A quote list is the response. The refusal sentence appears only when no cell was selected."""
    if grounded and answer and not _is_refusal(answer):
        return answer
    lines = _quote_lines(citations, passages)
    if not lines and mode in {"named", "domain", "nearest"}:
        lines = _passage_lines(passages)
    if lines:
        intro = _QUOTE_INTRO.get(language, _QUOTE_INTRO["en"])
        return intro + "\n" + "\n".join(lines)
    return _NO_FIGURE.get(language, _NO_FIGURE["en"])


def _passage_lines(passages: list[dict]) -> list[str]:
    benefits = [passage for passage in passages if passage.get("kind") == "benefit"]
    lines = []
    for passage in benefits or passages:
        text = str(passage.get("text") or "").strip()
        if not text:
            continue
        service = str(passage.get("service") or "").strip()
        line = f"{service}: {text}" if service and service not in text else text
        if line not in lines:
            lines.append(line)
    return lines


_HEBREW = re.compile(r"[\u0590-\u05FF]")
_HEBREW_PHRASE = re.compile(r"[\u0590-\u05FF]+(?:\s+[\u0590-\u05FF]+)*")
_FIGURE_SPAN = re.compile(r"חינם|\d+(?:\.\d+)?\s*%|\d+(?:\.\d+)?\s*₪|₪\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?")


async def to_english(chat, text: str, trace: dict | None = None, progress=None) -> str:
    """An English session shows no Hebrew. Known fund, tier, and gender names are replaced here."""
    spoken = speak_english(text)
    if not spoken or not _HEBREW.search(spoken):
        return spoken
    await report_stage(progress, "translate")
    return await _english_answer(chat, spoken, trace if trace is not None else {})


async def _english_answer(chat, hebrew: str, trace: dict) -> str:
    """Translate, and if that call fails keep the figures in English instead of leaving Hebrew."""
    try:
        text, dropped = await _translate_validated(chat, hebrew)
    except UpstreamError as exc:
        if not trace.get("errorClass"):
            trace["errorClass"] = error_class(exc)
        return english_without_hebrew(hebrew)
    if _HEBREW.search(text or ""):
        text = english_without_hebrew(text)
        dropped = True
    if dropped and not trace.get("errorClass"):
        trace["errorClass"] = "translation"
    return text


def english_without_hebrew(text: str) -> str:
    """Drop Hebrew letters after putting the validated figures back in English."""
    spoken = speak_english(text or "")
    shielded, displays = _shield_figures(spoken)
    restored = _restore_figures(shielded, displays)
    cleaned = _drop_hebrew(restored)
    return cleaned or "The wording could not be translated."


_BENEFIT_WORDS = (
    ("טיפולים בשנה", "treatments a year"),
    ("פעמיים בשנה", "twice a year"),
    ("פעם בשנה", "once a year"),
    ("כל חצי שנה", "every six months"),
    ("חצי שנה", "six months"),
    ("כל שנתיים", "every two years"),
    ("שנה וחצי", "a year and a half"),
    ("כל חודש", "every month"),
    ("כל רבעון", "every quarter"),
    ("עד גיל", "up to age"),
    ("בדיקת שדה ראייה", "a visual field test"),
    ("הנחה", "discount"),
    ("כיסוי", "coverage"),
    ("כולל", "including"),
    ("חינם", "free"),
    ("טיפולים", "treatments"),
    ("טיפול", "treatment"),
    ("פגישות", "visits"),
    ("שנתיים", "two years"),
    ("בשנה", "a year"),
    ("פעמיים", "twice"),
    ("שנים", "years"),
    ("שנה", "a year"),
    ("חודש", "a month"),
    ("פעם", "once"),
    ("גיל", "age"),
    ("עד", "up to"),
)


def _known_hebrew() -> list[tuple[str, str]]:
    """Hebrew service titles and deduction words, longest first, with an English name."""
    names: dict[str, str] = {}
    for english, hebrew in SERVICE_ALIASES:
        current = names.get(hebrew, "")
        if len(english) > len(current):
            names[hebrew] = english
    for english, hebrew in DOMAIN_ALIASES.items():
        names.setdefault(hebrew, english)
    for hebrew, english in _BENEFIT_WORDS:
        names.setdefault(hebrew, english)
    return sorted(names.items(), key=lambda item: len(item[0]), reverse=True)


_KNOWN_HEBREW = _known_hebrew()


def _apply_known_names(text: str) -> str:
    updated = text
    for hebrew, english in _KNOWN_HEBREW:
        if hebrew not in updated:
            continue
        updated = re.sub(
            rf"(?<![\u0590-\u05FF]){re.escape(hebrew)}(?![\u0590-\u05FF])",
            english,
            updated,
        )
    return updated


def _drop_hebrew(text: str) -> str:
    """Keep service names and deduction words. Only an unknown Hebrew phrase becomes 'this benefit'."""
    if not text or not _HEBREW.search(text):
        return text
    named = _apply_known_names(text)
    return "\n".join(_drop_hebrew_line(line) for line in named.split("\n")).strip()


def _drop_hebrew_line(line: str) -> str:
    if not _HEBREW.search(line):
        return re.sub(r"[ \t]{2,}", " ", line).strip()
    cleaned = _HEBREW_PHRASE.sub("\u0000", line)
    cleaned = _HEBREW.sub("", cleaned)
    cleaned = re.sub(r"(?:\u0000[\s,;:.\-–()\"'/]*)+", " this benefit ", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip(" \t,;:-")


async def _translate_validated(chat, hebrew: str) -> tuple[str, bool]:
    """Translate the words. The validated figures are written back into the English text."""
    if not hebrew or not _HEBREW.search(hebrew):
        return hebrew, False
    shielded, displays = _shield_figures(hebrew)
    parsed = await json_turn(chat, translate_messages(shielded), GPT_DEPLOYMENT)
    restored = _restore_figures(str((parsed or {}).get("translation") or "").strip(), displays)
    if not restored:
        parsed = await json_turn(
            chat,
            translate_messages(shielded, "Translate every Hebrew word, including each treatment name."),
            GPT_DEPLOYMENT,
        )
        restored = _restore_figures(str((parsed or {}).get("translation") or "").strip(), displays)
    if restored and not _HEBREW.search(restored):
        return restored, False
    if not restored:
        restored = _restore_figures(shielded, displays)
    replaced, still_hebrew = await _replace_hebrew(chat, restored)
    if still_hebrew or _HEBREW.search(replaced or ""):
        return _drop_hebrew(replaced), True
    return replaced, False


async def _replace_hebrew(chat, text: str) -> tuple[str, bool]:
    """Any Hebrew still in an English reply is sent back and replaced."""
    for _ in range(3):
        phrases = _hebrew_phrases(text)
        if not phrases:
            return text, False
        parsed = await json_turn(chat, phrase_messages(phrases), GPT_DEPLOYMENT)
        mapping = parsed.get("translations") if isinstance(parsed, dict) else None
        if not isinstance(mapping, dict):
            break
        updated = text
        for phrase in sorted(phrases, key=len, reverse=True):
            english = str(mapping.get(phrase) or "").strip()
            if english and not _HEBREW.search(english):
                updated = updated.replace(phrase, english)
        if updated == text:
            break
        text = updated
    return text, bool(_HEBREW.search(text or ""))


def _hebrew_phrases(text: str) -> list[str]:
    phrases = []
    for match in _HEBREW_PHRASE.finditer(text or ""):
        phrase = re.sub(r"\s+", " ", match.group(0)).strip()
        if phrase and phrase not in phrases:
            phrases.append(phrase)
    return phrases


def _shield_figures(text: str) -> tuple[str, list[str]]:
    displays: list[str] = []

    def replace(match: re.Match) -> str:
        raw = re.sub(r"\s+", " ", match.group(0)).strip()
        displays.append("free" if raw == "חינם" else raw)
        return f"[[{len(displays) - 1}]]"

    return _FIGURE_SPAN.sub(replace, text), displays


def _restore_figures(translated: str, displays: list[str]) -> str:
    if not translated:
        return ""
    text = translated
    missing = []
    for index, display in enumerate(displays):
        marker = f"[[{index}]]"
        if marker in text:
            text = text.replace(marker, display)
        else:
            missing.append(display)
    text = _drop_invented_figures(text, displays)
    if missing:
        text = text.rstrip() + "\n" + "\n".join(missing)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def _drop_invented_figures(text: str, displays: list[str]) -> str:
    allowed = {re.sub(r"\s+", "", item) for item in displays}

    def replace(match: re.Match) -> str:
        raw = match.group(0)
        if raw == "חינם":
            return "free" if "free" in allowed else ""
        if re.sub(r"\s+", "", raw) in allowed:
            return raw
        return ""

    return _FIGURE_SPAN.sub(replace, text)


def _quote_lines(citations: list[dict], passages: list[dict]) -> list[str]:
    blobs = [re.sub(r"\s+", "", passage.get("text", "")) for passage in passages]
    lines = []
    for citation in citations:
        quote = str(citation.get("quote") or "").strip()
        compact = re.sub(r"\s+", "", quote)
        if not compact or not any(compact in blob for blob in blobs):
            continue
        service = str(citation.get("service") or "").strip()
        if service and service not in quote:
            lines.append(f"{service}: {quote}")
        else:
            lines.append(quote)
    return lines


def _citations(parsed: dict) -> list[dict]:
    raw = parsed.get("citations") or []
    citations = []
    if not isinstance(raw, list):
        return citations
    for item in raw:
        if not isinstance(item, dict):
            continue
        citations.append(
            {
                "file": str(item.get("file") or ""),
                "service": str(item.get("service") or ""),
                "tier": str(item.get("tier") or ""),
                "quote": str(item.get("quote") or ""),
            }
        )
    return citations


def _passage(record) -> dict:
    return {
        "kind": record.kind,
        "file": record.file,
        "domain": record.domain,
        "service": record.service,
        "fund": record.fund,
        "tier": record.tier,
        "text": record.text,
    }
