"""One chat turn. The service stores nothing about the member."""

from __future__ import annotations

import time
import uuid

from phase2.answer import answer_turn, english_without_hebrew, to_english
from phase2.catalog import Catalog
from phase2.collect import collect_turn, confirm_or_answer
from phase2.ops_log import error_class, record, record_interaction
from phase2.profile import merge_profile, normalize_profile, public_profile
from phase2.prompts import PROVIDER_HOLD
from phase2.turn import GPT_DEPLOYMENT, MINI_DEPLOYMENT, ChatResult, UpstreamError, _confirmation_end, details_are_final, latest_user, qa_history, report_stage, take_message
from phase2.vectors import save_catalog_vector

__all__ = ["GPT_DEPLOYMENT", "MINI_DEPLOYMENT", "UpstreamError", "handle_chat"]


async def handle_chat(
    body: dict,
    *,
    chat,
    embedder,
    catalog: Catalog,
    log_path=None,
    interaction_path=None,
    vector_cache: dict | None = None,
    vector_path=None,
    catalog_sentences: set | None = None,
    progress=None,
) -> ChatResult:
    started = time.perf_counter()
    request_id = str(uuid.uuid4())
    language = body.get("language") if body.get("language") in {"he", "en"} else "en"
    raw_history = [item for item in (body.get("history") or []) if isinstance(item, dict)]
    history = [item for item in (take_message(raw) for raw in raw_history) if item]
    incoming = str(body.get("message") or "").strip()
    if incoming:
        history.append({"role": "user", "content": incoming})
    profile, errors = normalize_profile(merge_profile({}, body.get("profile")))
    phase_in = body.get("phase") if body.get("phase") in {"collect", "confirm", "qa"} else "collect"
    confirmed_in = bool(body.get("confirmed"))
    final = details_are_final(raw_history, bool(body.get("detailsSet")))
    if final and not errors:
        phase_in = "qa"
        confirmed_in = True
        start = int(body.get("qaStart") or 0)
        if start <= 0:
            start = _confirmation_end(raw_history)
        history = qa_history(history, True, start)
    pending = "" if errors else str(body.get("pendingQuestion") or "").strip()
    cache = vector_cache if vector_cache is not None else {}
    remember = None
    if vector_path is not None:
        allowed = catalog_sentences or set()

        def remember(text, vector, path=vector_path, sentences=allowed):
            save_catalog_vector(path, text, vector, sentences)

    noted = {"deployment": MINI_DEPLOYMENT}
    trace = {
        "question": latest_user(history),
        "mode": "",
        "passageCount": 0,
        "errorClass": "",
    }
    try:
        if phase_in == "qa" and confirmed_in and not errors:
            noted["deployment"] = GPT_DEPLOYMENT
            await report_stage(progress, "retrieve")
            result = await answer_turn(
                chat, embedder, catalog, history, profile, language, request_id, cache, trace, remember=remember, locked=final, progress=progress
            )
        elif confirmed_in and not errors and phase_in == "confirm":
            await report_stage(progress, "confirm")
            result = await confirm_or_answer(
                chat, embedder, catalog, history, profile, language, request_id, cache, noted, trace, pending, remember, progress
            )
        else:
            await report_stage(progress, "collect")
            result = await collect_turn(
                chat, history, profile, errors, language, request_id, not errors, incoming, pending, progress
            )
    except Exception as exc:
        if not trace["errorClass"]:
            trace["errorClass"] = error_class(exc)
        result = ChatResult(
            request_id=request_id,
            phase=phase_in,
            assistant_message=PROVIDER_HOLD.get(language, PROVIDER_HOLD["en"]),
            profile=public_profile(profile, include_identity=phase_in != "qa"),
            confirmed=phase_in == "qa" and confirmed_in,
            missing=errors,
            outcome="error",
            pending_question="" if errors or phase_in == "qa" else pending,
        )
    if language == "en":
        try:
            result.assistant_message = await to_english(chat, result.assistant_message, trace, progress)
        except Exception as exc:
            if not trace.get("errorClass"):
                trace["errorClass"] = error_class(exc)
            result.assistant_message = english_without_hebrew(result.assistant_message)
    await report_stage(progress, "log")
    _write(result, language, profile, noted["deployment"], started, log_path, trace, interaction_path)
    return result


def _write(result: ChatResult, language: str, profile: dict, deployment: str, started: float, log_path, trace: dict, interaction_path) -> None:
    passage = result.passages[0] if result.passages else {}
    shown = result.profile or {}
    record(
        result.outcome,
        {
            "requestId": result.request_id,
            "phase": result.phase,
            "outcome": result.outcome,
            "language": language,
            "fund": shown.get("hmo", "") if shown.get("hmo") in {"מכבי", "מאוחדת", "כללית"} else "",
            "tier": shown.get("tier", "") if shown.get("tier") in {"זהב", "כסף", "ארד"} else "",
            "latencyMs": int((time.perf_counter() - started) * 1000),
            "deployment": deployment,
            "file": passage.get("file", ""),
            "service": passage.get("service", ""),
            "errorClass": trace.get("errorClass", ""),
            "rejectedField": result.rejected_field,
            "rejectedReason": result.rejected_reason,
        },
        log_path,
    )
    record_interaction(
        {
            "requestId": result.request_id,
            "question": trace.get("question", ""),
            "answer": result.assistant_message,
            "errorClass": trace.get("errorClass", ""),
            "retrievalMode": trace.get("mode", ""),
            "passageCount": trace.get("passageCount", 0),
            "figureRefused": result.outcome == "refused",
        },
        interaction_path,
    )
