"""Chat UI. Run: streamlit run phase2/ui.py"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phase2.browser_store import browser_store, persisted_theme, remember_theme
from phase2.profile import retain_profile, with_english_names
from phase2.prompts import PROVIDER_HOLD
from phase2.turn import details_are_final

API_URL = os.environ.get("PHASE2_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Health fund benefits", layout="centered", initial_sidebar_state="collapsed")


THEMES = {
    "white": {
        "page": "#ffffff",
        "text": "#161616",
        "muted": "#4d4d4d",
        "surface": "#f3f3f3",
        "border": "#c8c8c8",
        "primary_bg": "#161616",
        "primary_text": "#ffffff",
        "secondary_bg": "#ffffff",
        "secondary_text": "#161616",
        "control_fill": "#ffffff",
        "control_border": "#161616",
        "control_mark": "#161616",
    },
    "black": {
        "page": "#111111",
        "text": "#f5f5f5",
        "muted": "#c6c6c6",
        "surface": "#1c1c1c",
        "border": "#3d3d3d",
        "primary_bg": "#f5f5f5",
        "primary_text": "#111111",
        "secondary_bg": "#1c1c1c",
        "secondary_text": "#f5f5f5",
        "control_fill": "#111111",
        "control_border": "#f5f5f5",
        "control_mark": "#f5f5f5",
    },
}


def _theme_name() -> str:
    return persisted_theme("black")


def _page_style(theme: str) -> None:
    color = THEMES[theme]
    mark = color["control_mark"].replace("#", "%23")
    running_filter = "none" if theme == "white" else "invert(1)"
    st.markdown(
        f"""
        <style>
        [data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"],
        [data-testid="collapsedControl"],
        [data-testid="stAppDeployButton"],
        [data-testid="stMainMenu"] {{
            display: none !important;
        }}
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stMain"],
        [data-testid="stBottom"],
        [data-testid="stBottom"] > div,
        [data-testid="stBottomBlockContainer"],
        [data-testid="stDialog"] {{
            background-color: {color["page"]} !important;
            color: {color["text"]} !important;
        }}
        [data-testid="stDecoration"] {{
            background-image: none !important;
            background-color: {color["border"]} !important;
        }}
        .stApp h1, .stApp h2, .stApp h3,
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stChatMessage"] p {{
            color: {color["text"]} !important;
        }}
        [data-testid="stCaptionContainer"] p {{
            color: {color["muted"]} !important;
        }}
        [role="tooltip"],
        [data-testid="stTooltipContent"] {{
            background-color: {color["text"]} !important;
            color: {color["page"]} !important;
        }}
        [role="tooltip"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stTooltipContent"] p {{
            background-color: transparent !important;
            color: {color["page"]} !important;
        }}
        [data-testid="stChatMessage"] {{
            background-color: {color["surface"]} !important;
            color: {color["text"]} !important;
        }}
        [data-testid="stChatInput"],
        [data-testid="stChatInput"] textarea {{
            background-color: {color["surface"]} !important;
            color: {color["text"]} !important;
            border-color: {color["border"]} !important;
        }}
        [data-testid="stAlert"],
        [data-testid="stStatusWidget"] {{
            background-color: {color["surface"]} !important;
            color: {color["text"]} !important;
        }}
        [data-testid="stAlert"] * {{
            color: {color["text"]} !important;
        }}
        [data-testid="stStatusWidget"] img {{
            filter: {running_filter} !important;
            opacity: 1 !important;
        }}
        [data-testid="stStatusWidget"] label {{
            color: {color["text"]} !important;
        }}
        [data-testid="stMain"] [data-testid="stBaseButton-primary"],
        [data-testid="stDialog"] [data-testid="stBaseButton-primary"] {{
            background-color: {color["primary_bg"]} !important;
            border: 1px solid {color["primary_bg"]} !important;
        }}
        [data-testid="stMain"] [data-testid="stBaseButton-primary"],
        [data-testid="stMain"] [data-testid="stBaseButton-primary"] *,
        [data-testid="stDialog"] [data-testid="stBaseButton-primary"],
        [data-testid="stDialog"] [data-testid="stBaseButton-primary"] * {{
            color: {color["primary_text"]} !important;
        }}
        [data-testid="stMain"] [data-testid="stBaseButton-secondary"],
        [data-testid="stDialog"] [data-testid="stBaseButton-secondary"] {{
            background-color: {color["secondary_bg"]} !important;
            border: 1px solid {color["border"]} !important;
        }}
        [data-testid="stMain"] [data-testid="stBaseButton-secondary"],
        [data-testid="stMain"] [data-testid="stBaseButton-secondary"] *,
        [data-testid="stDialog"] [data-testid="stBaseButton-secondary"],
        [data-testid="stDialog"] [data-testid="stBaseButton-secondary"] * {{
            color: {color["secondary_text"]} !important;
        }}
        .st-key-restart_conversation {{
            position: fixed !important;
            top: 7.55rem !important;
            left: min(calc(100vw - 8.225rem), calc(50vw + 24.775rem)) !important;
            right: auto !important;
            width: 2.15rem !important;
            height: 2.15rem !important;
            z-index: 1000 !important;
            margin: 0 !important;
            background: transparent !important;
        }}
        .st-key-theme_switch {{
            position: fixed !important;
            top: 3.85rem !important;
            left: min(calc(100vw - 8.225rem), calc(50vw + 24.775rem)) !important;
            right: auto !important;
            width: 2.15rem !important;
            height: 2.15rem !important;
            z-index: 1000 !important;
            margin: 0 !important;
            background: transparent !important;
        }}
        .st-key-restart_conversation button,
        .st-key-theme_switch button {{
            width: 2.15rem !important;
            height: 2.15rem !important;
            min-width: 2.15rem !important;
            min-height: 2.15rem !important;
            padding: 0 !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            border-radius: 999px !important;
            background-color: {color["secondary_bg"]} !important;
            color: {color["secondary_text"]} !important;
            border: 1px solid {color["border"]} !important;
        }}
        .st-key-restart_conversation button p,
        .st-key-theme_switch button p {{
            display: none !important;
        }}
        .st-key-restart_conversation button *,
        .st-key-theme_switch button * {{
            color: {color["secondary_text"]} !important;
        }}
        .st-key-restart_conversation [data-testid="stIconMaterial"],
        .st-key-theme_switch [data-testid="stIconMaterial"] {{
            font-size: 1.15rem;
        }}
        label[data-baseweb="radio"] > div:first-child {{
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            box-sizing: border-box !important;
            background-color: {color["control_fill"]} !important;
            border: 1.5px solid {color["control_border"]} !important;
            box-shadow: none !important;
        }}
        label[data-baseweb="radio"] > div:first-child > div {{
            width: 8px !important;
            height: 8px !important;
            margin: 0 !important;
            background-color: transparent !important;
            border-radius: 50% !important;
        }}
        label[data-baseweb="radio"]:has(input:checked) > div:first-child > div {{
            background-color: {color["control_mark"]} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _theme_button(theme: str) -> None:
    target = "white" if theme == "black" else "black"
    icon = ":material/light_mode:" if theme == "white" else ":material/dark_mode:"
    if st.button("", icon=icon, key="theme_switch", type="tertiary"):
        remember_theme(target)
        st.session_state["phase2_theme_refresh"] = True


def _blank(language: str) -> dict:
    return {
        "history": [],
        "profile": {},
        "phase": "collect",
        "confirmed": False,
        "language": "he" if language == "he" else "en",
        "pendingQuestion": "",
        "detailsSet": False,
        "qaStart": 0,
    }


@st.dialog("Restart conversation")
def _confirm_restart(english: bool) -> None:
    st.write("All the conversation will be erased." if english else "כל השיחה תימחק.")
    confirm, cancel = st.columns(2)
    if confirm.button("Confirm" if english else "אישור", type="primary", use_container_width=True):
        st.session_state["phase2_pending_clear"] = _blank("en" if english else "he")
        st.rerun()
    if cancel.button("Cancel" if english else "ביטול", use_container_width=True):
        st.rerun()


def _session(raw) -> dict | None:
    if not isinstance(raw, dict):
        return None
    phase = raw.get("phase")
    history = raw.get("history")
    profile = raw.get("profile")
    history = [item for item in history if isinstance(item, dict)] if isinstance(history, list) else []
    final = details_are_final(history, bool(raw.get("detailsSet")) or (phase == "qa" and bool(raw.get("confirmed"))))
    return {
        "history": history,
        "profile": dict(profile) if isinstance(profile, dict) else {},
        "phase": "qa" if final else (phase if phase in {"collect", "confirm", "qa"} else "collect"),
        "confirmed": True if final else bool(raw.get("confirmed")),
        "language": "he" if raw.get("language") == "he" else "en",
        "pendingQuestion": str(raw.get("pendingQuestion") or ""),
        "detailsSet": final,
        "qaStart": raw.get("qaStart") if isinstance(raw.get("qaStart"), int) and raw.get("qaStart") > 0 else 0,
    }


_STAGE_LABELS = {
    "en": {
        "collect": "Collecting your details",
        "validate": "Checking the values you sent",
        "confirm": "Checking your confirmation",
        "retrieve": "Looking up benefits",
        "order": "Ordering the matching benefits",
        "answer": "Writing the answer",
        "translate": "Translating into English",
        "log": "Saving the activity record",
    },
    "he": {
        "collect": "אוסף את הפרטים",
        "validate": "בודק את הערכים שנשלחו",
        "confirm": "בודק את האישור",
        "retrieve": "מחפש הטבות",
        "order": "מסדר את ההטבות המתאימות",
        "answer": "כותב את התשובה",
        "translate": "מתרגם לאנגלית",
        "log": "שומר את רשומת הפעילות",
    },
}


def _stage_label(stage: str, english: bool) -> str:
    labels = _STAGE_LABELS["en" if english else "he"]
    return labels.get(stage, "Working on your message" if english else "מעבד את ההודעה")


def _payload(state: dict, message: str) -> dict:
    final = details_are_final(state.get("history") or [], bool(state.get("detailsSet")))
    phase = "qa" if final else state["phase"]
    confirmed = True if final else (
        state["phase"] == "confirm" or (state["phase"] == "qa" and state["confirmed"])
    )
    return {
        "phase": phase,
        "language": state["language"],
        "confirmed": confirmed,
        "detailsSet": final,
        "qaStart": int(state.get("qaStart") or 0),
        "profile": state["profile"],
        "history": _sent_history(state),
        "message": message,
        "pendingQuestion": state.get("pendingQuestion") or "",
    }


def _sent_history(state: dict) -> list[dict]:
    """The model sees role and content. detailsFinal stays on the request so a lost detailsSet flag can be recovered."""
    sent = []
    for item in state["history"]:
        if not isinstance(item, dict) or item.get("role") not in {"user", "assistant"}:
            continue
        row = {"role": item.get("role"), "content": str(item.get("content") or "")}
        if item.get("detailsFinal") is True:
            row["detailsFinal"] = True
        sent.append(row)
    return sent


class _StreamMissing(Exception):
    """The running service has no stage stream. The JSON route is used instead."""


def _read_stream(payload: dict, on_stage) -> dict:
    body = None
    with httpx.stream("POST", f"{API_URL}/v1/chat/stream", json=payload, timeout=60) as response:
        if response.status_code == 404:
            raise _StreamMissing()
        response.raise_for_status()
        for line in response.iter_lines():
            if not line or line.startswith(":"):
                continue
            data = line[5:].strip() if line.startswith("data:") else line.strip()
            if not data:
                continue
            event = json.loads(data)
            kind = event.get("type")
            if kind == "progress":
                on_stage(str(event.get("stage") or ""))
            elif kind == "result" and isinstance(event.get("body"), dict):
                body = event["body"]
            elif kind == "error":
                raise httpx.HTTPError(str(event.get("message") or "The benefit service is unavailable."))
    if not isinstance(body, dict):
        raise httpx.HTTPError("The benefit service returned no reply.")
    return body


def _read_json(payload: dict) -> dict:
    response = httpx.post(f"{API_URL}/v1/chat", json=payload, timeout=60)
    response.raise_for_status()
    body = response.json()
    if not isinstance(body, dict):
        raise httpx.HTTPError("The benefit service returned no reply.")
    return body


def _submit(state: dict, message: str, on_stage) -> dict:
    payload = _payload(state, message)
    final = bool(payload["detailsSet"])
    phase = payload["phase"]
    try:
        body = _read_stream(payload, on_stage)
    except _StreamMissing:
        on_stage("retrieve" if payload["phase"] == "qa" else "collect")
        body = _read_json(payload)
    assistant = {"role": "assistant", "content": body.get("assistantMessage", "")}
    history = [
        *state["history"],
        {"role": "user", "content": message},
        assistant,
    ]
    stayed = final or details_are_final(history, False) or (
        (body.get("phase") or phase) == "qa" and bool(body.get("confirmed"))
    )
    if stayed:
        assistant["detailsFinal"] = True
    if stayed and not final:
        saved_start = len(history)
    elif stayed:
        saved_start = int(state.get("qaStart") or 0)
    else:
        saved_start = 0
    return {
        "history": history,
        "profile": retain_profile(state["profile"], body.get("profile")),
        "phase": "qa" if stayed else (body.get("phase") or state["phase"]),
        "confirmed": True if stayed else bool(body.get("confirmed")),
        "language": state["language"],
        "pendingQuestion": "" if stayed else (body.get("pendingQuestion") or ""),
        "detailsSet": stayed,
        "qaStart": saved_start,
    }


def _restart_button(english: bool) -> bool:
    return st.button(
        "",
        icon=":material/restart_alt:",
        key="restart_conversation",
        help="Restart conversation" if english else "התחל שיחה מחדש",
        type="tertiary",
    )


def _render_chrome(state: dict, theme: str) -> dict:
    """Language, restart, and the page title. Called once so those widgets are not registered twice."""
    english = state["language"] == "en"
    state["language"] = st.radio(
        "Language / שפה",
        options=["en", "he"],
        format_func=lambda code: "English" if code == "en" else "עברית",
        horizontal=True,
        index=0 if english else 1,
    )
    english = state["language"] == "en"
    _theme_button(theme)
    if _restart_button(english):
        _confirm_restart(english)
    st.title("Health fund benefits" if english else "הטבות קופת החולים")
    return state


def _paint_transcript(state: dict) -> None:
    for item in state["history"]:
        role = item.get("role") if item.get("role") in {"user", "assistant"} else "assistant"
        with st.chat_message(role):
            for line in str(item.get("content", "")).split("\n"):
                st.write(line if line else " ")


def _working_state(loaded: dict) -> dict:
    return {
        "history": list(loaded["history"]),
        "profile": dict(loaded["profile"]),
        "phase": loaded["phase"],
        "confirmed": loaded["confirmed"],
        "language": loaded["language"],
        "pendingQuestion": loaded.get("pendingQuestion") or "",
        "detailsSet": loaded["detailsSet"],
        "qaStart": loaded["qaStart"],
    }


def main() -> None:
    theme = _theme_name()
    _page_style(theme)
    pending = _session(st.session_state.get("phase2_pending_clear"))
    loaded = _session(st.session_state.get("phase2_session"))
    if loaded is None and pending is None:
        browser_store(save=None, key="phase2_session")
        st.caption("Loading the saved chat from this browser.")
        st.chat_input("Message")
        return
    wiping = pending is not None and pending != loaded
    if wiping:
        loaded = pending
    elif pending is not None:
        st.session_state.pop("phase2_pending_clear", None)
    status_slot = st.empty()
    state = _working_state(loaded)
    if not wiping:
        state["profile"] = with_english_names(state["profile"])
    state = _render_chrome(state, theme)
    chat_slot = st.empty()
    with chat_slot.container():
        _paint_transcript(state)
    message = st.chat_input("Message" if state["language"] == "en" else "הודעה")
    if message and not wiping:
        english = state["language"] == "en"
        try:
            with status_slot.container():
                with st.status("Working on your message…" if english else "מעבד את ההודעה…", expanded=False) as status:
                    seen: list[str] = []

                    def on_stage(stage: str, status=status, english=english, seen=seen) -> None:
                        label = _stage_label(stage, english)
                        status.update(label=label)
                        if stage not in seen:
                            seen.append(stage)
                            status.write(label)

                    state = _submit(state, message, on_stage)
                    status.update(label="Done" if english else "הסתיים", state="complete")
        except httpx.HTTPError:
            st.error(PROVIDER_HOLD["en" if english else "he"])
            browser_store(save=None, key="phase2_session")
            return
        if not wiping:
            state["profile"] = with_english_names(state["profile"])
        with chat_slot.container():
            _paint_transcript(state)
    if wiping:
        state = _blank(state["language"])
        st.session_state["phase2_pending_clear"] = state
    browser_store(save=state if wiping or state != loaded else None, key="phase2_session")
    if st.session_state.pop("phase2_theme_refresh", False):
        st.rerun()


if __name__ == "__main__":
    main()
else:
    main()
