"""Streamlit UI for phase 1. Run: streamlit run phase1/app.py"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

logging.getLogger("azure").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phase1.credentials import AzureCredentials, from_env
from phase1.errors import ExtractionError
from phase1.manual_edit import begin_edit, save_edit
from phase1.pipeline import extract_document
from phase1.schema import apply_output_language, leaf_paths, translate_path
from phase1.stats_store import (
    SHARE_EMAIL,
    aggregate,
    clear_runs,
    load_runs,
    mailto_link,
    record_run,
)
from phase1.ui_text import UI, language_name
from phase2.browser_store import persisted_theme, remember_theme

st.set_page_config(page_title="Form extraction", layout="centered", initial_sidebar_state="collapsed")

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
    return persisted_theme("white")


def _page_style(theme: str) -> None:
    color = THEMES[theme]
    running_filter = "none" if theme == "white" else "invert(1)"
    mark = color["control_mark"].replace("#", "%23")
    check = (
        "data:image/svg+xml,"
        "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 12 10'%3E"
        f"%3Cpath d='M1 5.2 L4.2 8.2 L11 1.2' fill='none' stroke='{mark}' "
        "stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'/%3E"
        "%3C/svg%3E"
    )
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
        [data-testid="stMain"] {{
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
        [data-testid="stCaptionContainer"] p {{
            color: {color["text"]} !important;
        }}
        [data-testid="stCaptionContainer"] p {{
            color: {color["muted"]} !important;
        }}
        [data-testid="stMain"] [data-testid="stBaseButton-primary"],
        [data-testid="stMain"] [data-testid="stBaseButton-primaryFormSubmit"] {{
            background-color: {color["primary_bg"]} !important;
            border: 1px solid {color["primary_bg"]} !important;
        }}
        [data-testid="stMain"] [data-testid="stBaseButton-primary"],
        [data-testid="stMain"] [data-testid="stBaseButton-primary"] *,
        [data-testid="stMain"] [data-testid="stBaseButton-primaryFormSubmit"],
        [data-testid="stMain"] [data-testid="stBaseButton-primaryFormSubmit"] * {{
            color: {color["primary_text"]} !important;
        }}
        [data-testid="stMain"] [data-testid="stBaseButton-secondary"],
        [data-testid="stMain"] [data-testid="stBaseButton-secondaryFormSubmit"] {{
            background-color: {color["secondary_bg"]} !important;
            border: 1px solid {color["border"]} !important;
        }}
        [data-testid="stMain"] [data-testid="stBaseButton-secondary"],
        [data-testid="stMain"] [data-testid="stBaseButton-secondary"] *,
        [data-testid="stMain"] [data-testid="stBaseButton-secondaryFormSubmit"],
        [data-testid="stMain"] [data-testid="stBaseButton-secondaryFormSubmit"] *,
        [data-testid="stMain"] [data-testid="stBaseLinkButton-secondary"],
        [data-testid="stMain"] [data-testid="stBaseLinkButton-secondary"] * {{
            color: {color["secondary_text"]} !important;
        }}
        [data-testid="stMain"] [data-testid="stBaseLinkButton-secondary"] {{
            background-color: {color["secondary_bg"]} !important;
            border: 1px solid {color["border"]} !important;
        }}
        [data-testid="stTable"] table {{
            background-color: {color["page"]} !important;
            color: {color["text"]} !important;
        }}
        [data-testid="stTable"] th,
        [data-testid="stTable"] td {{
            background-color: {color["page"]} !important;
            color: {color["text"]} !important;
            border-color: {color["border"]} !important;
        }}
        [data-testid="stTable"] thead th {{
            background-color: {color["surface"]} !important;
        }}
        [data-testid="stTable"] .blank,
        [data-testid="stTable"] .row_heading {{
            display: none !important;
        }}
        [data-testid="stMain"] [data-testid="stBaseButton-primary"]:hover,
        [data-testid="stMain"] [data-testid="stBaseButton-secondary"]:hover {{
            filter: brightness(0.92);
        }}
        [data-testid="stFileUploader"],
        [data-testid="stFileUploaderDropzone"],
        [data-testid="stExpander"] details,
        [data-testid="stAlert"],
        [data-testid="stCode"],
        [data-testid="stJson"],
        [data-testid="stStatusWidget"] {{
            background-color: {color["surface"]} !important;
            color: {color["text"]} !important;
            border-color: {color["border"]} !important;
        }}
        [data-testid="stAlert"] *,
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary span,
        [data-testid="stCode"] pre,
        [data-testid="stCode"] code,
        [data-testid="stJson"],
        [data-testid="stJson"] * {{
            color: {color["text"]} !important;
        }}
        [data-testid="stCode"] pre,
        [data-testid="stCode"] pre div,
        [data-testid="stCode"] code {{
            background: {color["surface"]} !important;
            background-color: {color["surface"]} !important;
            color: {color["text"]} !important;
        }}
        [data-testid="stCode"] span,
        [data-testid="stCode"] .token {{
            color: {color["text"]} !important;
            background: transparent !important;
            background-color: transparent !important;
        }}
        [data-testid="stCodeCopyButton"] {{
            color: {color["text"]} !important;
        }}
        [data-testid="stJson"],
        [data-testid="stJson"] .react-json-view {{
            background: {color["surface"]} !important;
            background-color: {color["surface"]} !important;
            color: {color["text"]} !important;
        }}
        [data-testid="stJson"] span,
        [data-testid="stJson"] div {{
            color: {color["text"]} !important;
            background-color: transparent !important;
        }}
        [data-testid="stTextArea"] textarea,
        [data-testid="stTextArea"] [data-baseweb="textarea"],
        [data-testid="stTextArea"] [data-baseweb="base-input"] {{
            background-color: {color["page"]} !important;
            color: {color["text"]} !important;
            -webkit-text-fill-color: {color["text"]} !important;
        }}
        [data-testid="stStatusWidget"] img {{
            filter: {running_filter} !important;
            opacity: 1 !important;
        }}
        [data-testid="stStatusWidget"] label {{
            color: {color["text"]} !important;
        }}
        [data-testid="stMetric"] {{
            background-color: {color["surface"]};
            border: 1px solid {color["border"]};
            border-radius: 0.5rem;
            padding: 0.55rem 0.75rem;
        }}
        [data-testid="stMetricLabel"] p,
        [data-testid="stMetricValue"] {{
            color: {color["text"]} !important;
        }}
        [data-testid="stMain"] textarea,
        [data-testid="stMain"] [data-baseweb="input"],
        [data-testid="stMain"] [data-baseweb="input"] input {{
            background-color: {color["page"]} !important;
            color: {color["text"]} !important;
            border-color: {color["border"]} !important;
        }}
        .st-key-debug_mode {{
            position: fixed;
            bottom: 1rem;
            left: 1rem;
            z-index: 1000;
            width: fit-content !important;
            max-width: 14rem;
            margin: 0 !important;
            background: {color["surface"]};
            color: {color["text"]};
            border: 1px solid {color["border"]};
            border-radius: 0.5rem;
            padding: 0.15rem 0.55rem 0.15rem 0.35rem;
        }}
        .st-key-debug_mode [data-testid="stCheckbox"] {{
            width: fit-content !important;
        }}
        .st-key-debug_mode label,
        .st-key-debug_mode p {{
            color: {color["text"]} !important;
        }}
        label[data-baseweb="checkbox"] > span {{
            background-color: {color["control_fill"]} !important;
            background-image: none !important;
            border: 1.5px solid {color["control_border"]} !important;
            box-shadow: none !important;
        }}
        label[data-baseweb="checkbox"]:has(input:checked) > span {{
            background-color: {color["control_fill"]} !important;
            background-image: url("{check}") !important;
            background-repeat: no-repeat !important;
            background-position: center !important;
            background-size: 11px 9px !important;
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
        .st-key-theme_switch,
        .st-key-theme_switch [data-testid="stButton"],
        .st-key-theme_switch [data-testid="stButton"] > div {{
            display: flex !important;
            justify-content: flex-end !important;
            width: 100% !important;
            background: transparent !important;
        }}
        .st-key-theme_switch button {{
            width: 2.15rem !important;
            height: 2.15rem !important;
            min-width: 2.15rem !important;
            min-height: 2.15rem !important;
            margin-left: auto !important;
            padding: 0 !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            border-radius: 999px !important;
            background-color: {color["secondary_bg"]} !important;
            color: {color["secondary_text"]} !important;
            border: 1px solid {color["border"]} !important;
        }}
        .st-key-theme_switch button p {{
            display: none !important;
        }}
        .st-key-theme_switch button * {{
            color: {color["secondary_text"]} !important;
        }}
        .st-key-theme_switch [data-testid="stIconMaterial"] {{
            font-size: 1.15rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    theme = _theme_name()
    _page_style(theme)
    if "result" not in st.session_state:
        st.session_state.result = None
    language_column, theme_column = st.columns([4, 1], vertical_alignment="bottom")
    output_language = language_column.radio(
        "Output language / שפת הפלט",
        options=["en", "he"],
        format_func=lambda code: "English" if code == "en" else "עברית",
        horizontal=True,
    )
    text = UI[output_language]
    target = "black" if theme == "white" else "white"
    icon = ":material/light_mode:" if theme == "white" else ":material/dark_mode:"
    if theme_column.button("", icon=icon, key="theme_switch", type="tertiary"):
        remember_theme(target)
        st.rerun()
    if output_language == "he":
        st.markdown(
            """
            <style>
            [data-testid="stMain"] { direction: rtl; }
            [data-testid="stMain"] input,
            [data-testid="stJson"], pre { direction: ltr; text-align: left; }
            </style>
            """,
            unsafe_allow_html=True,
        )
    st.title(text["title"])
    st.info(text["file_types"])
    credentials = from_env()
    upload = st.file_uploader(text["upload"], type=["pdf", "jpg", "jpeg"])
    if "debug_mode" not in st.session_state:
        st.session_state.debug_mode = False
    debug = bool(st.session_state.debug_mode)
    if st.button(text["extract"], type="primary"):
        _extract(upload, output_language, credentials, text)
    result = st.session_state.result
    if result is not None:
        _show_result(result, output_language, text)
    if debug:
        _debug_panel(text)
    _stats_panel(text)
    st.checkbox(text["debug"], key="debug_mode")


def _progress_key(step: str) -> str:
    if step.startswith("send the file") or step.startswith("receive the Document"):
        return "progress_ocr"
    if "LLM" in step or step.startswith("prepare the LLM"):
        return "progress_model"
    if step.startswith("optional:"):
        return "progress_review"
    if step.startswith("run checks") or step.startswith("publish"):
        return "progress_checks"
    return "progress_file"


def _extract(upload, output_language: str, credentials: AzureCredentials, text: dict) -> None:
    if upload is None:
        st.error(text["need_file"])
        return
    trace: list = []
    with st.status(text["working"], expanded=False) as status:
        def on_step(entry: dict) -> None:
            key = _progress_key(str(entry.get("step", "")))
            status.update(label=text.get(key, text["working"]))

        try:
            result = extract_document(
                upload.getvalue(),
                upload.name,
                output_language,
                credentials,
                trace=trace,
                on_step=on_step,
            )
        except ExtractionError as exc:
            trace.append(
                {
                    "step": "show the error to the user",
                    "code": exc.code,
                    "message": text.get(exc.code, str(exc)),
                    "details": "" if exc.code == "connection" else exc.details,
                }
            )
            _remember_debug("failed", trace)
            status.update(label=text["working_failed"], state="error")
            st.error(text.get(exc.code, str(exc)))
            return
        status.update(label=text["working_done"], state="complete")
    st.session_state.result = result
    st.session_state.edit_record = begin_edit(result.model_json, result.canonical_fields)
    st.session_state.edit_draft = None
    _remember_debug("completed", trace)
    suffix = Path(upload.name).suffix.lower()
    record_run(
        {
            "file_type": "jpg" if suffix in {".jpg", ".jpeg"} else "pdf",
            "detected_language": result.detected_language,
            "output_language": output_language,
            "completeness": result.completeness,
            "accuracy": result.accuracy,
            "ocr_calls": result.ocr_calls,
            "failures": result.failures,
        }
    )


def _show_result(result, output_language: str, text: dict) -> None:
    st.caption(text["disclaimer"])
    left, right = st.columns(2)
    left.metric(text["completeness"], f"{result.completeness:.1%}")
    left.caption(text["filled_fields"].format(filled=result.filled_fields, total=len(leaf_paths())))
    right.metric(text["accuracy"], f"{result.accuracy:.1%}")
    st.caption(text["score_help"])
    if result.grade_notes:
        st.subheader(text["grade_notes"])
        for note in result.grade_notes:
            st.write(_grade_line(note, output_language, text))
    st.write(f"**{text['detected']}:** {language_name(result.detected_language, output_language)}")
    st.write(f"**{text['ocr_calls']}:** {result.ocr_calls}")
    for message in result.display_advice(output_language):
        st.warning(message)
    st.subheader(text["failures"])
    if result.failures:
        st.dataframe(
            [
                {
                    text["field"]: translate_path(item["field"], output_language),
                    text["source"]: text.get(f"source_{item['source']}", item["source"]),
                    text["reason"]: text.get(f"reason_{item['reason']}", item["reason"]),
                }
                for item in result.failures
            ],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.write(text["no_failures"])
    if result.irregular:
        st.subheader(text["nonstandard"])
        st.caption(text["nonstandard_help"])
        st.dataframe(
            [
                {
                    text["field"]: translate_path(item["field"], output_language),
                    text["value"]: item["value"],
                    text["reason"]: text.get(f"format_{item['reason']}", item["reason"]),
                }
                for item in result.irregular
            ],
            hide_index=True,
            use_container_width=True,
        )
    shown = _shown_json(result, output_language)
    st.subheader(text["json"])
    record = st.session_state.get("edit_record") or {}
    if record.get("last_saved") is not None:
        st.caption(text["edit_help"])
    st.json(shown)


def _grade_line(note: dict, output_language: str, text: dict) -> str:
    field_name = translate_path(note.get("field") or "", output_language)
    if note.get("kind") == "authorized":
        return text["note_authorized"].format(
            field=field_name,
            before=note.get("from_digit", ""),
            after=note.get("to_digit", ""),
        )
    confidence = f"{float(note.get('confidence') or 0):.0%}"
    word = note.get("text", "")
    kind = note.get("kind")
    if kind == "used_low":
        return text["note_used_low"].format(word=word, confidence=confidence, field=field_name)
    if kind == "unused_clear":
        return text["note_unused_clear"].format(word=word, confidence=confidence)
    return text["note_unused_low"].format(word=word, confidence=confidence)


def _shown_json(result, output_language: str):
    record = st.session_state.get("edit_record") or {}
    if record.get("last_saved") is not None:
        saved = record["last_saved"]
        if output_language == "he":
            return apply_output_language(saved, "he") if _looks_english(saved) else saved
        return saved
    return result.display_fields(output_language)


def _looks_english(fields: dict) -> bool:
    return "lastName" in fields or "firstName" in fields


def _remember_debug(outcome: str, trace: list) -> None:
    runs = st.session_state.setdefault("debug_runs", [])
    runs.append(
        {
            "at": datetime.now(timezone.utc).strftime("%H:%M:%S"),
            "outcome": outcome,
            "steps": trace,
        }
    )
    del runs[:-3]


def _debug_panel(text: dict) -> None:
    st.subheader(text["debug"])
    st.caption(text["debug_help"])
    record = st.session_state.get("edit_record")
    if record:
        st.markdown(f"**{text['model_json']}**")
        st.code(json.dumps(record["model_json"], ensure_ascii=False, indent=2), language="json")
        st.markdown(f"**{text['edit_json']}**")
        st.caption(text["edit_help"])
        draft = st.session_state.get("edit_draft")
        if draft is None:
            draft = json.dumps(record.get("last_saved") or record["published_json"], ensure_ascii=False, indent=2)
        edited = st.text_area(text["edit_json"], value=draft, height=280)
        if st.button(text["save_json"]):
            try:
                parsed = json.loads(edited)
            except json.JSONDecodeError:
                st.error(text["bad_json"])
            else:
                if not isinstance(parsed, dict):
                    st.error(text["bad_json"])
                else:
                    st.session_state.edit_record = save_edit(record, parsed)
                    st.session_state.edit_draft = edited
                    st.success(text["saved"])
        if record.get("last_saved") is not None:
            st.markdown(f"**{text['last_saved']}**")
            st.code(json.dumps(record["last_saved"], ensure_ascii=False, indent=2), language="json")
    runs = st.session_state.get("debug_runs", [])
    if not runs:
        st.write(text["debug_empty"])
        return
    for run in reversed(runs):
        with st.expander(f"{run['at']}  {run['outcome']}", expanded=False):
            for step in run["steps"]:
                st.markdown(f"**{step.get('step', 'step')}**")
                st.code(json.dumps(step, ensure_ascii=False, indent=2, default=str), language="json")


def _stats_panel(text: dict) -> None:
    shown = st.checkbox(text["show_stats"], value=False)
    if not shown:
        return
    st.subheader(text["stats_title"])
    runs = load_runs()
    summary = aggregate(runs)
    if summary["runs"] == 0:
        st.write(text["no_runs"])
    else:
        one, two, three = st.columns(3)
        one.metric(text["runs"], summary["runs"])
        two.metric(text["mean_completeness"], f"{summary['mean_completeness']:.1%}")
        three.metric(text["mean_accuracy"], f"{summary['mean_accuracy']:.1%}")
        if summary["failure_counts"]:
            st.table(
                [{"failure": key, "count": count} for key, count in sorted(summary["failure_counts"].items())]
            )
    st.link_button(text["share"], mailto_link(runs))
    st.caption(f"{text['future']} ({SHARE_EMAIL})")
    if st.button(text["clear_stats"]):
        clear_runs()
        st.rerun()


if __name__ == "__main__":
    main()
else:
    main()
