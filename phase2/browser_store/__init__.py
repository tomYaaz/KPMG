"""Read and write the chat session in the browser's localStorage."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

_STORE = components.declare_component(
    "phase2_browser_store",
    path=str(Path(__file__).resolve().parent / "frontend"),
)


def browser_store(*, save: dict | None, key: str):
    """Return the saved session, or write `save` when it is present."""
    return _STORE(save=save, key=key, default=None, height=0)


def browser_theme(*, save: str | None, key: str):
    """Return the saved theme, or write `save` when it is white or black."""
    return _STORE(kind="theme", save=save or "", key=key, default=None, height=0)


def persisted_theme(default: str) -> str:
    """Use the theme saved in this browser. The default is only for a first visit."""
    theme = st.session_state.get("ui_theme")
    if theme in {"white", "black"} and st.session_state.get("ui_theme_chosen"):
        browser_theme(save=theme, key="ui_theme_store")
        return theme
    if theme in {"white", "black"}:
        return theme
    saved = browser_theme(save=None, key="ui_theme_store")
    if saved in {"white", "black"}:
        st.session_state.ui_theme = saved
        st.session_state.ui_theme_chosen = True
        return saved
    if saved == "":
        st.session_state.ui_theme = default
    return default


def remember_theme(theme: str) -> None:
    st.session_state.ui_theme = theme
    st.session_state.ui_theme_chosen = True
