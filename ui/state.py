"""
Centralized Streamlit session_state key management.
All keys defined here — no scattered string literals in components.
"""
from __future__ import annotations

import streamlit as st

from config.settings import Settings, load_settings
from graph.graph_store import GraphStore
from graph.graph_builder import GraphBuilder
from llm.client import LLMClient
from llm.scaledown import ScaledownClient
from query.tiny_index import build_tiny_index


# ── Key constants ─────────────────────────────────────────────────────────────
KEY_STORE       = "graph_store"
KEY_LLM         = "llm_client"
KEY_BUILDER     = "graph_builder"
KEY_SETTINGS    = "settings"
KEY_MESSAGES    = "messages"          # list[dict]
KEY_LAST_CTX    = "last_query_ctx"    # QueryContext | None
KEY_INGESTED    = "ingested_files"    # set[str]
KEY_USE_SCALEDOWN = "use_scaledown"   # bool
KEY_TINY_INDEX  = "tiny_index_cache"  # str | None — rebuilt on new PDF
KEY_METRICS     = "query_metrics"     # list[dict] — per-query stats


def init_session_state() -> None:
    """Initialize all session state keys exactly once."""
    if KEY_SETTINGS not in st.session_state:
        st.session_state[KEY_SETTINGS] = load_settings()

    if KEY_STORE not in st.session_state:
        st.session_state[KEY_STORE] = GraphStore()

    if KEY_LLM not in st.session_state:
        settings: Settings = st.session_state[KEY_SETTINGS]
        st.session_state[KEY_LLM] = LLMClient(settings)

    if KEY_BUILDER not in st.session_state:
        settings = st.session_state[KEY_SETTINGS]
        st.session_state[KEY_BUILDER] = GraphBuilder(
            st.session_state[KEY_STORE],
            st.session_state[KEY_LLM],
            settings,
        )

    if KEY_MESSAGES not in st.session_state:
        st.session_state[KEY_MESSAGES] = []

    if KEY_LAST_CTX not in st.session_state:
        st.session_state[KEY_LAST_CTX] = None

    if KEY_INGESTED not in st.session_state:
        st.session_state[KEY_INGESTED] = set()

    if KEY_USE_SCALEDOWN not in st.session_state:
        # Auto-enable if key is configured
        settings = st.session_state[KEY_SETTINGS]
        st.session_state[KEY_USE_SCALEDOWN] = bool(settings.scaledown_api_key)

    if KEY_TINY_INDEX not in st.session_state:
        st.session_state[KEY_TINY_INDEX] = None

    if KEY_METRICS not in st.session_state:
        st.session_state[KEY_METRICS] = []


def get_store() -> GraphStore:
    return st.session_state[KEY_STORE]


def get_llm() -> LLMClient:
    return st.session_state[KEY_LLM]


def get_builder() -> GraphBuilder:
    return st.session_state[KEY_BUILDER]


def get_settings() -> Settings:
    return st.session_state[KEY_SETTINGS]


def get_messages() -> list[dict]:
    return st.session_state[KEY_MESSAGES]


def add_message(
    role: str,
    content: str,
    citations: list | None = None,
    confidence: float | None = None,
    scaledown_stats: dict | None = None,
) -> None:
    msg: dict = {"role": role, "content": content}
    if citations is not None:
        msg["citations"] = citations
    if confidence is not None:
        msg["confidence"] = confidence
    if scaledown_stats:
        msg["scaledown_stats"] = scaledown_stats
    st.session_state[KEY_MESSAGES].append(msg)


def get_last_ctx():
    return st.session_state.get(KEY_LAST_CTX)


def set_last_ctx(ctx) -> None:
    st.session_state[KEY_LAST_CTX] = ctx


def is_file_ingested(filename: str) -> bool:
    return filename in st.session_state[KEY_INGESTED]


def mark_file_ingested(filename: str) -> None:
    st.session_state[KEY_INGESTED].add(filename)
    # Invalidate tiny index cache so it rebuilds on next query
    st.session_state[KEY_TINY_INDEX] = None


def get_tiny_index() -> str | None:
    return st.session_state.get(KEY_TINY_INDEX)


def set_tiny_index(value: str) -> None:
    st.session_state[KEY_TINY_INDEX] = value


def get_use_scaledown() -> bool:
    return st.session_state.get(KEY_USE_SCALEDOWN, False)


def set_use_scaledown(value: bool) -> None:
    st.session_state[KEY_USE_SCALEDOWN] = value


def get_scaledown_client() -> ScaledownClient | None:
    settings = get_settings()
    if get_use_scaledown() and settings.scaledown_api_key:
        return ScaledownClient(settings.scaledown_api_key, settings.scaledown_rate)
    return None


def get_metrics() -> list[dict]:
    return st.session_state.get(KEY_METRICS, [])


def append_metric(m: dict) -> None:
    st.session_state.setdefault(KEY_METRICS, []).append(m)


def refresh_tiny_index() -> str:
    """Rebuild and cache the tiny index. Call after ingestion."""
    from query.tiny_index import build_tiny_index
    settings = get_settings()
    index = build_tiny_index(get_store(), settings.tiny_index_max_chars)
    set_tiny_index(index)
    return index
