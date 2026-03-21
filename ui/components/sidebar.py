"""
Sidebar: PDF upload, Scaledown toggle, and graph statistics.
"""
from __future__ import annotations

import streamlit as st

from ui import state


def render_sidebar() -> None:
    with st.sidebar:
        st.title("⚖️ LexMitra")
        st.caption("AI Legislative Analyzer · Citizen's Dashboard")
        st.divider()

        # API key warning
        settings = state.get_settings()
        if not settings.openrouter_api_key or "your-key" in settings.openrouter_api_key:
            st.warning("Set `OPENROUTER_API_KEY` in `.env` to enable LLM features.")

        # PDF upload
        st.subheader("Upload PDFs")
        uploaded = st.file_uploader(
            "Drop PDF files here",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if uploaded:
            _handle_uploads(uploaded)

        # Graph statistics
        st.divider()
        _render_stats()

        # Scaledown section
        st.divider()
        _render_scaledown_section(settings)

        # Metrics dashboard
        st.divider()
        _render_metrics_section()

        # Footer
        st.divider()
        st.caption(f"Model: `{settings.model_name}`")
        st.caption("LexMitra · Graph-Based Legislative RAG")


def _handle_uploads(uploaded_files) -> None:
    builder = state.get_builder()
    new_files = [f for f in uploaded_files if not state.is_file_ingested(f.name)]

    if not new_files:
        names = ", ".join(f.name for f in uploaded_files)
        st.success(f"Already loaded: {names}")
        return

    for f in new_files:
        with st.spinner(f"Parsing {f.name}…"):
            try:
                builder.ingest_pdf(f.read(), f.name)
                state.mark_file_ingested(f.name)
                # Rebuild tiny index cache after each new PDF
                state.refresh_tiny_index()
                st.success(f"✓ {f.name}")
            except Exception as e:
                st.error(f"Failed: {f.name} — {e}")


def _render_stats() -> None:
    st.subheader("Graph Stats")
    store = state.get_store()
    stats = store.get_stats()

    if stats["nodes"] == 0:
        st.caption("No documents loaded yet.")
        return

    ingested = list(st.session_state.get(state.KEY_INGESTED, set()))
    if ingested:
        st.caption("Loaded: " + " · ".join(ingested))

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Nodes", stats["nodes"])
        st.metric("Chapters", stats["chapters"])
        st.metric("Tables", stats["tables"])
    with col2:
        st.metric("Edges", stats["edges"])
        st.metric("Sections", stats["sections"])
        st.metric("Paragraphs", stats["paragraphs"])


def _render_scaledown_section(settings) -> None:
    has_key = bool(settings.scaledown_api_key)

    with st.expander("⚡ Scaledown Compression", expanded=has_key):
        if not has_key:
            st.caption(
                "Scaledown compresses the retrieved context before sending it to the LLM, "
                "reducing token cost and latency. Add `SCALEDOWN_API_KEY` to `.env` to enable."
            )
            st.link_button("Get API key →", "https://scaledown.ai", use_container_width=True)
            return

        current = state.get_use_scaledown()
        new_val = st.toggle(
            "Enable compression",
            value=current,
            help="When ON, Scaledown compresses the packed context before the final LLM call.",
        )
        if new_val != current:
            state.set_use_scaledown(new_val)

        if new_val:
            st.caption(f"Rate: `{settings.scaledown_rate}` · API key configured ✓")
            ctx = state.get_last_ctx()
            if ctx and getattr(ctx, "scaledown_stats", {}):
                s = ctx.scaledown_stats
                reduction = s.get("reduction_pct", 0)
                st.metric(
                    "Last compression",
                    f"{reduction}% smaller",
                    f"{s.get('original_tokens', '?')} → {s.get('compressed_tokens', '?')} tokens",
                )


def _render_metrics_section() -> None:
    metrics = state.get_metrics()
    if not metrics:
        return

    last = metrics[-1]
    c1, c2 = st.columns(2)
    c1.metric("Last query", f"{last['pipeline_ms']:.0f} ms")
    c2.metric("Confidence", f"{last['confidence']:.0%}")

    with st.expander("📊 Performance Metrics", expanded=False):
        n = len(metrics)
        avg_ms = sum(m["pipeline_ms"] for m in metrics) / n
        avg_conf = sum(m["confidence"] for m in metrics) / n
        total_nodes = sum(m["nodes_traversed"] for m in metrics)

        # Information Density = how much value per token consumed
        # Estimated tokens from context chars when Scaledown not active (1 token ≈ 4 chars)
        densities = []
        for m in metrics:
            if m["scaledown_used"] and m["compressed_tokens"] > 0:
                tokens = m["compressed_tokens"]
            else:
                tokens = max(m["context_chars"] // 4, 1)
            if m["confidence"] > 0:
                densities.append((m["confidence"] * 1000) / tokens)
        avg_density = sum(densities) / len(densities) if densities else 0.0

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Queries answered", n)
            st.metric("Avg pipeline latency", f"{avg_ms:.0f} ms")
        with col2:
            st.metric("Avg confidence", f"{avg_conf:.0%}")
            st.metric("Avg nodes traversed", f"{total_nodes // n}")

        if avg_density > 0:
            st.metric(
                "Information Density",
                f"{avg_density:.2f}",
                help="Confidence × 1000 ÷ tokens consumed. Higher = more value per token.",
            )

        # Scaledown cumulative stats
        sd_queries = [m for m in metrics if m["scaledown_used"]]
        if sd_queries:
            st.divider()
            st.caption("**Token compression (Scaledown)**")
            total_orig = sum(m["original_tokens"] for m in sd_queries)
            total_comp = sum(m["compressed_tokens"] for m in sd_queries)
            total_saved = total_orig - total_comp
            avg_red = sum(m["reduction_pct"] for m in sd_queries) / len(sd_queries)

            col3, col4 = st.columns(2)
            with col3:
                st.metric("Tokens sent to LLM", f"{total_comp:,}")
                st.metric("Tokens saved", f"{total_saved:,}")
            with col4:
                st.metric("Would-be tokens", f"{total_orig:,}")
                st.metric("Avg compression", f"{avg_red:.1f}%")
