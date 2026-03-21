"""
Chat window: consistent message history + streaming answer + step-by-step status.
"""
from __future__ import annotations

import asyncio

import streamlit as st

from query.pipeline import run_pipeline_steps_1_4, get_synthesis_messages, finalize_ctx
from ui import state
from ui.components.citations import render_citations


def render_chat() -> None:
    store = state.get_store()
    has_docs = store.get_stats()["nodes"] > 0

    # ── Message history ───────────────────────────────────────────────────────
    messages = state.get_messages()

    if not messages:
        _render_welcome(has_docs)

    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("citations"):
                    render_citations(
                        msg["citations"],
                        msg.get("confidence", 0.0),
                        msg.get("scaledown_stats"),
                    )

    # ── Input ─────────────────────────────────────────────────────────────────
    placeholder = (
        "Ask a question about your documents…"
        if has_docs
        else "Upload a PDF first, then ask a question…"
    )
    question = st.chat_input(placeholder, disabled=not has_docs)

    if question:
        _handle_question(question)


def _handle_question(question: str) -> None:
    # 1. Render + persist user message
    with st.chat_message("user"):
        st.markdown(question)
    state.add_message("user", question)

    # 2. Assistant bubble
    with st.chat_message("assistant"):
        full_answer = ""
        ctx = None

        # Step-by-step status panel (collapsible after done)
        with st.status("Searching document graph…", expanded=True) as status:
            try:
                status.write("Step 1 — selecting entry nodes via index…")
                ctx = asyncio.run(run_pipeline_steps_1_4(
                    question=question,
                    store=state.get_store(),
                    llm=state.get_llm(),
                    settings=state.get_settings(),
                    scaledown=state.get_scaledown_client(),
                    tiny_index_cache=state.get_tiny_index(),
                ))

                n_candidates = len(ctx.candidate_nodes)
                n_scored = len(ctx.scored_nodes)
                ctx_chars = len(ctx.packed_context)

                status.write(
                    f"Step 2-4 — traversed {n_candidates} nodes → "
                    f"scored & packed {n_scored} into "
                    f"{ctx_chars:,} chars of context."
                )

                if getattr(ctx, "scaledown_stats", {}):
                    s = ctx.scaledown_stats
                    status.write(
                        f"⚡ Scaledown: {s.get('original_tokens','?')} → "
                        f"{s.get('compressed_tokens','?')} tokens "
                        f"({s.get('reduction_pct',0)}% reduction)"
                    )

                status.update(label="Generating answer…", state="running", expanded=False)

            except Exception as e:
                status.update(label=f"Pipeline error — {type(e).__name__}", state="error", expanded=True)
                st.error(
                    f"**{type(e).__name__}:** {e}\n\n"
                    "Check that a document is ingested and `OPENROUTER_API_KEY` is set correctly."
                )
                state.add_message("assistant", f"Error: {e}")
                return

        # 3. Stream Step 5 directly into the assistant bubble
        try:
            messages = get_synthesis_messages(ctx)
            full_answer = st.write_stream(
                state.get_llm().stream_sync(messages, max_tokens=2048, temperature=0.1)
            )
        except Exception as e:
            full_answer = f"Answer generation failed ({type(e).__name__}): {e}"
            st.error(full_answer + "\n\nYou can retry by submitting the same question.")

        # 4. Parse confidence + citations from streamed text
        ctx = finalize_ctx(ctx, full_answer)
        state.set_last_ctx(ctx)

        # Record per-query metrics for the dashboard
        sd = ctx.scaledown_stats or {}
        state.append_metric({
            "pipeline_ms": round(ctx.pipeline_latency_ms),
            "nodes_traversed": len(ctx.candidate_nodes),
            "nodes_scored": len(ctx.scored_nodes),
            "context_chars": len(ctx.packed_context),
            "confidence": ctx.confidence,
            "original_tokens": sd.get("original_tokens", 0),
            "compressed_tokens": sd.get("compressed_tokens", 0),
            "reduction_pct": sd.get("reduction_pct", 0),
            "scaledown_used": bool(sd),
        })

        # 5. Show citations below the streamed text
        if ctx.citations:
            render_citations(ctx.citations, ctx.confidence, getattr(ctx, "scaledown_stats", {}))

    state.add_message(
        "assistant",
        full_answer,
        citations=ctx.citations if ctx else [],
        confidence=ctx.confidence if ctx else 0.0,
        scaledown_stats=getattr(ctx, "scaledown_stats", {}) if ctx else {},
    )


def _render_welcome(has_docs: bool) -> None:
    with st.container():
        st.markdown(
            """
            <div style="text-align:center;padding:2rem 1rem 1rem;">
              <h2 style="margin-bottom:0.25rem;">⚖️ LexMitra</h2>
              <p style="color:#888;margin-top:0;">
                AI Legislative Analyzer &mdash; Citizen's Dashboard for Indian Law &amp; Parliamentary Bills
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if not has_docs:
            st.info(
                "Upload a PDF bill, act, or policy document in the sidebar, then ask a plain-English question. "
                "LexMitra reads the document graph — not the full token stream — to give you a precise, "
                "cited answer at a fraction of the token cost."
            )
        else:
            st.success("Document loaded. Ask your question below — LexMitra will find the relevant clauses.")
