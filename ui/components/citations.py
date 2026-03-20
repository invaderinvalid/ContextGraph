"""
Expandable citations panel: shows source nodes with path, page, and score.
"""
from __future__ import annotations

import streamlit as st


def render_citations(
    citations: list[dict],
    confidence: float,
    scaledown_stats: dict | None = None,
) -> None:
    if not citations:
        return

    conf_pct = int(confidence * 100)
    if confidence >= 0.7:
        conf_color = "green"
    elif confidence >= 0.4:
        conf_color = "orange"
    else:
        conf_color = "red"

    badge = f":{conf_color}[{conf_pct}% confidence]"
    st.caption(f"{badge} · {len(citations)} source(s) used")

    with st.expander("View sources"):
        for i, cit in enumerate(citations, 1):
            path = cit.get("path", "Unknown")
            page = cit.get("page", "?")
            score = cit.get("score", 0.0)
            node_type = cit.get("node_type", "node")
            st.markdown(
                f"**{i}.** `{path}`  \n"
                f"<small>page {page} · {node_type} · relevance {score:.2f}</small>",
                unsafe_allow_html=True,
            )

        if scaledown_stats and scaledown_stats.get("reduction_pct"):
            st.divider()
            s = scaledown_stats
            st.caption(
                f"⚡ Scaledown compressed context by **{s['reduction_pct']}%** "
                f"({s.get('original_tokens','?')} → {s.get('compressed_tokens','?')} tokens)"
            )
