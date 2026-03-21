"""
Interactive graph visualization using pyvis, rendered via Streamlit HTML component.
Shows only the last-query subgraph (≤50 nodes).
"""
from __future__ import annotations

import tempfile

import streamlit as st
import streamlit.components.v1 as components

from ui import state

# Physics options tuned for no overlap, good separation
_PHYSICS_OPTIONS = """
{
  "physics": {
    "enabled": true,
    "solver": "forceAtlas2Based",
    "forceAtlas2Based": {
      "gravitationalConstant": -120,
      "centralGravity": 0.005,
      "springLength": 200,
      "springConstant": 0.08,
      "damping": 0.4,
      "avoidOverlap": 1
    },
    "stabilization": {
      "enabled": true,
      "iterations": 50,
      "updateInterval": 25,
      "fit": true
    },
    "minVelocity": 0.5
  },
  "nodes": {
    "font": {"size": 12, "color": "white"},
    "borderWidth": 1.5,
    "shadow": true
  },
  "edges": {
    "arrows": {"to": {"enabled": true, "scaleFactor": 0.4}},
    "smooth": {"type": "dynamic"},
    "font": {"size": 9, "color": "#aaaaaa", "align": "middle"},
    "color": {"inherit": false, "color": "#555555"},
    "width": 1
  },
  "interaction": {
    "hover": true,
    "tooltipDelay": 100,
    "navigationButtons": true,
    "keyboard": true
  },
  "layout": {
    "improvedLayout": true
  }
}
"""

# ── Glassmorphic navigation button CSS ────────────────────────────────────────
# Targets the vis.js navigation buttons: up, down, left, right, zoomIn, zoomOut, zoomExtends
_NAV_BUTTON_CSS = """
<style>
  /* ── Base button: frosted glass panel ──────────────────────────── */
  div.vis-navigation div.vis-button {
    background: linear-gradient(135deg,
      rgba(99, 102, 241, 0.15) 0%,
      rgba(6, 182, 212, 0.10) 50%,
      rgba(139, 92, 246, 0.12) 100%) !important;
    backdrop-filter: blur(12px) saturate(1.4) !important;
    -webkit-backdrop-filter: blur(12px) saturate(1.4) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 12px !important;
    box-shadow:
      0 4px 16px rgba(0, 0, 0, 0.35),
      inset 0 1px 0 rgba(255, 255, 255, 0.08),
      0 0 0 1px rgba(99, 102, 241, 0.10) !important;
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
    width: 36px !important;
    height: 36px !important;
    cursor: pointer !important;
    opacity: 0.85 !important;
  }

  /* ── Hover: glow + lift ────────────────────────────────────────── */
  div.vis-navigation div.vis-button:hover {
    background: linear-gradient(135deg,
      rgba(99, 102, 241, 0.30) 0%,
      rgba(6, 182, 212, 0.22) 50%,
      rgba(139, 92, 246, 0.25) 100%) !important;
    border-color: rgba(99, 102, 241, 0.45) !important;
    box-shadow:
      0 6px 24px rgba(99, 102, 241, 0.30),
      inset 0 1px 0 rgba(255, 255, 255, 0.15),
      0 0 20px rgba(99, 102, 241, 0.15) !important;
    transform: translateY(-1px) scale(1.08) !important;
    opacity: 1 !important;
  }

  /* ── Active press: inset depth ─────────────────────────────────── */
  div.vis-navigation div.vis-button:active {
    transform: translateY(0px) scale(0.96) !important;
    box-shadow:
      0 2px 8px rgba(0, 0, 0, 0.4),
      inset 0 2px 4px rgba(0, 0, 0, 0.3) !important;
    background: linear-gradient(135deg,
      rgba(99, 102, 241, 0.35) 0%,
      rgba(6, 182, 212, 0.28) 50%,
      rgba(139, 92, 246, 0.30) 100%) !important;
  }

  /* ── Directional buttons: custom accent tints ──────────────────── */
  div.vis-navigation div.vis-button.vis-up {
    border-top: 2px solid rgba(34, 211, 238, 0.50) !important;
  }
  div.vis-navigation div.vis-button.vis-down {
    border-bottom: 2px solid rgba(34, 211, 238, 0.50) !important;
  }
  div.vis-navigation div.vis-button.vis-left {
    border-left: 2px solid rgba(34, 211, 238, 0.50) !important;
  }
  div.vis-navigation div.vis-button.vis-right {
    border-right: 2px solid rgba(34, 211, 238, 0.50) !important;
  }

  /* ── Zoom buttons: emerald accent ──────────────────────────────── */
  div.vis-navigation div.vis-button.vis-zoomIn {
    background: linear-gradient(135deg,
      rgba(16, 185, 129, 0.18) 0%,
      rgba(52, 211, 153, 0.12) 100%) !important;
    border: 1px solid rgba(16, 185, 129, 0.25) !important;
  }
  div.vis-navigation div.vis-button.vis-zoomIn:hover {
    background: linear-gradient(135deg,
      rgba(16, 185, 129, 0.35) 0%,
      rgba(52, 211, 153, 0.25) 100%) !important;
    border-color: rgba(16, 185, 129, 0.50) !important;
    box-shadow:
      0 6px 24px rgba(16, 185, 129, 0.25),
      0 0 20px rgba(16, 185, 129, 0.12) !important;
  }

  div.vis-navigation div.vis-button.vis-zoomOut {
    background: linear-gradient(135deg,
      rgba(245, 158, 11, 0.18) 0%,
      rgba(251, 191, 36, 0.12) 100%) !important;
    border: 1px solid rgba(245, 158, 11, 0.25) !important;
  }
  div.vis-navigation div.vis-button.vis-zoomOut:hover {
    background: linear-gradient(135deg,
      rgba(245, 158, 11, 0.35) 0%,
      rgba(251, 191, 36, 0.25) 100%) !important;
    border-color: rgba(245, 158, 11, 0.50) !important;
    box-shadow:
      0 6px 24px rgba(245, 158, 11, 0.25),
      0 0 20px rgba(245, 158, 11, 0.12) !important;
  }

  /* ── Zoom-to-fit: violet accent ────────────────────────────────── */
  div.vis-navigation div.vis-button.vis-zoomExtends {
    background: linear-gradient(135deg,
      rgba(139, 92, 246, 0.20) 0%,
      rgba(167, 139, 250, 0.12) 100%) !important;
    border: 1px solid rgba(139, 92, 246, 0.30) !important;
  }
  div.vis-navigation div.vis-button.vis-zoomExtends:hover {
    background: linear-gradient(135deg,
      rgba(139, 92, 246, 0.38) 0%,
      rgba(167, 139, 250, 0.28) 100%) !important;
    border-color: rgba(139, 92, 246, 0.55) !important;
    box-shadow:
      0 6px 24px rgba(139, 92, 246, 0.25),
      0 0 20px rgba(139, 92, 246, 0.12) !important;
  }

  /* ── Override default vis.js icon images with cleaner look ─────── */
  div.vis-navigation div.vis-button:after {
    filter: brightness(2.0) drop-shadow(0 0 2px rgba(255,255,255,0.3)) !important;
  }

  /* ── Tooltip styling ───────────────────────────────────────────── */
  div.vis-tooltip {
    background: rgba(17, 24, 39, 0.95) !important;
    backdrop-filter: blur(8px) !important;
    border: 1px solid rgba(99, 102, 241, 0.25) !important;
    border-radius: 10px !important;
    padding: 0 !important;
    color: #E5E7EB !important;
    font-family: Inter, system-ui, sans-serif !important;
    box-shadow: 0 8px 32px rgba(0,0,0,0.5), 0 0 24px rgba(99,102,241,0.08) !important;
    max-width: 360px !important;
  }
</style>
"""


def render_graph_viz() -> None:
    ctx = state.get_last_ctx()
    if ctx is None or not ctx.subgraph_node_ids:
        st.info("Run a query to see the retrieved subgraph here.")
        return

    store = state.get_store()
    viz_data = store.get_subgraph_for_viz(ctx.subgraph_node_ids)

    if not viz_data["nodes"]:
        st.info("No nodes to visualize for the last query.")
        return

    _cache_key = frozenset(ctx.subgraph_node_ids)
    if st.session_state.get("_graph_html_key") == _cache_key:
        components.html(st.session_state["_graph_html"], height=580, scrolling=False)
        cols = st.columns(6)
        legend = [("🟣", "Document"), ("🟢", "Chapter"), ("🔵", "Section"),
                  ("🟠", "Paragraph"), ("🔴", "Table"), ("🟣", "Figure")]
        for col, (icon, label) in zip(cols, legend):
            col.caption(f"{icon} {label}")
        n_nodes = len(viz_data["nodes"])
        n_edges = len(viz_data["edges"])
        st.caption(
            f"{n_nodes} nodes · {n_edges} edges · "
            f"solid = structural · dashed = semantic · "
            f"↓ parent · → next · KW keyword · ENT entity · REF cross-ref"
        )
        return

    try:
        from pyvis.network import Network

        net = Network(
            height="560px",
            width="100%",
            directed=True,
            bgcolor="#111827",
            font_color="white",
            notebook=False,
        )
        net.set_options(_PHYSICS_OPTIONS)

        for node in viz_data["nodes"]:
            # Pass through all enriched fields from graph_store (shape, shadow, etc.)
            add_kwargs = {
                "label": node["label"],
                "title": node["title"],
                "color": {
                    "background": node["color"],
                    "border": _darken(node["color"]),
                    "highlight": {"background": node["color"], "border": "#ffffff"},
                    "hover": {"background": node["color"], "border": "#ffffff"},
                },
                "size": node["size"],
            }
            # Pass through production-grade styling if present
            for key in ("shape", "borderWidth", "borderWidthSelected", "shadow", "font"):
                if key in node:
                    add_kwargs[key] = node[key]

            net.add_node(node["id"], **add_kwargs)

        for edge in viz_data["edges"]:
            add_kwargs = {
                "label": edge["label"] if not edge["dashes"] else "",
                "dashes": edge["dashes"],
                "width": edge["width"],
            }
            # Use per-edge-type color if provided, else fallback
            if "color" in edge and isinstance(edge["color"], dict):
                add_kwargs["color"] = edge["color"]
            else:
                add_kwargs["color"] = {"color": "#666666" if edge["dashes"] else "#888888"}
            # Pass through smooth, arrows, font if present
            for key in ("smooth", "arrows", "font"):
                if key in edge:
                    add_kwargs[key] = edge[key]

            net.add_edge(edge["from"], edge["to"], **add_kwargs)

        with tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w") as f:
            net.save_graph(f.name)
            html_content = open(f.name).read()

        # Inject dark background + glassmorphic button CSS
        html_content = html_content.replace(
            "<body>",
            '<body style="background:#111827;margin:0;padding:0;">'
            + _NAV_BUTTON_CSS,
        )

        st.session_state["_graph_html_key"] = _cache_key
        st.session_state["_graph_html"] = html_content
        components.html(html_content, height=580, scrolling=False)

        # Legend row — updated for the new color palette
        cols = st.columns(6)
        legend = [
            ("🟣", "Document"),
            ("🟢", "Chapter"),
            ("🔵", "Section"),
            ("🟠", "Paragraph"),
            ("🔴", "Table"),
            ("🟣", "Figure"),
        ]
        for col, (icon, label) in zip(cols, legend):
            col.caption(f"{icon} {label}")

        n_nodes = len(viz_data["nodes"])
        n_edges = len(viz_data["edges"])
        st.caption(
            f"{n_nodes} nodes · {n_edges} edges · "
            f"solid = structural · dashed = semantic · "
            f"↓ parent · → next · KW keyword · ENT entity · REF cross-ref"
        )

    except ImportError:
        st.warning("Install `pyvis` to enable graph visualization: `pip install pyvis`")
    except Exception as e:
        st.warning(f"Graph visualization error: {e}")


def _darken(hex_color: str) -> str:
    """Return a slightly darker shade for node borders."""
    _darker = {
        # New production palette
        "#6366F1": "#4338CA",   # document (indigo)
        "#10B981": "#059669",   # chapter (emerald)
        "#06B6D4": "#0891B2",   # section (cyan)
        "#F59E0B": "#D97706",   # paragraph (amber)
        "#EF4444": "#DC2626",   # table (red)
        "#8B5CF6": "#7C3AED",   # figure (violet)
        "#6B7280": "#4B5563",   # fallback (gray)
        # Legacy palette (backward compat)
        "#4A90D9": "#2C6FAC",
        "#5BA35B": "#3D7A3D",
        "#7BC47B": "#4F9E4F",
        "#F5A623": "#C07A00",
        "#D0021B": "#9A0013",
        "#9B9B9B": "#6E6E6E",
    }
    return _darker.get(hex_color, "#374151")
