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
      "iterations": 250,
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
            net.add_node(
                node["id"],
                label=node["label"],
                title=node["title"],
                color={"background": node["color"], "border": _darken(node["color"]), "highlight": {"background": node["color"], "border": "#ffffff"}},
                size=node["size"],
                font={"size": 11 if node["size"] < 16 else 13},
            )

        for edge in viz_data["edges"]:
            net.add_edge(
                edge["from"],
                edge["to"],
                label=edge["label"] if not edge["dashes"] else "",
                dashes=edge["dashes"],
                width=edge["width"],
                color={"color": "#666666" if edge["dashes"] else "#888888"},
            )

        with tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w") as f:
            net.save_graph(f.name)
            html_content = open(f.name).read()

        # Inject CSS to remove pyvis default white background
        html_content = html_content.replace(
            "<body>",
            '<body style="background:#111827;margin:0;padding:0;">',
        )

        components.html(html_content, height=580, scrolling=False)

        # Legend row
        cols = st.columns(4)
        legend = [
            ("🔵", "Chapter / Document"),
            ("🟢", "Section"),
            ("🟠", "Paragraph"),
            ("🔴 ⚫", "Table / Figure"),
        ]
        for col, (icon, label) in zip(cols, legend):
            col.caption(f"{icon} {label}")

        n_nodes = len(viz_data["nodes"])
        n_edges = len(viz_data["edges"])
        st.caption(f"{n_nodes} nodes · {n_edges} edges · solid = structural, dashed = semantic")

    except ImportError:
        st.warning("Install `pyvis` to enable graph visualization: `pip install pyvis`")
    except Exception as e:
        st.warning(f"Graph visualization error: {e}")


def _darken(hex_color: str) -> str:
    """Return a slightly darker shade for node borders."""
    _darker = {
        "#4A90D9": "#2C6FAC",
        "#5BA35B": "#3D7A3D",
        "#7BC47B": "#4F9E4F",
        "#F5A623": "#C07A00",
        "#D0021B": "#9A0013",
        "#9B9B9B": "#6E6E6E",
    }
    return _darker.get(hex_color, "#444444")
