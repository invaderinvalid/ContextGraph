"""
In-memory hybrid graph store: NetworkX MultiDiGraph + fast lookup indexes.
"""
from __future__ import annotations

from typing import Literal

import networkx as nx

from graph.models import DocumentGraph, Edge, EdgeType, Node, NodeType


class GraphStore:
    def __init__(self):
        self._g = DocumentGraph()
        self._g.nx_graph = nx.MultiDiGraph()

    # ── Node operations ───────────────────────────────────────────────────────

    def add_node(self, node: Node) -> None:
        self._g.nodes[node.id] = node
        self._g.nx_graph.add_node(node.id, node_type=node.node_type)

        # Update entity index
        for entity in node.entities:
            key = entity.lower()
            self._g.entity_index.setdefault(key, [])
            if node.id not in self._g.entity_index[key]:
                self._g.entity_index[key].append(node.id)

        # Update keyword index
        for kw in node.keywords:
            key = kw.lower()
            self._g.keyword_index.setdefault(key, [])
            if node.id not in self._g.keyword_index[key]:
                self._g.keyword_index[key].append(node.id)

        # Update chapter summary index
        if node.node_type in ("chapter", "section") and node.summary:
            self._g.chapter_summary_index.append((node.id, node.summary))

    def update_node_summary(self, node_id: str, summary: str) -> None:
        node = self._g.nodes.get(node_id)
        if not node:
            return
        node.summary = summary
        # Refresh summary index entry
        self._g.chapter_summary_index = [
            (nid, s) for nid, s in self._g.chapter_summary_index if nid != node_id
        ]
        self._g.chapter_summary_index.append((node_id, summary))

    def get_node(self, node_id: str) -> Node | None:
        return self._g.nodes.get(node_id)

    def all_nodes(self) -> list[Node]:
        return list(self._g.nodes.values())

    def nodes_of_type(self, *types: NodeType) -> list[Node]:
        return [n for n in self._g.nodes.values() if n.node_type in types]

    # ── Edge operations ───────────────────────────────────────────────────────

    def add_edge(self, edge: Edge) -> None:
        self._g.nx_graph.add_edge(
            edge.source_id,
            edge.target_id,
            key=edge.id,
            edge_type=edge.edge_type,
            weight=edge.weight,
            **edge.metadata,
        )

    # ── Traversal ─────────────────────────────────────────────────────────────

    def get_neighbors(
        self,
        node_id: str,
        edge_types: list[EdgeType] | None = None,
        direction: Literal["out", "in", "both"] = "both",
    ) -> list[tuple[Node, Edge]]:
        """Return (neighbor_node, edge) pairs filtered by edge type and direction."""
        results: list[tuple[Node, Edge]] = []
        g = self._g.nx_graph

        if direction in ("out", "both"):
            for _, target_id, key, data in g.out_edges(node_id, data=True, keys=True):
                if edge_types and data.get("edge_type") not in edge_types:
                    continue
                neighbor = self._g.nodes.get(target_id)
                if neighbor:
                    edge = Edge(
                        id=key,
                        source_id=node_id,
                        target_id=target_id,
                        edge_type=data.get("edge_type", "KEYWORD_LINK"),
                        weight=data.get("weight", 1.0),
                    )
                    results.append((neighbor, edge))

        if direction in ("in", "both"):
            for source_id, _, key, data in g.in_edges(node_id, data=True, keys=True):
                if edge_types and data.get("edge_type") not in edge_types:
                    continue
                neighbor = self._g.nodes.get(source_id)
                if neighbor:
                    edge = Edge(
                        id=key,
                        source_id=source_id,
                        target_id=node_id,
                        edge_type=data.get("edge_type", "KEYWORD_LINK"),
                        weight=data.get("weight", 1.0),
                    )
                    results.append((neighbor, edge))

        return results

    def get_children(self, node_id: str) -> list[Node]:
        return [
            n for n, e in self.get_neighbors(node_id, edge_types=["PARENT_OF"], direction="out")
        ]

    def get_parent(self, node_id: str) -> Node | None:
        parents = self.get_neighbors(node_id, edge_types=["PARENT_OF"], direction="in")
        return parents[0][0] if parents else None

    # ── Index lookups ─────────────────────────────────────────────────────────

    def find_nodes_by_entity(self, entity: str) -> list[Node]:
        key = entity.lower()
        ids = self._g.entity_index.get(key, [])
        return [self._g.nodes[i] for i in ids if i in self._g.nodes]

    def find_nodes_by_keyword(self, keyword: str) -> list[Node]:
        key = keyword.lower()
        ids = self._g.keyword_index.get(key, [])
        return [self._g.nodes[i] for i in ids if i in self._g.nodes]

    def get_chapter_summaries(self) -> list[tuple[str, str]]:
        return list(self._g.chapter_summary_index)

    def get_doc_root(self, doc_path: str) -> Node | None:
        root_id = self._g.doc_roots.get(doc_path)
        return self._g.nodes.get(root_id) if root_id else None

    def set_doc_root(self, doc_path: str, node_id: str) -> None:
        self._g.doc_roots[doc_path] = node_id

    # ── Stats ─────────────────────────────────────────────────────────────────

    def get_stats(self) -> dict[str, int]:
        nodes = self._g.nodes.values()
        return {
            "nodes": len(self._g.nodes),
            "edges": self._g.nx_graph.number_of_edges(),
            "documents": sum(1 for n in nodes if n.node_type == "document"),
            "chapters": sum(1 for n in nodes if n.node_type == "chapter"),
            "sections": sum(1 for n in nodes if n.node_type == "section"),
            "paragraphs": sum(1 for n in nodes if n.node_type == "paragraph"),
            "tables": sum(1 for n in nodes if n.node_type == "table"),
            "figures": sum(1 for n in nodes if n.node_type == "figure"),
        }

    # ── Visualization helper ──────────────────────────────────────────────────

    # Production-grade color palette (modern, high-contrast on dark bg)
    _NODE_STYLE = {
        "document": {"bg": "#6366F1", "border": "#4338CA", "hi": "#818CF8", "shape": "star",         "size": 32, "bw": 3.0, "icon": "📄"},
        "chapter":  {"bg": "#10B981", "border": "#059669", "hi": "#34D399", "shape": "diamond",      "size": 26, "bw": 2.5, "icon": "📑"},
        "section":  {"bg": "#06B6D4", "border": "#0891B2", "hi": "#22D3EE", "shape": "dot",          "size": 20, "bw": 2.0, "icon": "§"},
        "paragraph":{"bg": "#F59E0B", "border": "#D97706", "hi": "#FBBF24", "shape": "square",       "size": 14, "bw": 1.5, "icon": "¶"},
        "table":    {"bg": "#EF4444", "border": "#DC2626", "hi": "#F87171", "shape": "triangle",      "size": 16, "bw": 2.0, "icon": "▦"},
        "figure":   {"bg": "#8B5CF6", "border": "#7C3AED", "hi": "#A78BFA", "shape": "triangleDown", "size": 14, "bw": 1.5, "icon": "▣"},
    }
    _DEFAULT_NODE_STYLE = {"bg": "#6B7280", "border": "#4B5563", "hi": "#9CA3AF", "shape": "dot", "size": 12, "bw": 1.5, "icon": "·"}

    _EDGE_STYLE = {
        "PARENT_OF":    {"color": "#22D3EE", "width": 2.5, "dashes": False,         "tag": "↓"},
        "NEXT":         {"color": "#9CA3AF", "width": 1.5, "dashes": False,         "tag": "→"},
        "KEYWORD_LINK": {"color": "#FBBF24", "width": 1.2, "dashes": [6, 3],       "tag": "KW"},
        "ENTITY_LINK":  {"color": "#F472B6", "width": 1.2, "dashes": [4, 2, 1, 2], "tag": "ENT"},
        "REF_LINK":     {"color": "#A3E635", "width": 1.4, "dashes": [8, 4],       "tag": "REF"},
    }
    _DEFAULT_EDGE_STYLE = {"color": "#6B7280", "width": 1.0, "dashes": True, "tag": "?"}

    def get_subgraph_for_viz(self, node_ids: list[str]) -> dict:
        """Return pyvis-compatible dict for a subgraph of given node_ids."""
        viz_nodes = []
        for nid in node_ids:
            node = self._g.nodes.get(nid)
            if not node:
                continue

            s = self._NODE_STYLE.get(node.node_type, self._DEFAULT_NODE_STYLE)

            # Smart label: icon + cleaned text, max 35 chars
            raw = node.path.split(" > ")[-1]
            label_text = raw[:35] + ("…" if len(raw) > 35 else "")
            label = f"{s['icon']} {label_text}"

            # Rich HTML tooltip
            title = self._build_tooltip(node, s)

            viz_nodes.append({
                "id": nid,
                "label": label,
                "title": title,
                # color stays as a simple string for backward compat with graph_viz._darken()
                "color": str(s["bg"]),
                "size": s["size"],
                "shape": s["shape"],
                "borderWidth": s["bw"],
                "borderWidthSelected": float(s["bw"]) + 1.5,
                "shadow": {"enabled": True, "color": str(s["bg"]) + "40", "size": 8, "x": 2, "y": 2},
                "font": {
                    "size": max(10, int(s["size"]) // 2 + 3),
                    "color": "#F3F4F6",
                    "face": "Inter, system-ui, sans-serif",
                    "strokeWidth": 2,
                    "strokeColor": "#111827",
                },
            })

        node_id_set = set(node_ids)
        viz_edges = []
        for src, tgt, key, data in self._g.nx_graph.edges(data=True, keys=True):
            if src in node_id_set and tgt in node_id_set:
                etype = data.get("edge_type", "")
                es = self._EDGE_STYLE.get(etype, self._DEFAULT_EDGE_STYLE)
                viz_edges.append({
                    "from": src,
                    "to": tgt,
                    "label": es["tag"],
                    "dashes": es["dashes"],
                    "width": es["width"],
                    "color": {"color": es["color"], "highlight": "#ffffff", "hover": es["color"]},
                    "font": {"size": 8, "color": es["color"], "strokeWidth": 0, "align": "middle"},
                    "smooth": {"type": "curvedCW", "roundness": 0.15} if etype in ("KEYWORD_LINK", "ENTITY_LINK") else {"type": "dynamic"},
                    "arrows": {"to": {"enabled": True, "scaleFactor": 0.5 if etype == "PARENT_OF" else 0.35}},
                })

        return {"nodes": viz_nodes, "edges": viz_edges}

    @staticmethod
    def _build_tooltip(node: "Node", style: dict) -> str:
        """Build a rich HTML tooltip for a graph node."""
        nt = node.node_type.upper()
        page = node.page
        path = node.path.replace(">", "›")  # nicer separator

        # Summary or text excerpt
        body = ""
        if node.node_type in ("chapter", "section") and node.summary:
            body = node.summary[:250]
        elif node.text:
            body = node.text[:250]
        if len(body) >= 250:
            body += "…"

        # Keyword + entity tags
        kw_html = ""
        if node.keywords:
            tags = " ".join(
                f'<span style="background:#FBBF2433;color:#FBBF24;padding:1px 5px;'
                f'border-radius:3px;font-size:10px;margin:1px;">{k}</span>'
                for k in node.keywords[:8]
            )
            kw_html = f'<div style="margin-top:6px;">🏷️ {tags}</div>'

        ent_html = ""
        if node.entities:
            tags = " ".join(
                f'<span style="background:#F472B633;color:#F472B6;padding:1px 5px;'
                f'border-radius:3px;font-size:10px;margin:1px;">{e}</span>'
                for e in node.entities[:6]
            )
            ent_html = f'<div style="margin-top:4px;">🔗 {tags}</div>'

        return (
            f'<div style="font-family:Inter,system-ui,sans-serif;max-width:320px;'
            f'background:#1F2937;border:1px solid {style["border"]};border-radius:8px;'
            f'padding:10px 12px;color:#E5E7EB;line-height:1.4;">'
            f'<div style="font-size:11px;color:{style["bg"]};font-weight:700;'
            f'text-transform:uppercase;letter-spacing:0.5px;margin-bottom:4px;">'
            f'{nt}</div>'
            f'<div style="font-size:13px;font-weight:600;color:#F9FAFB;margin-bottom:4px;">'
            f'{path}</div>'
            f'<div style="font-size:10px;color:#9CA3AF;margin-bottom:6px;">'
            f'Page {page}</div>'
            f'<div style="font-size:11px;color:#D1D5DB;">{body}</div>'
            f'{kw_html}{ent_html}'
            f'</div>'
        )
