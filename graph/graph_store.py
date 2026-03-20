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

    def get_subgraph_for_viz(self, node_ids: list[str]) -> dict:
        """Return pyvis-compatible dict for a subgraph of given node_ids."""
        node_color_map = {
            "document": "#4A90D9",
            "chapter": "#5BA35B",
            "section": "#7BC47B",
            "paragraph": "#F5A623",
            "table": "#D0021B",
            "figure": "#9B9B9B",
        }

        viz_nodes = []
        for nid in node_ids:
            node = self._g.nodes.get(nid)
            if not node:
                continue
            label = node.path.split(" > ")[-1][:40]
            title = f"p.{node.page} | {node.path}"
            if node.summary:
                title += f"\n\n{node.summary[:200]}"
            viz_nodes.append({
                "id": nid,
                "label": label,
                "title": title,
                "color": node_color_map.get(node.node_type, "#9B9B9B"),
                "size": 20 if node.node_type in ("document", "chapter") else 12,
            })

        node_id_set = set(node_ids)
        viz_edges = []
        for src, tgt, key, data in self._g.nx_graph.edges(data=True, keys=True):
            if src in node_id_set and tgt in node_id_set:
                edge_type = data.get("edge_type", "")
                dash = edge_type not in ("PARENT_OF", "NEXT")
                viz_edges.append({
                    "from": src,
                    "to": tgt,
                    "label": edge_type,
                    "dashes": dash,
                    "width": 2 if edge_type == "PARENT_OF" else 1,
                })

        return {"nodes": viz_nodes, "edges": viz_edges}
