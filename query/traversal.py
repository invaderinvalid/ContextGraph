from __future__ import annotations
from graph.models import EdgeType, Node
from graph.graph_store import GraphStore

_HOP1_TYPES: list[EdgeType] = ["PARENT_OF", "NEXT", "KEYWORD_LINK", "ENTITY_LINK", "REF_LINK"]
_HOP2_TYPES: list[EdgeType] = ["PARENT_OF", "ENTITY_LINK", "REF_LINK"]  # skip NEXT at hop 2

def expand_subgraph(
    entry_node_ids: list[str],
    store: GraphStore,
    max_hops: int = 2,
    max_nodes: int = 50,
) -> list[Node]:
    visited: dict[str, int] = {}   # node_id → hop at which it was first seen
    queue: list[tuple[str, int]] = [(nid, 0) for nid in entry_node_ids if store.get_node(nid)]
    results: list[Node] = []
    while queue and len(results) < max_nodes:
        node_id, hop = queue.pop(0)

        if node_id in visited:
            continue
        visited[node_id] = hop

        node = store.get_node(node_id)
        if not node:
            continue
        results.append(node)

        if hop >= max_hops:
            continue

        edge_types = _HOP1_TYPES if hop == 0 else _HOP2_TYPES
        neighbors = store.get_neighbors(node_id, edge_types=edge_types, direction="out")

        for neighbor, edge in neighbors:
            if neighbor.id not in visited:
                queue.append((neighbor.id, hop + 1))

    return results
