"""
Step 4: Pack scored nodes into a context string within the LLM window limit.
"""
from __future__ import annotations

from config.settings import Settings
from graph.models import Node
from query.smart_packer import format_node_with_provenance


def pack_context(
    scored_nodes: list[tuple[Node, float]],
    question: str,
    settings: Settings,
) -> tuple[str, list[dict]]:
    """
    Assemble the final context string to pass to the LLM.
    Packs highest-scored nodes first until target_chars is reached.
    Never exceeds hard_limit_chars.
    Returns (context_string, citation_list).
    """
    parts: list[str] = []
    citations: list[dict] = []
    total_chars = 0

    for node, score in scored_nodes:
        formatted = format_node_with_provenance(node, score)
        chunk_chars = len(formatted)

        if total_chars + chunk_chars > settings.context_hard_limit_chars:
            break

        parts.append(formatted)
        citations.append({
            "node_id": node.id,
            "path": node.path,
            "page": node.page,
            "score": score,
            "node_type": node.node_type,
        })
        total_chars += chunk_chars + 1  # +1 for separator

        if total_chars >= settings.context_target_chars:
            break

    context = "\n\n".join(parts)
    return context, citations
