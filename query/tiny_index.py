"""
Step 1: Build a tiny index of chapter summaries and use LLM to select entry nodes.
"""
from __future__ import annotations

import asyncio
import re

from config.settings import Settings
from graph.graph_store import GraphStore
from llm.client import LLMClient


def build_tiny_index(store: GraphStore, max_chars: int = 3500) -> str:
    """
    Construct a compact string of chapter/section summaries with node ids.
    Format per entry: "[node_id] {path}: {summary[:200]}"
    Truncated to max_chars.
    """
    summaries = store.get_chapter_summaries()
    lines = []
    total = 0

    for node_id, summary in summaries:
        node = store.get_node(node_id)
        if not node:
            continue
        summary_snippet = (summary or node.text or "")[:200].replace("\n", " ")
        line = f"[{node_id}] {node.path}: {summary_snippet}"
        if total + len(line) > max_chars:
            break
        lines.append(line)
        total += len(line) + 1

    return "\n".join(lines)


async def select_entry_nodes(
    question: str,
    store: GraphStore,
    llm: LLMClient,
    settings: Settings,
    tiny_index_cache: str | None = None,
) -> list[str]:
    """
    Ask the LLM to pick the best 3-8 entry node IDs from the tiny index.
    Falls back to keyword search if the LLM returns invalid output.
    """
    tiny_index = tiny_index_cache or build_tiny_index(store, settings.tiny_index_max_chars)

    if not tiny_index.strip() or tiny_index.count("\n") < 3:
        return _keyword_fallback(question, store)

    system_prompt = (
        "You are a precise document navigation assistant. "
        "You are given an index of document sections with their IDs and summaries. "
        "Select the 3 to 8 section IDs that are most relevant to the user's question. "
        'Return ONLY a JSON object with key "node_ids" containing a list of ID strings. '
        "Example: {\"node_ids\": [\"abc-123\", \"def-456\"]}. "
        "Do not include any explanation."
    )
    user_prompt = (
        f"Question: {question}\n\n"
        f"Section index:\n{tiny_index}"
    )

    try:
        result = await asyncio.wait_for(
            llm.complete_json(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=128,
                temperature=0.0,
            ),
            timeout=1.5,
        )
        node_ids = result.get("node_ids", [])
        # Validate: keep only IDs that exist in the store
        valid = [nid for nid in node_ids if store.get_node(nid) is not None]
        if valid:
            return valid
    except (asyncio.TimeoutError, Exception):
        pass

    return _keyword_fallback(question, store)


def _keyword_fallback(question: str, store: GraphStore) -> list[str]:
    """Simple keyword search fallback: find nodes whose text/summary matches question words."""
    words = re.findall(r"\b[a-zA-Z]{3,}\b", question.lower())
    seen: dict[str, int] = {}
    for word in set(words):
        for node in store.find_nodes_by_keyword(word):
            seen[node.id] = seen.get(node.id, 0) + 1

    sorted_ids = sorted(seen, key=lambda k: seen[k], reverse=True)
    return sorted_ids[:6] or [n.id for n in store.nodes_of_type("chapter")[:4]]
