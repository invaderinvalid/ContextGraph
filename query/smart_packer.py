"""
Step 3: Score candidate nodes, deduplicate, and format with provenance.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from config.settings import Settings
from graph.models import Node


def score_nodes(
    nodes: list[Node],
    question: str,
    entry_node_ids: list[str],
    settings: Settings,
) -> list[tuple[Node, float]]:
    """
    Score each candidate node for relevance to the question.
    Score = keyword_overlap * w_kw + entity_overlap * w_ent + structural * w_struct
    """
    q_keywords = _tokenize(question)
    q_entities = _extract_question_entities(question)
    entry_set = set(entry_node_ids)

    scored = []
    for node in nodes:
        kw_score = _jaccard(set(q_keywords), set(node.keywords))
        ent_score = _entity_overlap(q_entities, node.entities)
        struct_score = 1.0 if node.id in entry_set else 0.4

        total = (
            kw_score * settings.keyword_overlap_weight
            + ent_score * settings.entity_overlap_weight
            + struct_score * settings.structural_proximity_weight
        )
        scored.append((node, round(total, 4)))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def deduplicate_nodes(
    scored_nodes: list[tuple[Node, float]],
) -> list[tuple[Node, float]]:
    """
    Remove nodes whose text is highly similar to a higher-scored node already kept.
    Only considers nodes sharing the same parent path (same section).
    Pre-buckets by parent path to avoid O(n²) cross-section comparisons.
    """
    buckets: dict[str, list[tuple[Node, float]]] = defaultdict(list)
    singletons: list[tuple[Node, float]] = []

    for node, score in scored_nodes:
        parts = node.path.split(" > ")
        if len(parts) >= 2:
            buckets[" > ".join(parts[:-1])].append((node, score))
        else:
            singletons.append((node, score))

    kept: list[tuple[Node, float]] = list(singletons)
    for bucket in buckets.values():
        bucket_kept: list[tuple[Node, float]] = []
        for node, score in bucket:
            if not any(_text_jaccard(node.text, kn.text) > 0.85 for kn, _ in bucket_kept):
                bucket_kept.append((node, score))
        kept.extend(bucket_kept)

    kept.sort(key=lambda x: x[1], reverse=True)
    return kept


def format_node_with_provenance(node: Node, score: float) -> str:
    """
    Returns a formatted string with provenance header and content.
    """
    type_label = node.node_type.upper()
    header = f"--- [{type_label} | {node.path} | p.{node.page} | score={score:.2f}] ---"

    if node.node_type in ("chapter", "section") and node.summary:
        content = node.summary
    elif node.text:
        content = node.text
    else:
        content = node.summary or "(no content)"

    return f"{header}\n{content}"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    return [t for t in tokens if t not in _STOP]


def _extract_question_entities(question: str) -> set[str]:
    """Extract likely entity mentions from the question (capitalized phrases)."""
    return {
        m.group().lower()
        for m in re.finditer(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", question)
    }


def _jaccard(a: set, b: set) -> float:
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _entity_overlap(q_entities: set[str], node_entities: list[str]) -> float:
    if not q_entities:
        return 0.0
    node_ent_keys = {e.split(":")[0].lower() for e in node_entities}
    shared = q_entities & node_ent_keys
    return len(shared) / len(q_entities)


def _text_jaccard(a: str, b: str) -> float:
    """Character n-gram Jaccard for deduplication."""
    if not a or not b:
        return 0.0
    ngrams_a = set(_char_ngrams(a, 4))
    ngrams_b = set(_char_ngrams(b, 4))
    return _jaccard(ngrams_a, ngrams_b)


def _char_ngrams(text: str, n: int) -> list[str]:
    text = text.lower()
    return [text[i:i+n] for i in range(len(text) - n + 1)]


def _share_path_prefix(path_a: str, path_b: str) -> bool:
    """Check if two paths share at least 2 levels (same parent section)."""
    parts_a = path_a.split(" > ")
    parts_b = path_b.split(" > ")
    shared = sum(1 for a, b in zip(parts_a, parts_b) if a == b)
    return shared >= 2


_STOP = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "must", "that", "this", "these",
    "those", "it", "its", "as", "not", "what", "which", "who", "how",
    "when", "where", "does", "can", "any",
}
