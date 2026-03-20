"""
Regex-based entity extraction + TF-IDF keyword extraction.
No spaCy dependency (no Python 3.14 wheels available).
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from graph.models import Node

# ── Entity patterns ────────────────────────────────────────────────────────────

_RE_LAW = re.compile(
    r"\b(?:Article|Section|Clause|Schedule|Exhibit|Annex|Appendix|Part)\s+[\dA-Z][\w\.]*",
    re.IGNORECASE,
)

_RE_DATE = re.compile(
    r"\b(?:\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}"
    r"|\d{4}[/\-]\d{2}[/\-]\d{2}"
    r"|(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+\d{1,2},?\s+\d{4}"
    r"|\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+\d{4})\b",
    re.IGNORECASE,
)

_RE_MONEY = re.compile(
    r"\b(?:USD|EUR|GBP|AUD|CAD|\$|€|£)\s*[\d,]+(?:\.\d{1,2})?\s*(?:million|billion|thousand)?\b",
    re.IGNORECASE,
)

# Capitalized 2-3 word noun phrases (ORG / PERSON heuristic)
_RE_PROPER_NOUN = re.compile(
    r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b"
)

# Common stopwords to filter from proper noun matches
_STOPWORDS = {
    "The", "This", "That", "These", "Those", "Such", "Any", "All",
    "Each", "Every", "Both", "Either", "Neither", "Other", "Another",
    "Pursuant", "Subject", "Under", "Within", "Without", "Between",
    "During", "Before", "After", "Upon", "Into", "Onto", "From",
    "With", "For", "And", "But", "Or", "Nor", "Yet", "So",
    "However", "Therefore", "Whereas", "Herein", "Hereby", "Hereof",
    "Thereof", "Therein", "Whereby",
}

# TF-IDF stopwords
_TFIDF_STOP = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "must", "that", "this",
    "these", "those", "it", "its", "as", "not", "no", "nor", "so", "yet",
    "either", "neither", "each", "any", "all", "such", "than", "then",
    "when", "where", "which", "who", "whom", "whose", "how", "if", "unless",
    "until", "while", "both", "whether", "herein", "thereof", "hereby",
    "pursuant", "hereof", "therein", "whereby",
}


def extract_entities(text: str) -> list[str]:
    """Extract entity strings in 'text:TYPE' format."""
    entities = []

    for m in _RE_LAW.finditer(text):
        entities.append(f"{m.group().strip()}:LAW")

    for m in _RE_DATE.finditer(text):
        entities.append(f"{m.group().strip()}:DATE")

    for m in _RE_MONEY.finditer(text):
        entities.append(f"{m.group().strip()}:MONEY")

    seen_proper = set()
    for m in _RE_PROPER_NOUN.finditer(text):
        phrase = m.group(1).strip()
        if phrase not in _STOPWORDS and phrase not in seen_proper:
            seen_proper.add(phrase)
            entities.append(f"{phrase}:PROPER")

    return entities


def build_tfidf_keywords(texts: list[str], top_k: int = 15) -> list[list[str]]:
    """
    Compute TF-IDF keywords for each text in the list.
    Returns a list of keyword lists (one per text), ordered by score desc.
    """
    if not texts:
        return []

    # Tokenize
    def tokenize(t: str) -> list[str]:
        tokens = re.findall(r"\b[a-zA-Z][a-zA-Z\-]{2,}\b", t.lower())
        return [tok for tok in tokens if tok not in _TFIDF_STOP]

    tokenized = [tokenize(t) for t in texts]

    # Document frequency
    df: Counter = Counter()
    for tokens in tokenized:
        for tok in set(tokens):
            df[tok] += 1

    N = len(texts)
    results = []
    for tokens in tokenized:
        tf = Counter(tokens)
        total = sum(tf.values()) or 1
        scores: dict[str, float] = {}
        for tok, count in tf.items():
            tf_score = count / total
            idf_score = math.log((N + 1) / (df[tok] + 1)) + 1
            scores[tok] = tf_score * idf_score
        top = sorted(scores, key=lambda k: scores[k], reverse=True)[:top_k]
        results.append(top)

    return results


def annotate_nodes(nodes: list["Node"]) -> None:
    """
    Annotate a list of Node objects in-place with .entities and .keywords.
    Computes TF-IDF over the full node set for better keyword quality.
    """
    texts = [n.text for n in nodes]
    keyword_lists = build_tfidf_keywords(texts)

    for node, keywords in zip(nodes, keyword_lists):
        node.keywords = keywords
        node.entities = extract_entities(node.text)
