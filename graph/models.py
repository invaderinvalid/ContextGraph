from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

NodeType = Literal["document", "chapter", "section", "paragraph", "table", "figure"]

EdgeType = Literal[
    "PARENT_OF",    # structural: parent → child
    "NEXT",         # sequential: sibling → sibling (same parent)
    "KEYWORD_LINK", # semantic: keyword overlap > threshold
    "ENTITY_LINK",  # semantic: shared named entity
    "REF_LINK",     # explicit: "see §X" resolved to target node
]


@dataclass
class Node:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    node_type: NodeType = "paragraph"
    text: str = ""
    summary: str = ""       # LLM-generated for chapter/section; text excerpt for leaves
    page: int = 0
    path: str = ""          # "ContractA.pdf > Article 2 > §2.1 Definitions"
    doc_path: str = ""      # source filename
    entities: list[str] = field(default_factory=list)   # ["OpenAI:ORG", "2025-01-01:DATE"]
    keywords: list[str] = field(default_factory=list)   # top-15 TF-IDF keywords
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Edge:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    source_id: str = ""
    target_id: str = ""
    edge_type: EdgeType = "KEYWORD_LINK"
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DocumentGraph:
    nodes: dict[str, Node] = field(default_factory=dict)
    # networkx.MultiDiGraph stored as Any to avoid hard import at model level
    nx_graph: Any = None
    entity_index: dict[str, list[str]] = field(default_factory=dict)    # entity_key → [node_ids]
    keyword_index: dict[str, list[str]] = field(default_factory=dict)   # keyword → [node_ids]
    chapter_summary_index: list[tuple[str, str]] = field(default_factory=list)  # (node_id, summary)
    doc_roots: dict[str, str] = field(default_factory=dict)             # doc_path → root_node_id
