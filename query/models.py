from __future__ import annotations

from dataclasses import dataclass, field

from graph.models import Node


@dataclass
class QueryContext:
    question: str
    entry_node_ids: list[str] = field(default_factory=list)        # Step 1 output
    candidate_nodes: list[Node] = field(default_factory=list)       # Step 2 output
    scored_nodes: list[tuple[Node, float]] = field(default_factory=list)  # Step 3 output
    packed_context: str = ""                                         # Step 4 output
    citations: list[dict] = field(default_factory=list)              # Step 4 output
    final_answer: str = ""                                           # Step 5 output
    confidence: float = 0.0                                          # Step 5 output
    subgraph_node_ids: list[str] = field(default_factory=list)       # for viz
    scaledown_stats: dict = field(default_factory=dict)              # compression stats
    pipeline_latency_ms: float = 0.0                                 # Steps 1-4 wall time
