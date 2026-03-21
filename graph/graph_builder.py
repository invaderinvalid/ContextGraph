"""
Orchestrates full PDF ingestion → populated GraphStore.
Steps:
  1. Parse PDF → RawBlock list
  2. Build hierarchy tree → Node tree
  3. Register all nodes + PARENT_OF + NEXT edges
  4. Annotate entities + keywords
  5. Build semantic edges (KEYWORD_LINK, ENTITY_LINK)
  6. Resolve REF_LINKs from "see §X" patterns
  7. Generate chapter/section summaries via LLM
"""
from __future__ import annotations

import asyncio
import re
from collections import defaultdict
from io import BytesIO

from tqdm import tqdm

from config.settings import Settings
from graph.models import Edge, Node
from graph.graph_store import GraphStore
from ingestion.entity_extractor import annotate_nodes
from ingestion.hierarchy_builder import build_hierarchy, collect_all_nodes
from ingestion.pdf_parser import parse_pdf
from llm.client import LLMClient


class GraphBuilder:
    def __init__(self, store: GraphStore, llm: LLMClient, settings: Settings):
        self.store = store
        self.llm = llm
        self.settings = settings

    def ingest_pdf(self, pdf_bytes: bytes, filename: str) -> str:
        """
        Full ingestion pipeline. Returns root node id.
        """
        print(f"[GraphBuilder] Parsing {filename}…")
        blocks = parse_pdf(pdf_bytes, self.settings.min_heading_font_ratio)
        print(f"  → {len(blocks)} blocks extracted")

        root = build_hierarchy(blocks, filename)
        all_nodes = collect_all_nodes(root)
        print(f"  → {len(all_nodes)} nodes in hierarchy tree")

        # Annotate leaf nodes with entities + keywords (TF-IDF across whole doc)
        leaf_nodes = [n for n in all_nodes if n.node_type in ("paragraph", "table", "figure")]
        annotate_nodes(leaf_nodes)

        # Register tree in store
        self._register_tree(root, parent_id=None)
        self.store.set_doc_root(filename, root.id)

        # Build semantic edges using inverted index pruning
        print(f"  → Building semantic edges…")
        self._build_semantic_edges(root.id)

        # Resolve REF_LINKs
        self._resolve_ref_links(root.id)

        # Generate chapter/section summaries
        print(f"  → Generating summaries…")
        self._generate_chapter_summaries_sync(root.id)

        stats = self.store.get_stats()
        print(f"  → Done: {stats}")
        return root.id

    # ── Tree registration ─────────────────────────────────────────────────────

    def _register_tree(self, node: Node, parent_id: str | None) -> None:
        """Recursively add all nodes and structural edges to the store."""
        self.store.add_node(node)

        if parent_id is not None:
            self.store.add_edge(Edge(
                source_id=parent_id,
                target_id=node.id,
                edge_type="PARENT_OF",
                weight=1.0,
            ))

        children: list[Node] = node.metadata.get("children", [])
        prev_child_id: str | None = None
        for child in children:
            self._register_tree(child, parent_id=node.id)
            if prev_child_id is not None:
                self.store.add_edge(Edge(
                    source_id=prev_child_id,
                    target_id=child.id,
                    edge_type="NEXT",
                    weight=1.0,
                ))
            prev_child_id = child.id

    # ── Semantic edges ────────────────────────────────────────────────────────

    def _build_semantic_edges(self, doc_root_id: str) -> None:
        """
        Build KEYWORD_LINK and ENTITY_LINK edges using inverted index pruning.
        Only compares node pairs that share at least one keyword or entity.
        """
        root = self.store.get_node(doc_root_id)
        if not root:
            return

        # Collect leaf nodes (paragraph/table) for this document
        all_nodes = self._collect_doc_nodes(doc_root_id)
        leaf_nodes = [n for n in all_nodes if n.node_type in ("paragraph", "table")]

        # Build local inverted indexes
        kw_index: dict[str, list[str]] = defaultdict(list)
        ent_index: dict[str, list[str]] = defaultdict(list)

        for node in leaf_nodes:
            for kw in node.keywords:
                kw_index[kw.lower()].append(node.id)
            for ent in node.entities:
                # Normalize: strip type suffix for matching
                ent_key = ent.split(":")[0].lower()
                ent_index[ent_key].append(node.id)

        node_map = {n.id: n for n in leaf_nodes}
        added_edges: set[tuple[str, str]] = set()

        for node in leaf_nodes:
            # Gather candidate ids via index overlap
            candidate_ids: set[str] = set()
            for kw in node.keywords:
                for cid in kw_index.get(kw.lower(), []):
                    if cid != node.id:
                        candidate_ids.add(cid)
            for ent in node.entities:
                ent_key = ent.split(":")[0].lower()
                for cid in ent_index.get(ent_key, []):
                    if cid != node.id:
                        candidate_ids.add(cid)

            for cid in candidate_ids:
                pair = tuple(sorted([node.id, cid]))
                if pair in added_edges:
                    continue

                other = node_map.get(cid)
                if not other:
                    continue

                # KEYWORD_LINK
                kw_overlap = _jaccard(set(node.keywords), set(other.keywords))
                if kw_overlap >= self.settings.keyword_link_threshold:
                    self.store.add_edge(Edge(
                        source_id=node.id,
                        target_id=cid,
                        edge_type="KEYWORD_LINK",
                        weight=kw_overlap,
                        metadata={"shared_keywords": list(
                            set(node.keywords) & set(other.keywords)
                        )},
                    ))
                    added_edges.add(pair)
                    continue

                # ENTITY_LINK
                node_ent_keys = {e.split(":")[0].lower() for e in node.entities}
                other_ent_keys = {e.split(":")[0].lower() for e in other.entities}
                shared_ents = node_ent_keys & other_ent_keys
                if len(shared_ents) >= self.settings.entity_link_min_shared:
                    self.store.add_edge(Edge(
                        source_id=node.id,
                        target_id=cid,
                        edge_type="ENTITY_LINK",
                        weight=len(shared_ents) / max(len(node_ent_keys), 1),
                        metadata={"shared_entities": list(shared_ents)},
                    ))
                    added_edges.add(pair)

    # ── REF_LINK resolution ───────────────────────────────────────────────────

    def _resolve_ref_links(self, doc_root_id: str) -> None:
        """Match "see §X" patterns in nodes to actual node ids."""
        all_nodes = self._collect_doc_nodes(doc_root_id)

        # Build heading text map: normalized_heading_text → node_id
        heading_map: dict[str, str] = {}
        for node in all_nodes:
            if node.node_type in ("chapter", "section"):
                normalized = _normalize_ref(node.text)
                heading_map[normalized] = node.id
                # Also index by path segment
                path_seg = node.path.split(" > ")[-1]
                heading_map[_normalize_ref(path_seg)] = node.id

        added: set[tuple[str, str]] = set()
        for node in all_nodes:
            see_refs: list[str] = node.metadata.get("see_refs", [])
            for ref_text in see_refs:
                target_id = _resolve_ref_text(ref_text, heading_map)
                if target_id and target_id != node.id:
                    pair = (node.id, target_id)
                    if pair not in added:
                        self.store.add_edge(Edge(
                            source_id=node.id,
                            target_id=target_id,
                            edge_type="REF_LINK",
                            weight=1.0,
                            metadata={"ref_text": ref_text},
                        ))
                        added.add(pair)

    # ── Chapter summary generation ─────────────────────────────────────────────

    def _generate_chapter_summaries_sync(self, doc_root_id: str) -> None:
        asyncio.run(self._generate_chapter_summaries(doc_root_id))

    async def _generate_chapter_summaries(self, doc_root_id: str) -> None:
        all_nodes = self._collect_doc_nodes(doc_root_id)
        heading_nodes = [
            n for n in all_nodes
            if n.node_type in ("chapter", "section")
            and n.metadata.get("heading_level", 3) <= 2  # only H1/H2
        ]

        semaphore = asyncio.Semaphore(self.settings.summary_concurrency)

        async def summarize_one(node: Node) -> None:
            async with semaphore:
                # Collect descendant text up to max_chars
                text = _collect_descendant_text(
                    node, self.settings.summary_max_input_chars
                )
                if not text.strip():
                    node.summary = node.text[:200]
                    self.store.update_node_summary(node.id, node.summary)
                    return

                messages = [
                    {
                        "role": "system",
                        "content": (
                            "You are a precise document analyst. "
                            "Summarize the following section in 2-3 sentences. "
                            "Be factual, mention key topics, parties, or obligations. "
                            "Output ONLY the summary, no preamble."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Section: {node.path}\n\n{text}",
                    },
                ]
                try:
                    summary = await self.llm.complete(
                        messages, max_tokens=200, temperature=0.0,
                        model=self.settings.summary_model_name or None,
                    )
                except Exception:
                    summary = text[:200]

                node.summary = summary.strip()
                self.store.update_node_summary(node.id, node.summary)

        # H3 nodes: use text excerpt as pseudo-summary
        for node in all_nodes:
            if node.node_type == "section" and node.metadata.get("heading_level", 3) == 3:
                node.summary = node.text[:200]
                self.store.update_node_summary(node.id, node.summary)

        # Parallel summarization for H1/H2
        if heading_nodes:
            await asyncio.gather(*[summarize_one(n) for n in heading_nodes])

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _collect_doc_nodes(self, doc_root_id: str) -> list[Node]:
        """BFS from root, collect all nodes in this document."""
        result = []
        queue = [doc_root_id]
        visited = set()
        while queue:
            nid = queue.pop(0)
            if nid in visited:
                continue
            visited.add(nid)
            node = self.store.get_node(nid)
            if not node:
                continue
            result.append(node)
            children = self.store.get_children(nid)
            queue.extend(c.id for c in children)
        return result


# ── Module-level helpers ──────────────────────────────────────────────────────

def _jaccard(a: set, b: set) -> float:
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _normalize_ref(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _resolve_ref_text(ref_text: str, heading_map: dict[str, str]) -> str | None:
    """Find best matching node_id for a raw reference string."""
    # Extract the section identifier portion
    m = re.search(
        r"(?:§|section|article|clause|chapter|schedule|exhibit)s?\s*([\d\.A-Za-z]+)",
        ref_text,
        re.IGNORECASE,
    )
    if not m:
        return None

    ref_id = _normalize_ref(m.group(1))

    # Exact match
    for heading_key, node_id in heading_map.items():
        if ref_id in heading_key or heading_key.startswith(ref_id):
            return node_id

    return None


def _collect_descendant_text(node: Node, max_chars: int) -> str:
    """DFS collect text from all leaf descendants up to max_chars."""
    parts = []
    total = 0
    queue = list(node.metadata.get("children", []))
    while queue and total < max_chars:
        child = queue.pop(0)
        if child.text:
            chunk = child.text[:max_chars - total]
            parts.append(chunk)
            total += len(chunk)
        queue.extend(child.metadata.get("children", []))
    return "\n\n".join(parts)
