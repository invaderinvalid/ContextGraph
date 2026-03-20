"""
Converts a flat list of RawBlock objects into a tree of Node objects.
Document → Chapter (H1) → Section (H2/H3) → Leaf (paragraph/table/figure/caption)
"""
from __future__ import annotations

import re
import statistics
from typing import TYPE_CHECKING

from ingestion.pdf_parser import RawBlock
from graph.models import Node, NodeType

if TYPE_CHECKING:
    pass


def build_hierarchy(blocks: list[RawBlock], doc_path: str) -> Node:
    """
    Build a document tree from a flat list of RawBlock objects.
    Returns the root Document Node with children populated via node.metadata["children"].
    """
    doc_name = doc_path.split("/")[-1]
    root = Node(
        node_type="document",
        text="",
        page=blocks[0].page if blocks else 1,
        path=doc_name,
        doc_path=doc_path,
        metadata={"filename": doc_name, "children": []},
    )

    if not blocks:
        return root

    # Determine heading font size ranks across the document
    heading_blocks = [b for b in blocks if b.block_type == "heading"]
    font_size_ranks = _compute_font_size_ranks(heading_blocks)

    # Stack: list of Node objects — [root, maybe_chapter, maybe_section]
    stack: list[Node] = [root]

    leaf_counter = [0]  # for sequential NEXT edge tracking (done in graph_builder)

    for block in blocks:
        if block.block_type in ("header_footer",):
            continue

        if block.block_type == "heading":
            level = _assign_heading_level(block, font_size_ranks)
            node_type: NodeType = "chapter" if level == 1 else "section"

            # Pop stack down to parent level
            # H1 → parent is document (stack[0])
            # H2 → parent is chapter (stack[1]) or document if no chapter
            # H3 → parent is section (stack[2]) or chapter or document
            target_depth = level  # H1 stays at depth 1, H2 at 2, H3 at 3
            while len(stack) > target_depth:
                stack.pop()

            parent = stack[-1]
            path = _make_path(parent.path, block.text)
            new_node = Node(
                node_type=node_type,
                text=block.text,
                page=block.page,
                path=path,
                doc_path=doc_path,
                metadata={
                    "heading_level": level,
                    "is_bold": block.is_bold,
                    "font_sizes": block.font_sizes,
                    "children": [],
                    "see_refs": block.see_refs,
                },
            )
            parent.metadata["children"].append(new_node)
            stack.append(new_node)

        else:
            # Leaf node
            leaf_type: NodeType = _map_block_type(block.block_type)
            parent = stack[-1]
            path = _make_path(parent.path, f"[{leaf_type}:p{block.page}]")
            leaf_node = Node(
                node_type=leaf_type,
                text=block.text,
                page=block.page,
                path=path,
                doc_path=doc_path,
                metadata={
                    "is_bold": block.is_bold,
                    "font_sizes": block.font_sizes,
                    "bbox": block.bbox,
                    "raw_html": block.raw_html,
                    "see_refs": block.see_refs,
                    "children": [],
                },
            )
            parent.metadata["children"].append(leaf_node)

    return root


def _compute_font_size_ranks(heading_blocks: list[RawBlock]) -> dict[float, int]:
    """
    Assign heading level ranks: the largest font size → level 1 (chapter),
    second largest → level 2 (section), rest → level 3.
    Returns a map of font_size → heading_level.
    """
    if not heading_blocks:
        return {}

    sizes = set()
    for b in heading_blocks:
        if b.font_sizes:
            sizes.add(round(max(b.font_sizes), 1))

    sorted_sizes = sorted(sizes, reverse=True)
    ranks: dict[float, int] = {}
    for i, size in enumerate(sorted_sizes):
        ranks[size] = min(i + 1, 3)
    return ranks


def _assign_heading_level(block: RawBlock, font_size_ranks: dict[float, int]) -> int:
    """Return 1, 2, or 3 based on font size rank or numbering depth."""
    # First try numbering depth
    level = _level_from_numbering(block.text)
    if level:
        return level

    # Then try font size rank
    if block.font_sizes:
        max_size = round(max(block.font_sizes), 1)
        if max_size in font_size_ranks:
            return font_size_ranks[max_size]

    return 2  # default to section level


def _level_from_numbering(text: str) -> int | None:
    """Infer level from patterns like '1.', '1.2', '1.2.3'."""
    m = re.match(r"^(\d+(?:\.\d+)*)", text.strip())
    if m:
        dots = m.group(1).count(".")
        return min(dots + 1, 3)
    # Article / Chapter → H1
    if re.match(r"^(?:Article|Chapter)\s+", text, re.IGNORECASE):
        return 1
    # Section / Clause → H2
    if re.match(r"^(?:Section|Clause)\s+", text, re.IGNORECASE):
        return 2
    return None


def _make_path(parent_path: str, text: str) -> str:
    """Build provenance path string."""
    label = text[:60].strip()
    label = re.sub(r"\s+", " ", label)
    return f"{parent_path} > {label}"


def _map_block_type(block_type: str) -> NodeType:
    mapping = {
        "paragraph": "paragraph",
        "table": "table",
        "figure": "figure",
        "caption": "figure",
    }
    return mapping.get(block_type, "paragraph")


def collect_all_nodes(root: Node) -> list[Node]:
    """BFS traversal returning all nodes in the tree including root."""
    result = []
    queue = [root]
    while queue:
        node = queue.pop(0)
        result.append(node)
        children = node.metadata.get("children", [])
        queue.extend(children)
    return result
