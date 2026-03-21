"""
Layout-aware PDF parser.
Produces a flat list of RawBlock objects sorted by (page, top-to-bottom y0).
Uses pdfplumber for text/table extraction and pymupdf (fitz) for font metadata.
"""
from __future__ import annotations

import re
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from io import BytesIO
from typing import Literal

import fitz  # pymupdf
import pdfplumber

BlockType = Literal["heading", "paragraph", "table", "figure", "caption", "header_footer"]

# Compiled heading-number pattern: "1.", "1.2", "1.2.3 Title", "Article 3", etc.
_RE_NUMBERED = re.compile(
    r"^(?:(?:\d+\.)+\d*\s+[A-Z]|(?:Article|Section|Chapter|Clause|Schedule|Exhibit|Annex)\s+[\dA-Z])",
    re.IGNORECASE,
)

# Cross-reference patterns
_RE_SEE_REF = re.compile(
    r"(?:see|refer(?:red)?\s+to|as\s+defined\s+in|pursuant\s+to|under)\s+"
    r"(?:§|section|article|clause|chapter|schedule|exhibit)s?\s*[\d\.A-Z]+",
    re.IGNORECASE,
)


@dataclass
class RawBlock:
    page: int
    bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1)
    text: str
    block_type: BlockType
    font_sizes: list[float] = field(default_factory=list)
    is_bold: bool = False
    indent_level: int = 0
    raw_html: str | None = None  # for table blocks
    see_refs: list[str] = field(default_factory=list)


def parse_pdf(pdf_bytes: bytes, min_heading_font_ratio: float = 1.15) -> list[RawBlock]:
    """Parse PDF bytes into a list of RawBlock objects sorted by (page, y0)."""
    # Run fitz (font metadata) and pdfplumber (tables + words) in parallel —
    # they both open the same in-memory bytes independently.
    with ThreadPoolExecutor(max_workers=2) as ex:
        fut_fonts = ex.submit(_extract_font_info, pdf_bytes)
        fut_pages = ex.submit(_extract_page_data, pdf_bytes)
    font_info = fut_fonts.result()
    page_data = fut_pages.result()

    all_sizes = [s for pd in font_info.values() for s in pd["sizes"]]
    median_size = statistics.median(all_sizes) if all_sizes else 10.0

    blocks: list[RawBlock] = []

    for page_num in sorted(page_data.keys()):
        pdata = page_data[page_num]
        table_bboxes: list = []

        for t in pdata["tables"]:
            bbox = t["bbox"]
            table_bboxes.append(bbox)
            blocks.append(RawBlock(
                page=page_num,
                bbox=bbox,
                text=_table_to_text(t["rows"]),
                block_type="table",
                raw_html=_table_to_html(t["rows"]),
            ))

        for tb in _group_words_into_blocks(pdata["words"], table_bboxes):
            text = tb["text"].strip()
            if not text:
                continue
            bbox = tb["bbox"]
            blocks.append(RawBlock(
                page=page_num,
                bbox=bbox,
                text=text,
                block_type=_classify_block(
                    text=text,
                    font_sizes=tb["sizes"],
                    is_bold=tb["is_bold"],
                    median_size=median_size,
                    min_ratio=min_heading_font_ratio,
                    page_height=pdata["height"],
                    y0=bbox[1],
                ),
                font_sizes=tb["sizes"],
                is_bold=tb["is_bold"],
                indent_level=_estimate_indent(bbox[0], pdata["width"]),
                see_refs=_detect_see_references(text),
            ))

    blocks.sort(key=lambda b: (b.page, b.bbox[1]))

    # Fallback: if no headings found, lower the ratio threshold and re-classify
    heading_count = sum(1 for b in blocks if b.block_type == "heading")
    if heading_count == 0:
        for b in blocks:
            if b.block_type == "paragraph":
                b.block_type = _classify_block(
                    text=b.text,
                    font_sizes=b.font_sizes,
                    is_bold=b.is_bold,
                    median_size=median_size,
                    min_ratio=1.05,
                    page_height=0,
                    y0=0,
                )

    return blocks


def _extract_page_data(pdf_bytes: bytes) -> dict[int, dict]:
    """Extract tables and words from all pages using pdfplumber."""
    result: dict[int, dict] = {}
    with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            tables = []
            for table in page.find_tables():
                rows = table.extract()
                tables.append({"bbox": table.bbox, "rows": rows})
            result[page_num] = {
                "tables": tables,
                "words": page.extract_words(extra_attrs=["fontname", "size"]),
                "width": page.width,
                "height": page.height,
            }
    return result


def _extract_font_info(pdf_bytes: bytes) -> dict[int, dict]:
    """Use fitz to extract per-page font size info."""
    result: dict[int, dict] = {}
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        for page_num, page in enumerate(doc, start=1):
            sizes = []
            span_map = {}
            blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]
            for block in blocks:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        size = round(span.get("size", 10.0), 1)
                        sizes.append(size)
                        # Map bbox → font size for lookup
                        key = tuple(round(v, 1) for v in span["bbox"])
                        span_map[key] = {"size": size, "bold": "Bold" in span.get("font", "")}
            result[page_num] = {"sizes": sizes, "map": span_map}
        doc.close()
    except Exception:
        pass
    return result


def _group_words_into_blocks(words: list[dict], table_bboxes: list) -> list[dict]:
    """Group pdfplumber word dicts into text-line groups, skipping table regions."""
    if not words:
        return []

    filtered = []
    for w in words:
        wx0, wy0, wx1, wy1 = w["x0"], w["top"], w["x1"], w["bottom"]
        in_table = any(
            tx0 <= wx0 and wy0 >= ty0 and wx1 <= tx1 and wy1 <= ty1
            for tx0, ty0, tx1, ty1 in table_bboxes
        )
        if not in_table:
            filtered.append(w)

    if not filtered:
        return []

    # Sort by top, then x0
    filtered.sort(key=lambda w: (round(w["top"], 1), w["x0"]))

    blocks = []
    current: list[dict] = [filtered[0]]

    for word in filtered[1:]:
        prev = current[-1]
        same_line = abs(word["top"] - prev["top"]) < 3.0
        close_x = word["x0"] - prev["x1"] < 50  # same line continuation

        if same_line and close_x:
            current.append(word)
        else:
            # Check if this starts a new paragraph (larger y gap)
            gap = word["top"] - current[-1]["bottom"]
            if not same_line and gap < 5:
                # Adjacent lines → same block (paragraph)
                current.append(word)
            else:
                blocks.append(_words_to_block(current))
                current = [word]

    if current:
        blocks.append(_words_to_block(current))

    return blocks


def _words_to_block(words: list[dict]) -> dict:
    text = " ".join(w["text"] for w in words)
    sizes = [w.get("size", 10.0) for w in words if w.get("size")]
    if not sizes:
        sizes = [10.0]
    is_bold = any("Bold" in w.get("fontname", "") for w in words)
    x0 = min(w["x0"] for w in words)
    y0 = min(w["top"] for w in words)
    x1 = max(w["x1"] for w in words)
    y1 = max(w["bottom"] for w in words)
    return {"text": text, "sizes": sizes, "is_bold": is_bold, "bbox": (x0, y0, x1, y1)}


def _classify_block(
    text: str,
    font_sizes: list[float],
    is_bold: bool,
    median_size: float,
    min_ratio: float,
    page_height: float,
    y0: float,
) -> BlockType:
    if not text:
        return "paragraph"

    # Skip very short fragments (page numbers, running headers)
    if len(text) < 4:
        return "header_footer"

    # Header/footer heuristic: very top or bottom 5% of page
    if page_height > 0:
        if y0 < page_height * 0.05 or y0 > page_height * 0.93:
            if len(text) < 80:
                return "header_footer"

    avg_size = statistics.mean(font_sizes) if font_sizes else median_size
    max_size = max(font_sizes) if font_sizes else median_size

    # Signal C: explicit numbering/keyword pattern — highest priority
    if _RE_NUMBERED.match(text):
        return "heading"

    # Signal A: font size ratio
    signal_a = max_size >= median_size * min_ratio

    # Signal B: bold + short + doesn't end with sentence punctuation
    signal_b = is_bold and len(text) < 120 and not text.rstrip().endswith((".", ",", ";", ":"))

    # Figure/caption detection
    if re.match(r"^(?:Figure|Fig\.?|Table|Exhibit|Schedule)\s*\d", text, re.IGNORECASE):
        return "caption"

    if signal_a and signal_b:
        return "heading"
    if signal_a and _RE_NUMBERED.search(text):
        return "heading"

    return "paragraph"


def _detect_see_references(text: str) -> list[str]:
    return _RE_SEE_REF.findall(text)


def _table_to_text(rows: list[list]) -> str:
    if not rows:
        return ""
    lines = []
    for row in rows:
        cells = [str(c or "").strip() for c in row]
        lines.append(" | ".join(cells))
    return "\n".join(lines)


def _table_to_html(rows: list[list]) -> str:
    if not rows:
        return "<table></table>"
    html = ["<table>"]
    for i, row in enumerate(rows):
        html.append("<tr>")
        tag = "th" if i == 0 else "td"
        for cell in row:
            html.append(f"<{tag}>{cell or ''}</{tag}>")
        html.append("</tr>")
    html.append("</table>")
    return "".join(html)


def _estimate_indent(x0: float, page_width: float) -> int:
    if page_width <= 0:
        return 0
    ratio = x0 / page_width
    if ratio < 0.12:
        return 0
    elif ratio < 0.18:
        return 1
    elif ratio < 0.25:
        return 2
    return 3


