"""
Orchestrates the full 5-step query pipeline.
Exposes run_pipeline_steps_1_4() so the UI can stream Step 5 separately.
"""
from __future__ import annotations

import asyncio
import time

from config.settings import Settings
from graph.graph_store import GraphStore
from llm.client import LLMClient
from query.context_builder import pack_context
from query.models import QueryContext
from query.smart_packer import deduplicate_nodes, score_nodes
from query.synthesizer import build_synthesis_messages, synthesize_answer, _parse_answer, _match_used_citations
from query.tiny_index import select_entry_nodes
from query.traversal import expand_subgraph


async def run_pipeline_steps_1_4(
    question: str,
    store: GraphStore,
    llm: LLMClient,
    settings: Settings,
    scaledown=None,         # optional ScaledownClient
    tiny_index_cache: str | None = None,
) -> QueryContext:
    """
    Run Steps 1–4 and return a QueryContext with packed_context ready for Step 5.
    Optionally accepts a pre-built tiny_index string to skip rebuilding it.
    """
    _t0 = time.perf_counter()
    ctx = QueryContext(question=question)

    # Step 1: Entry node selection (1 fast LLM call, small JSON output)
    ctx.entry_node_ids = await select_entry_nodes(
        question, store, llm, settings, tiny_index_cache=tiny_index_cache
    )

    # Steps 2-4: pure in-memory — fast
    ctx.candidate_nodes = expand_subgraph(
        ctx.entry_node_ids,
        store,
        max_hops=settings.traversal_max_hops,
        max_nodes=settings.traversal_max_nodes,
    )
    ctx.scored_nodes = score_nodes(
        ctx.candidate_nodes, question, ctx.entry_node_ids, settings
    )
    ctx.scored_nodes = deduplicate_nodes(ctx.scored_nodes)
    ctx.packed_context, ctx.citations = pack_context(ctx.scored_nodes, question, settings)

    # Optional Scaledown compression — run in a thread, bound by timeout
    ctx.scaledown_stats = {}
    if scaledown and ctx.packed_context:
        try:
            compressed, stats = await asyncio.wait_for(
                asyncio.to_thread(scaledown.compress, ctx.packed_context, question),
                timeout=2.0,
            )
            ctx.packed_context = compressed
            ctx.scaledown_stats = stats
        except (asyncio.TimeoutError, Exception):
            pass  # keep original context; scaledown_stats stays {}

    ctx.subgraph_node_ids = [n.id for n, _ in ctx.scored_nodes[:40]]
    ctx.pipeline_latency_ms = (time.perf_counter() - _t0) * 1000
    return ctx


def get_synthesis_messages(ctx: QueryContext) -> list[dict]:
    """Build the final LLM messages from a completed Steps 1-4 context."""
    return build_synthesis_messages(ctx.question, ctx.packed_context)


def finalize_ctx(ctx: QueryContext, full_answer: str) -> QueryContext:
    """Parse confidence and citations from the streamed answer text."""
    ctx.final_answer, ctx.confidence = _parse_answer(full_answer)
    ctx.citations = _match_used_citations(ctx.final_answer, ctx.citations)
    return ctx


# ── Full non-streaming pipeline (for non-UI use) ──────────────────────────────

async def run_query(
    question: str,
    store: GraphStore,
    llm: LLMClient,
    settings: Settings,
    scaledown=None,
    tiny_index_cache: str | None = None,
) -> QueryContext:
    ctx = await run_pipeline_steps_1_4(
        question, store, llm, settings, scaledown, tiny_index_cache
    )
    ctx.final_answer, ctx.confidence, used_citations = await synthesize_answer(
        question, ctx.packed_context, ctx.citations, llm, settings
    )
    ctx.citations = used_citations
    return ctx


def run_query_sync(
    question: str,
    store: GraphStore,
    llm: LLMClient,
    settings: Settings,
    scaledown=None,
) -> QueryContext:
    return asyncio.run(run_query(question, store, llm, settings, scaledown))
