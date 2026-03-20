"""
Step 5: Final LLM call → answer + citations + confidence score.
"""
from __future__ import annotations

import re

from config.settings import Settings
from llm.client import LLMClient

_SYSTEM_PROMPT = """\
You are an expert document analyst. You answer questions STRICTLY based on the provided document context.

Rules:
1. Answer ONLY from the provided context. Never hallucinate or use outside knowledge.
2. Cite your sources using the exact path format shown in each section header, e.g. [Doc > Article 2 > §2.1, p.15]
3. If the context does not contain enough information to answer confidently, say so explicitly.
4. At the very end of your response, include a confidence score line in the exact format:
   Confidence: 0.XX  (where 0.00 = no answer possible, 1.00 = fully answered)
5. Be precise and concise. For legal/contract questions, quote exact clauses when relevant.
"""


def build_synthesis_messages(question: str, context: str) -> list[dict]:
    """Build the messages list for the final synthesis call."""
    user_content = (
        f"Question: {question}\n\n"
        f"=== DOCUMENT CONTEXT ===\n\n"
        f"{context}\n\n"
        f"=== END CONTEXT ===\n\n"
        f"Please answer the question based strictly on the context above."
    )
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


async def synthesize_answer(
    question: str,
    context: str,
    citations: list[dict],
    llm: LLMClient,
    settings: Settings,
) -> tuple[str, float, list[dict]]:
    """
    Final LLM call.
    Returns (answer_text, confidence_score, used_citations).
    """
    messages = build_synthesis_messages(question, context)
    raw_answer = await llm.complete(messages, max_tokens=2048, temperature=0.1)
    answer, confidence = _parse_answer(raw_answer)

    # Determine which citations were actually referenced in the answer
    used_citations = _match_used_citations(answer, citations)

    return answer, confidence, used_citations


def synthesize_answer_sync(
    question: str,
    context: str,
    citations: list[dict],
    llm: LLMClient,
    settings: Settings,
) -> tuple[str, float, list[dict]]:
    import asyncio
    return asyncio.run(synthesize_answer(question, context, citations, llm, settings))


def _parse_answer(raw: str) -> tuple[str, float]:
    """Extract the main answer text and confidence score."""
    confidence = 0.7  # default
    m = re.search(r"Confidence:\s*([\d\.]+)", raw, re.IGNORECASE)
    if m:
        try:
            confidence = float(m.group(1))
            confidence = max(0.0, min(1.0, confidence))
        except ValueError:
            pass

    # Remove the confidence line from the answer body
    answer = re.sub(r"\n*Confidence:\s*[\d\.]+\s*$", "", raw, flags=re.IGNORECASE).strip()
    return answer, confidence


def _match_used_citations(answer: str, citations: list[dict]) -> list[dict]:
    """
    Return citations whose path is referenced in the answer text.
    Falls back to top-3 citations if none are explicitly matched.
    """
    used = []
    answer_lower = answer.lower()
    for citation in citations:
        path_parts = citation["path"].split(" > ")
        # Check if any meaningful segment of the path appears in the answer
        for part in path_parts[1:]:  # skip document root
            if len(part) > 5 and part.lower() in answer_lower:
                used.append(citation)
                break

    return used if used else citations[:3]
