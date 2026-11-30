"""Draft a reply grounded in retrieved help-centre passages.

If ANTHROPIC_API_KEY is set, an LLM writes the reply using only the retrieved passages.
Otherwise (or if the API call fails) the service falls back to an extractive reply built
from the passages, so the API always works and costs nothing by default.
"""

from __future__ import annotations

import os

import httpx

from triage.retrieval import Passage

API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5")

SYSTEM_PROMPT = (
    "You are a support agent for Northwind Pay, a Canadian digital banking app. "
    "Write a short, friendly reply (2 to 4 sentences) to the customer using ONLY the facts in the "
    "provided help-centre passages. If the passages do not answer the question, say a support "
    "specialist will follow up. Never invent fees, limits or timelines."
)


RELATIVE_SCORE_CUTOFF = 0.5


def relevant_passages(passages: list[Passage], cutoff: float = RELATIVE_SCORE_CUTOFF) -> list[Passage]:
    """Keep passages from the best-matching article that score at least `cutoff` times the best score,
    so loosely related facts from other articles don't leak into replies."""
    if not passages:
        return []
    best = passages[0]
    return [p for p in passages if p.source == best.source and p.score >= best.score * cutoff]


def extractive_reply(passages: list[Passage]) -> str:
    facts = " ".join(p.text for p in relevant_passages(passages)[:2])
    return f"Thanks for reaching out. {facts}"


def llm_reply(question: str, passages: list[Passage], api_key: str, timeout: float = 20.0) -> str:
    context = "\n".join(f"[{i + 1}] ({p.title}) {p.text}" for i, p in enumerate(relevant_passages(passages)))
    response = httpx.post(
        API_URL,
        headers={"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
        json={
            "model": DEFAULT_MODEL,
            "max_tokens": 300,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": f"Help-centre passages:\n{context}\n\nCustomer message: {question}"}],
        },
        timeout=timeout,
    )
    response.raise_for_status()
    return "".join(block.get("text", "") for block in response.json()["content"]).strip()


def draft_reply(question: str, passages: list[Passage]) -> tuple[str, str]:
    """Return (reply, generator) where generator is 'llm' or 'extractive'."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if api_key:
        try:
            return llm_reply(question, passages, api_key), "llm"
        except (httpx.HTTPError, KeyError):
            pass
    return extractive_reply(passages), "extractive"
