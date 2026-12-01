"""FastAPI service: classify a support message, route it, and draft a grounded reply."""

from __future__ import annotations

import os
import time
from functools import lru_cache
from pathlib import Path

import httpx
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from triage import __version__
from triage.agent import AgentUnavailable, make_tools, run_agent
from triage.reply import draft_reply
from triage.retrieval import Retriever
from triage.routing import route

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "classifier.joblib"))
# Below this confidence the ticket goes to a human instead of getting an automatic reply.
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.35"))
RETRIEVAL_THRESHOLD = float(os.getenv("RETRIEVAL_THRESHOLD", "0.08"))

app = FastAPI(title="Support Ticket Triage", version=__version__)


class TicketIn(BaseModel):
    text: str = Field(..., min_length=3, max_length=2000, examples=["I still haven't received my new card, it's been two weeks"])


class IntentScore(BaseModel):
    intent: str
    confidence: float


class Source(BaseModel):
    source: str
    title: str
    text: str
    score: float


class TriageOut(BaseModel):
    intent: str
    confidence: float
    top_intents: list[IntentScore]
    team: str
    priority: str
    escalate_to_human: bool
    escalation_reason: str | None
    suggested_reply: str | None
    reply_generator: str | None
    sources: list[Source]
    latency_ms: float


@lru_cache
def get_model():
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Run `python -m triage.train` first.")
    return joblib.load(MODEL_PATH)


@lru_cache
def get_retriever() -> Retriever:
    return Retriever()


@app.on_event("startup")
def warm_up() -> None:
    """Load the model and build the retriever at startup so the first request isn't slow."""
    if MODEL_PATH.exists():
        get_model()
        get_retriever()


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": MODEL_PATH.exists(),
        "agent_available": bool(os.getenv("ANTHROPIC_API_KEY")),
        "version": __version__,
    }


@app.post("/triage", response_model=TriageOut)
def triage(ticket: TicketIn) -> TriageOut:
    start = time.perf_counter()
    text = ticket.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Empty message")

    model = get_model()
    probabilities = model.predict_proba([text])[0]
    ranked = probabilities.argsort()[::-1][:3]
    top = [IntentScore(intent=model.classes_[i], confidence=round(float(probabilities[i]), 3)) for i in ranked]
    best = top[0]
    routing = route(best.intent)

    passages = get_retriever().search(text, k=3, hint=best.intent)

    reason = None
    if best.confidence < CONFIDENCE_THRESHOLD:
        reason = "low_classifier_confidence"
    elif passages[0].score < RETRIEVAL_THRESHOLD:
        reason = "no_matching_help_article"
    elif routing["priority"] == "high":
        reason = "high_priority_intent"

    reply, generator = (None, None)
    if reason != "low_classifier_confidence" and reason != "no_matching_help_article":
        reply, generator = draft_reply(text, passages)

    return TriageOut(
        intent=best.intent,
        confidence=best.confidence,
        top_intents=top,
        team=routing["team"],
        priority=routing["priority"],
        escalate_to_human=reason is not None,
        escalation_reason=reason,
        suggested_reply=reply,
        reply_generator=generator,
        sources=[Source(**p.__dict__) for p in passages],
        latency_ms=round((time.perf_counter() - start) * 1000, 1),
    )


class AgentStep(BaseModel):
    tool: str
    input: dict
    output: dict | list


class AgentOut(BaseModel):
    reply: str
    escalated: bool
    escalation: dict | None
    steps: list[AgentStep]
    latency_ms: float


@app.post("/agent", response_model=AgentOut)
def agent(ticket: TicketIn) -> AgentOut:
    """Agent mode: the LLM chooses which tools to call (classify, search, escalate) and in what order."""
    start = time.perf_counter()
    try:
        result = run_agent(ticket.text.strip(), make_tools(get_model(), get_retriever()))
    except AgentUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {exc}")
    return AgentOut(**result, latency_ms=round((time.perf_counter() - start) * 1000, 1))
