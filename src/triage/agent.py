"""Agent mode: an LLM decides which tools to call to handle a support ticket.

The pipeline in api.py always runs the same steps in the same order. Here the model
plans its own steps: it can classify the ticket, search the help centre (as many times
as it needs, with its own queries), and decide to escalate to a human. The loop stops
when the model writes a final answer or hits MAX_STEPS.

Every tool call is recorded in a trace so the UI can show how the agent reached its answer.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable

import httpx

from triage.routing import route

API_URL = "https://api.anthropic.com/v1/messages"
MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5")
MAX_STEPS = 6

SYSTEM_PROMPT = """You are a support agent for Northwind Pay, a Canadian digital banking app.
Handle the customer's message using the tools:
1. Call classify_ticket first to understand the intent, team and priority.
2. Call search_help_articles to find the facts you need. You may search more than once with different queries.
3. If the ticket is high priority, if confidence is low, or if the help articles do not answer it, call escalate_to_human.
4. Finish with a short, friendly reply to the customer (2 to 4 sentences) that uses ONLY facts from the help articles.
   If you escalated, tell the customer a specialist will follow up.
Never invent fees, limits or timelines."""

TOOLS = [
    {
        "name": "classify_ticket",
        "description": "Classify a customer message into one of 77 banking support intents. Returns the top intents with confidence, plus the owning team and priority.",
        "input_schema": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "The customer message to classify."}},
            "required": ["text"],
        },
    },
    {
        "name": "search_help_articles",
        "description": "Search the Northwind Pay help centre. Returns the most relevant passages with their article title and a relevance score.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to search for, in plain words."}},
            "required": ["query"],
        },
    },
    {
        "name": "escalate_to_human",
        "description": "Hand the ticket to a human specialist. Use for fraud, security, account closure, low confidence, or when the help articles do not answer the question.",
        "input_schema": {
            "type": "object",
            "properties": {
                "team": {"type": "string", "description": "The team that should handle it."},
                "reason": {"type": "string", "description": "Short reason for escalating."},
            },
            "required": ["team", "reason"],
        },
    },
]


class AgentUnavailable(RuntimeError):
    """Raised when agent mode cannot run, for example when no API key is set."""


def call_llm(messages: list[dict], api_key: str) -> dict:
    """One call to the Messages API with the tool definitions. Kept separate so tests can replace it."""
    response = httpx.post(
        API_URL,
        headers={"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
        json={"model": MODEL, "max_tokens": 600, "system": SYSTEM_PROMPT, "tools": TOOLS, "messages": messages},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def make_tools(model, retriever) -> dict[str, Callable[[dict], Any]]:
    """Wrap the existing classifier and retriever as tools the agent can call."""

    def classify_ticket(args: dict) -> dict:
        probabilities = model.predict_proba([args["text"]])[0]
        ranked = probabilities.argsort()[::-1][:3]
        top = [{"intent": model.classes_[i], "confidence": round(float(probabilities[i]), 3)} for i in ranked]
        return {"top_intents": top, **route(top[0]["intent"])}

    def search_help_articles(args: dict) -> list[dict]:
        return [{"title": p.title, "text": p.text, "score": p.score} for p in retriever.search(args["query"], k=3)]

    def escalate_to_human(args: dict) -> dict:
        return {"status": "escalated", "team": args.get("team"), "reason": args.get("reason")}

    return {
        "classify_ticket": classify_ticket,
        "search_help_articles": search_help_articles,
        "escalate_to_human": escalate_to_human,
    }


def run_agent(text: str, tools: dict[str, Callable], llm: Callable[[list[dict], str], dict] | None = None) -> dict:
    """Run the tool-use loop. Returns the final reply, whether the agent escalated, and a step-by-step trace."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise AgentUnavailable("Agent mode needs ANTHROPIC_API_KEY to be set.")
    llm = llm or call_llm

    messages: list[dict] = [{"role": "user", "content": text}]
    trace: list[dict] = []
    escalated: dict | None = None

    for _ in range(MAX_STEPS):
        response = llm(messages, api_key)
        content = response.get("content", [])
        messages.append({"role": "assistant", "content": content})

        tool_calls = [block for block in content if block.get("type") == "tool_use"]
        if not tool_calls:
            reply = "".join(block.get("text", "") for block in content if block.get("type") == "text").strip()
            return {"reply": reply, "escalated": escalated is not None, "escalation": escalated, "steps": trace}

        results = []
        for call in tool_calls:
            tool = tools.get(call["name"])
            try:
                output = tool(call.get("input", {})) if tool else {"error": f"Unknown tool {call['name']}"}
            except Exception as exc:  # a failing tool should not crash the agent; the model sees the error
                output = {"error": str(exc)}
            if call["name"] == "escalate_to_human" and "error" not in output:
                escalated = output
            trace.append({"tool": call["name"], "input": call.get("input", {}), "output": output})
            results.append({"type": "tool_result", "tool_use_id": call["id"], "content": json.dumps(output)})
        messages.append({"role": "user", "content": results})

    return {
        "reply": "A support specialist will follow up on your message shortly.",
        "escalated": True,
        "escalation": escalated or {"status": "escalated", "reason": "step_limit_reached"},
        "steps": trace,
    }
