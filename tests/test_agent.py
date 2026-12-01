"""Agent tests use a scripted fake LLM, so they run without an API key or network."""

from fastapi.testclient import TestClient

from triage import agent as agent_module
from triage.api import app, get_model, get_retriever
from triage.agent import make_tools, run_agent

client = TestClient(app)


def scripted_llm(responses):
    """Return a fake llm() that replays the given responses in order and records what it was sent."""
    calls = []

    def llm(messages, api_key):
        calls.append([dict(m) for m in messages])
        return responses[len(calls) - 1]

    llm.calls = calls
    return llm


def tool_use(id_, name, input_):
    return {"type": "tool_use", "id": id_, "name": name, "input": input_}


def test_agent_runs_tools_and_returns_reply(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    llm = scripted_llm([
        {"content": [tool_use("1", "classify_ticket", {"text": "my card has not arrived"})]},
        {"content": [tool_use("2", "search_help_articles", {"query": "card not arrived"})]},
        {"content": [{"type": "text", "text": "Cards arrive in 5 to 7 business days."}]},
    ])
    result = run_agent("my card has not arrived", make_tools(get_model(), get_retriever()), llm=llm)

    assert result["reply"] == "Cards arrive in 5 to 7 business days."
    assert result["escalated"] is False
    assert [s["tool"] for s in result["steps"]] == ["classify_ticket", "search_help_articles"]
    assert result["steps"][0]["output"]["top_intents"][0]["intent"] == "card_arrival"
    assert result["steps"][1]["output"][0]["title"] == "Card delivery and activation"
    # The tool result is sent back to the model on the next turn
    assert llm.calls[1][-1]["content"][0]["type"] == "tool_result"


def test_agent_records_escalation(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    llm = scripted_llm([
        {"content": [tool_use("1", "escalate_to_human", {"team": "Fraud & Security", "reason": "unrecognised payments"})]},
        {"content": [{"type": "text", "text": "A specialist will follow up."}]},
    ])
    result = run_agent("someone used my card", make_tools(get_model(), get_retriever()), llm=llm)
    assert result["escalated"] is True
    assert result["escalation"]["team"] == "Fraud & Security"


def test_agent_stops_at_step_limit(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    looping = [{"content": [tool_use(str(i), "search_help_articles", {"query": "card"})]} for i in range(10)]
    result = run_agent("card", make_tools(get_model(), get_retriever()), llm=scripted_llm(looping))
    assert result["escalated"] is True
    assert len(result["steps"]) == agent_module.MAX_STEPS


def test_agent_endpoint_without_key_returns_503(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    response = client.post("/agent", json={"text": "my card has not arrived"})
    assert response.status_code == 503
