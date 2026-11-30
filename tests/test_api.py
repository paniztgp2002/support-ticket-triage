from fastapi.testclient import TestClient

from triage.api import app
from triage.routing import route

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_card_arrival_is_answered_automatically():
    body = client.post("/triage", json={"text": "I still haven't received my new card, it's been two weeks"}).json()
    assert body["intent"] == "card_arrival"
    assert body["team"] == "Cards"
    assert body["escalate_to_human"] is False
    assert body["suggested_reply"]
    assert body["sources"][0]["source"] == "card_delivery.md"


def test_reply_leaves_out_weakly_related_passages():
    body = client.post("/triage", json={"text": "I still haven't received my new card, it's been two weeks"}).json()
    assert "stolen" not in body["suggested_reply"]


def test_fraud_reply_uses_the_fraud_article():
    body = client.post("/triage", json={"text": "there are payments on my card I didn't make"}).json()
    assert body["sources"][0]["source"] == "lost_or_stolen_card.md"
    assert "declined" not in body["suggested_reply"]


def test_messy_input_with_typos():
    body = client.post("/triage", json={"text": "  my CARD hasnt arived yet!!! "}).json()
    assert body["intent"] in {"card_arrival", "card_delivery_estimate"}


def test_fraud_is_escalated_as_high_priority():
    body = client.post("/triage", json={"text": "There are payments on my card that I did not make"}).json()
    assert body["priority"] == "high"
    assert body["escalate_to_human"] is True


def test_off_topic_message_goes_to_human():
    body = client.post("/triage", json={"text": "what's the weather like today"}).json()
    assert body["escalate_to_human"] is True
    assert body["suggested_reply"] is None


def test_rejects_too_short_input():
    assert client.post("/triage", json={"text": "hi"}).status_code == 422


def test_routing_defaults():
    assert route("lost_or_stolen_card") == {"team": "Fraud & Security", "priority": "high"}
    assert route("top_up_failed")["team"] == "Top-ups"
    assert route("something_new")["team"] == "General Support"
