# Support Ticket Triage

An API that reads a customer support message, works out what the customer needs, sends it to the right team, and drafts a reply based only on the company's help-centre articles. Tickets the system is unsure about, or that are sensitive (fraud, account closure), go to a person.

Built for a fictional Canadian digital bank, "Northwind Pay", on the public [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) dataset (13,000 real-style customer queries, 77 intents).

**Live demo:** https://support-ticket-triage-350p.onrender.com · **API docs:** https://support-ticket-triage-350p.onrender.com/docs

## The problem

A small fintech startup gets hundreds of support messages a day. Agents spend time reading each one, deciding who owns it, and looking up the same help articles. The goal is to:

1. Classify each message into one of 77 intents
2. Route it to a team (Cards, Transfers, Top-ups, Fees & FX, Identity & Account, Fraud & Security) with a priority
3. Draft a reply grounded in help-centre content
4. Know when *not* to answer automatically

## How it works

```
message ──► intent classifier ──► routing rules ──► team + priority
                 │
                 └─► help-centre retriever ──► reply drafter (LLM or extractive fallback)
                                     │
            escalation rules ◄───────┘   (low confidence, no matching article, high-priority intent)
```

- **Classifier:** TF-IDF word and character n-grams + logistic regression (scikit-learn). Character n-grams make it robust to typos like "hasnt arived".
- **Retriever:** word + character TF-IDF search over 10 help-centre articles in `knowledge_base/`, using the predicted intent as an extra hint. Replies only use passages from the best-matching article.
- **Reply drafting:** if `ANTHROPIC_API_KEY` is set, an LLM writes a short reply using only the retrieved passages. Without a key, or if the API call fails, the service returns an extractive reply, so it always works and costs nothing by default.
- **Serving:** FastAPI with a small demo page, Docker image, CI on GitHub Actions, one-click deploy on Render.

## Agent mode

The pipeline above always runs the same steps in the same order. Agent mode (`POST /agent`, or the "Agent mode" switch in the demo) lets an LLM plan its own steps using three tools:

| Tool | What it does |
|---|---|
| `classify_ticket` | Runs the intent classifier and returns the top intents, team and priority |
| `search_help_articles` | Searches the help centre; the agent can search several times with its own queries |
| `escalate_to_human` | Hands the ticket to a team with a reason |

The agent loops (call the model, run the tools it asks for, send the results back) until it writes a final reply or reaches a 6-step limit, which counts as an escalation. Every tool call is returned in a `steps` trace so you can see how it reached its answer. Agent mode needs `ANTHROPIC_API_KEY`; without it the endpoint returns 503 and the demo disables the switch. Tests replay a scripted fake LLM, so they run without a key.

**Pipeline or agent?** The pipeline is cheaper, faster (about 4 ms vs a few seconds) and fully predictable, so it suits high-volume routing. The agent handles messy or multi-part messages better because it can rephrase its search and decide when to escalate, at the cost of an LLM call per step.

## Results

All numbers come from `python -m triage.train` and `python -m triage.evaluate_retrieval`; the full report is in `reports/results.md`.

**Intent classification** (Banking77 test set, 3,079 queries, 77 intents)

| Model | Accuracy | Macro F1 | Latency per query | Size |
|---|---|---|---|---|
| TF-IDF + logistic regression (deployed) | 91.6% | 0.916 | ~1.4 ms on CPU | 24 MB |
| TF-IDF + linear SVM | 91.2% | 0.912 | ~1.4 ms on CPU | 24 MB |

**Coverage vs accuracy.** Tickets below the confidence threshold go to a person. At the threshold used by the API (0.35), the system auto-handles 95.4% of tickets with 93.7% accuracy. Raising the threshold to 0.7 handles 81.5% of tickets at 98.0% accuracy. This is a business decision, so the threshold is an environment variable.

**Retrieval** (32 hand-labelled questions in `tests/retrieval_eval.csv`): with the predicted intent as a hint, the correct article is ranked first for all 32 questions; from the question alone it is first 93.8% of the time. The set is small, so this shows the approach works rather than proving 100% in general.

## Trade-offs I made

- **Classic ML over a transformer.** The TF-IDF model is about 1.4 ms per query on a CPU, trains in under a minute, and fits on a free hosting tier. A fine-tuned transformer would likely gain a few points of accuracy but needs more memory and is slower and more expensive to serve. `python -m triage.train --with-embeddings` adds a sentence-embedding model to the comparison so the trade-off can be measured, not guessed.
- **Logistic regression over SVM.** Almost the same accuracy, but it gives probabilities, which the escalation logic needs.
- **Escalate instead of guess.** Fraud and account-closure tickets always go to a person even when the model is confident; a reply is still drafted to save the agent time.
- **Word-only retrieval missed paraphrases.** "Payments I didn't make" matched the declined-payments article instead of the fraud one, because "recognised" and "recognise" are different words to TF-IDF. Adding character n-grams fixed this, and with them the predicted-intent hint started to help (93.8% to 100% top-1). Before that change, the hint made no difference.

## What I'd improve next

- Most errors are between near-duplicate intents (`why_verify_identity` vs `unable_to_verify_identity`, `top_up_failed` vs `top_up_reverted`). Merging intents that share a team and an answer would raise useful accuracy.
- Build a larger retrieval evaluation set from real tickets and compare with embedding-based search.
- Log predictions and agent corrections to retrain on real traffic.
- Add an LLM-as-judge check that the drafted reply only uses facts from the retrieved passages.

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m triage.train               # downloads Banking77, trains, writes reports/
python -m triage.evaluate_retrieval
pytest -q
uvicorn triage.api:app --reload      # open http://localhost:8000
```

Or with Docker:

```bash
docker build -t support-ticket-triage .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=your_key support-ticket-triage
```

## Example

```bash
curl -X POST localhost:8000/triage -H "Content-Type: application/json" \
  -d '{"text": "I still have not received my new card, it has been two weeks"}'
```

```json
{
  "intent": "card_arrival",
  "confidence": 0.99,
  "team": "Cards",
  "priority": "normal",
  "escalate_to_human": false,
  "suggested_reply": "Thanks for reaching out. ...",
  "sources": [{"source": "card_delivery.md", "title": "Card delivery and activation", "...": "..."}]
}
```

## Project layout

```
src/triage/
  data.py                 download and clean Banking77
  train.py                train and compare models, write reports
  routing.py              intent -> team and priority
  retrieval.py            help-centre search
  reply.py                LLM reply with extractive fallback
  api.py                  FastAPI service (pipeline and agent endpoints)
  agent.py                tool-use agent loop and tool definitions
  evaluate_retrieval.py   retrieval hit rates
knowledge_base/           help-centre articles (fictional company)
tests/                    API tests and retrieval evaluation set
```

Data: Banking77 by PolyAI (CC BY 4.0). Northwind Pay and its policies are fictional.
