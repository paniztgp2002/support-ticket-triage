"""Measure retrieval quality on a small hand-labelled set: does the right help article come back?

Compares retrieval with and without the classifier's predicted intent as a hint.
Usage: python -m triage.evaluate_retrieval
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from triage.retrieval import Retriever

ROOT = Path(__file__).resolve().parents[2]


def hit_rates(retriever: Retriever, eval_set: pd.DataFrame, model=None) -> dict:
    hit1 = hit3 = 0
    for row in eval_set.itertuples():
        hint = model.predict([row.query])[0] if model is not None else None
        sources = [p.source for p in retriever.search(row.query, k=3, hint=hint)]
        hit1 += sources[0] == row.expected_source
        hit3 += row.expected_source in sources
    n = len(eval_set)
    return {"hit@1": round(hit1 / n, 3), "hit@3": round(hit3 / n, 3), "n": n}


def main() -> None:
    eval_set = pd.read_csv(ROOT / "tests" / "retrieval_eval.csv")
    retriever = Retriever()
    model = joblib.load(ROOT / "models" / "classifier.joblib")
    results = {
        "query_only": hit_rates(retriever, eval_set),
        "query_plus_predicted_intent": hit_rates(retriever, eval_set, model),
    }
    (ROOT / "reports" / "retrieval_metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
