"""Train and compare intent classifiers, then save the chosen model and a results report.

Usage:
    python -m triage.train                  # fast models only
    python -m triage.train --with-embeddings # also try a sentence-embedding model (needs sentence-transformers)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from triage.data import load_splits, normalize_text

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "classifier.joblib"
REPORT_DIR = ROOT / "reports"


def tfidf_features() -> FeatureUnion:
    # Word n-grams capture phrasing; character n-grams make the model robust to typos.
    return FeatureUnion(
        [
            ("word", TfidfVectorizer(preprocessor=normalize_text, ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("char", TfidfVectorizer(preprocessor=normalize_text, analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
        ]
    )


def build_candidates(with_embeddings: bool) -> dict:
    candidates = {
        "tfidf_logreg": Pipeline([("features", tfidf_features()), ("clf", LogisticRegression(C=20, max_iter=3000))]),
        "tfidf_linear_svm": Pipeline([("features", tfidf_features()), ("clf", LinearSVC(C=1.0))]),
    }
    if with_embeddings:
        from triage.embeddings import SentenceEmbedder

        candidates["minilm_embeddings_logreg"] = Pipeline(
            [("features", SentenceEmbedder()), ("clf", LogisticRegression(C=10, max_iter=3000))]
        )
    return candidates


def single_query_latency_ms(model, texts: list[str], n: int = 200) -> float:
    sample = texts[:n]
    start = time.perf_counter()
    for text in sample:
        model.predict([text])
    return (time.perf_counter() - start) / len(sample) * 1000


def evaluate(name, model, train, test) -> dict:
    start = time.perf_counter()
    model.fit(train["text"].tolist(), train["category"].tolist())
    train_seconds = time.perf_counter() - start

    predictions = model.predict(test["text"].tolist())
    tmp_path = REPORT_DIR / f"_{name}.joblib"
    joblib.dump(model, tmp_path)
    size_mb = tmp_path.stat().st_size / 1e6
    tmp_path.unlink()

    return {
        "model": name,
        "accuracy": round(accuracy_score(test["category"], predictions), 4),
        "macro_f1": round(f1_score(test["category"], predictions, average="macro"), 4),
        "train_seconds": round(train_seconds, 1),
        "latency_ms_per_query": round(single_query_latency_ms(model, test["text"].tolist()), 2),
        "model_size_mb": round(size_mb, 1),
        "_predictions": predictions,
    }


def top_confusions(y_true, y_pred, labels, k: int = 8) -> list[dict]:
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    np.fill_diagonal(matrix, 0)
    flat = np.argsort(matrix, axis=None)[::-1][:k]
    rows, cols = np.unravel_index(flat, matrix.shape)
    return [
        {"true": labels[r], "predicted": labels[c], "count": int(matrix[r, c])}
        for r, c in zip(rows, cols)
        if matrix[r, c] > 0
    ]


def threshold_table(model, test, thresholds=(0.0, 0.2, 0.35, 0.5, 0.7)) -> list[dict]:
    """Coverage vs accuracy: what share of tickets get an automatic answer, and how accurate those are."""
    probabilities = model.predict_proba(test["text"].tolist())
    confidence = probabilities.max(axis=1)
    predicted = model.classes_[probabilities.argmax(axis=1)]
    correct = predicted == test["category"].to_numpy()
    rows = []
    for t in thresholds:
        covered = confidence >= t
        rows.append(
            {
                "threshold": t,
                "auto_handled": round(float(covered.mean()), 3),
                "accuracy_on_auto_handled": round(float(correct[covered].mean()), 3),
            }
        )
    return rows


def write_report(results: list[dict], chosen: str, confusions: list[dict], n_test: int, n_intents: int, thresholds: list[dict]) -> None:
    lines = [
        f"# Model comparison (Banking77 test set, {n_test:,} queries, {n_intents} intents)",
        "",
        "| Model | Accuracy | Macro F1 | Latency per query (ms) | Model size (MB) | Train time (s) |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        marker = " (deployed)" if r["model"] == chosen else ""
        lines.append(
            f"| {r['model']}{marker} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | "
            f"{r['latency_ms_per_query']} | {r['model_size_mb']} | {r['train_seconds']} |"
        )
    lines += [
        "",
        "## Confidence threshold trade-off (deployed model)",
        "",
        "Tickets below the threshold go to a human. The API uses 0.35.",
        "",
        "| Threshold | Share auto-handled | Accuracy on auto-handled |",
        "|---|---|---|",
    ]
    lines += [f"| {t['threshold']} | {t['auto_handled']:.1%} | {t['accuracy_on_auto_handled']:.1%} |" for t in thresholds]
    lines += ["", "## Most common confusions (deployed model)", "", "| True intent | Predicted as | Count |", "|---|---|---|"]
    lines += [f"| {c['true']} | {c['predicted']} | {c['count']} |" for c in confusions]
    (REPORT_DIR / "results.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-embeddings", action="store_true")
    parser.add_argument(
        "--deploy",
        default="tfidf_logreg",
        help="Model to save for the API. Logistic regression is the default because it gives calibrated-ish "
        "probabilities, which the API uses to decide when to escalate to a human.",
    )
    args = parser.parse_args()

    REPORT_DIR.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    train, test = load_splits()
    print(f"train={len(train)} test={len(test)} intents={train['category'].nunique()}")

    results, models = [], {}
    for name, model in build_candidates(args.with_embeddings).items():
        result = evaluate(name, model, train, test)
        models[name] = (model, result.pop("_predictions"))
        results.append(result)
        print(json.dumps(result))

    model, predictions = models[args.deploy]
    labels = sorted(train["category"].unique())
    confusions = top_confusions(test["category"].tolist(), predictions, labels)

    thresholds = threshold_table(model, test) if hasattr(model, "predict_proba") else []

    joblib.dump(model, MODEL_PATH)
    (REPORT_DIR / "metrics.json").write_text(
        json.dumps({"deployed": args.deploy, "results": results, "thresholds": thresholds}, indent=2)
    )
    write_report(results, args.deploy, confusions, len(test), len(labels), thresholds)
    print(f"saved {args.deploy} to {MODEL_PATH}")


if __name__ == "__main__":
    main()
