import json

from triage.compare_models import write_comparison

CLASSIC = {
    "deployed": "tfidf_logreg",
    "results": [
        {"model": "tfidf_logreg", "accuracy": 0.916, "macro_f1": 0.916, "train_seconds": 24.6, "latency_ms_per_query": 1.5, "model_size_mb": 24.0}
    ],
    "thresholds": [{"threshold": 0.35, "auto_handled": 0.954, "accuracy_on_auto_handled": 0.937}],
}
TRANSFORMER = {
    "result": {
        "model": "distilbert-base-uncased",
        "accuracy": 0.936,
        "macro_f1": 0.936,
        "train_seconds": 300.0,
        "train_device": "Tesla T4",
        "latency_ms_per_query": 15.0,
        "model_size_mb": 268.0,
    },
    "thresholds": [{"threshold": 0.35, "auto_handled": 0.97, "accuracy_on_auto_handled": 0.95}],
}


def test_comparison_without_transformer(tmp_path):
    (tmp_path / "metrics.json").write_text(json.dumps(CLASSIC))
    table = write_comparison(tmp_path).read_text()
    assert "tfidf_logreg (deployed)" in table
    assert "Summary" not in table


def test_comparison_with_transformer(tmp_path):
    (tmp_path / "metrics.json").write_text(json.dumps(CLASSIC))
    (tmp_path / "transformer_metrics.json").write_text(json.dumps(TRANSFORMER))
    table = write_comparison(tmp_path).read_text()
    assert "distilbert-base-uncased" in table
    assert "300.0 (Tesla T4)" in table
    assert "+2.0 points" in table
    assert "10x slower" in table


def test_missing_classic_metrics_returns_none(tmp_path):
    assert write_comparison(tmp_path) is None
