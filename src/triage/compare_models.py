"""Combine the classic-model and transformer results into one comparison table (reports/model_comparison.md)."""

from __future__ import annotations

import json
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parents[2] / "reports"
API_THRESHOLD = 0.35


def _row_at(thresholds: list[dict], threshold: float) -> dict | None:
    return next((t for t in thresholds if t["threshold"] == threshold), None)


def build_rows(classic: dict, transformer: dict | None) -> list[dict]:
    rows = []
    deployed = classic["deployed"]
    for r in classic["results"]:
        row = dict(r, deployed=r["model"] == deployed, train_device="cpu")
        if row["deployed"]:
            row["at_threshold"] = _row_at(classic.get("thresholds", []), API_THRESHOLD)
        rows.append(row)
    if transformer:
        rows.append(dict(transformer["result"], deployed=False, is_transformer=True, at_threshold=_row_at(transformer["thresholds"], API_THRESHOLD)))
    return rows


def render(rows: list[dict]) -> str:
    lines = [
        "# Classic ML vs fine-tuned transformer (Banking77 test set)",
        "",
        "Latency is measured on a CPU, one query at a time, because that is how the API serves requests.",
        f"Coverage columns use the API's confidence threshold ({API_THRESHOLD}).",
        "",
        "| Model | Accuracy | Macro F1 | CPU latency per query (ms) | Size (MB) | Train time (s) | Auto-handled | Accuracy on auto-handled |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        name = r["model"] + (" (deployed)" if r["deployed"] else "")
        train = f"{r['train_seconds']} ({r['train_device']})" if r.get("train_device", "cpu") != "cpu" else str(r["train_seconds"])
        t = r.get("at_threshold")
        auto = f"{t['auto_handled']:.1%}" if t else "n/a"
        auto_acc = f"{t['accuracy_on_auto_handled']:.1%}" if t and t["accuracy_on_auto_handled"] is not None else "n/a"
        lines.append(
            f"| {name} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | {r['latency_ms_per_query']} | "
            f"{r['model_size_mb']} | {train} | {auto} | {auto_acc} |"
        )
    deployed = next((r for r in rows if r["deployed"]), None)
    transformer = next((r for r in rows if r.get("is_transformer")), None)
    if deployed and transformer:
        gain = (transformer["accuracy"] - deployed["accuracy"]) * 100
        slower = transformer["latency_ms_per_query"] / max(deployed["latency_ms_per_query"], 1e-9)
        bigger = transformer["model_size_mb"] / max(deployed["model_size_mb"], 1e-9)
        lines += [
            "",
            f"**Summary:** {transformer['model']} changes accuracy by {gain:+.1f} points over {deployed['model']}, "
            f"is {slower:.0f}x slower per query on CPU and {bigger:.1f}x larger on disk.",
        ]
    return "\n".join(lines) + "\n"


def write_comparison(report_dir: Path = REPORT_DIR) -> Path | None:
    classic_path = report_dir / "metrics.json"
    if not classic_path.exists():
        print("reports/metrics.json not found; run `python -m triage.train` first to include the classic models")
        return None
    transformer_path = report_dir / "transformer_metrics.json"
    classic = json.loads(classic_path.read_text())
    transformer = json.loads(transformer_path.read_text()) if transformer_path.exists() else None
    out = report_dir / "model_comparison.md"
    out.write_text(render(build_rows(classic, transformer)))
    return out


if __name__ == "__main__":
    print(write_comparison())
