"""Fine-tune a small transformer (DistilBERT by default) on Banking77 and measure it against the deployed model.

The goal is to answer "why not a transformer?" with numbers: accuracy, latency on a CPU (where the API runs),
model size and training time. The deployed API model is not changed by this script.

Usage (a GPU makes training take minutes instead of hours; Google Colab's free GPU is enough):
    pip install -e ".[transformer]"
    python -m triage.train           # classic models first, so the comparison table has both
    python -m triage.train_transformer
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from triage.compare_models import write_comparison
from triage.data import load_splits

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "models" / "transformer"
REPORT_DIR = ROOT / "reports"
THRESHOLDS = (0.0, 0.2, 0.35, 0.5, 0.7)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(texts, label_ids, tokenizer, max_length: int, batch_size: int, shuffle: bool) -> DataLoader:
    pairs = list(zip(texts, label_ids))

    def collate(batch):
        batch_texts, batch_labels = zip(*batch)
        encoded = tokenizer(list(batch_texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        encoded["labels"] = torch.tensor(batch_labels)
        return encoded

    return DataLoader(pairs, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict_proba(model, tokenizer, texts: list[str], max_length: int, device, batch_size: int = 128) -> np.ndarray:
    model.eval()
    chunks = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(texts[start : start + batch_size], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        logits = model(**{k: v.to(device) for k, v in encoded.items()}).logits
        chunks.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(chunks)


def train_model(model, tokenizer, train_texts, train_ids, val_texts, val_ids, args, device) -> tuple[dict, list[dict]]:
    """Train for args.epochs and keep the weights from the epoch with the best validation accuracy."""
    loader = make_loader(train_texts, train_ids, tokenizer, args.max_length, args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * total_steps), total_steps)

    best_accuracy, best_state, history = -1.0, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running_loss += loss.item()

        val_probs = predict_proba(model, tokenizer, val_texts, args.max_length, device)
        val_accuracy = float((val_probs.argmax(axis=1) == np.array(val_ids)).mean())
        history.append({"epoch": epoch, "train_loss": round(running_loss / len(loader), 4), "val_accuracy": round(val_accuracy, 4)})
        print(json.dumps(history[-1]))
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return {"best_val_accuracy": round(best_accuracy, 4)}, history


@torch.no_grad()
def cpu_latency_ms(model, tokenizer, texts: list[str], max_length: int, n: int = 200) -> float:
    """Single-query latency on CPU, one request at a time, the way the API would serve it."""
    model = model.to("cpu").eval()
    sample = texts[:n]
    model(**tokenizer(sample[0], return_tensors="pt"))  # warm-up
    start = time.perf_counter()
    for text in sample:
        model(**tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt"))
    return (time.perf_counter() - start) / len(sample) * 1000


def threshold_table(probabilities: np.ndarray, true_ids: np.ndarray) -> list[dict]:
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == true_ids
    rows = []
    for t in THRESHOLDS:
        covered = confidence >= t
        rows.append(
            {
                "threshold": t,
                "auto_handled": round(float(covered.mean()), 3),
                "accuracy_on_auto_handled": round(float(correct[covered].mean()), 3) if covered.any() else None,
            }
        )
    return rows


def directory_size_mb(path: Path) -> float:
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6, 1)


def run(model, tokenizer, train: pd.DataFrame, test: pd.DataFrame, args, name: str) -> dict:
    """Train, evaluate on the test set, save the model, and write the reports. Returns the result row."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = sorted(train["category"].unique())
    label_to_id = {label: i for i, label in enumerate(labels)}

    # Hold out part of the training data to choose the epoch, so the test set is only used once at the end.
    train_part, val_part = train_test_split(train, test_size=0.1, stratify=train["category"], random_state=args.seed)
    model = model.to(device)

    start = time.perf_counter()
    summary, history = train_model(
        model,
        tokenizer,
        train_part["text"].tolist(),
        train_part["category"].map(label_to_id).tolist(),
        val_part["text"].tolist(),
        val_part["category"].map(label_to_id).tolist(),
        args,
        device,
    )
    train_seconds = time.perf_counter() - start

    test_texts = test["text"].tolist()
    true_ids = test["category"].map(label_to_id).to_numpy()
    probabilities = predict_proba(model, tokenizer, test_texts, args.max_length, device)
    predicted = probabilities.argmax(axis=1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.config.id2label = dict(enumerate(labels))
    model.config.label2id = label_to_id
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    result = {
        "model": name,
        "accuracy": round(accuracy_score(true_ids, predicted), 4),
        "macro_f1": round(f1_score(true_ids, predicted, average="macro"), 4),
        "train_seconds": round(train_seconds, 1),
        "train_device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "latency_ms_per_query": round(cpu_latency_ms(model, tokenizer, test_texts, args.max_length), 2),
        "model_size_mb": directory_size_mb(args.output_dir),
    }
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "transformer_metrics.json").write_text(
        json.dumps(
            {
                "result": result,
                "validation": summary,
                "history": history,
                "thresholds": threshold_table(probabilities, true_ids),
                "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            },
            indent=2,
        )
    )
    write_comparison(REPORT_DIR)
    print(json.dumps(result))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    set_seed(args.seed)
    train, test = load_splits()
    print(f"train={len(train)} test={len(test)} intents={train['category'].nunique()} cuda={torch.cuda.is_available()}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=train["category"].nunique())
    run(model, tokenizer, train, test, args, name=args.model.split("/")[-1])


if __name__ == "__main__":
    main()
