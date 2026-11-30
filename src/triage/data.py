"""Download, load and clean the Banking77 customer support dataset."""

from __future__ import annotations

import re
from pathlib import Path

import httpx
import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def download_if_missing(data_dir: Path = DATA_DIR) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        path = data_dir / f"{split}.csv"
        if not path.exists():
            response = httpx.get(f"{BASE_URL}/{split}.csv", timeout=60, follow_redirects=True)
            response.raise_for_status()
            path.write_bytes(response.content)


def normalize_text(text: str) -> str:
    """Light normalization for messy user input: lowercase, collapse whitespace, strip odd characters."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9£$€%?!.,'\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop empty rows and exact duplicates, and normalize label names."""
    df = df.dropna(subset=["text", "category"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0]
    df["category"] = df["category"].str.strip().str.rstrip("?").str.lower()
    df = df.drop_duplicates(subset=["text", "category"])
    return df.reset_index(drop=True)


def load_splits(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    download_if_missing(data_dir)
    train = clean(pd.read_csv(data_dir / "train.csv"))
    test = clean(pd.read_csv(data_dir / "test.csv"))
    return train, test
