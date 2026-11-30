"""Small retriever over the help-centre knowledge base (word + character TF-IDF, cosine similarity).

The knowledge base is tiny, so TF-IDF is fast, needs no GPU and no external service,
and is easy to inspect. Swapping in a vector database is listed under future work.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion

from triage.data import normalize_text

KB_DIR = Path(__file__).resolve().parents[2] / "knowledge_base"


@dataclass
class Passage:
    source: str
    title: str
    text: str
    score: float = 0.0


def load_passages(kb_dir: Path = KB_DIR) -> list[Passage]:
    """Split each markdown file into one passage per non-empty line under its title."""
    passages = []
    for path in sorted(kb_dir.glob("*.md")):
        lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        title = lines[0].lstrip("# ").strip()
        for line in lines[1:]:
            passages.append(Passage(source=path.name, title=title, text=line))
    return passages


class Retriever:
    def __init__(self, kb_dir: Path = KB_DIR):
        self.passages = load_passages(kb_dir)
        # Word n-grams match exact phrasing; character n-grams match word variants
        # ("recognise" vs "recognised") and typos, which word-only TF-IDF misses.
        self.vectorizer = FeatureUnion(
            [
                ("word", TfidfVectorizer(preprocessor=normalize_text, ngram_range=(1, 2), sublinear_tf=True)),
                ("char", TfidfVectorizer(preprocessor=normalize_text, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
            ]
        )
        corpus = [f"{p.title}. {p.text}" for p in self.passages]
        self.matrix = self.vectorizer.fit_transform(corpus)

    def search(self, query: str, k: int = 3, hint: str | None = None) -> list[Passage]:
        """Return the top-k passages. `hint` (the predicted intent) is appended to the query to help recall."""
        text = query if not hint else f"{query} {hint.replace('_', ' ')}"
        scores = cosine_similarity(self.vectorizer.transform([text]), self.matrix).ravel()
        best = scores.argsort()[::-1][:k]
        return [
            Passage(self.passages[i].source, self.passages[i].title, self.passages[i].text, round(float(scores[i]), 3))
            for i in best
        ]
