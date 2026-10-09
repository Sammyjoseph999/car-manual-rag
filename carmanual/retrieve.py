"""Embedding search over manual entries."""
import re

import numpy as np

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedder(model_name=DEFAULT_EMBEDDING_MODEL):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


class Index:
    """Exact cosine-similarity search over a list of texts."""

    def __init__(self, embedder, texts):
        if not texts:
            raise ValueError("Cannot build an index from zero texts.")
        self.embedder = embedder
        self.texts = list(texts)
        self.vectors = self._embed(self.texts)

    def _embed(self, texts):
        vectors = self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype="float32")

    def search(self, query, top_k=3):
        """Return (position, score) pairs for the top_k most similar texts."""
        scores = self.vectors @ self._embed([query])[0]
        best = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in best]


# Dashboard messages use abbreviations that drivers do not. Spelling them out
# in the indexed text lets a plain-language question reach the right entry.
GLOSSARY = {
    "ABS": "anti-lock braking system",
    "EPB": "electronic parking brake",
    "EPS": "electric power steering",
    "ESCL": "electronic steering column lock",
    "TPMS": "tyre pressure monitoring system",
}


def expand_abbreviations(text, glossary=GLOSSARY):
    for short, long in glossary.items():
        text = re.sub(rf"\b{short}\b", f"{short} ({long})", text)
    return text


def warning_text(record, expand=True):
    """The text embedded for one warning: its name and what the manual says about it."""
    text = f"{record['warning']}. {record['procedure']}"
    return expand_abbreviations(text) if expand else text
