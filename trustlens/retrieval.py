"""Semantic retrieval, with the original row and citation kept together."""

import json
from pathlib import Path

import numpy as np


def load_chunks(path="output/chunks.json"):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            "Generate the sample with python -m trustlens.demo from the project root."
        )
    chunks = json.loads(path.read_text(encoding="utf-8"))
    if not chunks:
        raise ValueError("The input has no chunks.")
    return chunks


def build_index(chunks, encoder):
    texts = [chunk["text"] for chunk in chunks]
    return encoder.encode(texts, normalize_embeddings=True, convert_to_numpy=True)


def search(query, chunks, vectors, encoder, k=2):
    """Use the same chunk order and encoder that built the index."""
    if not query.strip() or not isinstance(k, int) or k < 1:
        raise ValueError("Enter a question and a positive integer k.")
    if len(chunks) != len(vectors):
        raise ValueError("Rebuild the index after changing the evidence.")
    q = encoder.encode(query, normalize_embeddings=True, convert_to_numpy=True)
    scores = vectors @ q
    rows = np.argsort(-scores, kind="stable")[:k]
    return [(float(scores[i]), chunks[i]) for i in rows]
