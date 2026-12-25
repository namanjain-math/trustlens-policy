"""Turn a text PDF into searchable passages with page references."""

import json
import warnings
from pathlib import Path

import pymupdf


def split_text(text, size=100, overlap=20):
    """Keep some words from the previous passage at each boundary."""
    if not 0 <= overlap < size:
        raise ValueError("Choose size > 0 and 0 <= overlap < size.")
    words = text.split()
    step = size - overlap
    passages = []
    for start in range(0, len(words), step):
        end = start + size
        passages.append(" ".join(words[start:end]))
        if end >= len(words):
            break  # No extra passage containing only repeated words.
    return passages


def read_pdf(path, size=100, overlap=20):
    path = Path(path)
    chunks = []
    with pymupdf.open(path) as document:
        if document.needs_pass:
            raise ValueError("Please choose an unlocked PDF.")
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text", sort=True)
            if not text.strip():
                warnings.warn(f"{path.name}, page {page_number} has no readable text.")
                continue
            for position, passage in enumerate(split_text(text, size, overlap), start=1):
                chunks.append(
                    {
                        "source": path.name,
                        "page": page_number,
                        "chunk_on_page": position,
                        "text": passage,
                    }
                )
    if not chunks:
        raise ValueError("No selectable text found. Scanned documents need OCR.")
    return chunks


def save_chunks(chunks):
    output = Path(__file__).resolve().parents[1] / "output" / "chunks.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(chunks)} chunks to output/chunks.json")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--overlap", type=int, default=20)
    args = parser.parse_args()
    save_chunks(read_pdf(args.pdf, args.size, args.overlap))
