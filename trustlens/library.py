"""Store extracted text and metadata for each replacement chain in local SQLite."""

import json
import re
from contextlib import closing
from datetime import date
from threading import Lock

import pymupdf

from trustlens.engine import load_sample, timeline
from trustlens.history import connect
from trustlens.ingest import split_text

PDF_LOCK = Lock()
MAX_BYTES = 10 * 1024 * 1024


def extract(name, data):
    """Parse bytes in memory. A filename is a citation label, never an output path."""
    if not name.lower().endswith(".pdf") or len(name) > 150 or re.search(r"[\\/\x00-\x1f]", name):
        raise ValueError("Use a short PDF filename without slashes.")
    if len(data) > MAX_BYTES or not data.startswith(b"%PDF-"):
        raise ValueError("Select a valid PDF no larger than 10 MB.")
    rows, skipped = [], []
    try:
        with PDF_LOCK, pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                raise ValueError("Choose an unlocked PDF.")
            pages = len(doc)
            if pages > 100:
                raise ValueError("Use at most 100 pages per PDF.")
            for n, page in enumerate(doc, 1):
                text = page.get_text("text", sort=True)
                if not text.strip():
                    skipped.append(n)
                for j, block in enumerate(split_text(text, 100, 20), 1):
                    rows.append(dict(source=name, page=n, chunk_on_page=j, text=block))
                    if len(rows) > 600:
                        raise ValueError("Please split this very long document first.")
    except (pymupdf.FileDataError, RuntimeError) as exc:
        raise ValueError("This file could not be read as a PDF.") from exc
    if not rows:
        raise ValueError("No selectable text found. Scanned documents need OCR first.")
    return rows, {"source": name, "pages": pages, "chunks": len(rows), "skipped": skipped}


def prepare(title, uploads):
    if not 1 <= len(uploads) <= 8 or not 1 <= len(title.strip()) <= 70:
        raise ValueError("Give this set a title and include 1–8 versions of the same policy.")
    chunks, dates, docs = [], {}, []
    for name, day, data in uploads:
        if name.casefold() in {s.casefold() for s in dates}:
            raise ValueError("Use a different filename for each edition.")
        dates[name] = date.fromisoformat(day).isoformat()
        rows, doc = extract(name, data)
        doc["effective"] = dates[name]
        docs.append(doc)
        chunks.extend(rows)
    timeline(chunks, dates, "9999-12-31")
    docs.sort(key=lambda d: d["effective"])
    return {"title": title.strip(), "documents": docs, "chunks": chunks, "dates": dates}


def database(path):
    con = connect(path)
    con.execute("""CREATE TABLE IF NOT EXISTS policy_sets (
        id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL,
        documents TEXT NOT NULL, chunks TEXT NOT NULL)""")
    return con


def add_set(item, db):
    with closing(database(db)) as con, con:
        return con.execute(
            "INSERT INTO policy_sets(title,documents,chunks) VALUES (?,?,?)",
            (item["title"], json.dumps(item["documents"]), json.dumps(item["chunks"])),
        ).lastrowid


def sample():
    chunks, dates = load_sample()
    timeline(chunks, dates, "9999-12-31")
    docs = []
    for name in sorted(dates, key=dates.get):
        group = [r for r in chunks if r["source"] == name]
        docs.append(
            dict(
                source=name,
                effective=dates[name],
                pages=max(r["page"] for r in group),
                chunks=len(group),
                skipped=[],
            )
        )
    return dict(id=0, title="Internship policy · demo", documents=docs, chunks=chunks, dates=dates)


def collections(db):
    items = []
    try:
        example = sample()
        items.append({k: example[k] for k in ("id", "title", "documents")})
    except (OSError, ValueError, TypeError, KeyError):
        pass  # Custom collections can still be used without the original demo.
    with closing(database(db)) as con:
        for row in con.execute("SELECT id,title,documents FROM policy_sets ORDER BY id DESC"):
            items.append(
                {"id": row["id"], "title": row["title"], "documents": json.loads(row["documents"])}
            )
    return items


def read_set(key, db):
    if key == 0:
        return sample()
    with closing(database(db)) as con:
        row = con.execute("SELECT * FROM policy_sets WHERE id=?", (key,)).fetchone()
    if row is None:
        raise KeyError("Missing collection")
    docs = json.loads(row["documents"])
    return dict(
        id=key,
        title=row["title"],
        documents=docs,
        chunks=json.loads(row["chunks"]),
        dates={d["source"]: d["effective"] for d in docs},
    )


def remove_set(key, db):
    with closing(database(db)) as con, con:
        return con.execute("DELETE FROM policy_sets WHERE id=?", (key,)).rowcount
