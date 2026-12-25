"""Local dashboard server with selective inference. Validate each check and save reports only on request."""

import json
from contextlib import closing
from datetime import date
from threading import Lock
from time import perf_counter
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from trustlens.engine import PolicyEngine, model_engine
from trustlens.history import DEFAULT_DB, connect, get_check, recent, save
from trustlens.library import (
    MAX_BYTES,
    add_set,
    collections,
    prepare,
    read_set,
    remove_set,
)
from trustlens.selective import verify_claim


class DashboardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    claim: str = Field(min_length=1, max_length=500)
    as_of: date
    k: int = Field(default=2, ge=1, le=10)
    save_history: bool = False
    mode: Literal["rules", "hybrid", "selective"] = "rules"
    # Default to the tested duration rewrite in Selective. Keep older requests unchanged.
    normalize: bool | None = None


def create_app(db=DEFAULT_DB, factory=model_engine, collection_loader=read_set):
    api = FastAPI(title="TrustLens · Dashboard", version="0.5")
    cache = {}
    lock = Lock()

    def lookup(key):
        try:
            return collection_loader(key, db)
        except (KeyError, ValueError, OSError) as exc:
            raise HTTPException(
                404, "Policy set missing. Refresh the library or generate the demo."
            ) from exc

    @api.get("/health")
    def health():
        return {
            "status": "ok",
            "hybrid_loaded": "engine" in cache,
            "version": "0.5",
            "modes": ["rules", "hybrid", "selective"],
        }

    @api.get("/collections")
    def library():
        return collections(db)

    @api.get("/versions")
    def versions(collection: int = 0):
        return lookup(collection)["documents"]

    @api.post("/collections", status_code=201)
    def create(
        title: str = Form(...), dates: str = Form(...), files: list[UploadFile] = File(...)
    ):
        try:
            days = json.loads(dates)
            if (
                not isinstance(days, list)
                or len(files) != len(days)
                or not 1 <= len(files) <= 8
                or not all(isinstance(d, str) for d in days)
            ):
                raise ValueError("Give each of 1–8 PDFs one effective date.")
            if any((f.size or 0) > MAX_BYTES for f in files):
                raise ValueError("Each PDF must be at most 10 MB.")
            bundle = prepare(
                title,
                [(f.filename or "", d, f.file.read(MAX_BYTES + 1)) for f, d in zip(files, days)],
            )
        except (ValueError, OverflowError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"id": add_set(bundle, db), "documents": bundle["documents"]}

    @api.delete("/collections/{key}")
    def delete(key: int):
        if key == 0:
            raise HTTPException(409, "The built-in example cannot be removed.")
        with lock:
            if not remove_set(key, db):
                raise HTTPException(404, "Policy set missing.")
            if cache.get("key") == key:
                cache.clear()
        return {"deleted": key}

    @api.post("/verify")
    def verify(request: DashboardRequest, collection: int = 0):
        started = perf_counter()
        data = lookup(collection)
        rows, dates = data["chunks"], data["dates"]
        rules = PolicyEngine(rows, dates)

        def run_hybrid(text, day, k):
            with lock:
                try:
                    previous = cache.get("engine")
                    if previous is None:
                        engine = factory(rows, dates)
                    elif (
                        cache["key"] == collection
                        and previous.chunks == rows
                        and previous.dates == dates
                    ):
                        engine = previous
                    else:
                        engine = PolicyEngine(rows, dates, previous.encoder, previous.nli_pair)
                    cache.update(engine=engine, key=collection)
                    return engine.check(text, day, k)
                except (ImportError, RuntimeError, OSError, ValueError) as exc:
                    raise HTTPException(
                        503,
                        "Hybrid check failed. Check the model cache and server log, or try Rules.",
                    ) from exc

        report = verify_claim(request, rules, run_hybrid)
        day = report["as_of"]
        report["collection"] = {"id": collection, "title": data["title"]}
        report["elapsed_ms"] = round((perf_counter() - started) * 1000, 1)
        for doc in data["documents"]:
            if doc["skipped"] and doc["effective"] <= day:
                report["warnings"].append(
                    f"{doc['source']} has pages with no extractable text. Review the original PDF."
                )
        return {"id": save(report, db) if request.save_history else None, "report": report}

    @api.get("/history")
    def history(limit: int = Query(default=10, ge=1, le=100)):
        return recent(limit, db)

    @api.get("/history/{check_id}")
    def detail(check_id: int):
        report = get_check(check_id, db)
        if report is None:
            raise HTTPException(404, "No saved check with this ID.")
        return report

    @api.get("/activity")
    def activity():
        # Summaries keep full evidence out of the chart payload.
        with closing(connect(db)) as con:
            rows = con.execute("SELECT * FROM checks ORDER BY id DESC")
            output = []
            for row in rows:
                r = json.loads(row["report_json"])
                item = {
                    k: row[k] for k in ("id", "claim", "mode", "as_of", "verdict", "saved_utc")
                }
                item.update(
                    collection=r.get("collection", {}).get("title", "Legacy collection"),
                    warnings=len(r.get("warnings", [])),
                    elapsed_ms=r.get("elapsed_ms"),
                    route=r.get("route"),
                    nli_pairs=r.get("nli_pairs"),
                )
                output.append(item)
            return output

    return api


app = create_app()
