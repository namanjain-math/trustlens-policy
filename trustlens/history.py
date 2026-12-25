"""Local, append-only history of claim checks. The output folder is ignored by Git."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parents[1] / "output" / "checks.sqlite3"


def connect(db=DEFAULT_DB):
    path = Path(db)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS checks (
        id INTEGER PRIMARY KEY, saved_utc TEXT DEFAULT CURRENT_TIMESTAMP,
        claim TEXT NOT NULL, as_of TEXT NOT NULL, mode TEXT NOT NULL,
        verdict TEXT NOT NULL, report_json TEXT NOT NULL)""")
    return con


def save(report, db=DEFAULT_DB):
    with closing(connect(db)) as con, con:
        row = con.execute(
            "INSERT INTO checks(claim, as_of, mode, verdict, report_json) VALUES (?, ?, ?, ?, ?)",
            (
                report["claim"],
                report["as_of"],
                report["mode"],
                report["verdict"],
                json.dumps(report, ensure_ascii=False, allow_nan=False),
            ),
        )
        return row.lastrowid


def recent(limit=10, db=DEFAULT_DB):
    if not 1 <= limit <= 100:
        raise ValueError("Use a limit between 1 and 100.")
    with closing(connect(db)) as con:
        rows = con.execute(
            """SELECT id, saved_utc, claim, as_of, mode, verdict
                              FROM checks ORDER BY id DESC LIMIT ?""",
            (limit,),
        )
        return [dict(row) for row in rows]


def get_check(check_id, db=DEFAULT_DB):
    with closing(connect(db)) as con:
        row = con.execute("SELECT report_json FROM checks WHERE id = ?", (check_id,)).fetchone()
        return json.loads(row["report_json"]) if row else None
