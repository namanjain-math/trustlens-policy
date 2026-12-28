"""Verification for the visitor app. No shared collections, reports or document indexes."""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import BoundedSemaphore
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "docs" / "policies"
DATES = json.loads((ROOT / "trustlens" / "editions.json").read_text(encoding="utf-8"))
LIMIT = 3 * 1024 * 1024
SLOTS = BoundedSemaphore(2)


def examples():
    return [(name, day, (SAMPLES / name).read_bytes()) for name, day in DATES.items()]


def _extract(uploads):
    from trustlens.library import prepare

    item = prepare("Visitor", uploads)
    if any(doc["pages"] > 20 for doc in item["documents"]) or len(item["chunks"]) > 80:
        raise ValueError("Use at most 20 pages per PDF and 80 passages in total.")
    if any(doc["skipped"] for doc in item["documents"]):
        raise ValueError("A page has no selectable text. Remove blank pages or apply OCR first.")
    if sum(len(c["text"]) for c in item["chunks"]) > 100_000:
        raise ValueError("Too much text. Try a shorter policy.")
    return item


def read_uploads(uploads):
    """Parse in a short-lived child using stdin/stdout, never a visitor-supplied path."""
    if not 1 <= len(uploads) <= 2:
        raise ValueError("Choose one or two editions.")
    if any(len(data) > LIMIT or not data.startswith(b"%PDF-") for _, _, data in uploads):
        raise ValueError("Each file must be a PDF up to 3 MB.")
    if not SLOTS.acquire(blocking=False):
        raise ValueError("Both readers are busy. Try again shortly.")
    try:
        data = [[name, day, base64.b64encode(raw).decode()] for name, day, raw in uploads]
        env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "LANG") if k in os.environ}
        env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONUTF8="1")
        result = subprocess.run(
            [sys.executable, "-m", "trustlens.visitor"], cwd=ROOT, env=env,
            input=json.dumps(data).encode(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=12, check=True,
        )
        item = json.loads(result.stdout)
    except (subprocess.SubprocessError, OSError, json.JSONDecodeError) as exc:
        raise ValueError("Could not process this document. Try a smaller text PDF.") from exc
    finally:
        SLOTS.release()
    if "error" in item:
        raise ValueError(item["error"])
    return item


def check(item, claim, day, mode="rules", models=None, normalize=True):
    from trustlens.engine import PolicyEngine
    from trustlens.selective import verify_claim

    if not 1 <= len(claim.strip()) <= 500:
        raise ValueError("Enter a claim of 1–500 characters.")
    if mode not in ("rules", "selective", "hybrid"):
        raise ValueError("Choose a valid mode.")
    rules = PolicyEngine(item["chunks"], item["dates"])

    def hybrid(text, as_of, k):
        if models is None:
            raise ValueError("This instance runs Rules only.")
        encoder, nli, lock = models()
        with lock:
            engine = PolicyEngine(item["chunks"], item["dates"], encoder, nli)
            return engine.check(text, as_of, k)

    request = SimpleNamespace(claim=claim.strip(), as_of=day, mode=mode, k=1, normalize=normalize)
    return verify_claim(request, rules, hybrid)


if __name__ == "__main__":
    if sys.platform == "linux":
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
        resource.setrlimit(resource.RLIMIT_AS, (768 * 1024**2, 768 * 1024**2))
    try:
        files = [(name, day, base64.b64decode(data)) for name, day, data in json.load(sys.stdin)]
        print(json.dumps(_extract(files)))
    except ValueError as exc:
        print(json.dumps({"error": str(exc)[:220]}))
    except Exception:
        print(json.dumps({"error": "Unable to extract text. Try another PDF."}))
