"""Generate two fictional policy editions and extract their text locally."""

from pathlib import Path

import pymupdf

from trustlens.ingest import read_pdf, save_chunks


def create_sample(path, year, stipend):
    pages = [
        (
            "Stipend and duration",
            f"Interns receive a monthly stipend of INR {stipend}. "
            "The internship lasts six months. Payments are issued on the last working day of each month.",
        ),
        (
            "Mentoring and assessment",
            "Each intern meets a mentor every Friday. Interns submit a project report in the final week. "
            "The mentor reviews the report before the closing presentation.",
        ),
    ]
    with pymupdf.open() as document:
        for heading, body in pages:
            page = document.new_page(width=480, height=300)
            page.insert_text(
                (32, 43),
                f"TRUSTLENS   /   FICTIONAL INTERNSHIP POLICY   /   {year}",
                fontsize=10,
                color=(0, 0.4, 0.4),
            )
            page.insert_text((32, 92), heading, fontsize=20)
            page.insert_textbox((32, 118, 448, 265), body, fontsize=13, lineheight=1.45)
        document.save(path)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1] / "output"
    folder.mkdir(exist_ok=True)
    chunks = []
    for year, stipend in [(2024, "20,000"), (2026, "25,000")]:
        path = folder / f"policy_{year}.pdf"
        create_sample(path, year, stipend)
        chunks.extend(read_pdf(path))
    save_chunks(chunks)
