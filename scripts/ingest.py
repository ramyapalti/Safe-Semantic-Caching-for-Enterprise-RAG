"""Step 1: turn the downloaded Drive files into data/processed/docs.jsonl."""
import json
import re
from collections import Counter
from pathlib import Path

import docx       # python-docx
# import fitz       # pymupdf
import pymupdf as fitz
import openpyxl

RAW = Path("data/raw")
OUT = Path("data/processed/docs.jsonl")
DATE = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})(\d{2})")  # "2010-03-31_1812"


def read_pdf(p):
    with fitz.open(p) as d:
        return "\n".join(page.get_text() for page in d)


def read_docx(p):
    return "\n".join(par.text for par in docx.Document(p).paragraphs)


def read_xlsx(p):
    wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
    lines = []
    for ws in wb.worksheets:
        for row in ws.iter_rows(values_only=True):
            cells = [str(c) for c in row if c is not None]
            if cells:
                lines.append(" | ".join(cells))
    return "\n".join(lines)


def read_txt(p):
    return p.read_text(encoding="utf-8", errors="ignore")


READERS = {".pdf": read_pdf, ".docx": read_docx, ".xlsx": read_xlsx, ".txt": read_txt}


def folder_date(path):
    """Date and title from the nearest folder named like '2010-03-31_1812 - Title'."""
    for part in reversed(path.parts):
        m = DATE.match(part)
        if m:
            return f"{m[1]}T{m[2]}:{m[3]}:00", part
    return None, path.parent.name


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    found, skipped, empty = Counter(), Counter(), 0
    docs = []

    for p in sorted(RAW.rglob("*")):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        found[ext] += 1
        if ext not in READERS:
            skipped[ext] += 1
            continue
        try:
            text = READERS[ext](p).strip()
        except Exception as e:
            print(f"FAILED {p}: {e}")
            skipped[ext] += 1
            continue
        if not text:          # usually a scanned PDF with no text layer
            empty += 1
            continue
        date, title = folder_date(p)
        docs.append({
            "doc_id": f"d{len(docs) + 1:04d}",
            "title": title,
            "file": p.name,
            "date": date,
            "source_path": str(p.relative_to(RAW)),
            "text": text,
        })

    with OUT.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print("files found by type:  ", dict(found))
    print("skipped by type:      ", dict(skipped))
    print("empty (no text layer):", empty)
    print(f"wrote {len(docs)} docs to {OUT}")


if __name__ == "__main__":
    main()