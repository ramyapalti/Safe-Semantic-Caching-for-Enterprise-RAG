"""Append new question rows (JSONL) to miss_answers.jsonl as UTF-8; skips qids already present.
Usage: python -m scripts.append_questions data/processed/new_questions_2010-04b.jsonl
"""
import json
import sys
from pathlib import Path

MISS = Path("data/processed/miss_answers.jsonl")


def read_rows(path):
    raw = Path(path).read_bytes()
    text = raw.decode("utf-16") if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else raw.decode("utf-8-sig")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def main(path):
    old, new = read_rows(MISS), read_rows(path)
    seen = {r["qid"] for r in old}
    added = [r for r in new if r["qid"] not in seen]
    MISS.write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in old + added).encode("utf-8"))
    print(f"{len(old)} existing + {len(added)} new = {len(old) + len(added)} question groups "
          f"({len(new) - len(added)} skipped because the qid already exists)")


if __name__ == "__main__":
    main(sys.argv[1])