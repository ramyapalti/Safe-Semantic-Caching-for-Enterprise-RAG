"""One-off: undo a PowerShell `cat a >> b` that appended UTF-16 text, then append the new rows as UTF-8."""
import json
from pathlib import Path

MISS = Path("data/processed/miss_answers.jsonl")
NEW = Path("data/processed/new_questions_2010-04.jsonl")


def decode(raw):
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    if b"\x00" in raw:
        return raw.decode("utf-16-le")
    return raw.decode("utf-8-sig")


raw = MISS.read_bytes()
starts = [i for i in (raw.find(b"\xff\xfe"), raw.find(b"\x00") - 1) if i >= 0]
if starts:                                    # garbled UTF-16 tail found: keep only what came before it
    raw = raw[:min(starts)]
    print(f"cut miss_answers.jsonl at byte {min(starts)}")
old_lines = [l for l in raw.decode("utf-8-sig").splitlines() if l.strip()]
old_rows = [json.loads(l) for l in old_lines]  # fails loudly if anything before the cut is damaged

new_text = decode(NEW.read_bytes())
if "Ã" in new_text:
    raise SystemExit("new_questions file itself is mangled (contains 'Ã'); re-save it as UTF-8 first")
new_rows = [json.loads(l) for l in new_text.splitlines() if l.strip()]

seen = {r["qid"] for r in old_rows}
rows = old_rows + [r for r in new_rows if r["qid"] not in seen]
MISS.write_bytes(("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode("utf-8"))
print(f"{len(old_rows)} existing + {len(rows) - len(old_rows)} new = {len(rows)} question groups")