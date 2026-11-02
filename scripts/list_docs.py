"""Print one line per document so we can pick documents to write questions from."""
import json

with open("data/processed/docs.jsonl", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        print(d["doc_id"], d["date"], d["file"][:30], "|", d["title"][:60], f"({len(d['text'])} chars)")