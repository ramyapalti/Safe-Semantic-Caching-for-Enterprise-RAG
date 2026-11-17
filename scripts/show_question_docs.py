import json
from pathlib import Path

docs = {json.loads(l)["doc_id"]: json.loads(l) for l in Path("data/processed/docs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
for l in Path("data/processed/miss_answers.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(l)
    if int(r["qid"][1:]) <= 15:
        print(r["qid"], r["question"][:60])
        for d in r["doc_ids"]:
            print("     ", d, docs[d]["title"][:70])