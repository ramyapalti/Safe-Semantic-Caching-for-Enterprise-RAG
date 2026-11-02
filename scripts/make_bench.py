"""Build a query stream from miss_answers.jsonl: every question and paraphrase, shuffled."""
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

SRC = Path("data/processed/miss_answers.jsonl")
OUT = Path("data/processed/bench.jsonl")
START = datetime(2010, 4, 5, 9, 0)     # the week after our documents
STEP = timedelta(minutes=5)            # one query every 5 simulated minutes
USER = "u_a_analyst"                   # sees everything; other users come in Step 4


def main(seed=0):
    rows = [json.loads(l) for l in SRC.open(encoding="utf-8") if l.strip()]
    queries = [{"qid": r["qid"], "question": q, "user_id": USER}
               for r in rows for q in [r["question"], *r.get("paraphrases", [])]]
    random.Random(seed).shuffle(queries)          # fixed seed -> same order every time
    for i, q in enumerate(queries):
        q["time"] = (START + i * STEP).isoformat()

    with OUT.open("w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"{len(rows)} questions -> {len(queries)} queries written to {OUT}")


if __name__ == "__main__":
    main()