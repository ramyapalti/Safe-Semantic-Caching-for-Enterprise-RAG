"""Build a shuffled query stream from miss_answers.jsonl."""
import argparse
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

SRC = Path("data/processed/miss_answers.jsonl")
DEFAULT_OUT = Path("data/processed/bench.jsonl")
START = datetime(2010, 4, 5, 9, 0)
STEP = timedelta(minutes=5)
USER = "u_a_analyst"


def main(seed=0, out=DEFAULT_OUT, src=SRC):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in Path(src).open(encoding="utf-8") if line.strip()]
    queries = [
        {"qid": row["qid"], "question": question, "user_id": USER}
        for row in rows
        for question in [row["question"], *row.get("paraphrases", [])]
    ]
    random.Random(seed).shuffle(queries)
    for i, query in enumerate(queries):
        query["time"] = (START + i * STEP).isoformat()
    with out.open("w", encoding="utf-8") as f:
        for query in queries:
            f.write(json.dumps(query, ensure_ascii=False) + "\n")
    print(f"{len(rows)} questions -> {len(queries)} queries written to {out}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--src", default=str(SRC), help="question file in miss_answers.jsonl format")
    args = parser.parse_args()
    main(args.seed, args.out, args.src)
