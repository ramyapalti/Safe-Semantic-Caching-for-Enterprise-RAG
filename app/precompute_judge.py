"""Score every (question, cached question) pair the demo can show with the project's judge, once.

The dashboard then looks the scores up instead of running an LLM on every click. Pairs: each mock phrasing and
probe against its nearest cached questions (top --k by cosine with the demo's embedder).

    python app/precompute_judge.py                       # Qwen3-0.6B on CPU, a few minutes
    python app/precompute_judge.py --model Qwen/Qwen3-4B --device cuda
"""
import argparse
import json
import time
from pathlib import Path

from engine import JUDGE_FILE, Engine, pair_key   # also puts src/ on sys.path

from safecache.judge import make_judge


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--k", type=int, default=8, help="nearest cached questions per phrasing")
    args = ap.parse_args()

    eng = Engine()
    queries = [q for r in eng.rows for q in [r["question"], *r["paraphrases"]]] + [p["question"] for p in eng.probes]
    pairs = sorted({(q, eng.entries[i]["question"]) for q in queries for i, _ in eng.candidates(q, args.k)})
    print(f"{len(queries)} questions -> {len(pairs)} pairs to score with {args.model} on {args.device}")
    judge = make_judge(args.model, backend="hf", device=args.device, dtype=args.dtype)
    t0 = time.time()
    scores = judge.score(pairs, batch_size=16)
    print(f"scored in {time.time() - t0:.0f} s")
    JUDGE_FILE.write_text(json.dumps({
        "model": args.model, "prompt_id": judge.prompt_id, "embedder": Path(eng.model_path).name,
        "scores": {pair_key(a, b): round(p, 6) for (a, b), p in zip(pairs, scores)}}, indent=0), encoding="utf-8")
    print(f"wrote {JUDGE_FILE}")


if __name__ == "__main__":
    main()
