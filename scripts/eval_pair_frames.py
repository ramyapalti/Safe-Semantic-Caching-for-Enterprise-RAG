"""Paired frame comparison vs the Yes/No judge, on the same question pairs.

Paired comparison (safecache/frames.py, pair_messages): the LLM reads both questions, names the topic,
marks each slot same / different / one_missing / none, and says whether one answer serves both.
Yes/No judge (safecache/judge.py): one forward pass, P(Yes).

Both use the same model, so the comparison is about the method. Pairs are sampled from the question
file: paraphrase pairs (same question) and look-alike pairs (same family, different question).

Usage:
  python -m scripts.eval_pair_frames --model Qwen/Qwen3-4B --pairs 120
"""
import argparse
import itertools
import json
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from safecache.config import load_config
from safecache.frames import SLOTS, normalize_pair, pair_messages, pair_prompt_id
from safecache.judge import Judge
from safecache.llm import ChatLLM, parse_json
from safecache.providers import read_jsonl
from scripts.eval_scorers import families, phrasings, pick_device

OUT = Path("results/local/frames")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--pairs", type=int, default=120, help="pairs of each kind")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = pick_device(args.device)

    rows = read_jsonl(cfg["paths"]["miss_answers"])
    fam_of = families(rows)
    items = [(r["qid"], t) for r in rows for t in phrasings(r)]
    para, look = [], []
    for (qa, a), (qb, b) in itertools.combinations(items, 2):
        if qa == qb:
            para.append((a, b))
        elif fam_of[qa] == fam_of[qb]:
            look.append((a, b))
    rng = random.Random(0)
    para, look = rng.sample(para, min(args.pairs, len(para))), rng.sample(look, min(args.pairs, len(look)))
    pairs = para + look
    y_same = np.array([1] * len(para) + [0] * len(look))

    OUT.mkdir(parents=True, exist_ok=True)
    cache_path = OUT / f"paircache_{args.model.replace('/', '_')}_{args.dtype}_{pair_prompt_id()}.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    key = lambda a, b: f"{a}\t{b}"
    todo = [p for p in pairs if key(*p) not in cache]
    print(f"{len(para)} paraphrase pairs, {len(look)} look-alike pairs; {len(todo)} not compared yet")
    gen_s = None
    if todo:
        llm = ChatLLM(args.model, device=device, dtype=args.dtype)
        t0 = time.perf_counter()
        for i in range(0, len(todo), 32):
            chunk = todo[i:i + 32]
            for p, o in zip(chunk, llm.generate([pair_messages(*p) for p in chunk], max_new_tokens=100,
                                                batch_size=args.batch_size)):
                cache[key(*p)] = o
            cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            print(f"  compared {min(i + 32, len(todo))}/{len(todo)}", flush=True)
        gen_s = (time.perf_counter() - t0) / len(todo)
        t1 = time.perf_counter()
        llm.generate([pair_messages(*pairs[0])], max_new_tokens=100, batch_size=1)
        gen_one_s = time.perf_counter() - t1
        del llm
        if device == "mps":
            torch.mps.empty_cache()
    else:
        gen_one_s = None
    res = [normalize_pair(parse_json(cache[key(*p)])) for p in pairs]
    ok = np.array([r is not None for r in res])
    same = np.array([bool(r and r["same_information"]) for r in res])
    anydiff = np.array([bool(r and r["different_slots"]) for r in res])

    judge = Judge(args.model, device=device, dtype=args.dtype)
    p_yes = np.array(judge.score(pairs, batch_size=args.batch_size))

    def rates(mask_kind):
        return {"same_information_true": float(same[mask_kind].mean()),
                "any_slot_different": float(anydiff[mask_kind].mean()),
                "judge_yes_at_0.5": float((p_yes[mask_kind] >= 0.5).mean())}

    report = {"model": args.model, "pair_prompt_id": pair_prompt_id(), "unparsed": int((~ok).sum()),
              "seconds_per_pair_batched": gen_s, "seconds_one_pair": gen_one_s,
              "paraphrase": rates(y_same == 1), "lookalike": rates(y_same == 0)}
    diff_slots = Counter(s for r, y in zip(res, y_same) if r and y == 0 for s in r["different_slots"])
    false_diff = Counter(s for r, y in zip(res, y_same) if r and y == 1 for s in r["different_slots"])
    topics_same_family = Counter(r["topic"] for r in res if r)
    report["lookalike_slots_marked_different"] = dict(diff_slots)
    report["paraphrase_slots_marked_different"] = dict(false_diff)
    report["most_common_topics"] = topics_same_family.most_common(15)
    report["examples"] = [{"a": a, "b": b, "kind": "paraphrase" if y else "lookalike", "result": r,
                           "judge_p_yes": float(p)}
                          for (a, b), y, r, p in list(zip(pairs, y_same, res, p_yes))[:: max(1, len(pairs) // 16)]]

    P, L = report["paraphrase"], report["lookalike"]
    print(f"\nunparsed outputs: {report['unparsed']}/{len(pairs)}")
    print(f"paired comparison: says 'same' for {P['same_information_true']:.0%} of paraphrases and "
          f"{L['same_information_true']:.0%} of look-alikes")
    print(f"   any slot 'different': paraphrases {P['any_slot_different']:.0%}, look-alikes {L['any_slot_different']:.0%}")
    print(f"   look-alike slots marked different: {dict(diff_slots)}")
    print(f"   paraphrase slots wrongly marked different: {dict(false_diff)}")
    print(f"Yes/No judge at 0.5: says yes for {P['judge_yes_at_0.5']:.0%} of paraphrases and "
          f"{L['judge_yes_at_0.5']:.0%} of look-alikes")
    if gen_s:
        print(f"cost: {gen_s:.2f} s per pair batched, {gen_one_s:.2f} s for one pair")
    print("topics:", report["most_common_topics"][:8])
    out = OUT / f"{datetime.now():%Y-%m-%d_%H%M%S}_pairs_{args.model.replace('/', '_')}.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
