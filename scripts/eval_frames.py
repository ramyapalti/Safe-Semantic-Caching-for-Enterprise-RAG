"""Does reading the meaning of a question (its frame) tell paraphrases apart from look-alikes?

For every phrasing in the question file, an LLM writes its frame (topic, subject, attribute, time,
place, qualifiers; see safecache/frames.py). Then, for paraphrase pairs (same question) and
look-alike pairs (same family, different question):

  topic          is the topic the same? It should be for both kinds: topic names the area, not the fact.
  word rule      a slot conflicts when each value has a word the other lacks
  embedding rule a slot conflicts when the BGE-M3 cosine of the two slot values is below a cutoff
                 (language-neutral; tolerant of rewording such as "amount raised" vs "how much raised")

A good rule flags most look-alike pairs and few paraphrase pairs. For comparison, the English regex
slot rules flagged 22% of look-alike pairs at 4% paraphrase false alarms (months and quarters), or
44% at 19% (with capitalised names).

Usage:
  python -m scripts.eval_frames --model Qwen/Qwen3-4B
"""
import argparse
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from safecache.config import load_config
from safecache.frames import SLOTS, compare, frame_messages, normalize, prompt_id, slot_text
from safecache.llm import ChatLLM, parse_json
from safecache.m3 import M3Encoder
from scripts.eval_scorers import families, phrasings, pick_device
from safecache.providers import read_jsonl

OUT = Path("results/local/frames")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = pick_device(args.device)

    rows = read_jsonl(cfg["paths"]["miss_answers"])
    fam_of = families(rows)
    texts = [t for r in rows for t in phrasings(r)]
    owner = [r["qid"] for r in rows for _ in phrasings(r)]

    # ---- frames, cached per model and prompt
    OUT.mkdir(parents=True, exist_ok=True)
    cache_path = OUT / f"cache_{args.model.replace('/', '_')}_{args.dtype}_{prompt_id()}.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    todo = [t for t in texts if t not in cache]
    print(f"{len(texts)} phrasings, {len(todo)} without a frame yet")
    if todo:
        llm = ChatLLM(args.model, device=device, dtype=args.dtype)
        for i in range(0, len(todo), 32):
            chunk = todo[i:i + 32]
            outs = llm.generate([frame_messages(t) for t in chunk], max_new_tokens=120, batch_size=args.batch_size)
            for t, o in zip(chunk, outs):
                cache[t] = o
            cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            print(f"  framed {min(i + 32, len(todo))}/{len(todo)}", flush=True)
        del llm
        if device == "mps":
            torch.mps.empty_cache()
    frames = [normalize(parse_json(cache[t])) for t in texts]
    bad = sum(f is None for f in frames)
    print(f"unusable frames: {bad}/{len(frames)}")
    frames = [f or {"topic": "", **{s: [] for s in SLOTS}} for f in frames]

    # ---- pairs
    para, look = [], []
    for i, j in itertools.combinations(range(len(texts)), 2):
        if owner[i] == owner[j]:
            para.append((i, j))
        elif fam_of[owner[i]] == fam_of[owner[j]]:
            look.append((i, j))

    # ---- slot embeddings (BGE-M3 dense) for the embedding rule
    enc = M3Encoder(cfg["embedding"]["model_path"], device=device)
    values = sorted({slot_text(f, s) for f in frames for s in SLOTS if f[s]} | {f["topic"] for f in frames if f["topic"]})
    vec = dict(zip(values, enc.encode(values, outputs=("dense",))["dense"]))

    def slot_sims(i, j):
        """{slot: cosine} for slots filled in both frames."""
        out = {}
        for s in SLOTS:
            if frames[i][s] and frames[j][s]:
                out[s] = float(vec[slot_text(frames[i], s)] @ vec[slot_text(frames[j], s)])
        return out

    def stats(pairs):
        word = [compare(frames[i], frames[j]) for i, j in pairs]
        sims = [slot_sims(i, j) for i, j in pairs]
        topic_same = [bool(frames[i]["topic"]) and frames[i]["topic"].lower() == frames[j]["topic"].lower()
                      for i, j in pairs]
        topic_cos = [float(vec[frames[i]["topic"]] @ vec[frames[j]["topic"]])
                     if frames[i]["topic"] and frames[j]["topic"] else np.nan for i, j in pairs]
        return word, sims, topic_same, topic_cos

    wp, sp, tp, cp = stats(para)
    wl, sl, tl, cl = stats(look)
    report = {"model": args.model, "prompt_id": prompt_id(), "phrasings": len(texts), "unusable": bad,
              "paraphrase_pairs": len(para), "lookalike_pairs": len(look)}

    report["topic"] = {"identical_topic_paraphrase": float(np.mean(tp)), "identical_topic_lookalike": float(np.mean(tl)),
                       "topic_cosine_paraphrase": float(np.nanmean(cp)), "topic_cosine_lookalike": float(np.nanmean(cl)),
                       "distinct_topics": sorted({f["topic"] for f in frames})[:40]}
    report["word_rule"] = {
        "any_slot": {"paraphrase_flagged": float(np.mean([bool(w) for w in wp])),
                     "lookalike_flagged": float(np.mean([bool(w) for w in wl]))},
        "by_slot": {s: {"paraphrase_flagged": float(np.mean([s in w for w in wp])),
                        "lookalike_flagged": float(np.mean([s in w for w in wl]))} for s in SLOTS}}

    # embedding rule: score = lowest slot cosine (1.0 when no slot is filled in both)
    lowest = lambda sims: min(sims.values()) if sims else 1.0
    sp_low, sl_low = np.array([lowest(x) for x in sp]), np.array([lowest(x) for x in sl])
    y = np.r_[np.zeros(len(sp_low)), np.ones(len(sl_low))]
    emb = {"auc_lookalike_vs_paraphrase": float(roc_auc_score(y, -np.r_[sp_low, sl_low])), "cutoffs": []}
    for c in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9):
        emb["cutoffs"].append({"cutoff": c, "paraphrase_flagged": float((sp_low < c).mean()),
                               "lookalike_flagged": float((sl_low < c).mean())})
    report["embedding_rule"] = emb

    print(f"\ntopic identical: paraphrases {np.mean(tp):.0%}, look-alikes {np.mean(tl):.0%} "
          f"(topic cosine {np.nanmean(cp):.2f} / {np.nanmean(cl):.2f})")
    print(f"word rule, any slot: flags {np.mean([bool(w) for w in wl]):.0%} of look-alike pairs, "
          f"{np.mean([bool(w) for w in wp]):.0%} of paraphrase pairs")
    for s, v in report["word_rule"]["by_slot"].items():
        print(f"   {s:10} look-alikes {v['lookalike_flagged']:.0%}  paraphrases {v['paraphrase_flagged']:.0%}")
    print(f"embedding rule, AUC {emb['auc_lookalike_vs_paraphrase']:.3f}")
    for c in emb["cutoffs"]:
        print(f"   cutoff {c['cutoff']:.2f}: look-alikes {c['lookalike_flagged']:.0%}  paraphrases {c['paraphrase_flagged']:.0%}")

    examples = []
    for i, j in look[:: max(1, len(look) // 12)][:12]:
        examples.append({"a": texts[i], "b": texts[j], "frame_a": frames[i], "frame_b": frames[j],
                         "word_conflicts": compare(frames[i], frames[j]), "slot_cosines": slot_sims(i, j)})
    report["lookalike_examples"] = examples
    out = OUT / f"{datetime.now():%Y-%m-%d_%H%M%S}_{args.model.replace('/', '_')}.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / f"frames_{args.model.replace('/', '_')}_{prompt_id()}.jsonl").write_text(
        "\n".join(json.dumps({"qid": q, "text": t, "frame": f}, ensure_ascii=False)
                  for q, t, f in zip(owner, texts, frames)) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
