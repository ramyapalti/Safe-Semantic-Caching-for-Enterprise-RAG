"""No-answer probes: their answer is not in the cache, so every hit is wrong.
  python -m scripts.eval_probes --verifiers none,slots,slots+ans
"""
import argparse

import numpy as np

from safecache.config import load_config
from safecache.embed import Embedder
from safecache.providers import read_jsonl
from safecache.verify import make_verifier
from scripts.analyze_hard_negatives import phrasings

ap = argparse.ArgumentParser()
ap.add_argument("--verifiers", default="none,slots,slots+ans")
args = ap.parse_args()
cfg = load_config()
rows = read_jsonl(cfg["paths"]["miss_answers"])
probes = read_jsonl("data/processed/probes.jsonl")
texts = [t for r in rows for t in phrasings(r)]
ans = [r["answer"] for r in rows for _ in phrasings(r)]
emb = Embedder(cfg["embedding"]["model_path"])
S = emb.encode([p["question"] for p in probes]) @ emb.encode(texts).T

for spec in args.verifiers.split(","):
    v = make_verifier(spec.strip())
    for t in (0.75, 0.80, 0.85, 0.90):
        hits = []
        for i, p in enumerate(probes):
            cand = [int(j) for j in np.argsort(-S[i])[:5] if S[i, j] >= t]
            if not cand:
                continue
            res = (v.accept_many([(p["question"], texts[j]) for j in cand], [ans[j] for j in cand])
                   if v else [(True, None, "")] * len(cand))
            k = next((n for n, r in enumerate(res) if r[0]), None)
            if k is not None:
                hits.append((p["qid"], round(float(S[i, cand[k]]), 3), texts[cand[k]]))
        print(f"{spec:12} t={t:.2f}  wrong-hit rate {len(hits) / len(probes):.0%}")
        if t == 0.80:
            for h in hits:
                print("     ", h)