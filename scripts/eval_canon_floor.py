"""Blend with a hard P(Yes) floor: serve the best-blend candidate only if blend >= t AND its P(Yes) >= floor (judge keeps a veto).
(t, floor) picked on training families, scored held-out. Floor 0 = plain blend.
  python -m scripts.eval_canon_floor --config configs/local_149.yaml --dir results/gcp_l4_149/judge_canon --tags vllm-none-fp16 vllm-fp8-fp16"""
import argparse, json, re
from pathlib import Path
import numpy as np
from safecache.config import load_config
from scripts.eval_canon_variants import ALPHAS, FOLDS, TGRID, heldout, size_b
from scripts.eval_judge_canon import build_scorers, candidates
from scripts.eval_scorers import load_setup, pick_device

CAPS = (0.01, 0.02, 0.05)
FLOORS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)


def family(P, Sc, fin, right, al, calls):
    bl = np.where(fin, al * P + (1 - al) * np.where(fin, Sc, 0), -np.inf)
    ar = np.arange(len(bl)); b = bl.argmax(1)
    s, r, pb = bl[ar, b], right[ar, b], P[ar, b]
    meta, C, W = [], [], []
    for fl in FLOORS:
        for t in TGRID:
            h = (s >= t) & (pb >= fl)
            meta.append((fl, t)); C.append(h & r); W.append(h & ~r)
    return meta, np.array(C), np.array(W), np.tile(calls, (len(C), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local_149.yaml"); ap.add_argument("--dir", required=True)
    ap.add_argument("--tags", nargs="+", default=["vllm-none-fp16"]); ap.add_argument("--scorer", default="cosine+slots")
    a = ap.parse_args()
    st = load_setup(pick_device("cpu"), load_config(a.config))
    own, texts, fam_of, D = st["owner"], st["texts"], st["fam_of"], st["F"]["dense"]
    fam = np.array([fam_of[x] for x in own]); first = {}
    for i, x in enumerate(own): first.setdefault(x, i)
    canon = sorted(first.values()); cs = set(canon)
    q, top = candidates(D, canon, [i for i in range(len(own)) if i not in cs]); n = len(texts)
    S = build_scorers(st)[a.scorer]; Sc = S[q[:, None], top]; fin = np.isfinite(Sc)
    calls = fin.sum(1).astype(float); right = own[top] == own[q][:, None]
    roots = np.unique(fam[q]); np.random.default_rng(0).shuffle(roots)
    fold = np.array([{r: i % FOLDS for i, r in enumerate(roots)}[x] for x in fam[q]])
    rows = ["| judge | model | a | policy | " + " | ".join(f"{100*c:g}% cap correct (wrong)" for c in CAPS) + " |", "|" + "---|" * (4 + len(CAPS))]
    for tag in a.tags:
        for f in sorted(Path(a.dir).glob(f"cache_*_{tag}_*.json"), key=lambda f: size_b(re.match(r"cache_(.+?)_" + re.escape(tag), f.name).group(1).split("_", 1)[-1])):
            model = re.match(r"cache_(.+?)_" + re.escape(tag), f.name).group(1).split("_", 1)[-1]
            if size_b(model) < 1: continue
            cache = json.loads(f.read_text()); J = np.full((n, n), np.nan)
            for i, row in zip(q, top):
                for j in row: J[i, j] = cache[f"{texts[i]}\t{texts[j]}"]
            P = J[q[:, None], top]
            for al in (0.25, 0.5, "picked"):
                als = ALPHAS if al == "picked" else (al,)
                parts = [family(P, Sc, fin, right, x, calls) for x in als]
                C, W, N = [np.concatenate([p[k] for p in parts]) for k in (1, 2, 3)]
                meta = [m for p in parts for m in p[0]]
                is0 = np.array([m[0] == 0 for m in meta])
                for name, sel in (("blend, no floor", is0), ("blend + floor (picked)", np.ones(len(meta), bool))):
                    h = heldout(C[sel], W[sel], N[sel], fold, caps=CAPS)
                    rows.append(f"| {tag} | {model} | {al} | {name} | " + " | ".join(f"{h[c][0]:.1f} ({h[c][1]:.1f})" for c in CAPS) + " |")
    out = Path(a.dir) / "summary" / "blend_floor.md"
    out.write_text("\n".join(rows) + "\n"); print("\n".join(rows)); print("wrote", out)


if __name__ == "__main__":
    main()
