"""Final comparison: cosine / slots / adapter, with and without the LLM judge. Warm cache, leak-free.

Phrasings are split into folds grouped by look-alike family (as in train_adapter). Inside each fold,
every phrasing is a query and every OTHER phrasing of that fold is cached. The adapter for a fold is
trained on the other folds only (synthetic swaps, no human look-alike labels). A pipeline walks the
top-k neighbours best-first and serves the first one that passes its checks:
    score >= t   and   (slots: no slot conflict)   and   (judge: P(Yes) >= tau)
(t, tau) are chosen on the same data for every pipeline, so compare pipelines with each other,
not with certified LTT numbers.

  python -m scripts.eval_final                         # Qwen3-0.6B judge (fine on CPU)
  python -m scripts.eval_final --judge Qwen/Qwen3-4B   # stronger judge (GPU recommended)
Writes results/final/: summary.csv, grid.csv, wrong_hits.csv, missed.csv and four PNG plots.
"""
import argparse
import json
import random
from argparse import Namespace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from safecache.config import load_config
from safecache.embed import Embedder
from safecache.providers import read_jsonl
from safecache.verify import SlotChecker
from scripts.analyze_hard_negatives import families, phrasings
from scripts.train_adapter import counterfactuals, train


OUT = Path("results/final")
TS = np.round(np.arange(0.70, 0.991, 0.01), 2)
TAUS = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
CAPS = (0.02, 0.05, 0.10)
PIPELINES = [  # name, similarity, slot rule, judge
    ("cosine", "cos", False, False),
    ("cosine + slots", "cos", True, False),
    ("cosine + judge", "cos", False, True),
    ("cosine + slots + judge", "cos", True, True),
    ("adapter", "ada", False, False),
    ("adapter + judge", "ada", False, True),
    ("adapter + slots + judge", "ada", True, True),
]
COLORS = {"cosine": "#bdbdbd", "cosine + slots": "#757575", "cosine + judge": "#90caf9",
          "cosine + slots + judge": "#1565c0", "adapter": "#ffcc80", "adapter + judge": "#ef6c00",
          "adapter + slots + judge": "#bf360c"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- data and embeddings
    cfg = load_config()
    rows = read_jsonl(cfg["paths"]["miss_answers"])
    fam_of = families(rows)
    texts = [t for r in rows for t in phrasings(r)]
    own = np.array([r["qid"] for r in rows for _ in phrasings(r)])
    fam = np.array([fam_of[q] for q in own])
    n = len(texts)
    enc = Embedder(cfg["embedding"]["model_path"])
    E = enc.encode(texts)
    cf_text, cf_src = [], []
    for i, t in enumerate(texts):
        for c in counterfactuals(t, rng):
            cf_text.append(c)
            cf_src.append(i)
    C = enc.encode(cf_text)
    V = torch.from_numpy(np.vstack([E, C]).astype(np.float32))
    own_all = np.concatenate([own, np.array(["<cf>"] * len(C))])
    hp = Namespace(rank=128, epochs=30, batch=64, k=8, tau=0.05, lr=1e-3)

    # ---- folds: cosine and cross-validated adapter similarity, within-fold pairs only
    roots = sorted(set(fam))
    rng.shuffle(roots)
    fold_of = {r: k % args.folds for k, r in enumerate(roots)}
    fold = np.array([fold_of[f] for f in fam])
    SIM = {"cos": np.full((n, n), -np.inf), "ada": np.full((n, n), -np.inf)}
    for k in range(args.folds):
        te, tr = np.where(fold == k)[0], np.where(fold != k)[0]
        trs = set(tr.tolist())
        cf_of = {int(i): [] for i in tr}
        for m, s in enumerate(cf_src):
            if s in trs:
                cf_of[s].append(n + m)
        A = train(V, own_all, tr, cf_of, {}, hp)
        with torch.no_grad():
            Z = A(V[torch.from_numpy(te)]).numpy()
        SIM["cos"][np.ix_(te, te)] = E[te] @ E[te].T
        SIM["ada"][np.ix_(te, te)] = Z @ Z.T
        print(f"fold {k}: {len(te)} test phrasings; adapter trained on {len(tr)}")
    for S in SIM.values():
        np.fill_diagonal(S, -np.inf)

    K = args.top_k
    cand = {s: np.argsort(-SIM[s], axis=1)[:, :K] for s in SIM}
    pairs = sorted({(i, int(j)) for s in SIM for i in range(n) for j in cand[s][i] if np.isfinite(SIM[s][i, j])})
    sc = SlotChecker()
    slot_ok = {(i, j): sc.check(texts[i], texts[j])[0] for i, j in pairs}

    # ---- judge every candidate pair once (cached on disk)
    from safecache.judge import Judge
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    judge = Judge(args.judge, device=dev, dtype="fp16" if dev == "cuda" else "fp32",
                  domain_hint=(cfg.get("judge") or {}).get("domain_hint"))
    cache_path = OUT / f"judge_{args.judge.replace('/', '_')}_{judge.prompt_id}.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    key = lambda i, j: f"{texts[i]}\t{texts[j]}"
    todo = [p for p in pairs if key(*p) not in cache]
    print(f"{len(pairs)} candidate pairs, {len(todo)} to judge on {dev} with {args.judge}")
    for s in range(0, len(todo), 128):
        chunk = todo[s:s + 128]
        for (i, j), p in zip(chunk, judge.score([(texts[i], texts[j]) for i, j in chunk], batch_size=16)):
            cache[key(i, j)] = p
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
        print(f"  judged {s + len(chunk)}/{len(todo)}", flush=True)
    J = {p: cache[key(*p)] for p in pairs}

    # ---- replay every pipeline over the (t, tau) grid
    def run(sim, use_slots, use_judge, t, tau):
        S, served, calls = SIM[sim], np.full(n, -1), np.zeros(n, int)
        for i in range(n):
            for j in cand[sim][i]:
                j = int(j)
                if S[i, j] < t:
                    break
                if use_slots and not slot_ok[(i, j)]:
                    continue
                if use_judge:
                    calls[i] += 1
                    if J[(i, j)] < tau:
                        continue
                served[i] = j
                break
        return served, calls

    servable = np.array([np.isfinite(SIM["cos"][i][own == own[i]]).any() for i in range(n)])
    oracle = servable.mean()                                   # a paraphrase of the query is in the cache

    grid = []
    for name, sim, sl, jd in PIPELINES:
        for t in TS:
            for tau in (TAUS if jd else [None]):
                served, calls = run(sim, sl, jd, t, tau)
                hit = served >= 0
                right = hit & (own[np.maximum(served, 0)] == own)
                grid.append({"pipeline": name, "t": t, "tau": tau, "correct": right.mean(),
                             "wrong": (hit & ~right).mean(), "miss": (~hit).mean(), "judge_calls": calls.mean()})
    G = pd.DataFrame(grid)
    G.to_csv(OUT / "grid.csv", index=False)

    summ, best_pt = [], {}
    for name, *_ in PIPELINES:
        g = G[G.pipeline == name]
        row = {"pipeline": name}
        for c in CAPS:
            ok = g[g.wrong <= c].sort_values(["correct", "judge_calls"], ascending=[False, True])
            row[f"correct@{c:.0%}"] = ok.iloc[0].correct if len(ok) else 0.0
            if c == 0.05 and len(ok):
                b = ok.iloc[0]
                best_pt[name] = (b.t, None if pd.isna(b.tau) else b.tau)
                row.update({"wrong@5%": b.wrong, "miss@5%": b.miss, "t@5%": b.t, "tau@5%": b.tau,
                            "judge_calls@5%": b.judge_calls})
        summ.append(row)
    M = pd.DataFrame(summ)
    M.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"\nupper bound (a paraphrase is cached): {oracle:.1%}\n")
    print(M.round(3).to_string(index=False))

    # ---- wrong hits and missed paraphrases at each pipeline's 5% operating point
    wrong_rows, miss_rows = [], []
    for name, sim, sl, jd in PIPELINES:
        if name not in best_pt:
            continue
        t, tau = best_pt[name]
        served, _ = run(sim, sl, jd, t, tau)
        for i in range(n):
            j = served[i]
            if j >= 0 and own[j] != own[i]:
                wrong_rows.append({"pipeline": name, "qid": own[i], "served_qid": own[j],
                                   "score": round(float(SIM[sim][i, j]), 3), "judge": round(J.get((i, j), np.nan), 3),
                                   "query": texts[i], "served": texts[j]})
            if servable[i] and not (j >= 0 and own[j] == own[i]):
                same = [x for x in range(n) if own[x] == own[i] and x != i]
                p = max(same, key=lambda x: SIM[sim][i, x])
                if j >= 0:
                    why = "wrong answer served first"
                elif p not in cand[sim][i]:
                    why = "paraphrase not in top-k"
                elif SIM[sim][i, p] < t:
                    why = "paraphrase scored below threshold"
                elif sl and not slot_ok[(i, p)]:
                    why = "slot rule rejected paraphrase"
                elif jd and J[(i, p)] < tau:
                    why = "judge rejected paraphrase"
                else:
                    why = "other"
                miss_rows.append({"pipeline": name, "qid": own[i], "why": why,
                                  "score": round(float(SIM[sim][i, p]), 3), "query": texts[i], "paraphrase": texts[p]})
    pd.DataFrame(wrong_rows).to_csv(OUT / "wrong_hits.csv", index=False)
    MISS = pd.DataFrame(miss_rows)
    MISS.to_csv(OUT / "missed.csv", index=False)

    # ---- plot 1: correct hits at a 5% wrong-hit cap
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    y = np.arange(len(M))[::-1]
    ax.barh(y, M["correct@5%"] * 100, color=[COLORS[p] for p in M.pipeline])
    calls = np.nan_to_num(M.get("judge_calls@5%", pd.Series([0] * len(M))).to_numpy(dtype=float))
    for yy, v, c in zip(y, M["correct@5%"], calls):
        ax.text(v * 100 + 0.6, yy, f"{v:.0%}" + (f"   ({c:.1f} judge calls / query)" if c > 0 else ""),
                va="center", fontsize=8)
    ax.axvline(oracle * 100, ls="--", c="k", lw=1)
    ax.text(oracle * 100 - 0.5, y.max() + 0.45, f"upper bound {oracle:.0%}", ha="right", fontsize=8)
    ax.set_yticks(y, M.pipeline)
    ax.set_xlim(0, 100)
    ax.set_xlabel("queries answered correctly from the cache (%)")
    ax.set_title("Correct cache hits when wrong answers are capped at 5% of queries")
    fig.tight_layout()
    fig.savefig(OUT / "f1_correct_at_5pct.png", dpi=160)
    plt.close(fig)

    # ---- plot 2: trade-off curves
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for name, *_ in PIPELINES:
        g = G[G.pipeline == name].sort_values("wrong")
        ax.plot(g.wrong * 100, g.correct.cummax() * 100, label=name, color=COLORS[name],
                ls="-" if "judge" in name else "--", lw=2)
    ax.axhline(oracle * 100, ls=":", c="k", lw=1, label="upper bound")
    ax.axvline(5, c="#c62828", lw=0.8, alpha=0.5)
    ax.set(xlim=(0, 15), ylim=(0, 100), xlabel="wrong answers served (% of queries)",
           ylabel="correct answers served (% of queries)",
           title="More hits vs. more wrong answers (up and left is better)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "f2_tradeoff.png", dpi=160)
    plt.close(fig)

    # ---- plot 3: what happens to every query at the 5% operating point
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    left = np.zeros(len(M))
    for col, color, label in [("correct@5%", "#2e7d32", "correct answer"), ("wrong@5%", "#c62828", "wrong answer"),
                              ("miss@5%", "#bdbdbd", "cache miss (goes to RAG)")]:
        v = M.get(col, pd.Series([0] * len(M))).fillna(0).to_numpy() * 100
        ax.barh(y, v, left=left, color=color, label=label)
        left += v
    ax.set_yticks(y, M.pipeline)
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of queries (%)")
    ax.set_title("Outcome of every query (wrong answers capped at 5%)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "f3_outcomes.png", dpi=160)
    plt.close(fig)

    # ---- plot 4: the gap - why servable queries are not answered, for the best pipeline
    best = M.sort_values("correct@5%", ascending=False).pipeline.iloc[0]
    sub = MISS[MISS.pipeline == best]
    shares = sub.why.value_counts() / servable.sum() * 100
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(shares.index[::-1], shares.values[::-1], color="#78909c")
    for k, v in enumerate(shares.values[::-1]):
        ax.text(v + 0.3, k, f"{v:.0f}%", va="center", fontsize=8)
    got = M.loc[M.pipeline == best, "correct@5%"].iloc[0] / oracle * 100
    ax.set_xlabel("share of queries that HAD a cached paraphrase (%)")
    ax.set_title(f"The remaining gap for '{best}': {got:.0f}% of answerable queries served correctly")
    fig.tight_layout()
    fig.savefig(OUT / "f4_gap.png", dpi=160)
    plt.close(fig)
    print(f"\nbest pipeline at 5%: {best}\nwrote {OUT}/")


if __name__ == "__main__":
    main()