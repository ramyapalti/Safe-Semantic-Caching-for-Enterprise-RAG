"""Honest numbers for the judge: choose the thresholds on half of the question families, score them on the other half.

eval_judge.py picks (lo, hi, tau) and reports its result on the same data, so every number is optimistic and
differences of a few points between precisions cannot be trusted. This script needs no GPU and runs no judge.
It reads the judge scores already cached by eval_judge.py and does, for many random splits of the question families:

  1. pick the policy (lo, hi, tau) with the most correct hits whose wrong-hit rate is <= cap, using only the
     queries of the TRAIN families;
  2. score that policy on the queries of the TEST families (different families, never used to choose);
  3. repeat, so each number comes with a spread, and compare every precision with the fp16 reference on the SAME
     splits (paired), which is what shows whether a quantized judge is really worse.

Every policy is replayed once on the full streams and the outcome of each query is stored, so a split is only a
sum over the queries of its families. A query counts toward its own family's side; the cache itself still holds
all families.

  python -m scripts.eval_judge_heldout --config configs/local_149.yaml --device mps \\
      --dir results/gcp_l4_149/judge --scorer configs/scorers/learned_149.json \\
      --model Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen3-0.6B Qwen/Qwen2.5-3B-Instruct
Writes heldout_summary.csv / .md and heldout.png in --dir's parent folder (or --out).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from safecache.scorer import LearnedScorer
from scripts.eval_judge import CAPS, P_MIN, TOP_K, pairs_to_judge, prepare

HI_ALONE = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 1.01]
LOS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
TAUS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9]


def replay_detail(order, S, J, D, owner, lo, hi, tau):
    """Like eval_judge.replay_policy but returns, per query, 0 = miss, 1 = correct hit, 2 = wrong hit, and whether the
    judge was asked. Arrays are indexed by query (phrasing) index."""
    n = S.shape[0]
    code = np.zeros(n, dtype=np.int8)
    asked = np.zeros(n, dtype=bool)
    stored = []
    for i in order:
        hit = None
        if stored:
            st = np.asarray(stored)
            top = st[np.argsort(-D[i, st], kind="stable")[:TOP_K]]
            sc = S[i, top]
            b = int(np.argmax(sc))
            p, j = sc[b], top[b]
            if p >= hi:
                hit = j
            elif p >= lo:
                asked[i] = True
                if J[i, j] >= tau:         # NaN (pair not judged) compares False: counted as a miss
                    hit = j
        if hit is None:
            stored.append(i)
        else:
            code[i] = 1 if owner[hit] == owner[i] else 2
    return code, asked


def outcomes(policies, orders, S, J, D, owner):
    """(P, n) totals over the streams: correct, wrong, asked."""
    P, n = len(policies), S.shape[0]
    cor, wr, ask = (np.zeros((P, n)) for _ in range(3))
    for p, (lo, hi, tau) in enumerate(policies):
        for o in orders:
            code, asked = replay_detail(o, S, J, D, owner, lo, hi, tau)
            cor[p] += code == 1
            wr[p] += code == 2
            ask[p] += asked
    return cor, wr, ask


def pick_and_score(cor, wr, ask, mask_tr, mask_te, n_streams, cap, allowed):
    """Best policy on the train queries under the cap, then its numbers on the test queries."""
    ntr, nte = n_streams * mask_tr.sum(), n_streams * mask_te.sum()
    c_tr, w_tr = cor[:, mask_tr].sum(1) / ntr, wr[:, mask_tr].sum(1) / ntr
    ok = np.where(allowed & (w_tr <= cap))[0]
    if len(ok) == 0:
        return 0.0, 0.0, 0.0
    # most correct hits on train; ties: fewest judge calls
    a_tr = ask[:, mask_tr].sum(1) / ntr
    best = ok[np.lexsort((a_tr[ok], -c_tr[ok]))[0]]
    return cor[best, mask_te].sum() / nte, wr[best, mask_te].sum() / nte, ask[best, mask_te].sum() / nte


def load_J(folder, run, texts, need):
    j = run["judge"]
    path = Path(folder) / f"cache_{j['model'].replace('/', '_')}_{j['tag']}_{j['prompt_id']}.json"
    cache = json.loads(path.read_text(encoding="utf-8"))
    n = len(texts)
    J = np.full((n, n), np.nan)
    miss = 0
    for i, k in need:
        v = cache.get(f"{texts[i]}\t{texts[k]}")
        if v is None:
            miss += 1
        else:
            J[i, k] = v
    return J, miss


def newest_runs(folder):
    runs = {}
    for p in sorted(Path(folder).glob("2*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if "judge" in r:
            runs[(r["judge"]["model"], r["judge"]["tag"])] = r
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dir", required=True, help="folder with eval_judge results and caches")
    ap.add_argument("--model", required=True, nargs="+")
    ap.add_argument("--scorer", default="configs/scorers/learned_all.json")
    ap.add_argument("--ref-tag", default="hf-none-fp16")
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--out", help="default: the parent of --dir")
    args = ap.parse_args()
    out = Path(args.out) if args.out else Path(args.dir).parent
    out.mkdir(parents=True, exist_ok=True)

    device, cfg, setup, S = prepare(args)
    owner, fam_of, texts, orders = setup["owner"], setup["fam_of"], setup["texts"], setup["orders"]
    D = setup["F"]["dense"]
    n, ns = len(texts), len(orders)
    need = pairs_to_judge(S)
    qfam = np.array([fam_of[q] for q in owner])
    fams = np.unique(qfam)
    ltt = [v for v in LearnedScorer.load(args.scorer).thresholds.values() if v is not None]

    # scorer alone: lo == hi, no judge. Computed once, the same for every run.
    alone = [(h, h, 1.0) for h in sorted(set(HI_ALONE) | set(ltt))]
    aj = np.full((n, n), np.nan)
    a_cor, a_wr, a_ask = outcomes(alone, orders, S, aj, D, owner)

    judged_pol = [(lo, hi, tau) for hi in [1.01, 0.99, 0.95, 0.9, 0.8] for lo in LOS if lo <= hi for tau in TAUS]
    rng = np.random.default_rng(0)
    splits = []
    for _ in range(args.splits):
        perm = rng.permutation(fams)
        tr = set(perm[: len(perm) // 2].tolist())
        m = np.array([f in tr for f in qfam])
        splits.append((m, ~m))

    def run_splits(cor, wr, ask, allowed):
        res = {}
        for cap in CAPS:
            res[cap] = np.array([pick_and_score(cor, wr, ask, tr, te, ns, cap, allowed) for tr, te in splits])
        return res        # cap -> (splits, 3): test correct, test wrong, test judge rate

    rows, keep = [], {}
    all_alone = run_splits(a_cor, a_wr, a_ask, np.ones(len(alone), bool))
    print(f"{len(fams)} families, {len(splits)} random half/half splits, {len(judged_pol)} judge policies")
    for cap in CAPS:
        r = all_alone[cap]
        rows.append(dict(model="-", tag="scorer alone", cap=cap, test_correct=r[:, 0].mean(), lo95=np.percentile(r[:, 0], 5),
                         hi95=np.percentile(r[:, 0], 95), test_wrong=r[:, 1].mean(), within_cap=(r[:, 1] <= cap).mean(),
                         judge_rate=0.0, delta_vs_ref=np.nan, delta_lo=np.nan, delta_hi=np.nan, p_better=np.nan))

    runs = newest_runs(args.dir)
    for model in args.model:
        tags = sorted((t for (m, t) in runs if m == model), key=lambda t: (t != args.ref_tag, t))
        ref = None
        for tag in tags:
            J, miss = load_J(args.dir, runs[(model, tag)], texts, need)
            if miss:
                print(f"note: {model} {tag}: {miss} of {len(need)} pairs not in the cache (counted as 'judge says No'); "
                      "this happens when scorer scores differ slightly between machines")
            cor, wr, ask = outcomes(judged_pol, orders, S, J, D, owner)
            res = run_splits(cor, wr, ask, np.ones(len(judged_pol), bool))
            if tag == args.ref_tag:
                ref = res
            for cap in CAPS:
                r = res[cap]
                d = (r[:, 0] - ref[cap][:, 0]) if ref is not None else None
                rows.append(dict(model=model.split("/")[-1], tag=tag, cap=cap, test_correct=r[:, 0].mean(),
                                 lo95=np.percentile(r[:, 0], 5), hi95=np.percentile(r[:, 0], 95), test_wrong=r[:, 1].mean(),
                                 within_cap=(r[:, 1] <= cap).mean(), judge_rate=r[:, 2].mean(),
                                 delta_vs_ref=d.mean() if d is not None else np.nan,
                                 delta_lo=np.percentile(d, 5) if d is not None else np.nan,
                                 delta_hi=np.percentile(d, 95) if d is not None else np.nan,
                                 p_better=(d > 0).mean() if d is not None else np.nan))
            print(f"done {model.split('/')[-1]} {tag}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "heldout_summary.csv", index=False)
    show = df.copy()
    for c in ("test_correct", "lo95", "hi95", "test_wrong", "within_cap", "judge_rate", "delta_vs_ref", "delta_lo", "delta_hi"):
        show[c] = (show[c] * 100).round(1)
    show["p_better"] = show["p_better"].round(2)
    (out / "heldout_summary.md").write_text(
        "# Held-out judge results (policy chosen on half the families, scored on the other half)\n\n"
        f"{len(splits)} random splits of {len(fams)} families. test_correct / test_wrong / judge_rate in % of test queries; "
        "lo95-hi95 = 5th to 95th percentile over splits; within_cap = share of splits whose test wrong-hit rate stayed under "
        "the cap (in %); delta_vs_ref = test_correct minus the fp16 reference on the same splits (percentage points) with its "
        "5th-95th percentile; p_better = share of splits where it beat the reference.\n\n" + show.to_markdown(index=False) + "\n",
        encoding="utf-8")
    print(show.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models_in = [m for m in dict.fromkeys(df["model"]) if m != "-"]
    pal = {"-": "black", **{m: plt.cm.tab10(i) for i, m in enumerate(models_in)}}
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2), sharey=True)
    for ax, cap in zip(axes, CAPS):
        d = df[df["cap"] == cap].reset_index(drop=True)
        x = np.arange(len(d))
        y = d["test_correct"].to_numpy() * 100
        err = np.clip(np.vstack([y - d["lo95"].to_numpy() * 100, d["hi95"].to_numpy() * 100 - y]), 0, None)
        ax.bar(x, y, yerr=err, capsize=3, color=[pal[m] for m in d["model"]])
        ax.set_xticks(x, ["scorer alone" if t == "scorer alone" else t.replace("-fp16", "") for t in d["tag"]],
                      rotation=60, ha="right", fontsize=8)
        ax.set_title(f"wrong hits <= {cap:.0%}", fontsize=11)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("correct hits on held-out families\n(% of queries; bar = mean, whisker = 5-95%)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=pal[m]) for m in pal]
    fig.legend(handles, ["scorer alone"] + models_in, fontsize=9, loc="lower center", ncol=len(pal), title="colour = model",
               title_fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Held-out correct hits: thresholds chosen on half the question families, scored on the other half (200 splits)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "heldout.png", dpi=150)
    print("wrote", out / "heldout_summary.csv", out / "heldout_summary.md", out / "heldout.png")


if __name__ == "__main__":
    main()
