"""Offline test of policy variants on the judged pairs (CPU, no GPU): can a smarter way to use the judge beat the band policy?
Uses the judge scores saved by scripts/eval_judge_canon.py (cache_*.json), so nothing new is judged. Every variant starts from the dense
top-5 candidates, picks its parameters on 4/5 of the look-alike families and is scored on the other 1/5 (held-out), as in the main sweep.
For each scorer S (cosine+slots, learned dense-only, learned LR+slots; a candidate rejected by the scorer's slot rule has S = -inf):
  band K<=3        current policy: S sure -> serve; middle band -> judge the best K<=3 candidates; below -> miss
  veto gate        pure gate: serve only if S >= lo AND the judge says P(Yes) >= tau (best K candidates); the scorer never serves alone
  blend a          best candidate by a*P(Yes) + (1-a)*S among the candidates S does not reject; serve if >= t. Judges ALL of them.
  blend (a picked) the same, with a chosen on the training families from {0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9}
  judge only       best of all 5 by P(Yes), no scorer, no slots (only in the cosine+slots block)
Reported: held-out correct / wrong hits in % of all queries at wrong-hit caps 1/2/5%, and judge calls per query (cost).
  python -m scripts.eval_canon_variants --config configs/local_149.yaml --dir results/gcp_l4_149/judge_canon --tags vllm-none-fp16 vllm-fp8-fp16
Writes <dir>/summary/variants.md, variants.csv, variants.png."""
import argparse
import csv
import json
import re
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from safecache.config import load_config
from scripts.eval_judge_canon import SCORERS, build_scorers, candidates, policies
from scripts.eval_scorers import load_setup, pick_device

CAPS, FOLDS = (0.01, 0.02, 0.05), 5
ALPHAS = (0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9)
FINE_TAUS = tuple(np.round(np.linspace(0.05, 0.99, 20), 3))
TGRID = np.append(np.linspace(0.05, 1.0, 60), np.inf)


def size_b(n):
    m = re.search(r"(\d+(?:\.\d+)?)B", n)
    return float(m.group(1)) if m else 0.0


def heldout(C, W, N, fold, caps=CAPS):
    nq = C.shape[1]
    out = {}
    for cap in caps:
        def pick(mask):
            cw, cc, cn = W[:, mask].mean(1), C[:, mask].mean(1), N[:, mask].mean(1)
            ok = np.where(cw <= cap)[0]
            return ok[np.lexsort((cn[ok], -cc[ok]))[0]]
        c = w = n = 0
        for f in range(FOLDS):
            p = pick(fold != f)
            te = fold == f
            c += C[p][te].sum(); w += W[p][te].sum(); n += N[p][te].sum()
        out[cap] = (100 * c / nq, 100 * w / nq, n / nq)
    return out


def threshold_family(score, calls, right, grid=TGRID):
    ar = np.arange(len(score))
    b = score.argmax(1)
    best, r = score[ar, b], right[ar, b]
    C = np.array([(best >= t) & r for t in grid])
    W = np.array([(best >= t) & ~r for t in grid])
    return C, W, np.tile(calls, (len(grid), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local_149.yaml")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tags", nargs="+", default=["vllm-none-fp16", "vllm-fp8-fp16"])
    a = ap.parse_args()
    st = load_setup(pick_device(a.device), load_config(a.config))
    own, texts, fam_of, D = st["owner"], st["texts"], st["fam_of"], st["F"]["dense"]
    fam = np.array([fam_of[x] for x in own])
    first = {}
    for i, x in enumerate(own):
        first.setdefault(x, i)
    canon = sorted(first.values())
    cs = set(canon)
    queries = [i for i in range(len(own)) if i not in cs]
    q, top = candidates(D, canon, queries)
    nq, n = len(q), len(texts)
    scorers = build_scorers(st)
    right = own[top] == own[q][:, None]
    roots = np.unique(fam[q]); np.random.default_rng(0).shuffle(roots)
    fold_of = {r: i % FOLDS for i, r in enumerate(roots)}
    fold = np.array([fold_of[x] for x in fam[q]])
    results = {}                                           # tag -> scorer -> model -> variant -> {cap: (correct, wrong, calls)}
    for tag in a.tags:
        results[tag] = {sc: {} for sc in SCORERS}
        for f in sorted(Path(a.dir).glob(f"cache_*_{tag}_*.json")):
            model = re.match(r"cache_(.+?)_" + re.escape(tag), f.name).group(1).split("_", 1)[-1]
            cache = json.loads(f.read_text())
            J = np.full((n, n), np.nan)
            for i, row in zip(q, top):
                for j in row:
                    J[i, j] = cache[f"{texts[i]}\t{texts[j]}"]
            P = J[q[:, None], top]
            for sc in SCORERS:
                S = scorers[sc]
                Sc = S[q[:, None], top]
                fin = np.isfinite(Sc)
                calls = fin.sum(1).astype(float)
                res = {}
                _, C, W, N = policies(S, J, own, q, top, Ks=(1, 3))
                res["band K<=3"] = heldout(C, W, N, fold)
                # same band policy with a finer judge threshold grid (the blend searches a finer grid), and the pure veto gate:
                # hi = inf, so the scorer never serves alone; a candidate needs scorer >= lo AND judge P(Yes) >= tau
                meta, C, W, N = policies(S, J, own, q, top, Ks=(1, 3), taus=FINE_TAUS)
                res["band K<=3 (fine tau)"] = heldout(C, W, N, fold)
                inf_hi = np.array([m[1] == np.inf for m in meta])
                k1 = np.array([m[3] == 1 for m in meta])
                res["veto gate K=1"] = heldout(C[inf_hi & k1], W[inf_hi & k1], N[inf_hi & k1], fold)
                res["veto gate K<=3"] = heldout(C[inf_hi], W[inf_hi], N[inf_hi], fold)
                parts = []
                for al in ALPHAS:
                    fam_ = threshold_family(np.where(fin, al * P + (1 - al) * np.where(fin, Sc, 0), -np.inf), calls, right)
                    parts.append(fam_)
                    if al in (0.25, 0.5):
                        res[f"blend a={al}"] = heldout(*fam_, fold)
                res["blend (a picked)"] = heldout(*[np.concatenate(x) for x in zip(*parts)], fold)
                if sc == "cosine+slots":
                    res["judge only (no scorer)"] = heldout(*threshold_family(P, np.full(nq, 5.0), right), fold)
                results[tag][sc][model] = res
            print("done", tag, model)
    models = sorted({m for t in results.values() for s in t.values() for m in s}, key=lambda m: (size_b(m), m))
    out = Path(a.dir) / "summary"
    out.mkdir(exist_ok=True)
    with open(out / "variants.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["judge_tag", "scorer", "model", "variant", *[f"{k}_{int(c * 100)}" for c in CAPS for k in ("correct", "wrong", "calls")]])
        for t in results:
            for sc in SCORERS:
                for m in models:
                    for v, r in results[t][sc].get(m, {}).items():
                        w.writerow([t, sc, m, v, *[round(x, 2) for c in CAPS for x in r[c]]])
    md = ["# Policy variants on the judged pairs, held-out", "",
          "Correct % / wrong % of all queries at wrong-hit caps 1 / 2 / 5%, judge calls per query in brackets.", ""]
    for t in results:
        for sc in SCORERS:
            md += [f"## judge {t}, scorer {sc}", "", "| model | variant | cap 1% | cap 2% | cap 5% |", "|---|---|---|---|---|"]
            for m in models:
                for v, r in results[t][sc].get(m, {}).items():
                    md.append(f"| {m} | {v} | " + " | ".join(f"{r[c][0]:.1f} / {r[c][1]:.1f} ({r[c][2]:.2f})" for c in CAPS) + " |")
            md.append("")
    (out / "variants.md").write_text("\n".join(md), encoding="utf-8")
    # headline figure: rows = judge precision, columns = cap; per model one pair of bars per scorer (light = band, dark = blend)
    scol = dict(zip(SCORERS, ["#1f77b4", "#2ca02c", "#d62728"]))
    tags = list(results)
    fig, ax = plt.subplots(len(tags), 3, figsize=(18, 4.6 * len(tags)), sharey=True, squeeze=False)
    wb = 0.8 / (3 * len(SCORERS))
    for ti, t in enumerate(tags):
        for k, c in enumerate(CAPS):
            for mi, m in enumerate(models):
                for si, sc in enumerate(SCORERS):
                    r = results[t][sc].get(m)
                    if not r:
                        continue
                    x = mi + (3 * si - (3 * len(SCORERS) - 1) / 2) * wb
                    first = mi == 0 and k == 0 and ti == 0
                    ax[ti, k].bar(x, r["band K<=3"][c][0], wb * 0.92, color=scol[sc], alpha=0.3, label=f"{sc}: band" if first else None)
                    ax[ti, k].bar(x + wb, r["veto gate K<=3"][c][0], wb * 0.92, color=scol[sc], alpha=0.65, hatch="//", label=f"{sc}: veto gate" if first else None)
                    ax[ti, k].bar(x + 2 * wb, r["blend (a picked)"][c][0], wb * 0.92, color=scol[sc], label=f"{sc}: blend" if first else None)
            ax[ti, k].set_xticks(range(len(models)), models, fontsize=8)
            ax[ti, k].set_title(f"judge {t}, wrong-hit cap {int(c * 100)}%", fontsize=9)
            ax[ti, k].grid(axis="y", alpha=0.3)
        ax[ti, 0].set_ylabel("held-out correct hits, % of all queries")
    from matplotlib.ticker import MultipleLocator
    for a_ in ax.ravel():
        a_.set_ylim(0, 95); a_.yaxis.set_major_locator(MultipleLocator(5)); a_.yaxis.set_minor_locator(MultipleLocator(1)); a_.grid(which="major", axis="y", alpha=0.4); a_.grid(which="minor", axis="y", alpha=0.12); a_.tick_params(labelleft=True)
    ax[0, 0].legend(fontsize=6.5, ncol=3, loc="upper left")
    fig.suptitle("Judge policy per scorer: band (light), pure veto gate (hatched), blend of judge and scorer score (dark)", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.text(0.01, 0.01, textwrap.fill("band = judge only in the middle band of the scorer; blend = a*P(Yes)+(1-a)*scorer score over the candidates the scorer keeps, "
                                       "a chosen on training families; the blend asks the judge about every kept candidate (about 2.5 per query for the slot scorers, 5 for dense-only). "
                                       "Thresholds picked on other look-alike families (held-out).", 230), fontsize=7)
    (Path(a.dir) / "plots").mkdir(exist_ok=True); fig.savefig(Path(a.dir) / "plots" / "variants.png", dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
