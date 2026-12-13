"""Step 1 (CPU, offline): held-out correct / wrong / judge-calls for every judged model x precision, for three methods, at many wrong-hit caps.
  scorer        cosine+slots alone, no judge
  judge         best of the top-5 candidates by P(Yes), no scorer, no slot rule
  blend         a*P(Yes)+(1-a)*scorer score over the candidates the scorer keeps; a and threshold picked per cap
  band          scorer decides clear cases, judge only in the band [lo, hi); lo, hi, tau, K picked per cap
  scorer+judge  the best configuration picked from the pool {blend over a and threshold} U {band over lo, hi, tau, K} (picked per cap on training families)
The setting for every number is picked on 4/5 of the look-alike families and scored on the remaining 1/5 (5 folds), never on the same queries.
Writes <dir>/summary/heldout.csv (main runs) and <dir>/summary_quant/heldout.csv (AWQ/GPTQ runs, kept separate), read by plot_canon_curves.py and plot_canon_quant.py.
  python -m scripts.canon_heldout --config configs/local_149.yaml --dir results/gcp_l4_149/judge_canon"""
import argparse, csv
from pathlib import Path
import numpy as np
from scripts.eval_canon_variants import ALPHAS, FINE_TAUS, FOLDS, heldout, size_b, threshold_family
from scripts.eval_judge_canon import policies
from scripts.gate3_common import Setup, find_caches, group_of, summary_dir

CAPS = (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08)
GRID = np.append(np.linspace(0.02, 1.0, 99), np.inf)
TAGS = ["hf-none-fp16", "hf-int8-fp16", "hf-nf4-fp16", "vllm-none-fp16", "vllm-fp8-fp16", "vllm-awq-fp16", "vllm-gptq-fp16"]


def family_votes(C, W, N, fold, caps, nb):
    """For the pool: which family (blend or band) was picked on the training folds, in how many of the 5 held-out folds."""
    out = {}
    for cap in caps:
        picks = []
        for f in range(FOLDS):
            m = fold != f; cw, cc, cn = W[:, m].mean(1), C[:, m].mean(1), N[:, m].mean(1)
            ok = np.where(cw <= cap)[0]; picks.append("blend" if ok[np.lexsort((cn[ok], -cc[ok]))[0]] < nb else "band")
        nbl = picks.count("blend")
        out[cap] = "blend" if nbl == FOLDS else "band" if nbl == 0 else f"mixed ({nbl}/{FOLDS} blend)"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local_149.yaml"); ap.add_argument("--dir", required=True)
    a = ap.parse_args(); s = Setup(a.config)
    rows = {"main": [], "quant": []}
    # scorer alone: thresholds on the scorer's own best-candidate score (quantile grid, same as the band policy uses)
    best = np.where(s.fin, s.Sc, -np.inf).max(1)
    qgrid = np.append(np.unique(np.quantile(best[np.isfinite(best)], np.linspace(0, 1, 101))), np.inf)
    C, W, N = threshold_family(np.where(s.fin, s.Sc, -np.inf), s.fin.sum(1).astype(float), s.right, grid=qgrid)
    scorer = heldout(C, W, N * 0, s.fold, caps=CAPS)
    for model, tag, f in sorted(find_caches(a.dir), key=lambda x: (size_b(x[0]), x[0], TAGS.index(x[1]) if x[1] in TAGS else 99)):
        J = s.judged(f); P = s.P(J)
        Cj, Wj, _ = threshold_family(P, np.full(len(P), 5.0), s.right, grid=GRID)
        judge = heldout(Cj, Wj, np.full(Cj.shape, 5.0), s.fold, caps=CAPS)
        Cs, Ws, Ns = [], [], []
        for al in ALPHAS:
            for t in GRID:
                c, w, n = s.blend(P, al, t); Cs.append(c); Ws.append(w); Ns.append(n)
        meta, Cb, Wb, Nb = policies(s.S, J, s.own, s.q, s.top, Ks=(1, 3), taus=FINE_TAUS)
        Cs, Ws, Ns = np.array(Cs), np.array(Ws), np.array(Ns)
        blend = heldout(Cs, Ws, Ns, s.fold, caps=CAPS)
        band = heldout(Cb, Wb, Nb, s.fold, caps=CAPS)
        Cp, Wp, Np = np.vstack([Cs, Cb]), np.vstack([Ws, Wb]), np.vstack([Ns, Nb])
        pool = heldout(Cp, Wp, Np, s.fold, caps=CAPS); fam = family_votes(Cp, Wp, Np, s.fold, CAPS, len(Cs))
        for method, res in (("scorer", scorer), ("judge", judge), ("blend", blend), ("band", band), ("scorer+judge", pool)):
            for cap in CAPS:
                c, w, n = res[cap]
                rows[group_of(tag)].append(dict(model=model, tag=tag, method=method, cap=100 * cap, correct=c, wrong=w, calls=n, family=fam[cap] if method == "scorer+judge" else method if method in ("blend", "band") else ""))
        print("done", model, tag)
    for g, r in rows.items():
        if not r: print(f"no {g} runs, skipped"); continue
        out = summary_dir(a.dir, g)
        with open(out / "heldout.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(r[0])); w.writeheader(); w.writerows(r)
        print("wrote", out / "heldout.csv")

if __name__ == "__main__":
    main()
