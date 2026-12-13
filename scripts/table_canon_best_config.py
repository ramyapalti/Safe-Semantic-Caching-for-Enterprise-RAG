"""Best picked configuration per model x precision at 2% and 5% wrong-hit caps (blend with a picked, and band policy), cosine+slots scorer.
Picked on all 311 queries (in-sample, optimistic); held-out correct (family folds, picked on the other folds) next to it.
  python -m scripts.table_canon_best_config --config configs/local_149.yaml --dir results/gcp_l4_149/judge_canon
Writes <dir>/summary/best_config.md and best_config.csv"""
import argparse, csv
import numpy as np
from scripts.eval_canon_variants import ALPHAS, FINE_TAUS, TGRID, heldout
from scripts.eval_judge_canon import policies
from scripts.eval_canon_variants import size_b
from scripts.gate3_common import Setup, find_caches, summary_dir

CAPS = (0.02, 0.05)
TAGS = ["hf-none-fp16", "hf-int8-fp16", "hf-nf4-fp16", "vllm-none-fp16", "vllm-fp8-fp16"]


def pick(C, W, N, cap):
    cw, cc, cn = W.mean(1), C.mean(1), N.mean(1)
    ok = np.where(cw <= cap)[0]
    return ok[np.lexsort((cn[ok], -cc[ok]))[0]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local_149.yaml"); ap.add_argument("--dir", required=True); ap.add_argument("--group", default="main", choices=["main", "quant"])
    a = ap.parse_args(); s = Setup(a.config)
    from pathlib import Path
    rows = []
    if not find_caches(a.dir, a.group): print(f"no {a.group} runs, nothing to do"); return
    items = sorted(find_caches(a.dir, a.group), key=lambda x: (size_b(x[0]), x[0], TAGS.index(x[1]) if x[1] in TAGS else 99))
    for model, tag, f in items:
        P = s.P(s.judged(f)); meta_b, Cs, Ws, Ns = [], [], [], []
        for al in ALPHAS:
            for t in TGRID:
                C, W, N = s.blend(P, al, t); meta_b.append((al, t)); Cs.append(C); Ws.append(W); Ns.append(N)
        Cb, Wb, Nb = np.array(Cs), np.array(Ws), np.array(Ns)
        meta, C, W, N = policies(s.S, s.J if False else s.judged(f), s.own, s.q, s.top, Ks=(1, 3), taus=FINE_TAUS)
        hb, hn = heldout(Cb, Wb, Nb, s.fold, caps=CAPS), heldout(C, W, N, s.fold, caps=CAPS)
        for cap in CAPS:
            i = pick(Cb, Wb, Nb, cap)
            rows.append(dict(model=model, judge=tag, cap=100 * cap, policy="blend", settings=f"a={meta_b[i][0]}, thr={meta_b[i][1]:.2f}", correct=100 * Cb[i].mean(), wrong=100 * Wb[i].mean(), calls=Nb[i].mean(), heldout_correct=hb[cap][0]))
            j = pick(C, W, N, cap); lo, hi, tau, K = meta[j]
            rows.append(dict(model=model, judge=tag, cap=100 * cap, policy="band", settings=f"lo={lo:.2f}, hi={'inf' if not np.isfinite(hi) else f'{hi:.2f}'}, tau={tau:.2f}, K={K}", correct=100 * C[j].mean(), wrong=100 * W[j].mean(), calls=N[j].mean(), heldout_correct=hn[cap][0]))
        print("done", model, tag)
    out = summary_dir(a.dir, a.group)
    with open(out / "best_config.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    md = ["Picked on all 311 queries (in-sample, optimistic); held-out = picked on other look-alike families. Scorer cosine+slots. correct/wrong = % of all queries.", "",
          "| model | judge | cap | policy | picked settings | correct % (in-sample) | wrong % | judge calls/query | correct % (held-out) |", "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['model']} | {r['judge']} | {r['cap']:g}% | {r['policy']} | {r['settings']} | {r['correct']:.1f} | {r['wrong']:.1f} | {r['calls']:.2f} | {r['heldout_correct']:.1f} |" for r in rows]
    (out / "best_config.md").write_text("\n".join(md) + "\n"); print("wrote", out / "best_config.md")


if __name__ == "__main__":
    main()
