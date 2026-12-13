"""Print the picked settings (blend: a + threshold; band: lo, hi, tau, K) with the most correct hits under a wrong-hit cap,
fitted on ALL 311 queries (in-sample, optimistic), next to the held-out number for the same cap.
  python -m scripts.print_canon_operating_points --config configs/local_149.yaml --dir results/gcp_l4_149/judge_canon --tags vllm-none-fp16"""
import argparse, json, re
from pathlib import Path
import numpy as np
from safecache.config import load_config
from scripts.eval_canon_variants import ALPHAS, FINE_TAUS, FOLDS, TGRID, heldout, size_b, threshold_family
from scripts.eval_judge_canon import build_scorers, candidates, policies
from scripts.eval_scorers import load_setup, pick_device

CAPS = (0.01, 0.02, 0.05)


def best(C, W, N, cap):
    cw, cc, cn = W.mean(1), C.mean(1), N.mean(1)
    ok = np.where(cw <= cap)[0]
    i = ok[np.lexsort((cn[ok], -cc[ok]))[0]]
    return i, 100 * cc[i], 100 * cw[i], cn[i]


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
    q, top = candidates(D, canon, [i for i in range(len(own)) if i not in cs])
    n, nq = len(texts), len(q)
    S = build_scorers(st)[a.scorer]; Sc = S[q[:, None], top]; fin = np.isfinite(Sc)
    calls = fin.sum(1).astype(float); right = own[top] == own[q][:, None]
    roots = np.unique(fam[q]); np.random.default_rng(0).shuffle(roots)
    fold = np.array([{r: i % FOLDS for i, r in enumerate(roots)}[x] for x in fam[q]])
    print("lo/hi grid = scorer best-candidate score at the 0%,5%,...,100% quantiles over the 311 queries; hi may also be inf")
    for tag in a.tags:
        for f in sorted(Path(a.dir).glob(f"cache_*_{tag}_*.json"), key=lambda f: size_b(re.match(r"cache_(.+?)_" + re.escape(tag), f.name).group(1).split("_", 1)[-1])):
            model = re.match(r"cache_(.+?)_" + re.escape(tag), f.name).group(1).split("_", 1)[-1]
            cache = json.loads(f.read_text()); J = np.full((n, n), np.nan)
            for i, row in zip(q, top):
                for j in row: J[i, j] = cache[f"{texts[i]}\t{texts[j]}"]
            P = J[q[:, None], top]
            parts = [threshold_family(np.where(fin, al * P + (1 - al) * np.where(fin, Sc, 0), -np.inf), calls, right) for al in ALPHAS]
            Cb, Wb, Nb = [np.concatenate(x) for x in zip(*parts)]
            meta, C, W, N = policies(S, J, own, q, top, Ks=(1, 3), taus=FINE_TAUS)
            hb, hn = heldout(Cb, Wb, Nb, fold, caps=CAPS), heldout(C, W, N, fold, caps=CAPS)
            print(f"\n== {model} | {tag} | {a.scorer}")
            for cap in CAPS:
                i, c, w, k = best(Cb, Wb, Nb, cap)
                print(f"cap {100*cap:g}%  BLEND  a={ALPHAS[i // len(TGRID)]}  threshold={TGRID[i % len(TGRID)]:.2f}  in-sample correct {c:.1f}% wrong {w:.1f}% judge calls {k:.2f} | held-out correct {hb[cap][0]:.1f}%")
                i, c, w, k = best(C, W, N, cap); lo, hi, tau, K = meta[i]
                print(f"cap {100*cap:g}%  BAND   lo={lo:.3f} hi={hi:.3f} tau={tau:.2f} K={K}  in-sample correct {c:.1f}% wrong {w:.1f}% judge calls {k:.2f} | held-out correct {hn[cap][0]:.1f}%")


if __name__ == "__main__":
    main()
