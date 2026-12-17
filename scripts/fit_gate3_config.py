"""Fit the final Gate-3 operating point for ONE judge (default Qwen3-4B, vllm-none-fp16 as the reference precision) on all 311 queries at a wrong-hit cap,
and write it to a JSON config. Blend: a is fixed (default 0.25), threshold is picked. Band: lo, hi, tau, K are picked.
In-sample numbers are optimistic; held-out (family folds) numbers are stored next to them.
  python -m scripts.fit_gate3_config --dir results/gcp_l4_149/judge_canon --model Qwen3-4B --tag vllm-none-fp16 --cap 0.02 --a 0.25 --out configs/gate3_qwen3_4b.json"""
import argparse, json
from pathlib import Path
import numpy as np
from scripts.eval_canon_variants import FINE_TAUS, TGRID, heldout
from scripts.eval_judge_canon import policies
from scripts.gate3_common import CACHE_RE, Setup, find_caches


def pick(C, W, N, cap):
    cw, cc, cn = W.mean(1), C.mean(1), N.mean(1)
    ok = np.where(cw <= cap)[0]
    return ok[np.lexsort((cn[ok], -cc[ok]))[0]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local_149.yaml"); ap.add_argument("--dir", required=True)
    ap.add_argument("--model", default="Qwen3-4B"); ap.add_argument("--tag", default="vllm-none-fp16")
    ap.add_argument("--cap", type=float, default=0.02); ap.add_argument("--a", type=float, default=0.25)
    ap.add_argument("--out", default="configs/gate3_qwen3_4b.json")
    a = ap.parse_args()
    s = Setup(a.config)
    f = next(f for m, t, f in find_caches(a.dir) if m == a.model and t == a.tag)
    J = s.judged(f); P = s.P(J)
    # blend: a fixed, threshold picked
    res = [s.blend(P, a.a, t) for t in TGRID]
    C, W, N = (np.array([r[k] for r in res]) for k in range(3))
    i = pick(C, W, N, a.cap); bl = dict(a=a.a, threshold=float(TGRID[i]), floor=0.0)
    bl_in = dict(correct_pct=100 * C[i].mean(), wrong_pct=100 * W[i].mean(), judge_calls_per_query=N[i].mean(), heldout_correct_pct=heldout(C, W, N, s.fold, caps=(a.cap,))[a.cap][0])
    # band: lo, hi, tau, K picked
    meta, C, W, N = policies(s.S, J, s.own, s.q, s.top, Ks=(1, 3), taus=FINE_TAUS)
    j = pick(C, W, N, a.cap); lo, hi, tau, K = meta[j]
    bd = dict(lo=lo, hi=hi if np.isfinite(hi) else None, tau=float(tau), K=int(K))
    bd_in = dict(correct_pct=100 * C[j].mean(), wrong_pct=100 * W[j].mean(), judge_calls_per_query=N[j].mean(), heldout_correct_pct=heldout(C, W, N, s.fold, caps=(a.cap,))[a.cap][0])
    prompt_id = CACHE_RE.fullmatch(f.name).group(3)
    cfg = dict(judge=dict(model=f"Qwen/{a.model}" if "/" not in a.model else a.model, reference_tag=a.tag, prompt_id=prompt_id),
               scorer="cosine+slots (BGE-M3 dense cosine, candidate dropped when the slot rule fires)", cache="149 canonical questions, top-5 dense candidates",
               wrong_hit_cap=a.cap, blend=bl, blend_fit=bl_in, band=bd, band_fit=bd_in,
               notes="Fitted on all 311 paraphrase queries (in-sample, optimistic); held-out number from 5 family folds. Constants are absolute values on the BGE-M3 cosine scale: re-fit if encoder, slot rule, judge model or prompt change. Fit on one dataset only.")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(cfg, fh, indent=2, default=float)
    print(json.dumps(cfg, indent=2, default=float))


if __name__ == "__main__":
    main()
