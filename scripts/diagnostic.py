"""Diagnostics for cosine + slots on the warm cache (every other phrasing is cached).

1. Gap: at the threshold keeping wrong hits <= cap, where do queries with a cached paraphrase end up?
2. Oracle ceiling: a perfect verifier over the top-k above lower thresholds (before and after slots).
3. Missed paraphrases: their cosine, and whether the paraphrase is already the first slot-passing candidate.
4. Optional verifiers on the pairs they would decide (slot-passing top-k with cosine >= --low):
   AUROC, correct@cap with both thresholds picked in-sample, and the same with thresholds picked by
   5-fold cross-validation grouped by look-alike family (cv_correct / cv_wrong: the honest numbers).

  python -m scripts.diagnostic --config configs/colab.yaml
  python -m scripts.diagnostic --config configs/colab.yaml --judge Qwen/Qwen3-4B --tag q4b
  python -m scripts.diagnostic --config configs/colab.yaml --reranker BAAI/bge-reranker-v2-m3 --tag rerank
Writes results/diagnose/<tag>/{summary.json, missed.csv, pairs.csv}.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from safecache.config import load_config
from safecache.embed import Embedder
from safecache.providers import read_jsonl
from safecache.verify import SlotChecker
from scripts.analyze_hard_negatives import families, phrasings

OUT = Path("results/diagnose")
GRID = np.round(np.arange(0.50, 1.0001, 0.005), 3)
BELOW = "paraphrase scored below threshold"
FOLDS = 5

ANS_USER = ("Question: {a}\nSaved answer: {b}\n\n"
            "Is the saved answer a correct and complete answer to this exact question? Check every detail that "
            "changes the answer: who or what it is about, the time or period, any version, unit, basis or "
            "condition, and which value is asked for. If the answer is about something else, answer No. "
            "Answer only Yes or No.")


def f4(x):
    return None if x is None else round(float(x), 4)


def auc(y, s):
    y = np.asarray(y, bool)
    return f4(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None


def judge_scores(model, qq, qa, device, backend="hf", quant="none", dtype=None, gpu_util=0.80, max_len=1024):
    """One model load: question-question judge (both orders) and question-answer judge.
    backend/quant/dtype pick the precision setup (see safecache/judge.py); defaults are the original behaviour."""
    import gc
    from safecache.judge import make_judge
    dtype = dtype or ("fp16" if device == "cuda" else "bf16")
    j = make_judge(model, backend=backend, device=device, dtype=dtype, quant=quant,
                   gpu_memory_utilization=gpu_util, max_model_len=max_len)
    s_qq = (np.array(j.score(qq)) + np.array(j.score([(b, a) for a, b in qq]))) / 2
    j.prompt = lambda a, b: j.tok.apply_chat_template(
        [{"role": "system", "content": "You check whether a saved answer correctly answers a new question."},
         {"role": "user", "content": ANS_USER.format(a=a, b=b)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    s_qa = np.array(j.score(qa))
    info = j.info()
    del j
    gc.collect()
    return s_qq, s_qa, info


def rerank_scores(model, pairs, device):
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder(model, device=device, max_length=512)
    return np.asarray(ce.predict(pairs, batch_size=32, show_progress_bar=False), float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--k", type=int, help="candidates per query (default: prefilter.top_k)")
    ap.add_argument("--cap", type=float, default=0.05, help="max wrong hits as a share of all queries")
    ap.add_argument("--low", type=float, default=0.60, help="lowest cosine a verifier may unlock")
    ap.add_argument("--judge", help="HF causal LM; scores (query, cached question) and (query, cached answer)")
    ap.add_argument("--backend", default="hf", choices=["hf", "vllm"], help="judge engine (default hf)")
    ap.add_argument("--quant", default="none", help="judge precision. hf: none|int8|nf4 (CUDA only)  vllm: none|fp8|awq|gptq")
    ap.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], help="judge compute type (default fp16 on CUDA, else bf16)")
    ap.add_argument("--gpu-mem-util", type=float, help="vllm only (default: judge.gpu_memory_utilization in the config, else 0.80)")
    ap.add_argument("--max-model-len", type=int, help="vllm only (default: judge.max_model_len in the config, else 1024)")
    ap.add_argument("--reranker", help="cross-encoder, scored on (query, cached question) and (query, cached answer)")
    ap.add_argument("--device")
    ap.add_argument("--tag", default="", help="subfolder of results/diagnose for this run")
    args = ap.parse_args()

    cfg = load_config(args.config)
    k = args.k or cfg["prefilter"]["top_k"]
    rows = read_jsonl(cfg["paths"]["miss_answers"])
    fam_of = families(rows)
    answer_of = {r["qid"]: r["answer"] for r in rows}
    txt = [t for r in rows for t in phrasings(r)]
    own = np.array([r["qid"] for r in rows for _ in phrasings(r)])
    fam = np.array([fam_of[q] for q in own])
    n = len(txt)

    E = Embedder(cfg["embedding"]["model_path"]).encode(txt)
    S = E @ E.T
    np.fill_diagonal(S, -np.inf)
    top = np.argsort(-S, 1)[:, :k]                       # candidates, best first
    St = np.take_along_axis(S, top, 1)
    sib = own[top] == own[:, None]                        # candidate has the right answer
    la = (fam[top] == fam[:, None]) & ~sib                # candidate is a declared look-alike
    sc = SlotChecker()
    ok = np.array([[sc.check(txt[i], txt[j])[0] for j in top[i]] for i in range(n)])
    has_sib = np.array([(own == q).sum() > 1 for q in own])

    def policy(cand):
        """Serve the first allowed candidate. Rates are over ALL queries, as in correct_at_cap."""
        has = cand.any(1)
        right = has & sib[np.arange(n), cand.argmax(1)]
        return right.mean(), (has & ~right).mean(), has, right

    def best_at_cap(options):
        best = (0.0, None, None)
        for label, cand in options:
            c, w, *_ = policy(cand)
            if w <= args.cap and c > best[0]:
                best = (c, w, label)
        return best

    # ---- 1. baselines and the gap at the operating threshold ----
    summary = {"queries": n, "k": k, "cap": args.cap, "upper_bound": f4(has_sib.mean())}
    for name, m in (("cosine", np.ones_like(ok)), ("cosine+slots", ok)):
        c, w, t = best_at_cap((t, (St >= t) & m) for t in GRID)
        summary[name] = {"correct": f4(c), "wrong": f4(w), "threshold": t}
    t_star = summary["cosine+slots"]["threshold"] or 1.0

    _, _, has, right = policy((St >= t_star) & ok)

    def bucket(i):
        if right[i]:
            return "hit"
        if has[i]:
            return "wrong answer served first"
        if not sib[i].any():
            return "paraphrase not in top-k"
        if (sib[i] & (St[i] >= t_star)).any():
            return "slot rule rejected paraphrase"
        return BELOW

    b = np.array([bucket(i) for i in range(n)])
    summary["gap_at_threshold"] = {key: f4(v / has_sib.sum()) for key, v in Counter(b[has_sib]).most_common()}

    # ---- 2. oracle ceiling: a perfect verifier over the top-k above t ----
    summary["oracle"] = [{
        "threshold": float(t),
        "cosine+oracle": f4((sib & (St >= t)).any(1).mean()),
        "cosine+slots+oracle": f4((sib & (St >= t) & ok).any(1).mean()),
        "slot_passing_candidates_per_query": f4(((St >= t) & ok).sum(1).mean()),
    } for t in sorted({0.5, 0.6, 0.7, 0.8, t_star})]

    # ---- 3. the missed paraphrases ----
    miss = []
    for i in np.where(b == BELOW)[0]:
        sibs = np.where(own == own[i])[0]
        sibs = sibs[sibs != i]
        j = sibs[S[i, sibs].argmax()]
        wrong = [top[i, r] for r in range(k) if ok[i, r] and not sib[i, r]]
        w = wrong[0] if wrong else None
        miss.append({
            "qid": own[i], "query": txt[i], "sib_cos": f4(S[i, j]), "sibling": txt[j],
            "first_slot_pass_is_sib": bool(ok[i].any() and sib[i, ok[i].argmax()]),
            "top_wrong_cos": f4(S[i, w]) if w is not None else None,
            "top_wrong_is_lookalike": bool(w is not None and fam[w] == fam[i]),
            "top_wrong_qid": own[w] if w is not None else None,
            "top_wrong": txt[w] if w is not None else None,
        })
    md = pd.DataFrame(miss)
    if len(md):
        bins = pd.cut(md["sib_cos"], [-1, .5, .6, .7, .8, .9, 1]).value_counts().sort_index()
        summary["missed"] = {
            "n": len(md),
            "sib_cos_bins": {str(key): int(v) for key, v in bins.items()},
            "share_first_slot_pass_is_sib": f4(md["first_slot_pass_is_sib"].mean()),
        }

    # ---- 4. verifiers on the pairs they would decide ----
    I, R = np.where((St >= args.low) & ok)
    J = top[I, R]
    pairs = pd.DataFrame({
        "qid": own[I], "query": [txt[i] for i in I], "cached_qid": own[J], "cached": [txt[j] for j in J],
        "answer": [answer_of[own[j]] for j in J], "cos": St[I, R], "same": sib[I, R],
        "lookalike": la[I, R], "missed": b[I] == BELOW,
    })
    scores = {"cos": pairs["cos"].to_numpy()}
    if args.judge or args.reranker:
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"scoring {len(pairs)} pairs on {device}", flush=True)
        qq = list(zip(pairs["query"], pairs["cached"]))
        qa = list(zip(pairs["query"], pairs["answer"]))
        if args.judge:
            jc = cfg.get("judge") or {}
            gpu_util = args.gpu_mem_util if args.gpu_mem_util is not None else jc.get("gpu_memory_utilization", 0.80)
            max_len = args.max_model_len if args.max_model_len is not None else jc.get("max_model_len", 1024)
            scores["judge"], scores["judge_a"], summary["judge_setup"] = judge_scores(
                args.judge, qq, qa, device, backend=args.backend, quant=args.quant, dtype=args.dtype,
                gpu_util=gpu_util, max_len=max_len)
            scores["judge_min"] = np.minimum(scores["judge"], scores["judge_a"])   # both must say yes
        if args.reranker:
            scores["rerank_q"] = rerank_scores(args.reranker, qq, device)
            scores["rerank_a"] = rerank_scores(args.reranker, qa, device)

    hard = (pairs["same"] & pairs["missed"]) | pairs["lookalike"]   # unlock-these vs look-alikes
    summary["pairs"] = {"n": len(pairs), "must_accept": int(pairs["same"].sum()),
                        "must_accept_missed": int((pairs["same"] & pairs["missed"]).sum()),
                        "must_reject": int((~pairs["same"]).sum()),
                        "must_reject_lookalike": int(pairs["lookalike"].sum())}

    # folds grouped by look-alike family, so a family's look-alikes never help pick its own thresholds
    roots = np.unique(fam)
    np.random.default_rng(0).shuffle(roots)
    fold_of = {r: i % FOLDS for i, r in enumerate(roots)}
    fold = np.array([fold_of[x] for x in fam])

    def cv_at_cap(V, vs):
        """Pick (t, v) on 4/5 of the families, apply it to the held-out 1/5. Returns honest correct/wrong."""
        grid = []
        for t in GRID[GRID >= args.low]:
            for v in vs:
                cand = (St >= t) & ok & (V >= v)
                has = cand.any(1)
                right = has & sib[np.arange(n), cand.argmax(1)]
                grid.append(((float(t), float(v)), right, has & ~right))
        right_cv, wrong_cv, picked = np.zeros(n, bool), np.zeros(n, bool), []
        for f in range(FOLDS):
            tr, te = fold != f, fold == f
            feasible = [g for g in grid if g[2][tr].mean() <= args.cap]
            if not feasible:
                continue
            tv, right, wrong = max(feasible, key=lambda g: g[1][tr].mean())
            right_cv[te], wrong_cv[te] = right[te], wrong[te]
            picked.append(tv)
        return f4(right_cv.mean()), f4(wrong_cv.mean()), picked

    summary["verifiers"] = {}
    for name, s in scores.items():
        pairs[name] = s
        V = np.full(St.shape, -np.inf)
        V[I, R] = s
        vs = np.unique(np.quantile(s, np.linspace(0, 0.95, 40)))
        c, w, tv = best_at_cap(((t, v), (St >= t) & ok & (V >= v)) for t in GRID if t >= args.low for v in vs)
        cv_c, cv_w, picked = cv_at_cap(V, vs)
        summary["verifiers"][name] = {
            "auroc_all": auc(pairs["same"], s),
            "auroc_missed_vs_lookalike": auc(pairs["same"][hard], s[hard]),
            "correct_at_cap": f4(c), "wrong": f4(w),
            "cos_threshold": tv and float(tv[0]), "verifier_threshold": tv and float(tv[1]),
            "cv_correct": cv_c, "cv_wrong": cv_w, "cv_thresholds": picked,
        }

    out = OUT / args.tag if args.tag else OUT
    out.mkdir(parents=True, exist_ok=True)
    md.to_csv(out / "missed.csv", index=False)
    pairs.to_csv(out / "pairs.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()