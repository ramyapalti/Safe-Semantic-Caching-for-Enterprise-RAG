"""Summarize judge_parity_spike run files: does the judge tell paraphrases from look-alikes?

  python -m scripts.summarize_spike results/local/spike/*.json
For each file: AUC (chance = 0.5; with n pairs per kind it is noisy, see the +/- column), the spread of P(Yes) per kind,
the Yes-rate of each kind at several thresholds, the share of paraphrases kept at a fixed look-alike budget, and the look-alike pairs the judge was most sure were the same.
"""
import json
import statistics as st
import sys


def main(paths, show=3):
    for path in paths:
        d = json.load(open(path, encoding="utf-8"))
        P = d["pairs"]
        same = [x["p_yes"] for x in P if x["same"]]
        diff = [x["p_yes"] for x in P if not x["same"]]
        auc = sum((a > b) + 0.5 * (a == b) for a in same for b in diff) / (len(same) * len(diff))
        se = (auc * (1 - auc) / min(len(same), len(diff))) ** 0.5       # rough standard error
        i = d["info"]
        print(f"\n== {path}\n{i['model']}  {i['tag']}  n={len(same)}+{len(diff)}  "
              f"{d['pairs_per_s']:.1f} pairs/s  batch-1 p50 {d['batch1_p50_ms']:.0f} ms  "
              f"weights {i.get('weights_mb') and round(i['weights_mb'])} MB  load {d['load_s']:.0f}s (includes any download)")
        print(f"AUC {auc:.3f} +/- {se:.3f}   (0.5 = cannot tell them apart, 1.0 = perfect)")
        for name, v in (("paraphrase", same), ("look-alike", diff)):
            v = sorted(v)
            print(f"  {name:10} P(Yes) min {v[0]:.3f}  median {st.median(v):.3f}  max {v[-1]:.3f}")
        print("  tau    Yes-rate paraphrase   Yes-rate look-alike")
        for t in (0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 0.9, 0.95, 0.99):
            print(f"  {t:<5}  {sum(x >= t for x in same) / len(same):>8.0%}  {sum(x >= t for x in diff) / len(diff):>18.0%}")
        print("  operating view: pick the LOWEST tau whose look-alike Yes-rate stays under a budget")
        print("  look-alike budget   tau     paraphrases kept   (the judge's useful output)")
        for budget in (0.01, 0.05, 0.10):
            ok = [t for t in sorted(set(same + diff)) if sum(x >= t for x in diff) / len(diff) <= budget]
            t = ok[0] if ok else None
            kept = sum(x >= t for x in same) / len(same) if t is not None else 0.0
            print(f"  {budget:>12.0%}      {'-' if t is None else format(t, '.3f'):>6}  {kept:>14.0%}")
        print("  look-alike pairs judged most 'same':")
        for x in sorted([x for x in P if not x["same"]], key=lambda x: -x["p_yes"])[:show]:
            print(f"    {x['p_yes']:.3f}  A: {x['a']}\n           B: {x['b']}")


if __name__ == "__main__":
    main(sys.argv[1:])
