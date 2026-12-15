"""Step 8: can the embedding tell look-alike questions (different answers) apart?

Static test: cosine of paraphrase pairs vs look-alike pairs vs unrelated pairs, per-pair margins,
and a warm-cache nearest-neighbour test. Stream test (--runs): label every wrong hit in result files.

Usage:
  python -m scripts.analyze_hard_negatives --runs "results/*_cosine_t*_s*.json"
  python -m scripts.analyze_hard_negatives --config configs/h200.yaml --out results/h200/hard_negatives \n      --runs "results/h200/cuda_fp32_torch/*_cosine_t*_s*.json"
"""
import argparse
import csv
import glob
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from safecache.providers import normalize, read_jsonl
from safecache.config import apply_overrides, load_config
from safecache.embed import make_embedder

# Look-alike pairs among q001-q015 (those rows have no hard_negative_of field yet).
LEGACY_PAIRS = [("q001", "q002"), ("q003", "q004"), ("q005", "q006"), ("q005", "q012"),
                ("q007", "q008"), ("q009", "q010"), ("q013", "q014")]
THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95, 0.98]
OUT = Path("results/hard_negatives")


def phrasings(row):
    return [row["question"], *row.get("paraphrases", [])]


def families(rows):
    """Join look-alike pairs into families (q030/q031/q032 is one family). Returns {qid: family_root}."""
    parent = {r["qid"]: r["qid"] for r in rows}

    def find(q):
        while parent[q] != q:
            q = parent[q]
        return q

    pairs = [(r["qid"], r["hard_negative_of"]) for r in rows if r.get("hard_negative_of")]
    pairs += [p for p in LEGACY_PAIRS if p[0] in parent and p[1] in parent]
    for a, b in pairs:
        parent[find(a)] = find(b)
    return {q: find(q) for q in parent}


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)


def pair_table(sim, owner, texts, fam_of):
    members = defaultdict(list)
    for q, root in fam_of.items():
        members[root].append(q)
    out = []
    for group in members.values():
        for a, b in itertools.combinations(sorted(group), 2):
            ia, ib = np.where(owner == a)[0], np.where(owner == b)[0]
            cross = sim[np.ix_(ia, ib)]
            intra = [sim[i, j] for idx in (ia, ib) for i, j in itertools.combinations(idx, 2)]
            i, j = np.unravel_index(cross.argmax(), cross.shape)
            out.append({
                "qid_a": a, "qid_b": b,
                "min_intra": round(float(min(intra)), 4),
                "max_cross": round(float(cross.max()), 4),
                "margin": round(float(min(intra) - cross.max()), 4),   # <= 0: no threshold separates them
                "mean_intra": round(float(np.mean(intra)), 4),
                "mean_cross": round(float(cross.mean()), 4),
                "closest_a": texts[ia[i]], "closest_b": texts[ib[j]],
            })
    return sorted(out, key=lambda r: r["margin"])


def warm_cache(sim, owner, fam_of):
    s = sim.copy()
    np.fill_diagonal(s, -np.inf)
    top, best = s.argmax(1), s.max(1)
    right = owner[top] == owner
    size = defaultdict(int)
    for root in fam_of.values():
        size[root] += 1
    in_family = np.array([size[fam_of[q]] > 1 for q in owner])
    out = []
    for t in THRESHOLDS:
        served = best >= t
        for name, mask in [("all", np.ones_like(right)), ("look-alike families", in_family),
                           ("no look-alike", ~in_family)]:
            n = int(mask.sum())
            if n:
                out.append({"threshold": t, "subset": name, "n": n,
                            "correct": round(float((served & right & mask).sum() / n), 4),
                            "wrong": round(float((served & ~right & mask).sum() / n), 4),
                            "miss": round(float((~served & mask).sum() / n), 4)})
    return out, top, best, right


def confusions_md(sim, owner, texts, top, best, right):
    lines = ["| query (qid) | nearest other phrasing (qid) | cos | best same-question cos |",
             "|---|---|---|---|"]
    for i in np.argsort(-best):
        if not right[i]:
            # same = max(sim[i, j] for j in np.where(owner == owner[i])[0] if j != i)
            # questions without paraphrases (149-question set) have no same-question phrasing: show "-"
            same = max((sim[i, j] for j in np.where(owner == owner[i])[0] if j != i), default=None)
            same_txt = f"{same:.3f}" if same is not None else "-"
            lines.append(f"| {texts[i]} ({owner[i]}) | {texts[top[i]]} ({owner[top[i]]}) "
                         f"| {best[i]:.3f} | {same_txt} |")
    return "\n".join(lines)


def stream_wrong_hits(pattern, rows, fam_of):
    qid_of = {normalize(t): r["qid"] for r in rows for t in phrasings(r)}
    hits, starved = [], []
    for path in sorted(glob.glob(pattern)):
        run = json.loads(Path(path).read_text(encoding="utf-8"))
        if run["meta"]["mode"] != "cosine":
            continue
        t = run["config"]["prefilter"]["cosine_threshold"]
        for r in run["rows"]:
            if r["wrong_hit"]:
                served = qid_of.get(normalize(r["matched_question"] or ""), "?")
                hits.append({
                    "run": Path(path).name, "seed": run["meta"]["seed"], "threshold": t, "time": r["time"],
                    "qid": r["qid"], "served_qid": served,
                    "kind": "look-alike" if fam_of.get(served) == fam_of[r["qid"]] else "unexpected",
                    "right_entry_was_cached": r["reachable"], "score": r["candidate_score"],
                    "question": r["question"], "matched_question": r["matched_question"],
                })
        stored = {r["qid"] for r in run["rows"] if r["write_status"] == "STORED"}
        for q in sorted({r["qid"] for r in run["rows"]} - stored):   # every query for q was served from others
            starved.append({"run": Path(path).name, "threshold": t, "qid": q})
    return hits, starved


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", help='glob of result JSONs, e.g. "results/*_cosine_t*_s*.json"')
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    OUT = Path(args.out)

    cfg = apply_overrides(load_config(args.config))
    rows = read_jsonl(cfg["paths"]["miss_answers"])
    fam_of = families(rows)
    texts = [t for r in rows for t in phrasings(r)]
    owner = np.array([r["qid"] for r in rows for _ in phrasings(r)])
    emb = make_embedder(cfg).encode(texts)
    sim = emb @ emb.T

    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "sim.npy", sim)
    (OUT / "phrasings.json").write_text(json.dumps([{"qid": str(q), "text": t} for q, t in zip(owner, texts)],
                                                   ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "families.json").write_text(json.dumps(fam_of, indent=1), encoding="utf-8")

    pairs = pair_table(sim, owner, texts, fam_of)
    write_csv(OUT / "pair_stats.csv", pairs)
    warm, top, best, right = warm_cache(sim, owner, fam_of)
    write_csv(OUT / "warm_cache.csv", warm)
    (OUT / "worst_confusions.md").write_text(confusions_md(sim, owner, texts, top, best, right), encoding="utf-8")

    bad = [p for p in pairs if p["margin"] <= 0]
    print(f"{len(pairs)} look-alike pairs; {len(bad)} cannot be separated by ANY single threshold")
    for p in bad:
        print(f'  {p["qid_a"]} vs {p["qid_b"]}: max cross {p["max_cross"]:.3f} >= min intra {p["min_intra"]:.3f}')
        print(f'     "{p["closest_a"]}"\n     "{p["closest_b"]}"')
    print("\nwarm cache (every other phrasing cached):")
    for w in warm:
        if w["threshold"] in (0.80, 0.85, 0.90):
            print(f'  t={w["threshold"]:.2f} {w["subset"]:20} correct {w["correct"]:.2f} '
                  f'wrong {w["wrong"]:.2f} miss {w["miss"]:.2f}')

    if args.runs:
        hits, starved = stream_wrong_hits(args.runs, rows, fam_of)
        write_csv(OUT / "stream_wrong_hits.csv", hits)
        write_csv(OUT / "starved_qids.csv", starved)
        print(f"\n{len(hits)} wrong hits: {sum(h['kind'] == 'look-alike' for h in hits)} from declared look-alikes, "
              f"{sum(h['right_entry_was_cached'] for h in hits)} although the right question was already cached")
        print(f"{len(starved)} (run, question) cases where the question was never written to the cache")
    print(f"\nwrote {OUT}/")


if __name__ == "__main__":
    main()