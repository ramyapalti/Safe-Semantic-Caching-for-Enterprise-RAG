"""Follow-up experiments for the semantic cache, in one script.

A  How optimistic is the warm-cache setup?
   A1 stream ceiling, A2 paraphrase density, A3 where wrong answers come from,
   A4 honest (cross-validated) thresholds, A5 traffic shape, A6 write policy.
B  Judge prompts: does the wording matter beyond the threshold?
   B1 separation and hit rate per prompt, B2 where the scores fall.
C  Why the cached-answer check adds little.
   C1 do the two checks make different mistakes, C2 better ways to combine them and tight caps,
   C3 corrupted cached answers, C4 do the answers even state the distinguishing detail?

Streams are replayed by an in-memory copy of SafeCache's lookup (cosine top-k, cutoff, slots, judge,
write on miss). Part 'validate' compares it with the real run_stream on one seed.

  python -u -m scripts.experiments --config configs/colab.yaml --judge Qwen/Qwen3-4B
  python -u -m scripts.experiments --parts validate          # any of: validate,warm,stream,traffic

Writes results/experiments/: figures/*.png, README.md (one caption per figure), summary.json, CSVs.
Judge scores are cached in --cache-dir per model + prompt text; put it on Google Drive in Colab.
"""
import argparse
import copy
import gc
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from safecache import judge as J
from safecache.config import load_config
from safecache.embed import Embedder
from safecache.providers import normalize, read_jsonl
from safecache.verify import SlotChecker
from scripts.analyze_hard_negatives import families, phrasings

OUT = Path("results/experiments")
FIG = OUT / "figures"
LOW = 0.60                 # lowest cosine any pipeline may unlock (as in diagnostic.py)
T_TODAY = 0.87             # today's cutoff for cosine + slots
CAP = 0.05                 # main cap on wrong answers, as a share of all queries
CAPS = [0.005, 0.01, 0.02, 0.05]
FOLDS = 5
T_WARM = np.round(np.arange(0.60, 0.951, 0.01), 2)
T_STREAM = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.87, 0.90]
TAU_STREAM = [1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 0.9]
NAMED = {"lenient": 1e-8, "balanced": 1e-2, "strict": 0.5}       # the judge settings of fig 5
TRAFFIC = [0.5, 1, 2, 4, 8]                                       # synthetic stream length / questions
GREY, DARK, BLUE, LBLUE, ORANGE, LORANGE, RED, GREEN, NAVY = (
    "#a7b0b7", "#5b6770", "#1f6fbf", "#7fb0e0", "#e08a1e", "#f2c38a", "#c0392b", "#2e7d32", "#0b3d75")
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})

# ---------------------------------------------------------------------------- judge prompts
PLAIN_USER = ("Question A: {a}\nQuestion B: {b}\n\nDo these two questions ask for the same information, so "
              "that one answer fits both? Answer only Yes or No.")
FEWSHOT = (
    "Examples (made-up questions):\n"
    "A: What was Northwind's net income in Q3 2021? | B: How much did Northwind earn in the third quarter of 2021? -> Yes\n"
    "A: What was Northwind's net income in Q3 2021? | B: What was Northwind's net income in Q2 2021? -> No (different period)\n"
    "A: What was the FOB price of copper in March? | B: What was the CFR price of copper in March? -> No (different price basis)\n"
    "A: Who bought Acme's May cargo? | B: Which company purchased the cargo Acme sold in May? -> Yes\n"
    "A: How much did Ruritania's exports rise in 2020? | B: How much did Ruritania's imports rise in 2020? -> No (different quantity)\n\n"
    "Now the real questions.\n")
COMB_SYSTEM = "You check whether a saved answer can be reused for a new question."
COMB_USER = ("New question: {a}\nSaved question: {b}\nSaved answer: {c}\n\n"
             "Is the saved answer a correct and complete answer to the new question? The saved question shows "
             "what the saved answer is about. Check every detail that changes the answer: who or what it is "
             "about, the time or period, any version, unit, basis or condition, and which value is asked for. "
             "Different wording is fine if the information asked for is the same. Answer only Yes or No.")
# sees: q = cached question, a = cached answer, qa = both in one prompt
PROMPTS = {
    "strict_q": dict(label="question vs question (current)", system=J.SYSTEM, user=J.USER,
                     sees="q", both_orders=True),
    "plain_q": dict(label="question vs question, plain wording", system="You compare two questions.",
                    user=PLAIN_USER, sees="q", both_orders=True),
    "fewshot_q": dict(label="question vs question, + 5 examples", system=J.SYSTEM, user=FEWSHOT + J.USER,
                      sees="q", both_orders=True),
    "strict_a": dict(label="question vs cached answer (current)", system=J.ANS_SYSTEM, user=J.ANS_USER,
                     sees="a", both_orders=False),
    "combined": dict(label="cached question + answer, one prompt", system=COMB_SYSTEM, user=COMB_USER,
                     sees="qa", both_orders=False),
}
LABEL = {**{k: v["label"] for k, v in PROMPTS.items()}, "min": "question AND answer check (current)"}
PCOLOR = {"strict_q": BLUE, "plain_q": LBLUE, "fewshot_q": NAVY, "strict_a": ORANGE, "combined": LORANGE,
          "min": DARK}


class JudgeBank:
    """Loads the judge once; P(Yes) for (query, cached) pairs under any prompt. Cached on disk."""

    def __init__(self, model, cache_dir, batch=16):
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.j = J.Judge(model, device=dev, dtype="fp16" if dev == "cuda" else "bf16")
        self.model, self.batch, self.dir, self.mem, self.dirty = model, batch, Path(cache_dir), {}, set()
        self.dir.mkdir(parents=True, exist_ok=True)
        print(f"judge {model} on {dev}", flush=True)

    def _file(self, name):
        p = PROMPTS[name]
        h = hashlib.sha256(f'{p["system"]}|{p["user"]}|{p["both_orders"]}'.encode()).hexdigest()[:10]
        return self.dir / f'{self.model.replace("/", "_")}_{name}_{h}.json'

    def _cache(self, name):
        if name not in self.mem:
            f = self._file(name)
            self.mem[name] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        return self.mem[name]

    def _run(self, name, pairs):
        p, tok = PROMPTS[name], self.j.tok

        def build(a, b):
            b, c = b if isinstance(b, (tuple, list)) else (b, None)
            msgs = [{"role": "system", "content": p["system"]},
                    {"role": "user", "content": p["user"].format(a=a, b=b, c=c)}]
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)

        self.j.prompt = build                              # Judge.score(kind="q") uses self.prompt
        return np.array(self.j.score(pairs, batch_size=self.batch))

    def get(self, name, pairs):
        """pairs: [(query, b)], b = cached question, cached answer, or (cached question, answer)."""
        cache = self._cache(name)
        keys = [json.dumps([a, b], ensure_ascii=False) for a, b in pairs]
        todo = [k for k in dict.fromkeys(keys) if k not in cache]
        if len(todo) > 8:
            print(f"  judge [{name}]: scoring {len(todo)} new pairs", flush=True)
        for s in range(0, len(todo), 2048):
            chunk = todo[s:s + 2048]
            pr = [tuple(json.loads(k)) for k in chunk]
            sc = self._run(name, pr)
            if PROMPTS[name]["both_orders"]:
                sc = (sc + self._run(name, [(b, a) for a, b in pr])) / 2
            cache.update(zip(chunk, sc.tolist()))
            self.dirty.add(name)
            if len(chunk) > 8:
                self.flush()
        return np.array([cache[k] for k in keys], dtype=float)

    def flush(self):
        for name in self.dirty:
            self._file(name).write_text(json.dumps(self.mem[name]), encoding="utf-8")
        self.dirty = set()


# ---------------------------------------------------------------------------- data
class Data:
    """All texts (table phrasings first, then stream texts not in the table), embeddings, slots, scores."""

    def __init__(self, cfg, extra=()):
        rows = read_jsonl(cfg["paths"]["miss_answers"])
        self.fam_of = families(rows)
        self.answer = {r["qid"]: r["answer"] for r in rows}
        text = [t for r in rows for t in phrasings(r)]
        own = [r["qid"] for r in rows for _ in phrasings(r)]
        self.n_table = len(text)
        self._idx = {}
        for i, (q, t) in enumerate(zip(own, text)):
            self._idx.setdefault((q, normalize(t)), i)
        for q, t in extra:
            if (q, normalize(t)) not in self._idx:
                self._idx[(q, normalize(t))] = len(text)
                text.append(t)
                own.append(q)
        self.text, self.own = text, np.array(own)
        self.fam = np.array([self.fam_of[q] for q in own])
        self.sc, self.bank, self.lazy = SlotChecker(), None, 0
        self._slot, self._q, self._a = {}, {}, {}

    def idx(self, q, t):
        return self._idx[(q, normalize(t))]

    def embed(self, embedder):
        E = embedder.encode(self.text)
        self.S = E @ E.T

    def slot_ok(self, i, j):
        if (i, j) not in self._slot:
            self._slot[(i, j)] = self.sc.check(self.text[i], self.text[j])[0]
        return self._slot[(i, j)]

    def prefetch(self, qq, qa):
        qq = [p for p in dict.fromkeys(qq) if p not in self._q]
        qa = [p for p in dict.fromkeys(qa) if p not in self._a]
        if qq:
            self._q.update(zip(qq, self.bank.get("strict_q", [(self.text[i], self.text[j]) for i, j in qq])))
        if qa:
            self._a.update(zip(qa, self.bank.get("strict_a", [(self.text[i], self.answer[a]) for i, a in qa])))

    def q(self, i, j):                       # question-vs-question judge, both orders (as JudgeScorer)
        if (i, j) not in self._q:
            self.lazy += 1
            self.prefetch([(i, j)], [])
        return self._q[(i, j)]

    def a(self, i, aq):                      # question-vs-cached-answer judge
        if (i, aq) not in self._a:
            self.lazy += 1
            self.prefetch([], [(i, aq)])
        return self._a[(i, aq)]

    def prefetch_streams(self, streams, k):
        """Score in batches every pair a replay could ask about (later misses are scored one by one)."""
        qq, qa = set(), set()
        for s in streams:
            seen, seen_set = [], set()
            for i in s:
                if seen:
                    arr = np.array(seen)
                    for j in arr[np.argsort(-self.S[i, arr])[:k + 5]]:
                        j = int(j)
                        if self.S[i, j] >= LOW and self.slot_ok(i, j):
                            qq.add((i, j))
                            qa.add((i, self.own[j]))
                if i not in seen_set:
                    seen.append(i)
                    seen_set.add(i)
        self.prefetch(qq, qa)


def load_bench(seeds):
    from scripts.make_bench import main as make_bench
    out = {}
    for s in seeds:
        default = f"data/processed/bench_seed{s}.jsonl"
        path = make_bench(s, default) or default
        out[s] = (str(path), [(q["qid"], q["question"]) for q in read_jsonl(path)])
    return out


def synthetic_stream(D, ratio, rng, zipf=1.0):
    """Questions drawn with Zipf popularity, each time a random phrasing of it."""
    by_q = defaultdict(list)
    for i in range(D.n_table):
        by_q[D.own[i]].append(i)
    qids = sorted(by_q)
    p = 1.0 / rng.permutation(np.arange(1, len(qids) + 1)) ** zipf
    picks = rng.choice(len(qids), size=max(1, int(ratio * len(qids))), p=p / p.sum())
    return [int(rng.choice(by_q[qids[x]])) for x in picks]


# ---------------------------------------------------------------------------- stream simulator
def simulate(D, stream, t, rule, k, store_on_hit=None):
    """Replay a stream. Entry = (text index, question whose answer it holds). Serve the first of the
    top-k entries with cosine >= t that rule(i, j, answer_qid) accepts; on a miss store the query.
    store_on_hit(i, j, aq) -> also store the query (with the served answer) after a hit."""
    ent_t, ent_q, stored, fam_q, rows = [], [], set(), defaultdict(set), []
    for i in stream:
        q = D.own[i]
        f = D.fam_of[q]
        reachable = q in stored                           # an entry with the right answer exists
        lookalike = bool(fam_q[f] - {q})                  # an entry of a look-alike question exists
        served = None
        if ent_t:
            sims = D.S[i, ent_t]
            for r in np.argsort(-sims)[:k]:
                if sims[r] < t:
                    break
                if rule(i, ent_t[r], ent_q[r]):
                    served = r
                    break
        if served is None:
            ent_t.append(i), ent_q.append(q), stored.add(q), fam_q[f].add(q)
            rows.append((q, f, reachable, lookalike, False, False))
            continue
        aq = ent_q[served]
        if store_on_hit is not None and store_on_hit(i, ent_t[served], aq):
            ent_t.append(i), ent_q.append(aq), stored.add(aq), fam_q[D.fam_of[aq]].add(aq)
        right = bool(aq == q)
        rows.append((q, f, reachable, lookalike, right, not right))
    return pd.DataFrame(rows, columns=["qid", "family", "reachable", "lookalike_cached", "right", "wrong"])


def replay(D, streams, t, rule, k, store=None):
    return pd.concat([simulate(D, s, t, rule, k, store).assign(seed=seed) for seed, s in streams.items()],
                     ignore_index=True)


def rule_slots(D):
    return lambda i, j, aq: D.slot_ok(i, j)


def rule_oracle(D):
    return lambda i, j, aq: aq == D.own[i] and D.slot_ok(i, j)


def rule_judge(D, tau):
    return lambda i, j, aq: D.slot_ok(i, j) and min(D.q(i, j), D.a(i, aq)) >= tau


class OracleVerifier:
    """Perfect checker for the real run_stream: the cached answer is the query's answer and slots pass."""
    name = "oracle+slots"

    def __init__(self, qid_of_text, answer, sc):
        self.qid_of, self.answer, self.sc = qid_of_text, answer, sc

    def accept(self, query, cached, answer=None):
        ok = answer == self.answer.get(self.qid_of.get(query)) and self.sc.check(query, cached)[0]
        return ok, None, ""


def decompose(df):
    r, lc = df.reachable.to_numpy(), df.lookalike_cached.to_numpy()
    m = lambda col, mask: float(df[col].to_numpy()[mask].mean()) if mask.any() else float("nan")
    return {"right": float(df.right.mean()), "wrong": float(df.wrong.mean()), "reachable": float(r.mean()),
            "right_if_cached": m("right", r), "wrong_if_cached": m("wrong", r),
            "wrong_if_not_cached": m("wrong", ~r), "wrong_if_not_cached_lookalike": m("wrong", ~r & lc),
            "not_cached_lookalike_share": float((~r & lc).mean())}


# ---------------------------------------------------------------------------- warm-cache evaluation
def warm(D, k, m=None, rng=None):
    """Each table phrasing is a query. Cached: every other phrasing (m=None) or m phrasings per question."""
    n = D.n_table
    own, fam = D.own[:n], D.fam[:n]
    same, eye = own[:, None] == own[None, :], np.eye(n, dtype=bool)
    if m is None:
        cached = ~eye
    else:
        rank = np.empty(n, int)
        for q in np.unique(own):
            ix = np.where(own == q)[0]
            rank[ix] = rng.permutation(len(ix))
        radj = rank[None, :] - (rank[:, None] < rank[None, :])      # rank of j once query i is removed
        cached = np.where(same, radj < m, rank[None, :] < m) & ~eye
    S = np.where(cached, D.S[:n, :n], -np.inf)
    top = np.argsort(-S, 1)[:, :k]
    St = np.take_along_axis(S, top, 1)
    sib = own[top] == own[:, None]
    ok = np.array([[D.slot_ok(i, int(j)) for j in top[i]] for i in range(n)])
    I, R = np.where((St >= LOW) & ok)
    return dict(n=n, top=top, St=St, sib=sib, ok=ok, la=(fam[top] == fam[:, None]) & ~sib,
                has_sib=(cached & same).any(1), I=I, R=R, J=top[I, R])


def warm_scores(D, W, names):
    qt = [D.text[i] for i in W["I"]]
    cq = [D.text[j] for j in W["J"]]
    ans = [D.answer[D.own[j]] for j in W["J"]]
    seen = {"q": cq, "a": ans, "qa": list(zip(cq, ans))}
    out = {n: D.bank.get(n, list(zip(qt, seen[PROMPTS[n]["sees"]]))) for n in names}
    if {"strict_q", "strict_a"} <= out.keys():
        out["min"] = np.minimum(out["strict_q"], out["strict_a"])
    return out


def mat(W, s):
    V = np.full(W["St"].shape, -np.inf)
    V[W["I"], W["R"]] = s
    return V


def grid(s, n=40):
    return np.unique(np.quantile(s, np.linspace(0, 0.98, n)))


def options(W, Vs=(), grids=(), tgrid=T_WARM):
    """Every (cutoff, verifier thresholds) combination. Serve the first allowed candidate.
    Returns labels and right/wrong boolean arrays of shape (options, queries)."""
    rows, labels, R, Wr = np.arange(W["n"]), [], [], []
    for t in tgrid:
        a0 = (W["St"] >= t) & W["ok"]
        for vs in itertools.product(*grids):
            allowed = a0
            for V, v in zip(Vs, vs):
                allowed = allowed & (V >= v)
            has = allowed.any(1)
            right = has & W["sib"][rows, allowed.argmax(1)]
            labels.append((float(t), *map(float, vs)))
            R.append(right)
            Wr.append(has & ~right)
    return labels, np.array(R), np.array(Wr)


def fam_folds(fam, seed=0):
    roots = np.unique(fam)
    np.random.default_rng(seed).shuffle(roots)
    f = {r: i % FOLDS for i, r in enumerate(roots)}
    return np.array([f[x] for x in fam])


def pick(R, Wr, mask, cap):
    feas = Wr[:, mask].mean(1) <= cap
    return int(np.where(feas, R[:, mask].mean(1), -1.0).argmax()) if feas.any() else None


def evaluate(labels, R, Wr, fold, caps=CAPS):
    """In-sample and cross-validated (thresholds picked on 4/5 of the look-alike families) results."""
    n, out = R.shape[1], {}
    for cap in caps:
        o = pick(R, Wr, np.ones(n, bool), cap)
        right, wrong, picks = np.zeros(n, bool), np.zeros(n, bool), []
        for f in range(FOLDS):
            p = pick(R, Wr, fold != f, cap)
            if p is not None:
                te = fold == f
                right[te], wrong[te] = R[p, te], Wr[p, te]
                picks.append(labels[p])
        out[cap] = {"insample_correct": float(R[o].mean()) if o is not None else 0.0,
                    "insample_wrong": float(Wr[o].mean()) if o is not None else 0.0,
                    "insample_pick": labels[o] if o is not None else None,
                    "cv_correct": float(right.mean()), "cv_wrong": float(wrong.mean()), "cv_picks": picks}
    return out


def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def evaluate_learned(W, feats, fold, caps=CAPS):
    """Logistic regression on (logit q-judge, logit a-judge, cosine), fitted on the training folds only."""
    I, R_ = W["I"], W["R"]
    y = W["sib"][I, R_]
    res = {c: [np.zeros(W["n"], bool), np.zeros(W["n"], bool)] for c in caps}
    for f in range(FOLDS):
        tr = fold != f
        m = tr[I]
        if len(np.unique(y[m])) < 2:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(feats[m], y[m])
        s = clf.decision_function(feats)
        _, R, Wr = options(W, [mat(W, s)], [grid(s)])
        for c in caps:
            p = pick(R, Wr, tr, c)
            if p is not None:
                te = fold == f
                res[c][0][te], res[c][1][te] = R[p, te], Wr[p, te]
    return {c: {"cv_correct": float(r.mean()), "cv_wrong": float(w.mean())} for c, (r, w) in res.items()}


def auc(y, s):
    y = np.asarray(y, bool)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def alt_question(D):
    """For each question, another question whose answer we plant: a look-alike if any, else the nearest."""
    n, out = D.n_table, {}
    first = {}
    for i in range(n):
        first.setdefault(D.own[i], i)
    for q, i in first.items():
        la = np.where((D.fam[:n] == D.fam[i]) & (D.own[:n] != q))[0]
        if len(la):
            out[q] = D.own[la[0]]
        else:
            out[q] = D.own[int(np.where(D.own[:n] != q, D.S[i, :n], -np.inf).argmax())]
    return out


# ---------------------------------------------------------------------------- plotting helpers
CAPTIONS = {}


def fig_ax(title, subtitle=None, size=(10, 5.2), **kw):
    fig, ax = plt.subplots(figsize=size, layout="constrained", **kw)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=14)
    if subtitle:
        ax.set_title(subtitle, loc="left", fontsize=10.5, color=DARK)
    return fig, ax


def values(ax, bars, vals, fmt="{:.0f}%"):
    ax.bar_label(bars, labels=[fmt.format(v) for v in vals], padding=4, fontsize=11)


def save(fig, name, caption):
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    CAPTIONS[name] = caption


# ---------------------------------------------------------------------------- part: validate
def part_validate(D, cfg, emb, bench, streams, k, summary):
    from safecache.verify import make_verifier
    from scripts.run_bench import run_stream
    print("\n== validate: simulator vs real run_stream ==", flush=True)
    seed = min(bench)
    path, rows = bench[seed]
    oracle = OracleVerifier({t: q for q, t in rows}, D.answer, SlotChecker())
    out = []
    for label, t, verifier, rule in [("cosine + slots, cutoff 0.87", T_TODAY, make_verifier("slots"), rule_slots(D)),
                                     ("perfect checker + slots, cutoff 0.60", LOW, oracle, rule_oracle(D))]:
        c = copy.deepcopy(cfg)
        c["prefilter"]["cosine_threshold"] = t
        m, _ = run_stream(f"validate_s{seed}_t{t:.2f}", path, c, "cosine", emb, seed, verifier=verifier)
        sim = simulate(D, streams[seed], t, rule, k)
        out.append({"pipeline": label, "seed": seed,
                    "real_right": (m["hits"] - m["wrong_hits"]) / m["queries"], "sim_right": float(sim.right.mean()),
                    "real_wrong": m["wrong_hits"] / m["queries"], "sim_wrong": float(sim.wrong.mean()),
                    "real_blocked_by_recheck": m["blocked_by_recheck"]})
    df = pd.DataFrame(out)
    df.to_csv(OUT / "validate.csv", index=False)
    print(df.round(4).to_string(index=False))
    print("If real and sim differ by more than ~1 point, check write rejections / recheck in run_stream.")
    summary["validate"] = out


# ---------------------------------------------------------------------------- part: warm (A2, B, C)
def part_warm(D, k, summary):
    print("\n== warm cache: prompts, answer check, paraphrase density ==", flush=True)
    W = warm(D, k)
    n = W["n"]
    fold = fam_folds(D.fam[:n])
    S = warm_scores(D, W, list(PROMPTS))
    I = W["I"]
    same, look, cos = W["sib"][I, W["R"]], W["la"][I, W["R"]], W["St"][I, W["R"]]
    best = 100 * (W["sib"] & (W["St"] >= LOW) & W["ok"]).any(1).mean()
    print(f"{len(I)} pairs go to the judge: {same.sum()} true paraphrases, {look.sum()} look-alikes")
    pd.DataFrame({"query": [D.text[i] for i in I], "cached": [D.text[j] for j in W["J"]], "cos": cos,
                  "same": same, "lookalike": look, **S}).to_csv(OUT / "warm_pairs.csv", index=False)

    res = {"today": evaluate(*options(W), fold)}
    for name, s in S.items():
        res[name] = evaluate(*options(W, [mat(W, s)], [grid(s)]), fold)
    res["2d"] = evaluate(*options(W, [mat(W, S["strict_q"]), mat(W, S["strict_a"])],
                                  [grid(S["strict_q"], 20), grid(S["strict_a"], 20)], T_WARM[::2]), fold)
    res["learned"] = evaluate_learned(W, np.column_stack([logit(S["strict_q"]), logit(S["strict_a"]), cos]), fold)
    t_today = res["today"][CAP]["insample_pick"][0]
    hard = same & (cos < t_today)
    aurocs = {name: {"paraphrase_vs_lookalike": auc(same[same | look], s[same | look]),
                     "missed_vs_lookalike": auc(same[hard | look], s[hard | look])} for name, s in S.items()}
    flat = [{"pipeline": key, "cap": c, **{m: v for m, v in d.items() if m != "cv_picks"}}
            for key, by_cap in res.items() for c, d in by_cap.items()]
    pd.DataFrame(flat).to_csv(OUT / "warm_results.csv", index=False)

    # ---- B1: separation and hit rate per prompt
    order = ["strict_q", "plain_q", "fewshot_q", "strict_a", "combined", "min"]
    y = np.arange(len(order))[::-1]
    fig, (a1, a2) = fig_ax("B1. Does the judge prompt matter, beyond the threshold?", size=(15, 5.4),
                           ncols=2, sharey=True)
    v = [aurocs[o]["missed_vs_lookalike"] for o in order]
    values(a1, a1.barh(y, v, color=[PCOLOR[o] for o in order]), v, "{:.2f}")
    a1.set_yticks(y, [LABEL[o] for o in order])
    a1.set_xlim(0.5, 1.0)
    a1.set_title("Separation (AUROC): paraphrases today's cache misses\nvs look-alikes. 0.5 = coin flip, 1 = perfect",
                 loc="left", fontsize=11, color=DARK)
    w = 0.38
    v1 = [100 * res[o][0.01]["cv_correct"] for o in order]
    v5 = [100 * res[o][CAP]["cv_correct"] for o in order]
    values(a2, a2.barh(y + w / 2, v1, w, color=LBLUE, label="wrong answers capped at 1%"), v1)
    values(a2, a2.barh(y - w / 2, v5, w, color=BLUE, label="wrong answers capped at 5%"), v5)
    a2.axvline(best, ls="--", color=DARK, lw=1.5)
    a2.set_xlim(0, 105)
    a2.set_title(f"Queries answered correctly (%), thresholds cross-validated.\nDashed: best possible ({best:.0f}%)",
                 loc="left", fontsize=11, color=DARK)
    a2.legend(loc="lower right", frameon=False)
    save(fig, "B1_prompts", (
        "Warm cache (every other phrasing cached), cosine >= 0.6, slots, then the judge. Each row is a different "
        "judge prompt; the threshold on P(Yes) is chosen separately for each, on 4/5 of the look-alike families, "
        "and scored on the held-out 1/5. Left: how well the score ranks paraphrases that today's cache misses "
        "above look-alikes (threshold-free). Right: queries answered correctly at a 1% and 5% wrong-answer cap. "
        "If the prompts tie on the left, prompt engineering will not help; the threshold already does the work."))

    # ---- B2: where the scores fall
    fig, axes = plt.subplots(len(order), 1, figsize=(10, 1.8 * len(order) + 1.2), layout="constrained", sharex=True)
    fig.suptitle("B2. Where the judge's P(Yes) falls, per prompt", x=0.01, ha="left", fontweight="bold", fontsize=14)
    bins = np.linspace(-12, 0, 49)
    for ax, o in zip(axes, order):
        s = np.log10(np.clip(S[o], 1e-12, 1))
        ax.hist(s[same], bins, histtype="step", lw=2, color=BLUE, density=True, label="true paraphrase")
        if look.any():
            ax.hist(s[look], bins, histtype="step", lw=2, color=RED, density=True, label="look-alike (different answer)")
        pk = res[o][CAP]["insample_pick"]
        if pk:
            ax.axvline(np.log10(max(pk[1], 1e-12)), ls="--", color=DARK, lw=1.5)
        ax.set_title(LABEL[o], loc="left", fontsize=11, color=DARK)
        ax.set_yticks([])
    axes[0].legend(frameon=False, loc="upper left", fontsize=10)
    axes[-1].set_xlabel("judge P(Yes), log10 scale (-8 means 0.00000001); dashed = threshold chosen at a 5% cap")
    save(fig, "B2_prompt_scores", (
        "Distribution of the judge score for true paraphrases (blue) and look-alikes (red), on the pairs the judge "
        "decides in the warm cache. A good prompt puts blue to the right and red to the left with little overlap. "
        "If the dashed threshold sits far to the left (around -8), the prompt is so strict that true paraphrases "
        "get near-zero P(Yes) and the cache works in a noisy tail; a softer prompt may separate them better."))

    # ---- C1: do the question and answer checks make different mistakes?
    thr = {name: float(np.quantile(s[same], 0.10)) for name, s in S.items()}      # each keeps 90% of paraphrases
    acc = {name: s >= thr[name] for name, s in S.items()}
    aq, aa = acc["strict_q"], acc["strict_a"]
    cats = ["question check only", "answer check only", "both checks"]
    let_through = {cats[0]: int((aq & ~aa & look).sum()), cats[1]: int((~aq & aa & look).sum()),
                   cats[2]: int((aq & aa & look).sum())}
    blocked = {cats[0]: int((~aq & aa & same).sum()), cats[1]: int((aq & ~aa & same).sum()),
               cats[2]: int((~aq & ~aa & same).sum())}
    rank_corr = lambda x, z: float(np.corrcoef(pd.Series(x).rank(), pd.Series(z).rank())[0, 1]) if len(x) > 2 else float("nan")
    corr = {"lookalikes": rank_corr(S["strict_q"][look], S["strict_a"][look]),
            "paraphrases": rank_corr(S["strict_q"][same], S["strict_a"][same])}
    fig, axes = fig_ax("C1. Do the question check and the answer check make different mistakes?",
                       size=(14, 4.4), ncols=2)
    for ax, (title, d, tot) in zip(axes, [("Look-alikes let through by ...", let_through, int(look.sum())),
                                          ("True paraphrases blocked by ...", blocked, int(same.sum()))]):
        vals = [100 * d[c] / max(tot, 1) for c in cats][::-1]
        values(ax, ax.barh(cats[::-1], vals, color=[BLUE, ORANGE, DARK][::-1]), vals, "{:.1f}%")
        ax.set_title(f"{title}\n(% of {tot} pairs)", loc="left", fontsize=11, color=DARK)
        ax.set_xlabel("share of pairs (%)")
    save(fig, "C1_overlap", (
        "Each check gets the threshold that accepts 90% of true paraphrases, so they are compared at equal "
        "recall. Left: look-alikes that only one check lets through can be caught by requiring both; look-alikes "
        "that both let through cannot. Right: the cost side, paraphrases that requiring both would block. "
        f"Rank correlation of the two scores: {corr['lookalikes']:.2f} on look-alikes, {corr['paraphrases']:.2f} "
        "on paraphrases. A large 'both checks' bar on the left means the errors are shared and AND-ing cannot help."))

    # ---- C2: combining the checks, from loose to tight caps
    pipes = [("today", "cosine + slots (today)", DARK, "--"), ("strict_q", "judge: question", BLUE, "-"),
             ("strict_a", "judge: answer", ORANGE, "-"), ("min", "both, one threshold on the lower score (current)", GREY, "-"),
             ("2d", "both, a separate threshold for each", NAVY, "-"), ("learned", "both, learned combination", GREEN, "-"),
             ("combined", "question + answer in one prompt", LORANGE, "-")]
    fig, ax = fig_ax("C2. Combining the question and answer checks, from loose to tight caps",
                     "Warm cache, cosine >= 0.6 + slots + checker; thresholds cross-validated by look-alike family")
    x = np.arange(len(CAPS))
    for key, lab, col, ls in pipes:
        ax.plot(x, [100 * res[key][c]["cv_correct"] for c in CAPS], ls, marker="o", color=col, lw=2.5, ms=8, label=lab)
    ax.axhline(best, ls="--", color=GREY, lw=1.5)
    ax.text(0, best + 1.5, f"best possible {best:.0f}%", fontsize=11, color=DARK)
    ax.set_xticks(x, [f"{100 * c:g}%" for c in CAPS])
    ax.set_xlabel("cap on wrong answers (% of all queries)")
    ax.set_ylabel("queries answered correctly (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    save(fig, "C2_combinations", (
        "Queries answered correctly when wrong answers may not exceed the cap on the x-axis. At a loose cap (5%) "
        "the question check alone is close to the best possible, so a second check has little room to help; "
        "its value, if any, shows at tight caps. 'One threshold on the lower score' is what diagnostic.py does; "
        "a separate threshold per check, or a learned combination, removes the problem that the two scores are "
        "calibrated differently."))

    # ---- C3: corrupted cached answers
    alt = alt_question(D)
    tI, tJ = I[same], W["J"][same]
    bad = [D.answer[alt[D.own[j]]] for j in tJ]
    a_bad = D.bank.get("strict_a", [(D.text[i], b) for i, b in zip(tI, bad)])
    c_bad = D.bank.get("combined", [(D.text[i], (D.text[j], b)) for i, j, b in zip(tI, tJ, bad)])
    q_clean = S["strict_q"][same]
    corrupted = {"strict_q": q_clean, "strict_a": a_bad, "min": np.minimum(q_clean, a_bad), "combined": c_bad}
    order3 = ["strict_q", "strict_a", "min", "combined"]
    clean_acc = [100 * (S[o][same] >= thr[o]).mean() for o in order3]
    bad_acc = [100 * (corrupted[o] >= thr[o]).mean() for o in order3]
    fig, ax = fig_ax("C3. Does a check notice when the stored answer is wrong?",
                     "True paraphrase pairs; the stored answer is swapped for another question's answer "
                     "(a look-alike's if one exists)")
    x = np.arange(len(order3))
    values(ax, ax.bar(x - w / 2, clean_acc, w, color=BLUE, label="correct stored answer: served"), clean_acc)
    values(ax, ax.bar(x + w / 2, bad_acc, w, color=RED, label="wrong stored answer: served"), bad_acc)
    ax.set_xticks(x, [LABEL[o].replace(" (current)", "\n(current)").replace(", one", ",\none") for o in order3], fontsize=10)
    ax.set_ylabel("pairs served (%)")
    ax.set_ylim(0, 110)
    ax.legend(loc="upper right", frameon=False)
    save(fig, "C3_corrupted_answers", (
        "This benchmark always stores the correct answer for the cached question, so the answer check can only "
        "repeat what the question check already knows. In production the stored answer comes from RAG and can "
        "be wrong. Here each true paraphrase pair keeps its question but gets another question's answer. Each "
        "check uses the threshold that serves 90% of correct pairs (blue). Red is how often it still serves the "
        "wrong answer: the question check cannot see the answer, so its red bar equals its blue bar."))

    # ---- C4: do the cached answers state the detail that tells look-alikes apart?
    if look.any():
        cat = []
        for i, j in zip(I[look], W["J"][look]):
            a, b = D.sc.slots(D.text[i]), D.sc.slots(D.text[j])
            diff = {t for t in set(a) | set(b) if a.get(t, set()) != b.get(t, set())}
            ans = set(D.sc.slots(D.answer[D.own[j]]))
            cat.append("slot lexicon sees\nno difference" if not diff else
                       "cached answer\nstates that detail" if diff & ans else "cached answer\nleaves it out")
        cat = np.array(cat)
        names = ["cached answer\nstates that detail", "cached answer\nleaves it out", "slot lexicon sees\nno difference"]
        share = [100 * (cat == c).mean() for c in names]
        q_acc = [100 * aq[look][cat == c].mean() if (cat == c).any() else 0 for c in names]
        a_acc = [100 * aa[look][cat == c].mean() if (cat == c).any() else 0 for c in names]
        fig, (a1, a2) = fig_ax("C4. Do the cached answers even mention what makes look-alikes different?",
                               size=(15, 4.8), ncols=2)
        x = np.arange(len(names))
        values(a1, a1.bar(x, share, color=GREY), share)
        a1.set_xticks(x, names, fontsize=10)
        a1.set_title(f"Look-alike pairs the judge decides (n={int(look.sum())}), by whether the\nstored answer names "
                     "the differing detail (period, basis, company, ...)", loc="left", fontsize=11, color=DARK)
        a1.set_ylabel("share of look-alike pairs (%)")
        values(a2, a2.bar(x - w / 2, q_acc, w, color=BLUE, label="question check"), q_acc)
        values(a2, a2.bar(x + w / 2, a_acc, w, color=ORANGE, label="answer check"), a_acc)
        a2.set_xticks(x, names, fontsize=10)
        a2.set_title("Look-alikes let through (%), each check at 90% recall", loc="left", fontsize=11, color=DARK)
        a2.legend(frameon=False)
        save(fig, "C4_answer_detail", (
            "For each look-alike pair, the slot extractor finds the details that differ between the two questions "
            "and checks whether the stored answer names a value of that kind. If most answers leave it out (e.g. "
            "'$350/t' with no month or basis), the answer check has nothing to catch the look-alike with, and its "
            "orange bar stays high in the middle group."))

    # ---- A2: how much the warm cache gains from caching every paraphrase
    picks = res["min"][CAP]["cv_picks"]
    op_t, op_v = float(np.median([p[0] for p in picks])), float(np.median([p[1] for p in picks]))
    rng, dens = np.random.default_rng(0), []
    for m in [1, 2, 3, None]:
        for d in range(1 if m is None else 3):
            Wm, Sm = (W, S) if m is None else (None, None)
            if m is not None:
                Wm = warm(D, k, m, rng)
                Sm = warm_scores(D, Wm, ["strict_q", "strict_a"])
            _, Rt, Wt = options(Wm)
            o = pick(Rt, Wt, np.ones(n, bool), CAP)
            allowed = (Wm["St"] >= op_t) & Wm["ok"] & (mat(Wm, Sm["min"]) >= op_v)
            has = allowed.any(1)
            right = has & Wm["sib"][np.arange(n), allowed.argmax(1)]
            dens.append({"m": "all" if m is None else str(m), "draw": d,
                         "best": 100 * (Wm["sib"] & (Wm["St"] >= LOW) & Wm["ok"]).any(1).mean(),
                         "today": 100 * (Rt[o].mean() if o is not None else 0), "judge": 100 * right.mean(),
                         "judge_wrong": 100 * (has & ~right).mean()})
    dd = pd.DataFrame(dens)
    dd.to_csv(OUT / "density.csv", index=False)
    g = dd.groupby("m", sort=False)
    fig, ax = fig_ax("A2. How much of the warm-cache result comes from caching every paraphrase",
                     f"Warm cache with only N phrasings of each question cached (3 random draws). "
                     f"Judge thresholds fixed (cutoff {op_t:.2f}, P(Yes) >= {op_v:.1e})")
    xs = np.arange(4)
    for col, lab, c in [("best", "best possible", GREY), ("judge", "cosine + slots + judge", BLUE),
                        ("today", "cosine + slots (today), best cutoff at 5% cap", RED)]:
        mean, lo, hi = g[col].mean().to_numpy(), g[col].min().to_numpy(), g[col].max().to_numpy()
        ax.errorbar(xs, mean, yerr=[mean - lo, hi - mean], fmt="-o", color=c, lw=2.5, ms=8, capsize=4, label=lab)
        for x_, y_ in zip(xs, mean):
            ax.annotate(f"{y_:.0f}%", (x_, y_), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=11)
    ax.set_xticks(xs, ["1", "2", "3", "all others\n(figs 1-4)"])
    ax.set_xlabel("phrasings cached per question")
    ax.set_ylabel("queries answered correctly (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="lower right", frameon=False)
    save(fig, "A2_density", (
        "Figures 1-4 cache every other phrasing of a question, so a query can match its closest paraphrase. "
        "A live cache usually holds one phrasing per question (the first one that missed). This shows how the "
        "best possible result and the judge's result drop as fewer phrasings are cached. The gap between "
        "'all others' and '1' is optimism that comes from the warm-cache setup, not from the method."))

    summary["warm"] = {"best_possible": best, "results": flat, "auroc": aurocs, "matched_thresholds": thr,
                       "lookalikes_let_through": let_through, "paraphrases_blocked": blocked, "rank_corr": corr,
                       "corrupted_served_pct": dict(zip(order3, bad_acc)), "judge_op": [op_t, op_v]}
    D.bank.flush()


# ---------------------------------------------------------------------------- part: stream (A1, A3, A4, A6)
def part_stream(D, streams, k, summary):
    print("\n== stream replays ==", flush=True)
    D.prefetch_streams(streams.values(), k)
    runs = {}
    for t in T_STREAM:
        runs[("today", t, None)] = replay(D, streams, t, rule_slots(D), k)
        for tau in TAU_STREAM:
            runs[("judge", t, tau)] = replay(D, streams, t, rule_judge(D, tau), k)
    for t in (0.5, 0.6, 0.7, 0.8, T_TODAY):
        runs[("oracle", t, None)] = replay(D, streams, t, rule_oracle(D), k)
    pd.DataFrame([{"pipeline": a, "cutoff": t, "p_yes": tau, "right": df.right.mean(), "wrong": df.wrong.mean()}
                  for (a, t, tau), df in runs.items()]).to_csv(OUT / "stream_grid.csv", index=False)
    n_seeds = len(streams)
    summary["bench_queries"] = float(np.mean([len(s) for s in streams.values()]))

    # ---- A4: honest thresholds (picked on 4/5 of look-alike families, scored on the rest)
    fold = fam_folds(runs[("today", T_TODAY, None)].family.to_numpy())
    ev = {}
    for kind in ("today", "judge"):
        keys = [key for key in runs if key[0] == kind]
        ev[kind] = evaluate(keys, np.array([runs[key].right.to_numpy() for key in keys]),
                            np.array([runs[key].wrong.to_numpy() for key in keys]), fold, caps=[0.01, CAP])
    picks = ev["judge"][CAP]["cv_picks"]
    op = (float(np.median([p[1] for p in picks])), float(np.median([p[2] for p in picks]))) if picks else (LOW, 1e-8)
    summary["stream_op"] = op
    print(f"judge operating point (median of cross-validated picks): cutoff {op[0]:.2f}, P(Yes) >= {op[1]:.1e}")
    groups = [("today", CAP), ("judge", CAP), ("today", 0.01), ("judge", 0.01)]
    glabels = ["Today: cutoff only\ncap 5%", "Judge: cutoff + P(Yes)\ncap 5%",
               "Today: cutoff only\ncap 1%", "Judge: cutoff + P(Yes)\ncap 1%"]
    fig, (a1, a2) = fig_ax("A4. Stream results with thresholds picked in-sample vs cross-validated",
                           size=(15, 5), ncols=2)
    x, w = np.arange(len(groups)), 0.38
    for ax, metric, cin, ccv, ttl in [(a1, "correct", LBLUE, BLUE, "Right answers served (% of all queries)"),
                                      (a2, "wrong", LORANGE, RED, "Wrong answers served (% of all queries)")]:
        vin = [100 * ev[kd][c][f"insample_{metric}"] for kd, c in groups]
        vcv = [100 * ev[kd][c][f"cv_{metric}"] for kd, c in groups]
        values(ax, ax.bar(x - w / 2, vin, w, color=cin, label="picked on the same queries (optimistic)"), vin, "{:.1f}%")
        values(ax, ax.bar(x + w / 2, vcv, w, color=ccv, label="picked on other question families (honest)"), vcv, "{:.1f}%")
        ax.set_xticks(x, glabels, fontsize=10)
        ax.set_title(ttl, loc="left", fontsize=11, color=DARK)
        ax.legend(loc="upper left", frameon=False, fontsize=10)
    save(fig, "A4_honest_thresholds", (
        f"Benchmark streams ({n_seeds} seeds). For each pipeline the cutoff (and for the judge the P(Yes) "
        "threshold) is chosen as the best setting whose wrong answers stay under the cap. Light bars choose and "
        "score on the same queries; dark bars choose on 4/5 of the look-alike families and score on the held-out "
        "1/5. The difference is how much the reported numbers flatter the method. Families still share one "
        "stream, so the split is not perfectly independent."))

    # ---- A1: best possible in the stream vs the warm cache
    W = warm(D, k)
    ts = [0.5, 0.6, 0.7, 0.8, T_TODAY]
    warm_best = [100 * (W["sib"] & (W["St"] >= t) & W["ok"]).any(1).mean() for t in ts]
    stream_best = [100 * runs[("oracle", t, None)].right.mean() for t in ts]
    naive = 100 * np.mean([(len(s) - len(set(D.own[s]))) / len(s) for s in streams.values()])
    today = 100 * runs[("today", T_TODAY, None)].right.mean()
    op_run = replay(D, streams, op[0], rule_judge(D, op[1]), k)
    judge = 100 * op_run.right.mean()
    fig, ax = fig_ax("A1. Best possible hit rate: warm cache vs live stream",
                     f"Best possible = a perfect checker serves a cached paraphrase whenever one is in the top-{k},\n"
                     f"passes slots and is above the cutoff. Stream: benchmark replay, mean of {n_seeds} seeds.")
    ax.plot(ts, warm_best, "--o", color=GREY, lw=2.5, ms=8, label="best possible, warm cache (fig 2)")
    ax.plot(ts, stream_best, "-o", color=BLUE, lw=2.5, ms=8, label="best possible, live stream")
    for xs_, ys_ in ((ts, warm_best), (ts, stream_best)):
        for x_, y_ in zip(xs_, ys_):
            ax.annotate(f"{y_:.0f}%", (x_, y_), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=11)
    ax.axhline(naive, ls=":", color=DARK, lw=2)
    ax.text(0.505, naive + 1.5, f"stream, if every repeat were answered ({naive:.0f}%)", fontsize=11, color=DARK)
    ax.plot([T_TODAY], [today], "X", color=RED, ms=14, label=f"today in the stream ({today:.0f}%)")
    ax.plot([op[0]], [judge], "*", color=NAVY, ms=18, label=f"judge in the stream ({judge:.0f}%)")
    ax.set_xlabel("cosine cutoff (candidates below it are never considered)")
    ax.set_ylabel("queries answered correctly (% of all queries)")
    ax.set_ylim(0, 108)
    ax.legend(loc="lower left", frameon=False, fontsize=10)
    save(fig, "A1_stream_ceiling", (
        "The 93% in figures 2-4 is the best possible in the warm cache, where every other phrasing is cached and "
        "every query has its answer available. In a stream the first query of each question can never hit (the "
        "dotted line), and a later query can only match the phrasings that were stored before it, usually one. "
        "The blue line is the true stream ceiling at each cutoff; compare the stream results (cross, star) with "
        "it, not with 93%."))

    # ---- A3: where the wrong answers come from
    pipes = [("Today\n(cutoff 0.87)", ("today", T_TODAY, None)), ("Lower cutoff,\nno judge", ("today", LOW, None))]
    pipes += [(f"Judge:\n{nm}", ("judge", LOW, tau)) for nm, tau in NAMED.items()]
    dec = pd.DataFrame([{"pipeline": nm.replace("\n", " "), **decompose(runs[key])} for nm, key in pipes])
    dec.to_csv(OUT / "stream_decomposition.csv", index=False)
    print(dec.round(3).to_string(index=False))
    names = [p[0] for p in pipes]
    x = np.arange(len(names))
    fig, (a1, a2) = fig_ax("A3. Where wrong answers come from in a live stream", size=(16, 5.4), ncols=2,
                           gridspec_kw={"width_ratios": [3, 2]})
    r1, w1 = 100 * dec.right_if_cached.to_numpy(), 100 * dec.wrong_if_cached.to_numpy()
    values(a1, a1.bar(x - w / 2, r1, w, color=BLUE, label="right answer served"), r1)
    values(a1, a1.bar(x + w / 2, w1, w, color=RED, label="wrong answer served"), w1, "{:.1f}%")
    a1.set_xticks(x, names, fontsize=10)
    a1.set_ylim(0, 110)
    a1.set_title(f"Queries whose answer IS already cached ({100 * dec.reachable.mean():.0f}% of the stream)",
                 loc="left", fontsize=11, color=DARK)
    a1.legend(loc="upper left", frameon=False)
    u1, u2 = 100 * dec.wrong_if_not_cached.to_numpy(), 100 * dec.wrong_if_not_cached_lookalike.to_numpy()
    values(a2, a2.bar(x - w / 2, u1, w, color=RED, label="all of them"), u1, "{:.1f}%")
    values(a2, a2.bar(x + w / 2, np.nan_to_num(u2), w, color=LORANGE, label="only when a look-alike is cached"),
           np.nan_to_num(u2), "{:.1f}%")
    a2.set_xticks(x, names, fontsize=9)
    a2.set_title("Queries whose answer is NOT cached yet: every hit is wrong", loc="left", fontsize=11, color=DARK)
    a2.legend(loc="upper right", frameon=False)
    save(fig, "A3_wrong_answer_sources", (
        "Stream queries split by whether their answer was already in the cache when they arrived. Left: how "
        "often the cache then serves the right or a wrong answer. Right: queries with no correct entry, where "
        "any hit is a wrong answer; the orange bars are the riskiest case, a look-alike question already cached. "
        "The warm cache (figs 1-4) has almost none of the right-hand case, so it under-tests safety."))

    # ---- A6: write policy
    store = {"store on miss only\n(current rule)": None, "also store hits with\nP(Yes) >= 0.5": 0.5,
             "also store hits with\nP(Yes) >= 0.99": 0.99}
    wp = []
    for nm, xs_ in store.items():
        st = None if xs_ is None else (lambda i, j, aq, xs_=xs_: min(D.q(i, j), D.a(i, aq)) >= xs_)
        df = replay(D, streams, op[0], rule_judge(D, op[1]), k, st)
        wp.append({"policy": nm, "right": 100 * df.right.mean(), "wrong": 100 * df.wrong.mean()})
    wp = pd.DataFrame(wp)
    wp.to_csv(OUT / "write_policy.csv", index=False)
    fig, ax = fig_ax("A6. Storing new phrasings after a confident hit",
                     f"Benchmark streams, judge at cutoff {op[0]:.2f}, P(Yes) >= {op[1]:.1e}. Mean of {n_seeds} seeds.")
    x = np.arange(len(wp))
    values(ax, ax.bar(x - w / 2, wp.right, w, color=BLUE, label="right answers served"), wp.right)
    values(ax, ax.bar(x + w / 2, wp.wrong, w, color=RED, label="wrong answers served"), wp.wrong, "{:.1f}%")
    ax.axhline(naive, ls=":", color=DARK, lw=2)
    ax.text(len(wp) - 0.5, naive + 1.5, f"every repeat answered ({naive:.0f}%)", ha="right", fontsize=11, color=DARK)
    ax.set_xticks(x, wp.policy, fontsize=10)
    ax.set_ylabel("share of all queries (%)")
    ax.set_ylim(0, 80)
    ax.legend(loc="upper left", frameon=False)
    save(fig, "A6_write_policy", (
        "Today a query is stored only when it misses, so the cache keeps one phrasing per question. Here a query "
        "that hits with a high judge score is also stored, pointing to the answer it was served. The cache then "
        "collects more phrasings over time (towards the warm-cache setup), but a confident wrong hit gets copied "
        "too. Compare the red bars before adopting this."))

    summary["stream"] = {"naive_ceiling": naive, "best_possible": dict(zip(map(str, ts), stream_best)),
                         "warm_best_possible": dict(zip(map(str, ts), warm_best)), "today": today, "judge_op": judge,
                         "thresholds": {kd: {str(c): {m: v for m, v in d.items()} for c, d in e.items()}
                                        for kd, e in ev.items()},
                         "decomposition": dec.to_dict("records"), "write_policy": wp.to_dict("records")}
    print(f"sanity vs fig 5 (seeds 0-2 there): today {today:.1f}% right; "
          f"lenient judge {100 * runs[('judge', LOW, 1e-8)].right.mean():.1f}% right, "
          f"{100 * runs[('judge', LOW, 1e-8)].wrong.mean():.1f}% wrong; lazy judge calls: {D.lazy}")
    D.bank.flush()


# ---------------------------------------------------------------------------- part: traffic (A5)
def part_traffic(D, k, summary):
    print("\n== synthetic traffic ==", flush=True)
    op = summary.get("stream_op", (LOW, 1e-8))
    rng = np.random.default_rng(0)
    streams = {(r, d): synthetic_stream(D, r, rng) for r in TRAFFIC for d in range(3)}
    D.prefetch_streams(streams.values(), k)
    rows = []
    for (r, d), s in streams.items():
        rows.append({"ratio": r, "draw": d, "pipeline": "every repeat answered",
                     "right": (len(s) - len(set(D.own[s]))) / len(s), "wrong": 0.0})
        for nm, t, rule in [("best possible", LOW, rule_oracle(D)), ("judge", op[0], rule_judge(D, op[1])),
                            ("today", T_TODAY, rule_slots(D))]:
            df = simulate(D, s, t, rule, k)
            rows.append({"ratio": r, "draw": d, "pipeline": nm, "right": df.right.mean(), "wrong": df.wrong.mean()})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "traffic.csv", index=False)
    m = T.groupby(["pipeline", "ratio"])[["right", "wrong"]].mean() * 100
    fig, ax = fig_ax("A5. How the stream results depend on how often questions repeat",
                     f"Synthetic streams: questions drawn with Zipf popularity, a random phrasing each time "
                     f"(3 draws).\nJudge at cutoff {op[0]:.2f}, P(Yes) >= {op[1]:.1e}.")
    for nm, c, ls in [("every repeat answered", DARK, ":"), ("best possible", GREY, "--"),
                      ("judge", BLUE, "-"), ("today", RED, "-")]:
        v = m.loc[nm, "right"]
        ax.plot(v.index, v.values, ls, marker="o", color=c, lw=2.5, ms=8, label=nm)
    for r in TRAFFIC:
        ax.annotate(f'{m.loc[("judge", r), "wrong"]:.1f}% wrong', (r, m.loc[("judge", r), "right"]),
                    textcoords="offset points", xytext=(0, -18), ha="center", fontsize=9, color=BLUE)
    n_q = len(np.unique(D.own[:D.n_table]))
    if "bench_queries" in summary:
        xb = summary["bench_queries"] / n_q
        ax.axvline(xb, color=GREY, lw=1)
        ax.text(xb, 3, " benchmark stream length", fontsize=10, color=DARK)
    ax.set_xscale("log", base=2)
    ax.set_xticks(TRAFFIC, [f"{r:g}x" for r in TRAFFIC])
    ax.set_xlabel(f"stream length / number of questions ({n_q})")
    ax.set_ylabel("right answers served (% of all queries)")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper left", frameon=False)
    save(fig, "A5_traffic", (
        "The 68% stream ceiling is not a property of the cache: it is set by how often questions repeat in the "
        "benchmark. Longer streams (more repeats per question) raise the ceiling and let the cache collect more "
        "phrasings. Read the gap between 'best possible' and 'judge' at each length; the judge's wrong-answer "
        "rate is printed under its points. Real traffic statistics should decide which x to report."))
    summary["traffic"] = T.groupby(["pipeline", "ratio"]).right.mean().reset_index().to_dict("records")
    D.bank.flush()


# ---------------------------------------------------------------------------- main
def write_readme(summary):
    caps = summary.get("captions", {})
    lines = ["# Follow-up experiments", "", "Generated by `python -m scripts.experiments`.", ""]
    if summary.get("validate"):
        lines += ["## Simulator check (real run_stream vs in-memory replay, one seed)", "",
                  pd.DataFrame(summary["validate"]).round(4).to_markdown(index=False), ""]
    for name in sorted(caps):
        lines += [f"## {name}", "", f"![{name}](figures/{name}.png)", "", caps[name], ""]
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--judge", default="Qwen/Qwen3-4B")
    ap.add_argument("--parts", default="validate,warm,stream,traffic")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--cache-dir", default=str(OUT / "judge_cache"))
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    parts = {p.strip() for p in args.parts.split(",") if p.strip()}
    FIG.mkdir(parents=True, exist_ok=True)
    summ_path = OUT / "summary.json"
    summary = json.loads(summ_path.read_text(encoding="utf-8")) if summ_path.exists() else {}

    cfg = load_config(args.config)
    k = cfg["prefilter"]["top_k"]
    seeds = [int(s) for s in args.seeds.split(",")]
    bench = load_bench(seeds) if parts & {"validate", "stream"} else {}
    D = Data(cfg, extra=[qt for _, rows in bench.values() for qt in rows])
    emb = Embedder(cfg["embedding"]["model_path"])
    D.embed(emb)
    streams = {s: [D.idx(q, t) for q, t in rows] for s, (_, rows) in bench.items()}
    print(f"{D.n_table} table phrasings, {len(D.text) - D.n_table} extra stream texts, top-k {k}", flush=True)

    if "validate" in parts:
        part_validate(D, cfg, emb, bench, streams, k, summary)
    del emb
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass

    if parts & {"warm", "stream", "traffic"}:
        D.bank = JudgeBank(args.judge, args.cache_dir, args.batch)
    if "warm" in parts:
        part_warm(D, k, summary)
    if "stream" in parts:
        part_stream(D, streams, k, summary)
    if "traffic" in parts:
        part_traffic(D, k, summary)

    summary["judge_model"] = args.judge
    summary["captions"] = {**summary.get("captions", {}), **CAPTIONS}
    summ_path.write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                         encoding="utf-8")
    write_readme(summary)
    print(f"\nwrote {OUT}/ (figures, README.md, summary.json, CSVs)")


if __name__ == "__main__":
    main()