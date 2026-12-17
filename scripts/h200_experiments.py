"""H200 suite: the cache experiments with latency, memory and telemetry, plus clear figures.

  python -u -m scripts.h200_experiments --config configs/default.yaml
  python -u -m scripts.h200_experiments --run-previous          # also re-run experiments.py + plot_clear.py, timed
  python -u -m scripts.h200_experiments --parts checks,cold      # any of: checks,sizes,warm,cold,phrasings,real

Writes results/h200_pipeline_suite/: figures/*.png, README.md (plain-language notes per figure), summary.json,
telemetry.jsonl (every event), gpu_samples.csv (GPU use every second), stages.csv and CSV tables.
"""
import argparse
import copy
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from safecache import judge as J
from safecache.config import load_config
from safecache.embed import Embedder
from scripts.experiments import (CAP, COMB_SYSTEM, COMB_USER, FEWSHOT, LOW, PLAIN_USER, T_TODAY, Data,
                                 alt_question, evaluate, fam_folds, grid, load_bench, mat, options, pick)
from scripts.plot_clear import (BLUE, DARK, GLOSSARY, GREEN, GREY, LBLUE, NAVY, ORANGE, RED, bar_labels,
                                legend_below, new, percent_axis, spread, wrap)

plt.rcParams.update({"font.size": 16, "axes.labelsize": 16, "xtick.labelsize": 15, "ytick.labelsize": 15,
                     "legend.fontsize": 15, "axes.spines.top": False, "axes.spines.right": False})
torch.backends.cuda.matmul.allow_tf32 = True
CUDA = torch.cuda.is_available()
OUT = Path("results/h200_pipeline_suite")   # was results/h200, which holds the committed 53-question baseline
FIG = OUT / "figures"
NOTES = []

# ---------------------------------------------------------------- prompts and checks
MIN_USER = "A: {a}\nB: {b}\nSame question? Answer Yes or No."
ASHORT_USER = ("Question: {a}\nSaved answer: {b}\nDoes the saved answer answer this exact question? "
               "Answer Yes or No.")
PROMPTS = {   # name: (system prompt or None, user template, what fills {b}: q = stored question, a = answer)
    "q_current": (J.SYSTEM, J.USER, "q"),
    "q_short": ("You compare two questions.", PLAIN_USER, "q"),
    "q_minimal": (None, MIN_USER, "q"),
    "q_fewshot": (J.SYSTEM, FEWSHOT + J.USER, "q"),
    "a_current": (J.ANS_SYSTEM, J.ANS_USER, "a"),
    "a_short": (None, ASHORT_USER, "a"),
    "qa_combined": (COMB_SYSTEM, COMB_USER, "qa"),
}
CHECKS = {    # name: (label, [(prompt, reading orders)]); a pair passes only if every part says yes
    "q_current_2": ("Compare questions: current prompt,\nboth orders (today's judge)", [("q_current", 2)]),
    "q_current_1": ("Compare questions: current prompt,\none order", [("q_current", 1)]),
    "q_short_2": ("Compare questions: short prompt,\nboth orders", [("q_short", 2)]),
    "q_short_1": ("Compare questions: short prompt,\none order", [("q_short", 1)]),
    "q_minimal_1": ("Compare questions: one-line prompt,\none order", [("q_minimal", 1)]),
    "q_fewshot_2": ("Compare questions: with 5 examples,\nboth orders", [("q_fewshot", 2)]),
    "a_current": ("Check the stored answer:\ncurrent prompt", [("a_current", 1)]),
    "a_short": ("Check the stored answer:\nshort prompt", [("a_short", 1)]),
    "qa_combined": ("Question + stored answer\nin one prompt", [("qa_combined", 1)]),
    "q_and_a": ("Both checks must agree\n(current, 3 model calls)", [("q_current", 2), ("a_current", 1)]),
    "q_and_a_fast": ("Both checks, short prompts\n(2 model calls)", [("q_short", 1), ("a_short", 1)]),
}
PROMPT_ABLATION = ["q_current_2", "q_current_1", "q_short_2", "q_short_1", "q_minimal_1", "q_fewshot_2"]
CHECK_COMPARISON = ["q_current_2", "a_current", "a_short", "qa_combined", "q_and_a", "q_and_a_fast"]
SWEEP = ["q_current_2", "a_current", "q_and_a", "q_and_a_fast"]
MAIN = "q_and_a"
SHORT = {"today": "Today's cache (no judge)", "q_current_2": "Judge: compare questions",
         "a_current": "Judge: check the answer", "q_and_a": "Judge: both checks",
         "q_and_a_fast": "Judge: both, short prompts"}
CCOLOR = {"today": DARK, "q_current_2": BLUE, "a_current": ORANGE, "q_and_a": NAVY, "q_and_a_fast": GREEN}
T_COLD = [0.60, 0.65, 0.70, 0.75, 0.80, 0.87]
TAU_COLD = [1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 0.1, 0.5, 0.9]


# ---------------------------------------------------------------- telemetry
def sync():
    if CUDA:
        torch.cuda.synchronize()


def stats(ms):
    a = np.asarray(ms, float)
    return {"ms_mean": float(a.mean()), "ms_p50": float(np.percentile(a, 50)), "ms_p95": float(np.percentile(a, 95))}


def time_it(fn, reps=30, warmup=3):
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(reps):
        sync()
        t = time.perf_counter()
        fn()
        sync()
        out.append(1000 * (time.perf_counter() - t))
    return stats(out)


class Telemetry:
    """Event log (telemetry.jsonl), per-stage time and peak GPU memory, and GPU samples every second."""

    def __init__(self, out):
        self.out, self.t0, self.stage_name, self.stages, self.samples = out, time.time(), "start", [], []
        self.f = open(out / "telemetry.jsonl", "a", encoding="utf-8")
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    def log(self, event, **kw):
        rec = {"t": round(time.time() - self.t0, 3), "stage": self.stage_name, "event": event, **kw}
        self.f.write(json.dumps(rec, default=str) + "\n")
        self.f.flush()

    def _sample(self):
        cmd = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"]
        while not self._stop.is_set():
            try:
                vals = subprocess.check_output(cmd, text=True, timeout=5).strip().splitlines()[0].split(",")
                num = []
                for v in vals:
                    try:
                        num.append(float(v))
                    except ValueError:
                        num.append(float("nan"))
                self.samples.append({"t": time.time() - self.t0, "stage": self.stage_name, "gpu_util_pct": num[0],
                                     "gpu_mem_used_gb": num[1] / 1024, "power_w": num[2]})
            except Exception:
                pass
            self._stop.wait(1.0)

    @contextmanager
    def stage(self, name):
        prev, self.stage_name = self.stage_name, name
        if CUDA:
            torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        self.log("stage_start")
        try:
            yield
        finally:
            sec = time.perf_counter() - t
            peak = torch.cuda.max_memory_allocated() / 1e9 if CUDA else 0.0
            smi = max([s["gpu_mem_used_gb"] for s in self.samples if s["stage"] == name] or [0.0])
            self.stages.append({"stage": name, "seconds": sec, "peak_gpu_gb": max(peak, smi)})
            self.log("stage_end", seconds=round(sec, 2), peak_torch_gb=round(peak, 2), peak_smi_gb=round(smi, 2))
            print(f"[{name}] {sec / 60:.1f} min, peak GPU memory {max(peak, smi):.1f} GB", flush=True)
            self.stage_name = prev

    def close(self):
        self._stop.set()
        self.thread.join(timeout=3)
        self.f.close()
        pd.DataFrame(self.samples).to_csv(self.out / "gpu_samples.csv", index=False)
        pd.DataFrame(self.stages).to_csv(self.out / "stages.csv", index=False)


def env_info():
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "torch": torch.__version__, "cuda": torch.version.cuda}
    for mod in ("transformers", "sentence_transformers", "faiss"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    if CUDA:
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_memory_gb=round(p.total_memory / 1e9, 1), bf16=torch.cuda.is_bf16_supported())
    try:
        info["driver"] = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                                  "--format=csv,noheader"], text=True).strip()
    except Exception:
        pass
    try:
        info["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except Exception:
        pass
    return info


# ---------------------------------------------------------------- judge
class Bank:
    """One judge model. P(Yes) for (query, second) in the given reading order, cached on disk."""

    def __init__(self, model, cache_dir, batch, tele):
        before = torch.cuda.memory_allocated() if CUDA else 0
        t = time.perf_counter()
        self.j = J.Judge(model, device="cuda" if CUDA else "cpu", dtype="bf16")
        self.load_s = time.perf_counter() - t
        self.weights_gb = ((torch.cuda.memory_allocated() if CUDA else 0) - before) / 1e9
        self.model, self.batch, self.tele, self.mem = model, batch, tele, {}
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.throughput = []
        tele.log("judge_loaded", model=model, seconds=round(self.load_s, 1), weights_gb=round(self.weights_gb, 2))
        print(f"judge {model}: loaded in {self.load_s:.0f} s, {self.weights_gb:.1f} GB", flush=True)

    def build(self, name):
        system, user, _ = PROMPTS[name]
        tok = self.j.tok

        def f(a, b):
            b, c = b if isinstance(b, (tuple, list)) else (b, None)
            msgs = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": user.format(a=a, b=b, c=c)}]
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return f

    def _file(self, name):
        system, user, _ = PROMPTS[name]
        h = hashlib.sha256(f"{system}|{user}".encode()).hexdigest()[:10]
        return self.dir / f'{self.model.replace("/", "_")}_{name}_{h}.json'

    def raw(self, name, pairs):
        if name not in self.mem:
            f = self._file(name)
            self.mem[name] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        cache = self.mem[name]
        keys = [json.dumps([a, b], ensure_ascii=False) for a, b in pairs]
        todo = [k for k in dict.fromkeys(keys) if k not in cache]
        if todo:
            self.j.prompt = self.build(name)
            t = time.perf_counter()
            for s in range(0, len(todo), 4096):
                chunk = todo[s:s + 4096]
                cache.update(zip(chunk, self.j.score([tuple(json.loads(k)) for k in chunk], batch_size=self.batch)))
            sec = time.perf_counter() - t
            if len(todo) > 8:
                rate = len(todo) / sec
                self.throughput.append({"prompt": name, "pairs": len(todo), "seconds": sec, "pairs_per_s": rate})
                self.tele.log("judge_scored", model=self.model, prompt=name, pairs=len(todo),
                              seconds=round(sec, 2), pairs_per_s=round(rate, 1))
                print(f"  {self.model} [{name}]: {len(todo)} pairs, {rate:.0f} pairs/s", flush=True)
                self._file(name).write_text(json.dumps(cache), encoding="utf-8")
        return np.array([cache[k] for k in keys], float)

    def flush(self):
        for name, cache in self.mem.items():
            self._file(name).write_text(json.dumps(cache), encoding="utf-8")

    def time_prompt(self, name, pairs, warmup=10):
        """One request at a time, as on the request path."""
        f = self.build(name)
        self.j.prompt = f
        tokens = [len(self.j.tok(f(a, b), add_special_tokens=False).input_ids) for a, b in pairs]
        for a, b in pairs[:warmup]:
            self.j.score([(a, b)], batch_size=1)
        ms = []
        for a, b in pairs:
            sync()
            t = time.perf_counter()
            self.j.score([(a, b)], batch_size=1)
            ms.append(1000 * (time.perf_counter() - t))
        out = {**stats(ms), "tokens_mean": float(np.mean(tokens))}
        self.tele.log("judge_latency", model=self.model, prompt=name, **out)
        return out


def second(D, name, j, aq=None):
    kind = PROMPTS[name][2]
    aq = D.own[j] if aq is None else aq
    return D.text[j] if kind == "q" else D.answer[aq] if kind == "a" else (D.text[j], D.answer[aq])


def check_scores(bank, D, check, pairs, aq=None):
    """pairs: [(query index, stored index)]; aq: optional owners of the stored answer (to plant wrong ones)."""
    out = None
    for name, orders in CHECKS[check][1]:
        b = [second(D, name, j, None if aq is None else aq[n]) for n, (_, j) in enumerate(pairs)]
        s = bank.raw(name, [(D.text[i], x) for (i, _), x in zip(pairs, b)])
        if orders == 2:
            s = (s + bank.raw(name, [(D.text[j], D.text[i]) for i, j in pairs])) / 2
        out = s if out is None else np.minimum(out, s)
    return out


def check_ms(lat, check, key="ms_mean"):
    return sum(orders * lat["prompts"][p][key] for p, orders in CHECKS[check][1])


def check_tokens(lat, check):
    return sum(orders * lat["prompts"][p]["tokens_mean"] for p, orders in CHECKS[check][1])


class ScoreTable:
    def __init__(self, bank, D, check):
        self.bank, self.D, self.check, self.s, self.lazy = bank, D, check, {}, 0

    def prefetch(self, pairs):
        todo = [p for p in dict.fromkeys(pairs) if p not in self.s]
        if todo:
            self.s.update(zip(todo, check_scores(self.bank, self.D, self.check, todo)))

    def get(self, i, j):
        if (i, j) not in self.s:
            self.lazy += 1
            self.prefetch([(i, j)])
        return self.s[(i, j)]


# ---------------------------------------------------------------- warm cache
def warm_ranked(D, k, m, rank=None):
    """Every table phrasing is a query. Stored: all other phrasings (m='all') or the m best-ranked per question."""
    n = D.n_table
    own, fam = D.own[:n], D.fam[:n]
    same, eye = own[:, None] == own[None, :], np.eye(n, dtype=bool)
    if m == "all":
        cached = ~eye
    else:
        radj = rank[None, :] - (rank[:, None] < rank[None, :])
        cached = np.where(same, radj < m, rank[None, :] < m) & ~eye
    S = np.where(cached, D.S[:n, :n], -np.inf)
    top = np.argsort(-S, 1)[:, :k]
    St = np.take_along_axis(S, top, 1)
    sib = own[top] == own[:, None]
    ok = np.array([[D.slot_ok(i, int(j)) for j in top[i]] for i in range(n)])
    I, R = np.where((St >= LOW) & ok)
    return dict(n=n, top=top, St=St, sib=sib, ok=ok, la=(fam[top] == fam[:, None]) & ~sib, I=I, R=R, J=top[I, R])


def ranks(D, how, rng):
    n, own = D.n_table, D.own[:D.n_table]
    rank = np.zeros(n, int)
    for q in np.unique(own):
        ix = np.where(own == q)[0]
        if how == "random":
            rank[ix] = rng.permutation(len(ix))
        else:                                              # most typical = closest on average to the others
            sub = D.S[np.ix_(ix, ix)]
            typ = (sub.sum(1) - np.diag(sub)) / max(len(ix) - 1, 1)
            rank[ix] = np.argsort(np.argsort(-typ))
    return rank


def outcome(W, allowed):
    has = allowed.any(1)
    right = has & W["sib"][np.arange(W["n"]), allowed.argmax(1)]
    return right, has & ~right


WARM = {}


def warm_check(bank, D, W, fold, check):
    if check not in WARM:
        pairs = list(zip(W["I"].tolist(), W["J"].tolist()))
        s = check_scores(bank, D, check, pairs)
        labels, R, Wr = options(W, [mat(W, s)], [grid(s)])
        WARM[check] = dict(s=s, ev=evaluate(labels, R, Wr, fold, caps=[0.01, 0.05]),
                           points=list(zip(100 * Wr.mean(1), 100 * R.mean(1))))
    return WARM[check]


def op_from(ev):
    """Cutoff and judge threshold chosen on other questions: 1% limit on wrong answers, else 5%."""
    for cap in (0.01, 0.05):
        picks = ev[cap]["cv_picks"]
        if picks:
            v = [p[1] for p in picks if p[1] is not None]
            return cap, float(np.median([p[0] for p in picks])), (float(np.median(v)) if v else None)
    return 0.05, LOW, 1e-8


def frontier(points):
    out, best = [], -1.0
    for w, r in sorted(points):
        if r > best:
            out.append((float(w), float(r)))
            best = r
    return out


def best_at(points, cap):
    ok = [r for w, r in points if w <= cap + 1e-9]
    return max(ok) if ok else None


# ---------------------------------------------------------------- cold cache (live stream)
def simulate(D, stream, t, accept, k):
    """Live stream that starts empty; answers are stored on a miss. accept(i, j) -> (ok, judge was called)."""
    ent, stored, fam_q, rows = [], set(), defaultdict(set), []
    for pos, i in enumerate(stream):
        q = D.own[i]
        f = D.fam_of[q]
        reachable, look = q in stored, bool(fam_q[f] - {q})
        served, judged = None, 0
        if ent:
            sims = D.S[i, ent]
            for r in np.argsort(-sims)[:k]:
                if sims[r] < t:
                    break
                ok, jd = accept(i, ent[r])
                judged += jd
                if ok:
                    served = ent[r]
                    break
        if served is None:
            ent.append(i)
            stored.add(q)
            fam_q[f].add(q)
            rows.append((pos, q, f, reachable, look, False, False, judged))
        else:
            right = bool(D.own[served] == q)
            rows.append((pos, q, f, reachable, look, right, not right, judged))
    return pd.DataFrame(rows, columns=["pos", "qid", "family", "reachable", "lookalike_cached", "right", "wrong",
                                       "judge_calls"])


def replay(D, streams, t, accept, k):
    return pd.concat([simulate(D, s, t, accept, k).assign(seed=seed) for seed, s in streams.items()],
                     ignore_index=True)


def acc_slots(D):
    return lambda i, j: (D.slot_ok(i, j), 0)


def acc_oracle(D):
    return lambda i, j: (bool(D.own[j] == D.own[i]) and D.slot_ok(i, j), 0)


def acc_check(D, table, tau):
    def f(i, j):
        if not D.slot_ok(i, j):
            return False, 0
        return table.get(i, j) >= tau, 1
    return f


def stream_pairs(D, streams, k):
    pairs = set()
    for s in streams:
        seen = []
        for i in s:
            if seen:
                arr = np.array(seen)
                for j in arr[np.argsort(-D.S[i, arr])[:k + 5]]:
                    j = int(j)
                    if D.S[i, j] >= LOW and D.slot_ok(i, j):
                        pairs.add((i, j))
            if i not in seen:
                seen.append(i)
    return list(pairs)


# ---------------------------------------------------------------- figure helpers
def save(fig, name, title, what, read, means):
    fig.savefig(FIG / f"{name}.png", dpi=150)
    plt.close(fig)
    NOTES.append(dict(file=f"figures/{name}.png", title=title, what=what, read=read, means=means))
    print("figure:", name, flush=True)


def ledger(name, title, rows, panels, what, read, means):
    """Rows of horizontal bars shared across panels. panels: [(panel title, [(values, color, label, texts)], xmax)]."""
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(7 + 5.2 * n, 1.2 * len(rows) + 3.4), layout="constrained", sharey=True)
    axes = np.atleast_1d(axes)
    fig.suptitle(wrap(title, 34 + 24 * n), x=0.01, ha="left", fontsize=21, fontweight="bold")
    y = np.arange(len(rows))[::-1]
    for ax, (ptitle, series, xmax) in zip(axes, panels):
        h = 0.74 / len(series)
        for s, (vals, color, label, texts) in enumerate(series):
            bars = ax.barh(y + ((len(series) - 1) / 2 - s) * h, list(vals), h * 0.92, color=color, label=label)
            bar_labels(ax, bars, texts, 14 if len(series) > 1 else 15)
        ax.set_title(ptitle, loc="left", fontsize=16, color=DARK, pad=12)
        ax.set_xlim(0, xmax)
        ax.set_xticks([])                       # the values are written on the bars
        ax.spines["bottom"].set_visible(False)
    axes[0].set_yticks(y, rows)
    if any(lab for _, series, _ in panels for _, _, lab, _ in series):
        legend_below(fig, 3)
    save(fig, name, title, what, read, means)


def tradeoff(name, title, subtitle, curves, best, what, read, means, xmax=8):
    fig, ax = new(title, subtitle, size=(13.5, 7.8))
    ends = []
    for label, pts, color in curves:
        f = [(w, r) for w, r in frontier(pts) if w <= xmax]
        if not f:
            continue
        xs, ys = map(list, zip(*f))
        ax.plot(xs + [xmax], ys + [ys[-1]], color=color, lw=3.5, drawstyle="steps-post")
        ax.plot(xs, ys, "o", color=color, ms=6)
        ends.append((ys[-1], label, color))
    for (_, label, color), yl in zip(ends, spread([e[0] for e in ends], 5.5)):
        ax.text(xmax * 1.02, yl, label, va="center", fontsize=15, color=color, fontweight="bold")
    ax.axhline(best, ls="--", color=GREY, lw=2)
    ax.text(0.1, best + 1.5, f"best possible {best:.0f}%", fontsize=15, color=DARK)
    ax.axvline(1, ls=":", color=RED, lw=2)
    ax.text(1.1, 3, "1% wrong", color=RED, fontsize=15)
    ticks = list(range(0, xmax + 1, 2))
    ax.set_xticks(ticks, [f"{t}%" for t in ticks])
    ax.set_xlim(0, xmax * 1.5)
    ax.spines["bottom"].set_bounds(0, xmax)
    ax.set_ylim(0, 105)
    percent_axis(ax, "y")
    ax.set_xlabel("wrong answers (share of all questions)")
    ax.set_ylabel("questions answered correctly")
    save(fig, name, title, what, read, means)


# ---------------------------------------------------------------- parts
def run_previous(args, tele):
    jobs = [("scripts.experiments", ["--config", args.config, "--judge", args.judge, "--batch", str(args.batch),
                                     "--cache-dir", str(Path(args.cache_dir) / "previous")]),
            ("scripts.plot_clear", ["--config", args.config])]
    for mod, extra in jobs:
        with tele.stage(f"previous: {mod}"):
            subprocess.run([sys.executable, "-u", "-m", mod, *extra], check=False)


def part_latency(D, emb, bank, W, args, summary):
    rng = np.random.default_rng(0)
    texts = [D.text[i] for i in rng.choice(D.n_table, size=min(args.bench_n, D.n_table), replace=False)]
    for t in texts[:10]:
        emb.encode([t])
    ms = []
    for t in texts:
        sync()
        t0 = time.perf_counter()
        emb.encode([t])
        sync()
        ms.append(1000 * (time.perf_counter() - t0))
    embed = stats(ms)

    search = []
    try:
        import faiss
    except Exception:
        faiss = None
    for n in [x for x in (1_000, 10_000, 100_000, 1_000_000, 10_000_000) if x <= args.lookup_max]:
        X = rng.standard_normal((n, 1024), dtype=np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        q = X[0].copy()
        base = {"entries": n, "gb": X.nbytes / 1e9}
        search.append({**base, "method": "numpy (CPU)", **time_it(lambda: np.argpartition(-(X @ q), 5)[:5])})
        if CUDA:
            Xg, qg = torch.from_numpy(X).cuda(), torch.from_numpy(q).cuda()
            search.append({**base, "method": "torch (GPU)", **time_it(lambda: torch.topk(Xg @ qg, 5).indices.cpu())})
            del Xg, qg
        if faiss is not None:
            index = faiss.IndexFlatIP(1024)
            index.add(X)
            search.append({**base, "method": "faiss (CPU)", **time_it(lambda: index.search(q[None], 5))})
            del index
        del X
        gc.collect()
        if CUDA:
            torch.cuda.empty_cache()

    idx = rng.choice(len(W["I"]), size=min(args.bench_n, len(W["I"])), replace=False)
    pairs = [(int(W["I"][x]), int(W["J"][x])) for x in idx]
    prompts = {name: bank.time_prompt(name, [(D.text[i], second(D, name, j)) for i, j in pairs]) for name in PROMPTS}
    lat = {"embed": embed, "search": search, "prompts": prompts}
    summary["latency"] = lat
    pd.DataFrame(search).to_csv(OUT / "search_latency.csv", index=False)
    pd.DataFrame([{"prompt": k, **v} for k, v in prompts.items()]).to_csv(OUT / "judge_latency.csv", index=False)
    fig_search(lat)
    return lat


def part_checks(D, bank, W, fold, lat, summary):
    alt = alt_question(D)
    same = W["sib"][W["I"], W["R"]]
    tp = [(int(i), int(j)) for i, j in zip(W["I"][same], W["J"][same])]
    bad_owner = [alt[D.own[j]] for _, j in tp]
    rows = []
    for c in CHECKS:
        r = warm_check(bank, D, W, fold, c)
        thr = np.quantile(r["s"][same], 0.10)                 # serves 9 in 10 correct pairs
        bad = check_scores(bank, D, c, tp, aq=bad_owner)
        rows.append({"check": c, "label": CHECKS[c][0].replace("\n", " "),
                     "right_1pct": 100 * r["ev"][0.01]["cv_correct"], "right_5pct": 100 * r["ev"][0.05]["cv_correct"],
                     "wrong_answer_served": 100 * float((bad >= thr).mean()),
                     "calls": sum(o for _, o in CHECKS[c][1]), "ms_per_pair": check_ms(lat, c),
                     "ms_p95": check_ms(lat, c, "ms_p95"), "tokens": check_tokens(lat, c)})
    T = pd.DataFrame(rows).set_index("check")
    T.to_csv(OUT / "checks.csv")
    summary["checks"] = T.reset_index().to_dict("records")
    fig_prompts(T)
    fig_checks(T)


def part_sizes(D, W, fold, main_bank, models, args, tele, summary):
    rng = np.random.default_rng(1)
    idx = rng.choice(len(W["I"]), size=min(100, len(W["I"])), replace=False)
    sample = [(int(W["I"][x]), int(W["J"][x])) for x in idx]
    pairs = list(zip(W["I"].tolist(), W["J"].tolist()))
    rows = []
    for model in models:
        with tele.stage(f"judge size: {model.split('/')[-1]}"):
            bank = main_bank if model == main_bank.model else Bank(model, args.cache_dir, args.batch, tele)
            s = check_scores(bank, D, MAIN, pairs)
            ev = evaluate(*options(W, [mat(W, s)], [grid(s)]), fold, caps=[0.01, 0.05])
            t = {p: bank.time_prompt(p, [(D.text[i], second(D, p, j)) for i, j in sample])
                 for p in ("q_current", "a_current")}
            rows.append({"model": model, "right_1pct": 100 * ev[0.01]["cv_correct"],
                         "right_5pct": 100 * ev[0.05]["cv_correct"],
                         "ms_per_pair": 2 * t["q_current"]["ms_mean"] + t["a_current"]["ms_mean"],
                         "weights_gb": bank.weights_gb})
            if bank is not main_bank:
                bank.flush()
                del bank
                gc.collect()
                if CUDA:
                    torch.cuda.empty_cache()
    Z = pd.DataFrame(rows)
    Z.to_csv(OUT / "judge_sizes.csv", index=False)
    summary["sizes"] = rows
    fig_sizes(Z)


def part_warm(D, bank, W, fold, summary):
    best = 100 * float((W["sib"] & (W["St"] >= LOW) & W["ok"]).any(1).mean())
    _, R, Wr = options(W)
    curves = [(SHORT["today"], list(zip(100 * Wr.mean(1), 100 * R.mean(1))), CCOLOR["today"])]
    curves += [(SHORT[c], warm_check(bank, D, W, fold, c)["points"], CCOLOR[c]) for c in SWEEP]
    cap, t, v = op_from(warm_check(bank, D, W, fold, MAIN)["ev"])
    summary["warm"] = {"best_possible": best, "op": {"cap": cap, "cutoff": t, "p_yes": v},
                       "right_at_1pct": {lab: best_at(p, 1) for lab, p, _ in curves}}
    b1, t1 = best_at(curves[3][1], 1), best_at(curves[0][1], 1)
    today_txt = f"today's cache {t1:.0f}%" if t1 and t1 >= 1 else "today's cache answers almost nothing"
    title = f"Every answer stored: both checks answer {b1:.0f}% correctly with at most 1% wrong; {today_txt}"
    tradeoff("04_warm_cache_tradeoff", title,
             "Earlier test: every question's answer is already stored. Each line shows the most right answers a "
             "method can give for a given share of wrong answers, over all its settings.",
             curves, best,
             "Every cutoff and judge threshold, in the setup where all answers are stored (the earlier test).",
             "Read a line at a chosen share of wrong answers (x) to get the most right answers (y) that method can "
             "reach. Higher and further left is better. The red dotted line marks 1% wrong.",
             "The judge lines sit far above today's cache at every level of wrong answers. Both checks are best "
             "when wrong answers must stay very low.")
    return (t, v), best


def part_cold(D, streams, k, bank, lat, tele, summary):
    pairs = stream_pairs(D, streams.values(), k)
    tables = {c: ScoreTable(bank, D, c) for c in SWEEP}
    for tb in tables.values():
        tb.prefetch(pairs)
    runs = {("today", t, None): replay(D, streams, t, acc_slots(D), k) for t in T_COLD}
    for c in SWEEP:
        for t in T_COLD:
            for tau in TAU_COLD:
                runs[(c, t, tau)] = replay(D, streams, t, acc_check(D, tables[c], tau), k)
    oracle = replay(D, streams, LOW, acc_oracle(D), k)
    best = 100 * float(oracle.right.mean())
    naive = 100 * float(np.mean([(len(s) - len(set(D.own[s]))) / len(s) for s in streams.values()]))
    pd.DataFrame([{"check": c, "cutoff": t, "p_yes": tau, "right": 100 * f.right.mean(), "wrong": 100 * f.wrong.mean(),
                   "judge_calls_per_question": f.judge_calls.mean()} for (c, t, tau), f in runs.items()]
                 ).to_csv(OUT / "cold_grid.csv", index=False)

    fold = fam_folds(oracle["family"].to_numpy())
    small = [s for s in lat["search"] if s["method"] == "numpy (CPU)"]
    search_ms = small[0]["ms_p50"] if small else 0.0
    ops, frames, curves = {}, {"best possible": oracle}, []
    for c in ["today"] + SWEEP:
        keys = [key for key in runs if key[0] == c]
        curves.append((SHORT[c], [(100 * runs[key].wrong.mean(), 100 * runs[key].right.mean()) for key in keys],
                       CCOLOR[c]))
        ev = evaluate([key[1:] for key in keys], np.array([runs[key].right.to_numpy() for key in keys]),
                      np.array([runs[key].wrong.to_numpy() for key in keys]), fold, caps=[0.01, 0.05])
        cap, t, tau = op_from(ev)
        f = replay(D, streams, t, acc_slots(D) if c == "today" else acc_check(D, tables[c], tau), k)
        frames[c] = f
        ops[c] = {"cap": cap, "cutoff": t, "p_yes": tau, "right": 100 * float(f.right.mean()),
                  "wrong": 100 * float(f.wrong.mean()), "judge_calls": float(f.judge_calls.mean()),
                  "embed_ms": lat["embed"]["ms_mean"], "search_ms": search_ms,
                  "judge_ms": 0.0 if c == "today" else float(f.judge_calls.mean()) * check_ms(lat, c)}
    for c, tb in tables.items():
        tele.log("lazy_judge_calls", check=c, n=tb.lazy)
    summary["cold"] = {"best_possible": best, "every_repeat_answered": naive, "ops": ops}

    b1, t1 = best_at(curves[3][1], 1), best_at(curves[0][1], 1)
    today_txt = f"today's cache {t1:.0f}%" if t1 and t1 >= 1 else "today's cache answers almost nothing"
    tradeoff("05_cold_cache_tradeoff",
             f"Live stream starting empty: both checks answer {b1:.0f}% correctly with at most 1% wrong; {today_txt}",
             f"Live stream, mean of {len(streams)} streams. {100 - naive:.0f}% of questions are asked for the first "
             f"time, so nothing could answer them.",
             curves, best,
             "The same sweep as figure 4, but in a live stream where the cache starts empty and fills up.",
             "Same reading as figure 4. The dashed line is the most any method could reach in this stream.",
             "This is the realistic version. Compare the judge lines with the dashed line, not with figure 4's "
             "numbers: about a third of questions arrive for the first time and can never be answered from the cache.")
    fig_warmup(frames)
    return ops


def part_phrasings(D, k, bank, warm_op, dims, summary):
    t, v = warm_op
    rng = np.random.default_rng(0)
    groups = defaultdict(list)
    for i in range(D.n_table):
        groups[D.own[i]].append(i)
    rows = []
    for how in ("random", "typical"):
        for d in range(3 if how == "random" else 1):
            rank = ranks(D, how, rng)
            for m in [0, 1, 2, 3, "all"]:
                keep = [i for ix in groups.values() for i in ix if m == "all" or rank[i] < m]
                mem = {"entries": len(keep), "vector_bytes": len(keep) * dims * 4,
                       "question_bytes": sum(len(D.text[i].encode()) for i in keep),
                       "answer_bytes": sum(len(D.answer[D.own[i]].encode()) for i in keep)}
                row = {"how": how, "draw": d, "m": str(m), **mem}
                if m == 0:
                    rows.append({**row, "best": 0.0, "today": 0.0, "judge": 0.0, "judge_wrong": 0.0})
                    continue
                Wm = warm_ranked(D, k, m, rank)
                s = check_scores(bank, D, MAIN, list(zip(Wm["I"].tolist(), Wm["J"].tolist())))
                right, wrong = outcome(Wm, (Wm["St"] >= t) & Wm["ok"] & (mat(Wm, s) >= v))
                _, Rt, Wt = options(Wm)
                o = pick(Rt, Wt, np.ones(Wm["n"], bool), CAP)
                rows.append({**row, "best": 100 * float((Wm["sib"] & (Wm["St"] >= LOW) & Wm["ok"]).any(1).mean()),
                             "today": 100 * float(Rt[o].mean()) if o is not None else 0.0,
                             "judge": 100 * float(right.mean()), "judge_wrong": 100 * float(wrong.mean())})
    P = pd.DataFrame(rows)
    P.to_csv(OUT / "phrasings.csv", index=False)
    summary["phrasings"] = P.groupby(["how", "m"]).mean(numeric_only=True).reset_index().to_dict("records")
    fig_phrasings(P, t, v)
    fig_memory(P, len(groups))


def part_real(cfg, bench, emb, args, ops, tele, summary):
    from safecache import verify
    from scripts.run_bench import run_stream
    seed = min(bench)
    path, _ = bench[seed]
    specs = {"today": ("slots", ops.get("today", {}).get("cutoff", T_TODAY))}
    if MAIN in ops:
        specs[MAIN] = (f"slots+judge-min:{args.judge}@{ops[MAIN]['p_yes']:g}", ops[MAIN]["cutoff"])
    out = {}
    for key, (spec, t) in specs.items():
        with tele.stage(f"real run_stream: {SHORT[key]}"):
            c = copy.deepcopy(cfg)
            c["prefilter"]["cosine_threshold"] = t
            m, res = run_stream(f"h200_real_{key}_s{seed}", path, c, "cosine", emb, seed, verifier=verify.make_verifier(spec))
            rows = json.loads(Path(res).read_text(encoding="utf-8"))["rows"]
            ov = 1000 * np.array([r["overhead_s"] for r in rows])
            out[key] = {"spec": spec, "cutoff": t, **stats(ov),
                        "right": 100 * (m["hits"] - m["wrong_hits"]) / m["queries"],
                        "wrong": 100 * m["wrong_hits"] / m["queries"]}
            tele.log("real_latency", key=key, **out[key])
    verify._SCORERS.clear()
    gc.collect()
    if CUDA:
        torch.cuda.empty_cache()
    summary["real"] = out
    pd.DataFrame([{"setting": k, **v} for k, v in out.items()]).to_csv(OUT / "real_latency.csv", index=False)
    return out


# ---------------------------------------------------------------- figures
def fig_prompts(T):
    S = T.loc[PROMPT_ABLATION]
    cur = T.loc["q_current_2"]
    fast = S[S.right_1pct >= cur.right_1pct - 2].sort_values("ms_per_pair").iloc[0]
    if fast.name == "q_current_2":
        title = f"No shorter prompt keeps the accuracy; today's judge needs {cur.ms_per_pair:.0f} ms per checked pair"
    else:
        title = (f"A shorter setup checks a pair in {fast.ms_per_pair:.0f} ms instead of {cur.ms_per_pair:.0f} ms, "
                 f"with {fast.right_1pct - cur.right_1pct:+.0f} points of right answers")
    ledger("01_prompt_ablation", title, [CHECKS[c][0] for c in PROMPT_ABLATION],
           [("Questions answered correctly\n(every answer stored)",
             [(S.right_5pct, LBLUE, "wrong answers kept under 5%", [f"{v:.0f}%" for v in S.right_5pct]),
              (S.right_1pct, BLUE, "wrong answers kept under 1%", [f"{v:.0f}%" for v in S.right_1pct])], 115),
            ("Judge time per checked pair\n(one request at a time)",
             [(S.ms_per_pair, GREY, None, [f"{m:.0f} ms ({t:.0f} tokens)" for m, t in zip(S.ms_per_pair, S.tokens)])],
             float(S.ms_per_pair.max()) * 2.0)],
           "Different ways of asking the judge whether two questions are the same, and how long each takes.",
           "Left: right answers (longer is better), for a 5% and a 1% limit on wrong answers. Right: time for the "
           "judge to check one stored question, measured one request at a time on this GPU, with the number of "
           "tokens it reads. 'Both orders' reads the pair twice (two model calls).",
           "Differences of 1-2 points are noise with 149 questions. If a short prompt or a single reading order is "
           "within that range, it is the better choice: same answers, less time.")


def fig_checks(T):
    S = T.loc[CHECK_COMPARISON]
    q, b = T.loc["q_current_2"], T.loc[MAIN]
    title = (f"Adding the answer check: {q.right_1pct:.0f}% to {b.right_1pct:.0f}% right at a 1% limit, wrong stored "
             f"answers served {q.wrong_answer_served:.0f}% to {b.wrong_answer_served:.0f}%, time per pair "
             f"{q.ms_per_pair:.0f} to {b.ms_per_pair:.0f} ms")
    ledger("02_question_vs_answer_check", title, [CHECKS[c][0] for c in CHECK_COMPARISON],
           [("Questions answered correctly\n(wrong answers kept under 1%)",
             [(S.right_1pct, BLUE, None, [f"{v:.0f}%" for v in S.right_1pct])], 115),
            ("Wrong stored answers\nstill served (lower is better)",
             [(S.wrong_answer_served, RED, None, [f"{v:.0f}%" for v in S.wrong_answer_served])], 125),
            ("Judge time per checked pair",
             [(S.ms_per_pair, GREY, None, [f"{m:.0f} ms ({int(c)} call{'s' if c > 1 else ''})"
                                           for m, c in zip(S.ms_per_pair, S.calls)])],
             float(S.ms_per_pair.max()) * 2.0)],
           "The question check, the answer check, and combinations: accuracy, protection against a wrong stored "
           "answer, and time.",
           "Left: right answers when wrong answers must stay under 1%. Middle: in a test where the stored answer is "
           "swapped for another question's answer, how often it still gets served (each check set to serve 9 in 10 "
           "correct pairs). Right: judge time per checked pair and number of model calls.",
           "Comparing questions cannot see the answer, so it serves almost every wrong stored answer. Adding the "
           "answer check costs one extra model call per pair and buys both more right answers at strict limits and "
           "protection against bad stored answers.")


def fig_sizes(Z):
    names = [m.split("/")[-1] for m in Z.model]
    ledger("03_judge_size", f"Judge size: {names[0]} to {names[-1]} changes right answers from "
                            f"{Z.right_1pct.iloc[0]:.0f}% to {Z.right_1pct.iloc[-1]:.0f}% (1% limit) and time from "
                            f"{Z.ms_per_pair.iloc[0]:.0f} to {Z.ms_per_pair.iloc[-1]:.0f} ms per pair", names,
           [("Questions answered correctly\n(both checks, every answer stored)",
             [(Z.right_5pct, LBLUE, "wrong answers kept under 5%", [f"{v:.0f}%" for v in Z.right_5pct]),
              (Z.right_1pct, BLUE, "wrong answers kept under 1%", [f"{v:.0f}%" for v in Z.right_1pct])], 115),
            ("Judge time per checked pair\n(both checks, 3 model calls)",
             [(Z.ms_per_pair, GREY, None, [f"{v:.0f} ms" for v in Z.ms_per_pair])], float(Z.ms_per_pair.max()) * 1.6),
            ("GPU memory for the\nmodel weights",
             [(Z.weights_gb, ORANGE, None, [f"{v:.1f} GB" for v in Z.weights_gb])], float(Z.weights_gb.max()) * 1.6)],
           "Qwen3 judges of different sizes, all using both checks.",
           "Left: right answers (longer is better). Middle: time per checked pair. Right: GPU memory the weights take.",
           "Pick the smallest judge whose right answers are within 1-2 points of the largest.")


def fig_warmup(frames):
    def roll(f):
        return f.groupby("pos").right.mean().rolling(40, min_periods=10).mean() * 100

    def part(f, lo, hi):
        g = f.groupby("pos").right.mean()
        return 100 * g[(g.index >= lo) & (g.index < hi)].mean()

    n = int(frames["today"].pos.max()) + 1
    j, t = frames[MAIN], frames["today"]
    title = (f"As the cache fills up, the judge's right answers grow from {part(j, 0, 50):.0f}% (first 50 questions) "
             f"to {part(j, n - 100, n):.0f}% (last 100); today's cache: {part(t, 0, 50):.0f}% to {part(t, n - 100, n):.0f}%")
    fig, ax = new(title, "Live stream starting empty. Share of right answers over the last 40 questions, "
                         "mean of all streams.", size=(13.5, 7.5))
    ends = []
    for key, label, color, ls in [("best possible", "Best possible", GREY, "--"), (MAIN, SHORT[MAIN], NAVY, "-"),
                                  ("today", SHORT["today"], DARK, "-")]:
        r = roll(frames[key])
        ax.plot(r.index, r.values, ls, color=color, lw=3.5)
        ends.append((float(r.values[-1]), label, color))
    for (_, label, color), yl in zip(ends, spread([e[0] for e in ends], 6)):
        ax.text(n * 1.02, yl, label, va="center", fontsize=15, color=color, fontweight="bold")
    ax.set_xlim(0, n * 1.38)
    ax.spines["bottom"].set_bounds(0, n)
    ax.set_ylim(0, 100)
    percent_axis(ax, "y")
    ax.set_xlabel("question number in the stream")
    ax.set_ylabel("right answers (last 40 questions)")
    save(fig, "06_cache_warm_up", title,
         "How the share of right answers changes as the cache fills up during a live stream.",
         "x is the position in the stream, y the share of right answers over the last 40 questions. The dashed "
         "line is the most any method could answer at that point.",
         "Early on almost every question is new, so even a perfect cache answers little. The gap between the "
         "judge and the dashed line is what the checks still miss.")


def fig_time(ops, real):
    keys = ["today"] + [c for c in SWEEP if c in ops]
    E = np.array([ops[c]["embed_ms"] for c in keys])
    Sx = np.array([ops[c]["search_ms"] for c in keys])
    Jx = np.array([ops[c]["judge_ms"] for c in keys])
    title = (f"Per question, both checks add {ops[MAIN]['judge_ms']:.0f} ms on average; searching the cache takes "
             f"{ops[MAIN]['search_ms']:.2f} ms and embedding the question {ops[MAIN]['embed_ms']:.0f} ms")
    fig, ax = new(title, "Mean time per question in the live stream at each method's chosen setting. Questions "
                         "that miss also wait for the RAG system, which is not shown.", size=(15, 7.8))
    y = np.arange(len(keys))[::-1]
    left = np.zeros(len(keys))
    for vals, color, label in [(E, LBLUE, "embed the question"), (Sx, GREY, "search the cache"),
                               (Jx, NAVY, "judge checks")]:
        ax.barh(y, vals, left=left, color=color, label=label, height=0.6)
        left += vals
    for yy, tot, c in zip(y, left, keys):
        ax.text(tot + left.max() * 0.02, yy, f"{tot:.0f} ms · {ops[c]['right']:.0f}% right · "
                                             f"{ops[c]['wrong']:.1f}% wrong", va="center", fontsize=15)
    shown = False
    for yy, c in zip(y, keys):
        if real and c in real:
            ax.plot(real[c]["ms_mean"], yy, "D", color="black", ms=12,
                    label=None if shown else "measured end to end (real run, one stream)")
            shown = True
    ax.set_yticks(y, [SHORT[c] for c in keys])
    ax.set_xlim(0, left.max() * 2.1)
    ax.set_xlabel("milliseconds per question (mean)")
    legend_below(fig, 4)
    save(fig, "07_time_per_question", title,
         "Where the time goes for one question: turning it into a vector, searching the stored questions, and the "
         "judge checking candidates.",
         "Each bar is one method at the setting chosen on other questions (wrong answers under 1% where possible). "
         "The text gives total time and results. Black diamonds are measured with the real cache code and the real "
         "judge on one stream; they should sit near the end of the bar.",
         "The judge dominates the time and search is negligible, so to go faster: fewer model calls per pair, "
         "shorter prompts, or a smaller judge. Timings use plain transformers one request at a time; a serving "
         "engine with prompt caching would be faster.")


def fig_phrasings(P, t, v):
    order = ["0", "1", "2", "3", "all"]
    g = P.groupby(["how", "m"])[["best", "today", "judge", "judge_wrong"]].mean()
    j1, ja, jt = g.loc[("random", "1"), "judge"], g.loc[("random", "all"), "judge"], g.loc[("typical", "1"), "judge"]
    title = (f"One stored phrasing per question already gives {j1:.0f}% right answers ({jt:.0f}% if it is the most "
             f"typical one); storing all gives {ja:.0f}%")
    w = g.loc["random", "judge_wrong"]
    fig, ax = new(title, f"Every answer stored, but only N phrasings of each question. Judge settings fixed (cutoff "
                         f"{t:.2f}, P(Yes) at least {v:.0e}); it serves {w.min():.1f}-{w.max():.1f}% wrong answers.",
                  size=(13.5, 7.5))
    x = np.arange(5)
    ends = []
    for how, col, label, color, ls in [("random", "best", "Best possible", GREY, "--"),
                                       ("random", "judge", "Judge (both checks)", NAVY, "-"),
                                       ("typical", "judge", "Judge, most typical\nphrasing stored", GREEN, ":"),
                                       ("random", "today", "Today's cache", DARK, "-")]:
        vals = [g.loc[(how, m), col] for m in order]
        ax.plot(x, vals, ls, marker="o", color=color, lw=3.5, ms=9)
        ends.append((vals[-1], label, color))
        if (how, col) == ("random", "judge"):
            for xx, vv in zip(x[1:], vals[1:]):
                ax.annotate(f"{vv:.0f}%", (xx, vv), textcoords="offset points", xytext=(0, 12), ha="center",
                            fontsize=15, color=NAVY)
    for (_, label, color), yl in zip(ends, spread([e[0] for e in ends], 7)):
        ax.text(4.2, yl, label, va="center", fontsize=15, color=color, fontweight="bold")
    ax.set_xticks(x, ["0", "1", "2", "3", "all others\n(earlier test)"])
    ax.set_xlim(-0.2, 5.7)
    ax.spines["bottom"].set_bounds(0, 4)
    ax.set_ylim(0, 105)
    percent_axis(ax, "y")
    ax.set_xlabel("phrasings stored per question")
    ax.set_ylabel("questions answered correctly")
    save(fig, "08_phrasings_stored_accuracy", title,
         "How many phrasings of each question need to be stored. 0 means the cache is empty; 'all others' is the "
         "earlier test.",
         "Each line is one method; higher is better. The green dotted line stores the most typical phrasing "
         "(closest on average to the others) instead of a random one.",
         "Most of the benefit comes from the first stored phrasing. The questions have about 3 phrasings each, so "
         "the x-axis cannot go further with this data.")


def fig_memory(P, n_questions):
    order = ["0", "1", "2", "3", "all"]
    g = P[(P.how == "random") & (P.draw == 0)].set_index("m").loc[order]
    acc = P[P.how == "random"].groupby("m").judge.mean()
    tot = (g.vector_bytes + g.question_bytes + g.answer_bytes).to_numpy()
    per_million = tot / n_questions * 1e6 / 1e9
    ratio = tot[-1] / tot[1] if tot[1] else float("nan")
    title = (f"Storing every phrasing takes {ratio:.1f}x the memory of one per question, for "
             f"{acc['all'] - acc['1']:.0f} more points of right answers")
    fig, ax = new(title, "Memory of the stored entries: 1024 numbers (4 bytes each) per stored phrasing, its text, "
                         "and a copy of the answer.", size=(13.5, 7.5))
    x = np.arange(5)
    bottom = np.zeros(5)
    for col, color, label in [("vector_bytes", BLUE, "vectors"), ("question_bytes", LBLUE, "question text"),
                              ("answer_bytes", ORANGE, "answer text")]:
        vals = g[col].to_numpy() / 1024
        ax.bar(x, vals, 0.6, bottom=bottom, color=color, label=label)
        bottom += vals
    for xx, tb, pm in zip(x, tot, per_million):
        ax.text(xx, tb / 1024 + bottom.max() * 0.03, f"{tb / 1024:.0f} KB\n{pm:.1f} GB per\nmillion questions",
                ha="center", va="bottom", fontsize=14)
    ax.set_xticks(x, ["0", "1", "2", "3", "all others"])
    ax.set_ylim(0, bottom.max() * 1.5)
    ax.set_xlabel("phrasings stored per question")
    ax.set_ylabel("memory for this dataset (KB)")
    legend_below(fig, 3)
    save(fig, "09_phrasings_stored_memory", title,
         "How much memory the stored entries take for each number of stored phrasings per question.",
         "Bar height is the memory for this dataset; the text above also scales it to a million questions with "
         "the same number of phrasings each. Blue is the vectors, which dominate.",
         "Memory grows in line with the number of stored phrasings, while right answers barely change after the "
         "first one (figure 8). Storing the answer once per question, or the vectors as 2-byte numbers, would "
         "roughly halve it again.")


def fig_search(lat):
    S = pd.DataFrame(lat["search"])
    if S.empty:
        return
    judge_ms, embed_ms = check_ms(lat, MAIN), lat["embed"]["ms_mean"]
    biggest = S[S.entries == S.entries.max()]
    fastest = biggest.ms_p50.min()
    gb = float(biggest.gb.iloc[0])
    title = (f"Searching {int(S.entries.max()):,} stored questions takes {fastest:.1f} ms, against {judge_ms:.0f} ms "
             f"for one judge check (both checks)")
    fig, ax = new(title, f"Time to find the 5 closest stored questions (median of 30 searches). "
                         f"{int(S.entries.max()):,} stored vectors take {gb:.1f} GB.", size=(13.5, 7.5))
    ends = []
    for method, color in [("numpy (CPU)", DARK), ("torch (GPU)", BLUE), ("faiss (CPU)", ORANGE)]:
        s = S[S.method == method]
        if len(s):
            ax.plot(s.entries, s.ms_p50, "-o", color=color, lw=3.5, ms=9)
            ends.append((float(np.log10(s.ms_p50.iloc[-1])), method, color))
    ax.axhline(judge_ms, ls="--", color=NAVY, lw=2.5)
    ax.text(S.entries.min(), judge_ms * 1.25, f"one judge check, both checks ({judge_ms:.0f} ms)", fontsize=15,
            color=NAVY)
    ax.axhline(embed_ms, ls=":", color=LBLUE, lw=2.5)
    ax.text(S.entries.min(), embed_ms * 1.25, f"embedding the question ({embed_ms:.0f} ms)", fontsize=15, color=BLUE)
    xmax = S.entries.max()
    for (_, label, color), yl in zip(ends, spread([e[0] for e in ends], 0.25)):
        ax.text(xmax * 1.5, 10 ** yl, label, va="center", fontsize=15, color=color, fontweight="bold")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = sorted(S.entries.unique())
    names = {1_000: "1 thousand", 10_000: "10 thousand", 100_000: "100 thousand", 1_000_000: "1 million",
             10_000_000: "10 million"}
    ax.set_xticks(ticks, [names.get(t, f"{t:,}") for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(min(ticks) * 0.6, xmax * 12)
    ax.set_xlabel("stored questions")
    ax.set_ylabel("milliseconds (log scale)")
    save(fig, "10_search_time_vs_cache_size", title,
         "How long it takes to find the closest stored questions as the cache grows, with three search methods.",
         "Lines are search time (log scale) for each method. The dashed line is one judge check, the dotted line "
         "embedding the question.",
         "Search is not the bottleneck, even at a million entries; the judge is. Storing fewer phrasings saves "
         "memory, not time.")


def fig_telemetry(tele, env):
    S = pd.DataFrame(tele.stages)
    if S.empty:
        return
    total = S.seconds.sum() / 60
    title = f"The whole run took {total:.0f} minutes on one {env.get('gpu', 'GPU')}"
    fig, ax = new(title, "Time per step of this run; the label also gives the most GPU memory used during the step.",
                  size=(14, 0.75 * len(S) + 3.5))
    y = np.arange(len(S))[::-1]
    bars = ax.barh(y, S.seconds / 60, color=BLUE, height=0.6)
    bar_labels(ax, bars, [f"{s / 60:.1f} min · {g:.0f} GB" for s, g in zip(S.seconds, S.peak_gpu_gb)], 14)
    ax.set_yticks(y, [wrap(s, 36) for s in S.stage])
    ax.set_xlim(0, S.seconds.max() / 60 * 1.5)
    ax.set_xlabel("minutes")
    save(fig, "00_run_time", title, "Time and GPU memory for each step of this run.",
         "Longer bars took longer. GPU utilisation and power every second are in gpu_samples.csv; every event "
         "(model loads, scoring speed, each latency measurement) is in telemetry.jsonl.",
         "Use this to see what to skip on reruns; judge scores are cached, so a second run mostly repeats the "
         "stream replays.")


EXTRA = """- **Warm cache**: every question's answer is already stored (the earlier test).
- **Cold cache / live stream**: the cache starts empty and stores an answer each time it misses.
- **Checked pair**: one stored question the judge compares with the new question; one question may need several.
- **One order / both orders**: the question check can read (new, stored) once, or also (stored, new) and
  average the two; both orders means two model calls.
- **ms per checked pair**: measured one request at a time (batch size 1) on this GPU, as in real use.
- **Chosen setting**: the cutoff and judge threshold picked on other questions, keeping wrong answers under 1%
  (5% if 1% is impossible)."""


def table(d):
    return "\n".join(["| item | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in d.items()])


def write_readme(summary):
    lines = ["# H200 suite: results, latency and telemetry", "", GLOSSARY, EXTRA, "", "## Machine", "",
             table(summary.get("env", {})), ""]
    if summary.get("real"):
        lines += ["## Real end-to-end check (real cache code and judge, one stream)", "",
                  pd.DataFrame([{"setting": SHORT[k], "mean ms": round(v["ms_mean"], 1), "p50 ms": round(v["ms_p50"], 1),
                                 "p95 ms": round(v["ms_p95"], 1), "right %": round(v["right"], 1),
                                 "wrong %": round(v["wrong"], 1)} for k, v in summary["real"].items()]
                               ).to_markdown(index=False), ""]
    for n in sorted(NOTES, key=lambda x: x["file"]):
        lines += [f"## {n['title']}", "", f"![]({n['file']})", "", f"**What it shows.** {n['what']}", "",
                  f"**How to read it.** {n['read']}", "", f"**What it means.** {n['means']}", ""]
    lines += ["## Files", "", "- `telemetry.jsonl`: every event with a timestamp",
              "- `gpu_samples.csv`: GPU utilisation, memory and power every second",
              "- `stages.csv`, `checks.csv`, `judge_sizes.csv`, `cold_grid.csv`, `phrasings.csv`, "
              "`search_latency.csv`, `judge_latency.csv`, `real_latency.csv`, `summary.json`"]
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--judge", default="Qwen/Qwen3-4B")
    ap.add_argument("--sizes", default="Qwen/Qwen3-1.7B,Qwen/Qwen3-4B,Qwen/Qwen3-8B")
    ap.add_argument("--parts", default="checks,sizes,warm,cold,phrasings,real")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--cache-dir", default=str(OUT / "judge_cache"))
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--bench-n", type=int, default=200, help="pairs / questions per latency measurement")
    ap.add_argument("--lookup-max", type=int, default=1_000_000, help="largest cache size for the search timing")
    ap.add_argument("--run-previous", action="store_true", help="also run experiments.py and plot_clear.py")
    args = ap.parse_args()
    parts = {p.strip() for p in args.parts.split(",") if p.strip()}
    FIG.mkdir(parents=True, exist_ok=True)
    tele = Telemetry(OUT)
    summary = {"args": vars(args)}
    bank, ops, real = None, {}, None
    try:
        with tele.stage("environment"):
            summary["env"] = env_info()
            tele.log("env", **summary["env"])
        if args.run_previous:
            run_previous(args, tele)

        cfg = load_config(args.config)
        k = cfg["prefilter"]["top_k"]
        with tele.stage("load data and embedder"):
            bench = load_bench([int(s) for s in args.seeds.split(",")])
            D = Data(cfg, extra=[qt for _, rows in bench.values() for qt in rows])
            emb = Embedder(cfg["embedding"]["model_path"], device="cuda" if CUDA else None)
            D.embed(emb)
            streams = {s: [D.idx(q, t) for q, t in rows] for s, (_, rows) in bench.items()}
            W = warm_ranked(D, k, "all")
            fold = fam_folds(D.fam[:D.n_table])
        with tele.stage(f"load judge {args.judge}"):
            bank = Bank(args.judge, args.cache_dir, args.batch, tele)
        with tele.stage("latency: embedding, search, judge prompts"):
            lat = part_latency(D, emb, bank, W, args, summary)
        if "checks" in parts:
            with tele.stage("prompt ablation and question vs answer check"):
                part_checks(D, bank, W, fold, lat, summary)
        if "sizes" in parts:
            part_sizes(D, W, fold, bank, [m.strip() for m in args.sizes.split(",") if m.strip()], args, tele, summary)
        warm_op = None
        if parts & {"warm", "phrasings"}:
            with tele.stage("warm cache sweep"):
                warm_op, _ = part_warm(D, bank, W, fold, summary)
        if "cold" in parts:
            with tele.stage("cold cache sweep (live streams)"):
                ops = part_cold(D, streams, k, bank, lat, tele, summary)
        if "phrasings" in parts:
            with tele.stage("phrasings stored per question + memory"):
                part_phrasings(D, k, bank, warm_op, cfg["embedding"]["dims"], summary)
        if "real" in parts and ops:
            real = part_real(cfg, bench, emb, args, ops, tele, summary)
        if ops:
            fig_time(ops, real)
    finally:
        if bank is not None:
            bank.flush()
            summary["judge_throughput"] = bank.throughput
        tele.close()
        fig_telemetry(tele, summary.get("env", {}))
        summary["stages"] = tele.stages
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item")
                                                     else str(o)), encoding="utf-8")
        write_readme(summary)
        print(f"wrote {OUT}/ (figures, README.md, telemetry)")


if __name__ == "__main__":
    main()