"""Shared helpers for the fixed Gate-3 operating point: canonical-cache setup, judged-pair loading, blend and band evaluation at ONE fixed setting."""
import json, re
from pathlib import Path
import numpy as np
from safecache.config import load_config
from scripts.eval_canon_variants import FOLDS
from scripts import scorer_registry as R
from scripts.eval_judge_canon import candidates
from scripts.eval_scorers import load_setup, pick_device

CACHE_RE = re.compile(r"cache_(.+?)_((?:hf|vllm)-[a-z0-9]+-[a-z0-9]+)_([0-9a-f]{10})\.json")


class Setup:
    """Canonical-cache setup for ONE scorer family (scripts/scorer_registry.py) and top-k dense candidates.
    k <= 5 reuses judge caches written with k = 5 (top-3 is the first 3 of the cosine-sorted top-5).
    Pass st= (from load_setup) to share one encoding across several Setups."""
    def __init__(self, config, scorer="cosine+slots", top_k=5, st=None):
        st = st or load_setup(pick_device("cpu"), load_config(config))
        self.scorer, self.top_k = scorer, top_k
        self.own, self.texts, fam_of, D = st["owner"], st["texts"], st["fam_of"], st["F"]["dense"]
        fam = np.array([fam_of[x] for x in self.own]); first = {}
        for i, x in enumerate(self.own): first.setdefault(x, i)
        canon = sorted(first.values()); cs = set(canon)
        self.q, self.top = candidates(D, canon, [i for i in range(len(self.own)) if i not in cs], top_k)
        self.S = R.build(st, [scorer], verbose=False)[scorer]
        self.Sc = self.S[self.q[:, None], self.top]; self.fin = np.isfinite(self.Sc)
        self.right = self.own[self.top] == self.own[self.q][:, None]
        roots = np.unique(fam[self.q]); np.random.default_rng(0).shuffle(roots)
        self.fold = np.array([{r: i % FOLDS for i, r in enumerate(roots)}[x] for x in fam[self.q]])
        self.n = len(self.texts)

    def judged(self, f):
        cache = json.loads(Path(f).read_text()); J = np.full((self.n, self.n), np.nan)
        for i, row in zip(self.q, self.top):
            for j in row: J[i, j] = cache[f"{self.texts[i]}\t{self.texts[j]}"]
        return J

    def P(self, J):
        return J[self.q[:, None], self.top]

    def blend(self, P, a, t, floor=0.0):
        """Per-query (correct, wrong, judge_calls) at a fixed blend setting."""
        bl = np.where(self.fin, a * P + (1 - a) * np.where(self.fin, self.Sc, 0), -np.inf)
        ar = np.arange(len(bl)); b = bl.argmax(1)
        hit = (bl[ar, b] >= t) & (P[ar, b] >= floor); r = self.right[ar, b]
        return hit & r, hit & ~r, self.fin.sum(1).astype(float)

    def band(self, P, lo, hi, tau, K):
        sc = self.Sc; order = np.argsort(-sc, 1, kind="stable")
        sc, top = np.take_along_axis(sc, order, 1), np.take_along_axis(self.top, order, 1)
        right = np.take_along_axis(self.right, order, 1); pj = np.take_along_axis(P, order, 1)
        best = sc[:, 0]; nq = len(best); ar = np.arange(nq)
        band = (best >= lo) & (best < hi); hit0 = best >= hi
        valid = (sc[:, :K] >= lo) & np.isfinite(sc[:, :K])
        pk = np.where(valid, pj[:, :K], -1.0); bj = pk.argmax(1)
        hit = hit0 | (band & (pk[ar, bj] >= tau)); r = right[ar, np.where(hit0, 0, bj)]
        return hit & r, hit & ~r, np.where(band, valid.sum(1), 0).astype(float)


def group_of(tag):
    """'quant' = pre-quantized checkpoints (AWQ, GPTQ); everything else = 'main'. They are summarised and plotted separately."""
    return "quant" if tag.split("-")[1] in ("awq", "gptq") else "main"


def summary_dir(d, group="main", create=True):
    p = Path(d) / ("summary" if group == "main" else "summary_quant")
    if create: p.mkdir(exist_ok=True)
    return p


def plots_dir(d, group="main"):
    """Images go here (plots/ for main runs, plots_quant/ for AWQ/GPTQ); tables and csv stay in summary/ and summary_quant/."""
    p = Path(d) / ("plots" if group == "main" else "plots_quant"); p.mkdir(exist_ok=True); return p


def find_caches(d, group=None):
    out = []
    for f in sorted(Path(d).glob("cache_*.json")):
        m = CACHE_RE.fullmatch(f.name)
        if m and (group is None or group_of(m.group(2)) == group): out.append((m.group(1).split("_", 1)[-1], m.group(2), f))
    return out
