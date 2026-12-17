"""Research track: a detail-aware projection on frozen BGE-M3, trained on SYNTHETIC minimal pairs.

Negatives are generated, not labelled: each training phrasing with ONE detail swapped (month, quarter,
year, company, product, region). Positives are the human paraphrases. By default no human look-alike
label is used (--use-lookalikes adds the train folds' look-alikes). Folds are grouped by look-alike
family; the test is on held-out HUMAN families only. Thresholds for correct@cap are picked in-sample on
the test fold, identically for cosine and adapter, so the comparison is fair but not a guarantee.

  python -m scripts.train_adapter --config configs/local.yaml
  python -m scripts.train_adapter --config configs/local.yaml --use-lookalikes
"""
import argparse
import random
import re

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from safecache.config import load_config
from safecache.embed import Embedder
from safecache.providers import read_jsonl
from safecache.verify import LEXICON
from scripts.analyze_hard_negatives import families, phrasings

from safecache.config import load_config
from safecache.embed import Embedder

from pathlib import Path

MONTHS = "January February March April May June July August September October November December".split()
POOLS = [(MONTHS, 0), (["Q1", "Q2", "Q3", "Q4"], 0),
         (["first quarter", "second quarter", "third quarter", "fourth quarter"], re.I),
         (["2008", "2009", "2010", "2011"], 0)]
POOLS += [([al[0] for al in LEXICON[t].values()], re.I) for t in ("company", "product", "region")]

from safecache.verify import SlotChecker

SC = SlotChecker()


def correct_at_cap_veto(S, own, txt, cap, k=5, checker=SC):
    """Like correct_at_cap, but walk the top-k neighbours and skip slot conflicts (as eval_verifiers does)."""
    S = S.copy()
    np.fill_diagonal(S, -np.inf)
    best, right = np.full(len(own), -np.inf), np.zeros(len(own), bool)
    for i in range(len(own)):
        for j in np.argsort(-S[i])[:k]:
            if checker.check(txt[i], txt[j])[0]:
                best[i], right[i] = S[i, j], own[j] == own[i]
                break
    n_ok = int(np.isfinite(best).sum())                     # queries with no accepted candidate never hit
    r = right[np.argsort(-best)][:n_ok]
    c, w = np.cumsum(r) / len(own), np.cumsum(~r) / len(own)
    ok = w <= cap
    return float(c[ok].max()) if ok.any() else 0.0


def counterfactuals(text, rng, per_pool=2):
    """Copies of `text` with exactly one detail replaced by another value of the same kind."""
    out = []
    for pool, flags in POOLS:
        for w in pool:
            m = re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text, flags)
            if m:
                others = [x for x in pool if x.lower() != w.lower()]
                for new in rng.sample(others, min(per_pool, len(others))):
                    if m.group()[0].isupper():
                        new = new[0].upper() + new[1:]
                    out.append(text[:m.start()] + new + text[m.end():])
                break
    return out


QWORD = {"1": "first", "2": "second", "3": "third", "4": "fourth"}
QRANGE = {"1": "January-March", "2": "April-June", "3": "July-September", "4": "October-December"}


def equivalents(text, rng):
    """Same meaning, different wording: calendar quarters and company/product aliases.
    Regions are excluded on purpose: LEXICON groups Brazil with Argentina, which are NOT equivalent."""
    out = []
    m = re.search(r"\bQ([1-4]) (20\d\d)\b", text)                      # 'Q3 fiscal 2010' does not match
    if m:
        q, y = m.groups()
        for new in (f"the {QWORD[q]} quarter of {y}", f"{QRANGE[q]} {y}"):
            out.append(text[:m.start()] + new + text[m.end():])
    m = re.search(r"\b(?:the )?(first|second|third|fourth) quarter of (20\d\d)\b", text, re.I)
    if m:
        q = str(["first", "second", "third", "fourth"].index(m.group(1).lower()) + 1)
        out.append(text[:m.start()] + f"Q{q} {m.group(2)}" + text[m.end():])
    for t in ("company", "product"):
        for aliases in LEXICON[t].values():
            if len(aliases) < 2:
                continue
            hit = next((mm for a in aliases
                        if (mm := re.search(rf"(?<!\w){re.escape(a)}(?!\w)", text, re.I))), None)
            if hit:
                b = rng.choice([x for x in aliases if x.lower() != hit.group().lower()])
                out.append(text[:hit.start()] + b + text[hit.end():])
    return out


class TimeSlots(SlotChecker):
    """Domain-neutral slot check: dates, months, periods, years only (no hand-written lexicon)."""
    def slots(self, text):
        return {t: v for t, v in super().slots(text).items() if t in ("date", "month", "period", "year")}


TS = TimeSlots()


class Adapter(torch.nn.Module):
    """x -> normalize(x + V U x). V starts at zero, so the untrained adapter IS plain cosine."""

    def __init__(self, d, rank):
        super().__init__()
        self.U = torch.nn.Linear(d, rank, bias=False)
        self.V = torch.nn.Linear(rank, d, bias=False)
        torch.nn.init.zeros_(self.V.weight)

    def forward(self, x):
        return F.normalize(x + self.V(self.U(x)), dim=-1)


def train(V, own_all, tr, cf_of, la_of, args, eq_of=None):
    A = Adapter(V.shape[1], args.rank)
    opt = torch.optim.AdamW(A.parameters(), lr=args.lr, weight_decay=1e-4)
    eq_of = eq_of or {}
    same = {int(i): [int(j) for j in tr if own_all[j] == own_all[i] and j != i] + eq_of.get(int(i), [])
            for i in tr}
    anchors = [i for i, s in same.items() if s]
    for _ in range(args.epochs):
        random.shuffle(anchors)
        for b in range(0, len(anchors), args.batch):
            a = anchors[b:b + args.batch]
            p = [random.choice(same[i]) for i in a]
            negs = [random.sample(n, min(args.k, len(n))) for n in (cf_of[i] + la_of.get(i, []) for i in a)]
            mask = torch.tensor([[1] * len(n) + [0] * (args.k - len(n)) for n in negs], dtype=torch.bool)
            nidx = torch.tensor([n + [0] * (args.k - len(n)) for n in negs])
            za, zp, zn = A(V[a]), A(V[p]), A(V[nidx])
            pos = (za * zp).sum(-1, keepdim=True)
            hard = torch.einsum("bd,bkd->bk", za, zn).masked_fill(~mask, -1e4)
            sameq = torch.from_numpy(own_all[a][:, None] == own_all[p][None, :])
            batch = (za @ zp.T).masked_fill(sameq, -1e4)          # other questions in the batch
            logits = torch.cat([pos, hard, batch], 1) / args.tau
            loss = F.cross_entropy(logits, torch.zeros(len(a), dtype=torch.long))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return A


def correct_at_cap(S, own, cap):
    S = S.copy()
    np.fill_diagonal(S, -np.inf)
    top, best = S.argmax(1), S.max(1)
    right = (own[top] == own)[np.argsort(-best)]
    c, w = np.cumsum(right) / len(right), np.cumsum(~right) / len(right)
    ok = w <= cap
    return float(c[ok].max()) if ok.any() else 0.0


def lookalike_win(S, own, fam):
    """Share of look-alike-family queries whose nearest same-question phrasing beats every look-alike."""
    wins = n = 0
    for i in range(len(own)):
        same = own == own[i]
        same[i] = False
        la = (fam == fam[i]) & (own != own[i])
        if same.any() and la.any():
            n += 1
            wins += S[i, same].max() > S[i, la].max()
    return wins / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--use-lookalikes", action="store_true")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--swap", default="all", choices=["all", "time", "entity"])

    ap.add_argument("--positives", action="store_true")

    args = ap.parse_args()

    global POOLS
    POOLS = POOLS[:4] if args.swap == "time" else POOLS[4:] if args.swap == "entity" else POOLS

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    # cfg = load_config(args.config)
    cfg = load_config(args.config)
    rows = read_jsonl(cfg["paths"]["miss_answers"])
    fam_of = families(rows)
    texts = [t for r in rows for t in phrasings(r)]
    own = np.array([r["qid"] for r in rows for _ in phrasings(r)])
    fam = np.array([fam_of[q] for q in own])
    # enc = Embedder(cfg["embedding"]["model_path"])
    enc = Embedder(cfg["embedding"]["model_path"])
    E = enc.encode(texts)
    cf_text, cf_src = [], []
    for i, t in enumerate(texts):
        for c in counterfactuals(t, rng):
            cf_text.append(c)
            cf_src.append(i)

    C = enc.encode(cf_text)
    eq_text, eq_src = [], []
    if args.positives:
        for i, t in enumerate(texts):
            for e in equivalents(t, rng):
                eq_text.append(e)
                eq_src.append(i)
    R = enc.encode(eq_text) if eq_text else np.zeros((0, E.shape[1]), np.float32)
    V = torch.from_numpy(np.vstack([E, C, R]).astype(np.float32))
    own_all = np.concatenate([own, np.array(["<cf>"] * len(C)), own[np.array(eq_src, dtype=int)]])
    print(f"{len(texts)} phrasings, {len(cf_text)} swaps (negatives), {len(eq_text)} rewrites (positives)")
    print(f"{len(texts)} phrasings, {len(cf_text)} synthetic minimal pairs, "
          f"{len(set(fam))} family groups, look-alike labels in training: {args.use_lookalikes}")

    roots = sorted(set(fam))
    rng.shuffle(roots)
    fold_of = {r: k % args.folds for k, r in enumerate(roots)}
    res = []
    for k in range(args.folds):
        test = np.array([fold_of[f] == k for f in fam])
        tr, te = np.where(~test)[0], np.where(test)[0]
        trs = set(tr.tolist())
        cf_of = {int(i): [] for i in tr}
        for n, s in enumerate(cf_src):
            if s in trs:
                cf_of[s].append(len(E) + n)
        la_of = ({int(i): [int(j) for j in tr if fam[j] == fam[i] and own_all[j] != own_all[i]] for i in tr}
                 if args.use_lookalikes else {})
        eq_of = {int(i): [] for i in tr}
        for n, s in enumerate(eq_src):
            if s in trs:
                eq_of[s].append(len(E) + len(C) + n)
        A = train(V, own_all, tr, cf_of, la_of, args, eq_of)
        with torch.no_grad():
            Z = A(V[torch.from_numpy(te)]).numpy()
        # o, f = own[te], fam[te]
        # for name, S in (("cosine", E[te] @ E[te].T), ("adapter", Z @ Z.T)):
        #     res.append({"fold": k, "sim": name, "lookalike_win": lookalike_win(S, o, f),
        #                 **{f"correct@{c:.0%}": correct_at_cap(S, o, c) for c in (0.02, 0.05, 0.10)}})

        o, f = own[te], fam[te]
        tt = [texts[i] for i in te]
        for name, S in (("cosine", E[te] @ E[te].T), ("adapter", Z @ Z.T)):
            res.append({"fold": k, "sim": name, "lookalike_win": lookalike_win(S, o, f),
                        **{f"correct@{c:.0%}": correct_at_cap(S, o, c) for c in (0.02, 0.05, 0.10)},
                        **{f"+tslots@{c:.0%}": correct_at_cap_veto(S, o, tt, c, checker=TS) for c in (0.02, 0.05)}})
            
    df = pd.DataFrame(res)
    # print(df.round(3).to_string(index=False))
    # print("\nmean over folds:\n", df.groupby("sim").mean(numeric_only=True).drop(columns="fold").round(3))

    df["seed"], df["swap"], df["lookalikes"], df["positives"] = args.seed, args.swap, args.use_lookalikes, args.positives   
    out = Path("results/adapter/runs.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, mode="a", header=not out.exists(), index=False)
    print(df.groupby("sim").mean(numeric_only=True).drop(columns=["fold", "seed", "lookalikes", "positives"]).round(3).to_string())


if __name__ == "__main__":
    main()
