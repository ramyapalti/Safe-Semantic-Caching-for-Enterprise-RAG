"""Learned match scorer: decides if a saved question is the same question as the new one.

It replaces the single `cosine >= threshold` check. For each candidate from the vector search it
builds a few cheap features and a logistic regression turns them into a probability:

  dense             cosine of the BGE-M3 dense vectors (already returned by the search)
  centred           cosine after subtracting the mean training vector, computed from three dot
                    products so the candidate's vector never has to be read back:
                      (q-m).(c-m) = q.c - q.m - c.m + m.m      |q-m|^2 = 1 - 2 q.m + m.m
  sparse_raw        BGE-M3 lexical score: sum over shared tokens of w_q * w_c
  sparse_wjacc      weighted Jaccard of the two sparse weight maps
  sparse_unmatched  weight of the heaviest token that appears in only one question
  conflict_time     both questions name a month (or a quarter / period) and the values differ
  conflict_ent      both questions name capitalised entities and none are shared
  len_ratio         shorter / longer number of weighted tokens

A missing slot is never a conflict: paraphrases often leave details out.
The same functions build the offline feature matrices (scripts/eval_scorers.py), so the offline
experiments and the live cache compute identical features.
"""
import json
import math
import re
from pathlib import Path

import numpy as np

FEATURES = ["dense", "centred", "sparse_raw", "sparse_wjacc", "sparse_unmatched",
            "conflict_time", "conflict_ent", "len_ratio"]

MONTHS = ("january february march april may june july august september october november "
          "december").split()
PERIODS = {r"\bq1\b|first quarter|first-quarter": "Q1", r"\bq2\b|second quarter|second-quarter": "Q2",
           r"\bq3\b|third quarter|third-quarter": "Q3", r"\bq4\b|fourth quarter|fourth-quarter": "Q4",
           r"full[- ]year|annual|nine months|nine-month|year to date|year-to-date": "FY"}


# ---------------------------------------------------------------- slots
def lower_vocab(texts):
    """Words seen in lower case. A sentence-initial capitalised word in this set is an ordinary word
    ('What'), not a name ('Mosaic')."""
    return {w for t in texts for w in re.findall(r"\b[a-z][a-z\-]+\b", t)}


def slot_set(text, vocab):
    tl = text.lower()
    ents = set()
    for m in re.finditer(r"\b[A-Z][A-Za-z0-9\-/&]*", text):
        w = re.sub(r"'s$", "", m.group()).lower()
        if w in MONTHS or re.fullmatch(r"q[1-4]", w) or (m.start() == 0 and w in vocab):
            continue
        ents.add(w)
    return {
        "month": {mo for mo in MONTHS if re.search(rf"\b{mo}\b", tl)},
        "period": {v for p, v in PERIODS.items() if re.search(p, tl)},
        "ent": ents,
    }


def conflict(a, b, cats):
    """1 if both questions fill the same slot type with disjoint values."""
    return float(any(a[c] and b[c] and not (a[c] & b[c]) for c in cats))


# ---------------------------------------------------------------- sparse
def sparse_features(a, b):
    """(raw overlap score, weighted Jaccard, heaviest unmatched token weight)."""
    small, big = (a, b) if len(a) <= len(b) else (b, a)
    raw = float(sum(w * big[t] for t, w in small.items() if t in big))
    keys = a.keys() | b.keys()
    mn = sum(min(a.get(t, 0.0), b.get(t, 0.0)) for t in keys)
    mx = sum(max(a.get(t, 0.0), b.get(t, 0.0)) for t in keys)
    unmatched = max([w for t, w in a.items() if t not in b] + [w for t, w in b.items() if t not in a] + [0.0])
    return raw, (mn / mx if mx else 0.0), unmatched


def centred_cosine(cos, q_dot_m, c_dot_m, m_dot_m):
    num = cos - q_dot_m - c_dot_m + m_dot_m
    den = math.sqrt(max(1 - 2 * q_dot_m + m_dot_m, 1e-12) * max(1 - 2 * c_dot_m + m_dot_m, 1e-12))
    return num / den


# ---------------------------------------------------------------- model
class LearnedScorer:
    """Logistic regression stored as plain numbers in JSON, so serving needs only numpy."""

    def __init__(self, d):
        self.features = d["features"]
        if self.features != FEATURES:
            raise ValueError(f"scorer was trained on {self.features}, this code computes {FEATURES}")
        self.scaler_mean = np.asarray(d["scaler_mean"], dtype=np.float64)
        self.scaler_scale = np.asarray(d["scaler_scale"], dtype=np.float64)
        self.coef = np.asarray(d["coef"], dtype=np.float64)
        self.intercept = float(d["intercept"])
        self.centre = np.asarray(d["centre"], dtype=np.float32)
        self.m_dot_m = float(self.centre.astype(np.float64) @ self.centre.astype(np.float64))
        self.vocab = set(d["vocab"])
        self.thresholds = d.get("thresholds", {})
        self.meta = d.get("meta", {})
        self.raw = d

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.raw, indent=1), encoding="utf-8")

    def threshold_for(self, cap):
        """Learn-then-Test threshold stored for this wrong-hit cap, or None if none was certified."""
        t = self.thresholds.get(f"{float(cap):.2f}")
        return None if t is None else float(t)

    # ---- per-question parts (computed once per question)
    def centre_dot(self, dense):
        return float(np.asarray(dense, dtype=np.float32) @ self.centre)

    def slots(self, text):
        return slot_set(text, self.vocab)

    def side(self, text, dense_or_centre_dot, sparse):
        """Everything about one question that the pair features need."""
        cd = (float(dense_or_centre_dot) if np.isscalar(dense_or_centre_dot)
              else self.centre_dot(dense_or_centre_dot))
        return {"centre_dot": cd, "sparse": sparse, "slots": self.slots(text)}

    # ---- pair features and scoring
    def feature_row(self, cos, q, c):
        raw, wj, um = sparse_features(q["sparse"], c["sparse"])
        lq, lc = len(q["sparse"]), len(c["sparse"])
        return [
            float(cos),
            centred_cosine(float(cos), q["centre_dot"], c["centre_dot"], self.m_dot_m),
            raw, wj, um,
            conflict(q["slots"], c["slots"], ("month", "period")),
            conflict(q["slots"], c["slots"], ("ent",)),
            min(lq, lc) / max(lq, lc) if max(lq, lc) else 0.0,
        ]

    def predict(self, rows):
        x = (np.asarray(rows, dtype=np.float64) - self.scaler_mean) / self.scaler_scale
        z = x @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-z))
