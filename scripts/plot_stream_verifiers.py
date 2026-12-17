"""Stream results per verifier -> <results>/figures/s1_stream_verifiers.png
Usage: python -m scripts.plot_stream_verifiers
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from safecache.config import load_config

RESULTS = Path(load_config()["paths"]["results"])


def main():
    path = sorted(RESULTS.glob("*_baseline_summary.csv"))[-1]
    df = pd.read_csv(path)
    df = df[df["mode"] == "cosine"].copy()
    df["verifier"] = df["verifier"].fillna("none")
    df["correct_rate"] = (df["hits"] - df["wrong_hits"]) / df["queries"]
    df["wrong_rate"] = df["wrong_hits"] / df["queries"]
    g = (df.groupby(["verifier", "threshold"])[["correct_rate", "wrong_rate", "max_possible_hit_rate"]]
         .mean().reset_index())
    g["precision"] = g["correct_rate"] / (g["correct_rate"] + g["wrong_rate"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for v, s in g.groupby("verifier"):
        a1.plot(s["correct_rate"], s["precision"], "o-", label=v)
        a2.plot(s["threshold"], s["wrong_rate"], "o-", label=v)
    a1.axvline(g["max_possible_hit_rate"].mean(), ls="--", color="gray", lw=0.8)
    a1.set(xlabel="correct hits / all queries", ylabel="correct / all hits", title="Stream: coverage vs precision")
    a2.set(xlabel="cosine threshold", ylabel="wrong hits / all queries", title="Stream: wrong-hit rate")
    a1.legend(fontsize=8)
    out = RESULTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / "s1_stream_verifiers.png", dpi=160)
    print("using", path)
    print(g.round(3).to_string(index=False))
    print("wrote", out / "s1_stream_verifiers.png")


if __name__ == "__main__":
    main()