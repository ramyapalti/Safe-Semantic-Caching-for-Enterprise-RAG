"""Summarize results/adapter/runs.csv: mean over seeds, and paired adapter-minus-cosine differences."""
import pandas as pd

pd.set_option("display.width", 200)
d = pd.read_csv("results/adapter/runs.csv")
d["positives"] = d.get("positives", False)
d["positives"] = d["positives"].fillna(False)
keys = ["swap", "lookalikes", "positives"]
m = d.groupby(keys + ["seed", "sim"]).mean(numeric_only=True).drop(columns="fold")
print("mean over seeds:\n", m.groupby(keys + ["sim"]).mean().round(3).to_string())
p = m.unstack("sim")
diff = p.xs("adapter", axis=1, level="sim") - p.xs("cosine", axis=1, level="sim")
for k, g in diff.groupby(keys):
    print(f"\nadapter minus cosine, {dict(zip(keys, k))}")
    print(pd.DataFrame({"mean": g.mean(), "std": g.std(), "seeds_won": (g > 0).sum(), "n": len(g)}).round(3).to_string())