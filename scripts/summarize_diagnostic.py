"""Table of every scripts/diagnostic.py run found under a folder: baselines and, per judge setup, the question judge
(`judge`), the answer judge (`judge_a`) and both (`judge_min`).

  python -m scripts.summarize_diagnostic results/diagnose
Reads <folder>/<model>/<setup>/summary.json, writes <folder>/summary.csv and summary.md.
cv_correct / cv_wrong are the honest numbers (thresholds picked on other families); correct_at_cap is in-sample.
"""
import json
import sys
from pathlib import Path

import pandas as pd


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/diagnose")
    rows = []
    for f in sorted(root.glob("*/*/summary.json")):
        model, setup = f.parent.parent.name, f.parent.name
        s = json.loads(f.read_text(encoding="utf-8"))
        if setup == "baseline":
            for k in ("cosine", "cosine+slots"):
                rows.append({"model": "-", "setup": k, "verifier": "-", "correct_at_cap": s[k]["correct"],
                             "cv_correct": None, "cv_wrong": None, "auroc": None, "upper_bound": s.get("upper_bound")})
            continue
        for name, v in (s.get("verifiers") or {}).items():
            if name == "cos":
                continue
            rows.append({"model": model, "setup": setup, "verifier": name, "correct_at_cap": v["correct_at_cap"],
                         "cv_correct": v["cv_correct"], "cv_wrong": v["cv_wrong"], "auroc": v["auroc_all"],
                         "upper_bound": s.get("upper_bound")})
    if not rows:
        raise SystemExit(f"no summary.json under {root}/<model>/<setup>/")
    df = pd.DataFrame(rows).drop_duplicates(subset=["model", "setup", "verifier"], keep="last")
    df.to_csv(root / "summary.csv", index=False)
    (root / "summary.md").write_text("# Diagnostic runs (warm cache, cosine + slots + judge)\n\n"
                                     + df.round(3).to_markdown(index=False) + "\n", encoding="utf-8")
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
