"""Run one experiment from its config: configs/experiments/<name>.yaml.

An experiment config extends a base config (data paths, model paths, device) and adds an `experiment:` block:

  experiment:
    title: "Baseline 1 (warm cache): cosine, top-3 candidates"
    needs: cpu                      # cpu | gpu: what the steps need (gpu steps are skipped with --cpu-only)
    vars:                           # every {name} in the steps; change any of them with --set name=value
      scorers: cosine
      top_k: 3
      out: results/h200_149/warm/w0_baseline_cosine_top3
    steps:
      - module: scripts.eval_scorers_canon         # run as python -m <module>
        args: {config: "{config}", scorers: "{scorers}", top-k: "{top_k}", out: "{out}"}
      - module: scripts.plot_scorers
        args: {dir: "{out}"}

{config} is the experiment file itself, so every step reads the same data paths. An argument whose value is a list, or exactly "{var}" for a
list var, is passed as several values (--tags a b; --set tags=a,b); true is a bare flag; false or null leaves it out. A step may set `needs: gpu`.
Every run writes <vars.out>/experiment_run.json: the resolved commands, vars, git commit and time.

  python -m scripts.run_experiment configs/experiments/w0_baseline_cosine_top3.yaml
  python -m scripts.run_experiment configs/experiments/w2_families_judge.yaml --set top_k=3 --set models=Qwen3-1.7B
  python -m scripts.run_experiment configs/experiments/*.yaml --cpu-only --dry-run      # print what would run
"""
import argparse
import json
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def fill(value, env):
    if isinstance(value, str):
        m = re.fullmatch(r"\{(\w+)\}", value)
        if m and isinstance(env.get(m.group(1)), list):     # "{models}" with a list var -> its items
            return [str(v) for v in env[m.group(1)]]
        return value.format(**env)
    if isinstance(value, list):
        out = []
        for v in value:
            f = fill(v, env)
            out += f if isinstance(f, list) else [f]
        return out
    return value


def to_argv(args, env):
    argv = []
    for key, value in (args or {}).items():
        value = fill(value, env)
        flag = f"--{key}"
        if value is None or value is False or value == "":
            continue
        if value is True:
            argv.append(flag)
        elif isinstance(value, list):
            items = [str(v) for v in value if str(v) != ""]
            if items:
                argv += [flag, *items]
        else:
            argv += [flag, str(value)]
    return argv


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_one(path, sets, cpu_only, dry_run):
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    exp = raw.get("experiment") or {}
    if not exp.get("steps"):
        print(f"!! {path}: no experiment.steps, skipped")
        return True
    env = {k: ("" if v is None else v) for k, v in (exp.get("vars") or {}).items()}
    for s in sets:
        key, _, val = s.partition("=")
        if key not in env:
            print(f"!! {path}: --set {key} is not one of its vars {sorted(env)}; ignored")
            continue
        env[key] = val.split(",") if isinstance(env[key], list) else val     # list vars: --set models=a,b
    env["config"] = str(path)
    print(f"\n=== {Path(path).stem}: {exp.get('title', '')}")
    if cpu_only and exp.get("needs") == "gpu":
        print("   needs a GPU: skipped (--cpu-only)")
        return True
    done, ok = [], True
    for step in exp["steps"]:
        if cpu_only and step.get("needs") == "gpu":
            print(f"   skip (needs a GPU): {step['module']}")
            continue
        cmd = [sys.executable, "-m", step["module"], *to_argv(step.get("args"), env)]
        print("   $", " ".join(shlex.quote(c) for c in cmd[1:]), flush=True)
        if dry_run:
            continue
        t0 = time.perf_counter()
        rc = subprocess.call(cmd, cwd=ROOT)
        done.append({"command": " ".join(shlex.quote(c) for c in ["python", *cmd[1:]]), "rc": rc,
                     "seconds": round(time.perf_counter() - t0, 1)})
        if rc != 0:
            print(f"!! step failed (rc={rc}): {step['module']}")
            ok = False
            if not step.get("allow_fail"):
                break
    if not dry_run and env.get("out"):
        out = ROOT / str(env["out"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "experiment_run.json").write_text(json.dumps(
            {"experiment": str(path), "title": exp.get("title"), "vars": env, "git_commit": git_commit(),
             "finished": datetime.now().isoformat(timespec="seconds"), "ok": ok, "steps": done}, indent=1),
            encoding="utf-8")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+", help="experiment config(s), run in the order given")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="override one of the vars")
    ap.add_argument("--cpu-only", action="store_true", help="skip experiments and steps marked needs: gpu")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    a = ap.parse_args()
    results = {c: run_one(c, a.set, a.cpu_only, a.dry_run) for c in a.configs}
    failed = [c for c, ok in results.items() if not ok]
    print("\n" + ("all experiments finished" if not failed else f"failed: {failed}"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
