"""Experiment and analysis scripts, run from the repo root as `python -m scripts.<name>`.

The library lives in src/safecache. `pip install -e .` installs it; this line also makes
`python -m scripts.<name>` work from a plain checkout without installing.
"""
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
