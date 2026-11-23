# import yaml


# def load_config(path="configs/default.yaml"):
#     with open(path, encoding="utf-8") as f:
#         return yaml.safe_load(f)


"""Load YAML configs. A config may say `extends: other.yaml` to start from another file and override parts."""
import copy
from pathlib import Path

import yaml


def _merge(base, override):
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path="configs/default.yaml"):
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("extends", None)
    if parent:
        cfg = _merge(load_config(path.parent / parent), cfg)
    return cfg


def apply_overrides(cfg, device=None, dtype=None, store=None):
    """Fill GPU-related defaults (so old configs keep working) and apply command-line choices."""
    runtime = cfg.setdefault("runtime", {})
    runtime.setdefault("device", "auto")
    runtime.setdefault("dtype", "fp32")
    st = cfg.setdefault("store", {})
    st.setdefault("backend", "faiss_cpu")
    st.setdefault("dtype", "fp32")
    if device:
        runtime["device"] = device
    if dtype:
        runtime["dtype"] = dtype
    if store:
        st["backend"] = store
    return cfg