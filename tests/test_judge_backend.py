"""Judge backends: tests that need no model download."""
import hashlib

import pytest

torch = pytest.importorskip("torch")
judge_mod = pytest.importorskip("safecache.judge")


def test_prompt_id_unchanged():
    """The prompt text is part of every cached judge score. Changing it silently would reuse stale scores.
    34cc415d76 is the id of the original judge prompt (no domain hint)."""
    pid = hashlib.sha256((judge_mod.SYSTEM + judge_mod.USER).encode()).hexdigest()[:10]
    assert pid == "34cc415d76"


def test_make_judge_rejects_unknown_backend():
    with pytest.raises(ValueError):
        judge_mod.make_judge("any/model", backend="tensorrt")


def test_hf_quant_needs_cuda():
    pytest.importorskip("transformers")
    with pytest.raises((ValueError, OSError)):          # ValueError before any download; OSError if offline
        judge_mod.Judge("Qwen/Qwen3-0.6B", device="cpu", quant="int8")
