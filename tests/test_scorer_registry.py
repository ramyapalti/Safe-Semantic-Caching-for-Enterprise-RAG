import json

import numpy as np
import pytest

from scripts import scorer_registry as R


def test_selectors(tmp_path):
    assert R.resolve("all") == R.ALL
    assert R.resolve("shortlist") == R.SHORTLIST
    f = tmp_path / "top.json"
    f.write_text(json.dumps({"top": ["cosine+slots", "learned LR+slots"]}))
    assert R.resolve(f"cosine,@{f},cosine+slots") == ["cosine", "cosine+slots", "learned LR+slots"]
    with pytest.raises(SystemExit):
        R.resolve("no such scorer")


def test_aliases_resolve():
    assert R.canonical("learned dense-only") in R.ALL
    assert all(R.canonical(n) in R.ALL for n in R.SHORTLIST)


def test_top3_is_prefix_of_top5():
    """Top-3 candidates are the first 3 of the top-5, so judge scores saved for k = 5 cover k = 3."""
    rng = np.random.default_rng(0)
    D = rng.random((40, 40))
    canon, queries = list(range(0, 40, 2)), list(range(1, 40, 2))
    q5, t5 = R.candidates(D, canon, queries, 5)
    q3, t3 = R.candidates(D, canon, queries, 3)
    assert (q3 == q5).all() and (t3 == t5[:, :3]).all()


def test_split_canonical():
    canon, queries = R.split_canonical(np.array(["a", "a", "b", "c", "b"]))
    assert canon == [0, 2, 3] and queries == [1, 4]
