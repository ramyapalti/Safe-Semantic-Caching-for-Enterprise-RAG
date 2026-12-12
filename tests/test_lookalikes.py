"""The automatic family check: look-alikes are found from cached entries with close questions and
different answers, and a candidate is rejected when the new question leans towards a look-alike."""
import numpy as np

from safecache.lookalikes import LookalikeCheck

# phrasings 0-1: answer group 0 ("March"), 2-3: group 1 ("April"), 4: group 2 (unrelated)
SPARSE = [
    {"urea": 0.3, "price": 0.2, "march": 0.4},
    {"urea": 0.3, "cost": 0.2, "march": 0.4},
    {"urea": 0.3, "price": 0.2, "april": 0.4},
    {"urea": 0.3, "cost": 0.2, "april": 0.4},
    {"potash": 0.3, "exports": 0.3},
]
GROUP = [0, 0, 1, 1, 2]
SIM = np.full((5, 5), 0.3)
SIM[:4, :4] = 0.9
np.fill_diagonal(SIM, 1.0)


def make():
    return LookalikeCheck(SIM, SPARSE, GROUP, near=0.75, min_w=0.05)


def test_rejects_candidate_when_query_names_the_lookalike_detail():
    april_query = {"urea": 0.3, "price": 0.2, "april": 0.4}
    ok, why = make().check(april_query, cand=0)
    assert not ok and why == 1


def test_accepts_a_paraphrase_of_the_candidate():
    march_query = {"how": 0.01, "urea": 0.3, "cost": 0.2, "march": 0.4}
    assert make().check(march_query, cand=0)[0]


def test_needs_the_lookalike_in_the_cache():
    # the blind spot: with the April entries evicted (or never saved) the check cannot know about them
    alive = np.array([True, True, False, False, True])
    april_query = {"urea": 0.3, "price": 0.2, "april": 0.4}
    assert make().check(april_query, cand=0, alive=alive)[0]


def test_query_itself_never_counts_as_a_lookalike():
    # warm-cache evaluation: the query is phrasing 2 and must not reveal its own group
    alive = np.array([True, True, True, False, True])
    assert make().check(SPARSE[2], cand=0, exclude=2, alive=alive)[0]
