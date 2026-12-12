"""Find look-alike families from the cache itself: no labels, no word list, no language rules.

Two cached entries are look-alikes when their questions are close (dense cosine >= `near`) but their
answers differ. Entries with the same answer form one group, so a group that holds several phrasings
has a stable core: the tokens every phrasing uses.

What separates group A from a look-alike group B:
  sep(A, B) = tokens in the core of A that never appear in any phrasing of B   (e.g. "March")
  sep(B, A) = tokens in the core of B that never appear in any phrasing of A   (e.g. "April")

At lookup, a candidate from group A is rejected when the new question leans towards a look-alike B:
the BGE-M3 sparse weight of its tokens in sep(B, A) is larger than the weight of its tokens in sep(A, B).

Tokens are BGE-M3 sparse tokens (multilingual subwords with learned weights). Tokens below `min_w`
are ignored; the sparse head already gives function words near-zero weight, so no stop-word list
is needed. This is a cheap, label-free stand-in for hand-written slot rules: it learns which details
matter from the answers already in the cache.
"""
from collections import defaultdict

import numpy as np


class LookalikeCheck:
    def __init__(self, sim, sparse, group, near=0.75, min_w=0.05):
        """sim: n x n dense cosine between cached phrasings. sparse: per phrasing {token: weight}.
        group: per phrasing, an id that is equal exactly when two phrasings have the same answer."""
        self.sim, self.near, self.min_w = sim, near, min_w
        self.group = np.asarray(group)
        self.toks = [{t for t, w in s.items() if w >= min_w} for s in sparse]
        self.members = defaultdict(list)
        for k, g in enumerate(self.group):
            self.members[g].append(k)

    def _core_all(self, members):
        sets = [self.toks[m] for m in members]
        return set.intersection(*sets), set.union(*sets)

    def _in(self, g, exclude, alive):
        return [m for m in self.members[g] if m != exclude and (alive is None or alive[m])]

    def lookalikes(self, g, exclude=None, alive=None):
        """Groups whose phrasings come within `near` of group g's phrasings. Only phrasings in the cache
        count: `alive` marks them (None: all), and `exclude` (the query itself) never does."""
        mine = self._in(g, exclude, alive)
        if not mine:
            return []
        close = (self.sim[mine] >= self.near).any(0)
        close[mine] = False
        if exclude is not None:
            close[exclude] = False
        if alive is not None:
            close &= alive
        return sorted({self.group[k] for k in np.flatnonzero(close)} - {g})

    def check(self, query_sparse, cand, exclude=None, alive=None):
        """(accept, look-alike group that caused a rejection or None). `exclude`: the query's own
        index when it is also a phrasing in the matrices (warm-cache evaluation), so it never helps.
        `alive`: boolean mask of the phrasings currently in the cache (None: all of them)."""
        g = self.group[cand]
        mine = self._in(g, exclude, alive) or [cand]
        core_a, all_a = self._core_all(mine)
        q = {t: w for t, w in query_sparse.items() if w >= self.min_w}
        for h in self.lookalikes(g, exclude, alive):
            theirs = self._in(h, exclude, alive)
            if not theirs:
                continue
            core_b, all_b = self._core_all(theirs)
            towards_b = sum(q.get(t, 0.0) for t in core_b - all_a)
            towards_a = sum(q.get(t, 0.0) for t in core_a - all_b)
            if towards_b > towards_a:
                return False, h
        return True, None
