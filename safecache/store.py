"""The database. SQLite holds the entries (readable, easy to add columns); a vector index holds the vectors.
One vector index per partition. Rows are never deleted, only marked dead.

Vector index backends (config: store.backend):
  faiss_cpu  exact inner-product search with FAISS on the CPU (original behaviour)
  torch      exact inner-product search with PyTorch; vectors live in one tensor on the GPU (or CPU)
Both are exact, so they return the same neighbours up to float rounding and tie order.
"""
import json
import sqlite3

import faiss
import numpy as np

from .contract import Dependency

SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    partition_key TEXT NOT NULL,
    tenant_id     TEXT NOT NULL,
    access_scopes TEXT NOT NULL,                  -- JSON list, sorted
    question      TEXT NOT NULL,
    answer        TEXT NOT NULL,
    time_class    TEXT NOT NULL,
    valid_until   TEXT,                           -- ISO time or NULL
    status        TEXT NOT NULL DEFAULT 'live',   -- 'live' or 'dead'
    dead_reason   TEXT,
    sparse        TEXT,                           -- JSON {token_id: weight}; learned scorer only
    centre_dot    REAL                            -- question vector . scorer mean vector; learned scorer only
);
CREATE TABLE IF NOT EXISTS entry_deps (
    entry_id INTEGER NOT NULL,
    doc_id   TEXT NOT NULL,
    version  INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_deps_doc ON entry_deps(doc_id);
"""
BACKENDS = ("faiss_cpu", "torch")


class FaissFlatIndex:
    def __init__(self, dims):
        self.index = faiss.IndexIDMap(faiss.IndexFlatIP(dims))

    def __len__(self):
        return self.index.ntotal

    def add(self, vec, entry_id):
        self.index.add_with_ids(vec.reshape(1, -1), np.array([entry_id], dtype=np.int64))

    def search(self, vec, k):
        scores, ids = self.index.search(vec.reshape(1, -1), k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]


class TorchFlatIndex:
    """Vectors in a preallocated tensor (doubled when full); search = one matrix-vector product + top-k."""

    def __init__(self, dims, device, dtype="fp32", capacity=1024):
        import torch
        from .device import TORCH_DTYPES, sync
        self.torch, self.sync = torch, sync
        self.device, self.dtype = device, TORCH_DTYPES[dtype]
        self.vecs = torch.empty((capacity, dims), device=device, dtype=self.dtype)
        self.ids = np.empty(capacity, dtype=np.int64)
        self.n = 0

    def __len__(self):
        return self.n

    def add(self, vec, entry_id):
        torch = self.torch
        if self.n == self.vecs.shape[0]:
            bigger = torch.empty((2 * self.n, self.vecs.shape[1]), device=self.device, dtype=self.dtype)
            bigger[: self.n] = self.vecs
            self.vecs = bigger
            self.ids = np.resize(self.ids, 2 * self.n)
        self.vecs[self.n] = torch.from_numpy(vec).to(self.device, self.dtype)
        self.ids[self.n] = entry_id
        self.n += 1
        self.sync(self.device)                 # so write timings include the copy to the GPU

    def search(self, vec, k):
        torch = self.torch
        q = torch.from_numpy(vec).to(self.device, self.dtype)
        scores, idx = torch.topk(self.vecs[: self.n] @ q, min(k, self.n))
        scores, idx = scores.float().cpu().numpy(), idx.cpu().numpy()   # .cpu() waits for the GPU
        return [(int(self.ids[i]), float(s)) for i, s in zip(idx, scores)]


class Store:
    def __init__(self, dims, db_path=":memory:", backend="faiss_cpu", device="cpu", dtype="fp32"):
        if backend not in BACKENDS:
            raise ValueError(f"store backend must be one of {BACKENDS}, got {backend!r}")
        self.dims, self.backend, self.device, self.vec_dtype = dims, backend, device, dtype
        self.db = sqlite3.connect(db_path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.indexes = {}                      # partition_key -> vector index

    def _index(self, partition):
        if partition not in self.indexes:      # exact search; swap for HNSW later
            self.indexes[partition] = (FaissFlatIndex(self.dims) if self.backend == "faiss_cpu"
                                       else TorchFlatIndex(self.dims, self.device, self.vec_dtype))
        return self.indexes[partition]

    @staticmethod
    def _vec(embedding):
        return np.ascontiguousarray(embedding, dtype=np.float32).reshape(-1)

    def add(self, partition, req, centre_dot=None):
        sparse = getattr(req, "sparse", None)
        cur = self.db.execute(
            "INSERT INTO entries (partition_key, tenant_id, access_scopes, question, answer, "
            "time_class, valid_until, sparse, centre_dot) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (partition, req.tenant_id, json.dumps(sorted(req.access_scopes)), req.question,
             req.answer, req.time_class, req.valid_until,
             None if sparse is None else json.dumps({str(k): float(v) for k, v in sparse.items()}),
             centre_dot))
        entry_id = cur.lastrowid
        self.db.executemany("INSERT INTO entry_deps VALUES (?, ?, ?)",
                            [(entry_id, d.doc_id, d.version) for d in req.dependencies])
        self.db.commit()
        self._index(partition).add(self._vec(req.embedding), entry_id)
        return entry_id

    def search(self, partition, embedding, k):
        """Nearest saved questions in this partition: list of (entry_id, cosine), best first."""
        index = self.indexes.get(partition)
        if index is None or len(index) == 0:
            return []
        return index.search(self._vec(embedding), k)

    def get(self, entry_id):
        e = dict(self.db.execute("SELECT * FROM entries WHERE id = ?", (entry_id,)).fetchone())
        e["access_scopes"] = json.loads(e["access_scopes"])
        e["sparse"] = None if e["sparse"] is None else {int(k): v for k, v in json.loads(e["sparse"]).items()}
        e["dependencies"] = [Dependency(r["doc_id"], r["version"]) for r in self.db.execute(
            "SELECT doc_id, version FROM entry_deps WHERE entry_id = ?", (entry_id,))]
        return e

    def mark_dead(self, entry_id, reason):
        self.db.execute("UPDATE entries SET status = 'dead', dead_reason = ? WHERE id = ?",
                        (reason, entry_id))
        self.db.commit()


# """The database. SQLite holds the entries (readable, easy to add columns); FAISS holds the vectors.
# One FAISS index per partition. Rows are never deleted, only marked dead."""
# import json
# import sqlite3

# import faiss
# import numpy as np

# from .contract import Dependency

# SCHEMA = """
# CREATE TABLE IF NOT EXISTS entries (
#     id            INTEGER PRIMARY KEY AUTOINCREMENT,
#     partition_key TEXT NOT NULL,
#     tenant_id     TEXT NOT NULL,
#     access_scopes TEXT NOT NULL,                  -- JSON list, sorted
#     question      TEXT NOT NULL,
#     answer        TEXT NOT NULL,
#     time_class    TEXT NOT NULL,
#     valid_until   TEXT,                           -- ISO time or NULL
#     status        TEXT NOT NULL DEFAULT 'live',   -- 'live' or 'dead'
#     dead_reason   TEXT
# );
# CREATE TABLE IF NOT EXISTS entry_deps (
#     entry_id INTEGER NOT NULL,
#     doc_id   TEXT NOT NULL,
#     version  INTEGER NOT NULL
# );
# CREATE INDEX IF NOT EXISTS idx_deps_doc ON entry_deps(doc_id);
# """


# class Store:
#     def __init__(self, dims, db_path=":memory:"):
#         self.dims = dims
#         self.db = sqlite3.connect(db_path)
#         self.db.row_factory = sqlite3.Row
#         self.db.executescript(SCHEMA)
#         self.indexes = {}                      # partition_key -> FAISS index

#     def _index(self, partition):
#         if partition not in self.indexes:      # exact search; swap for HNSW later
#             self.indexes[partition] = faiss.IndexIDMap(faiss.IndexFlatIP(self.dims))
#         return self.indexes[partition]

#     def add(self, partition, req):
#         cur = self.db.execute(
#             "INSERT INTO entries (partition_key, tenant_id, access_scopes, question, answer, "
#             "time_class, valid_until) VALUES (?, ?, ?, ?, ?, ?, ?)",
#             (partition, req.tenant_id, json.dumps(sorted(req.access_scopes)), req.question,
#              req.answer, req.time_class, req.valid_until))
#         entry_id = cur.lastrowid
#         self.db.executemany("INSERT INTO entry_deps VALUES (?, ?, ?)",
#                             [(entry_id, d.doc_id, d.version) for d in req.dependencies])
#         self.db.commit()
#         vec = np.asarray(req.embedding, dtype=np.float32).reshape(1, -1)
#         self._index(partition).add_with_ids(vec, np.array([entry_id], dtype=np.int64))
#         return entry_id

#     def search(self, partition, embedding, k):
#         """Nearest saved questions in this partition: list of (entry_id, cosine), best first."""
#         index = self.indexes.get(partition)
#         if index is None or index.ntotal == 0:
#             return []
#         vec = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
#         scores, ids = index.search(vec, k)
#         return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

#     def get(self, entry_id):
#         e = dict(self.db.execute("SELECT * FROM entries WHERE id = ?", (entry_id,)).fetchone())
#         e["access_scopes"] = json.loads(e["access_scopes"])
#         e["dependencies"] = [Dependency(r["doc_id"], r["version"]) for r in self.db.execute(
#             "SELECT doc_id, version FROM entry_deps WHERE entry_id = ?", (entry_id,))]
#         return e

#     def mark_dead(self, entry_id, reason):
#         self.db.execute("UPDATE entries SET status = 'dead', dead_reason = ? WHERE id = ?",
#                         (reason, entry_id))
#         self.db.commit()