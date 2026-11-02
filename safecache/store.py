"""The database. SQLite holds the entries (readable, easy to add columns); FAISS holds the vectors.
One FAISS index per partition. Rows are never deleted, only marked dead."""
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
    dead_reason   TEXT
);
CREATE TABLE IF NOT EXISTS entry_deps (
    entry_id INTEGER NOT NULL,
    doc_id   TEXT NOT NULL,
    version  INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_deps_doc ON entry_deps(doc_id);
"""


class Store:
    def __init__(self, dims, db_path=":memory:"):
        self.dims = dims
        self.db = sqlite3.connect(db_path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.indexes = {}                      # partition_key -> FAISS index

    def _index(self, partition):
        if partition not in self.indexes:      # exact search; swap for HNSW later
            self.indexes[partition] = faiss.IndexIDMap(faiss.IndexFlatIP(self.dims))
        return self.indexes[partition]

    def add(self, partition, req):
        cur = self.db.execute(
            "INSERT INTO entries (partition_key, tenant_id, access_scopes, question, answer, "
            "time_class, valid_until) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (partition, req.tenant_id, json.dumps(sorted(req.access_scopes)), req.question,
             req.answer, req.time_class, req.valid_until))
        entry_id = cur.lastrowid
        self.db.executemany("INSERT INTO entry_deps VALUES (?, ?, ?)",
                            [(entry_id, d.doc_id, d.version) for d in req.dependencies])
        self.db.commit()
        vec = np.asarray(req.embedding, dtype=np.float32).reshape(1, -1)
        self._index(partition).add_with_ids(vec, np.array([entry_id], dtype=np.int64))
        return entry_id

    def search(self, partition, embedding, k):
        """Nearest saved questions in this partition: list of (entry_id, cosine), best first."""
        index = self.indexes.get(partition)
        if index is None or index.ntotal == 0:
            return []
        vec = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        scores, ids = index.search(vec, k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def get(self, entry_id):
        e = dict(self.db.execute("SELECT * FROM entries WHERE id = ?", (entry_id,)).fetchone())
        e["access_scopes"] = json.loads(e["access_scopes"])
        e["dependencies"] = [Dependency(r["doc_id"], r["version"]) for r in self.db.execute(
            "SELECT doc_id, version FROM entry_deps WHERE entry_id = ?", (entry_id,))]
        return e

    def mark_dead(self, entry_id, reason):
        self.db.execute("UPDATE entries SET status = 'dead', dead_reason = ? WHERE id = ?",
                        (reason, entry_id))
        self.db.commit()