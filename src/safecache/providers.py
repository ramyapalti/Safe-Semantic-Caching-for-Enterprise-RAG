"""Fake stand-ins for systems we don't have: permissions, document versions, and the RAG pipeline."""
import json


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize(question):
    return " ".join(question.lower().split())


class AuthProvider:
    """Who can see what. Reads users and documents from acl.jsonl."""

    def __init__(self, acl_path):
        rows = read_jsonl(acl_path)
        self.users = {r["user_id"]: r for r in rows if r["type"] == "user"}
        self.docs = {r["doc_id"]: r for r in rows if r["type"] == "doc"}

    def user(self, user_id):
        return self.users[user_id]

    def access_scopes(self, user_id):
        return set(self.users[user_id]["access_scopes"])

    def scopes_can_read(self, tenant_id, scopes, doc_id):
        """Can someone in this tenant with these scopes read this document?"""
        d = self.docs.get(doc_id)
        return d is not None and d["tenant_id"] == tenant_id and bool(set(d["allowed_scopes"]) & set(scopes))

    def can_read(self, user_id, doc_id):
        u = self.users.get(user_id)
        return u is not None and self.scopes_can_read(u["tenant_id"], u["access_scopes"], doc_id)

    def revoke(self, user_id, scope):
        """Test helper: take a scope away from a user."""
        u = self.users[user_id]
        u["access_scopes"] = [s for s in u["access_scopes"] if s != scope]


class VersionProvider:
    """Current version of each document. Starts from acl.jsonl."""

    def __init__(self, acl_path):
        self.versions = {r["doc_id"]: r["version"] for r in read_jsonl(acl_path) if r["type"] == "doc"}
        self.deleted = set()

    def current_version(self, doc_id):
        return self.versions[doc_id]

    def is_current(self, doc_id, version):
        return doc_id in self.versions and doc_id not in self.deleted and self.versions[doc_id] == version

    def update(self, doc_id, revision):
        """Test/benchmark helper: a newer version of the document was published."""
        self.versions[doc_id] = max(self.versions[doc_id], revision)

    def delete(self, doc_id):
        self.deleted.add(doc_id)


class MissAnswerTable:
    """Stands in for the RAG pipeline: on a miss, return a prepared answer and a fixed cost."""

    def __init__(self, path, latency_seconds):
        rows = read_jsonl(path)
        self.by_qid = {r["qid"]: r for r in rows}
        self.by_question = {normalize(r["question"]): r for r in rows}
        self.latency = latency_seconds

    def answer_for(self, question):
        return self.by_question[normalize(question)]

    def answer_for_qid(self, qid):
        return self.by_qid[qid]

    def miss_latency_seconds(self):
        return self.latency