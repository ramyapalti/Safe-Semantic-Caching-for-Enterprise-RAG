"""Inputs and outputs of the three cache operations. Mirrors contract.json."""
from dataclasses import dataclass
from typing import Optional

TIME_CLASSES = ("volatile", "static", "relative", "anchored")
MISS_REASONS = ("no_match", "scorer_reject", "expired", "judge_reject", "stale_source",
                "access_changed", "bypass", "timeout", "error")
REJECT_REASONS = ("stale_source", "access_changed", "invalid_entry", "error")


@dataclass
class Scope:
    tenant_id: str
    user_id: str
    role: str
    access_scopes: list


@dataclass
class Dependency:          # a document an answer was built from, at a specific version
    doc_id: str
    version: int


# ---- lookup ----
@dataclass
class LookupRequest:
    question: str
    embedding: object      # 1024 floats, normalized (numpy array)
    scope: Scope
    request_time: str      # ISO time; this is "now" for the cache
    embedding_revision: str = "bge-m3-v1"
    authorization_revision: str = "0"
    context_version: str = "v1"
    sparse: Optional[dict] = None    # BGE-M3 token weights {token_id: weight}; needed by the learned scorer


@dataclass
class Candidate:
    answer: str
    dependencies: list
    valid_until: Optional[str]
    score: float                       # the score the decision was made on (cosine, or match probability)
    question: Optional[str] = None
    cosine: Optional[float] = None


@dataclass
class LookupResult:
    status: str
    candidate: Optional[Candidate] = None
    miss_reason: Optional[str] = None
    best_score: Optional[float] = None


# ---- write ----
@dataclass
class WriteRequest:
    question: str
    answer: str
    embedding: object
    dependencies: list     # list[Dependency]
    tenant_id: str
    access_scopes: list
    time_class: str
    valid_until: Optional[str] = None
    sparse: Optional[dict] = None


@dataclass
class WriteResult:
    status: str                         # "STORED" or "REJECTED"
    reject_reason: Optional[str] = None


# ---- invalidate ----
@dataclass
class InvalidateEvent:
    tenant_id: str
    doc_id: str
    change_type: str       # "update", "delete" or "revoke"
    revision: int
    event_id: str


@dataclass
class Ack:
    applied: bool
    effective_revision: int
    affected_count: int
    status: str = "ACK"