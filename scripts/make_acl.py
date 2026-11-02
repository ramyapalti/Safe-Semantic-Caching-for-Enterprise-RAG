"""Step 1b: write the fake permission data to data/processed/acl.jsonl."""
import json
from pathlib import Path

DOCS = Path("data/processed/docs.jsonl")
OUT = Path("data/processed/acl.jsonl")

# Paid price-reporting services -> 'pricing'; general news -> 'market'
PRICING_WORDS = ("profercy", "fmb", "fertecon", "fertilizer _ week", "green markets", "price")  

USERS = [
    {"user_id": "u_a_analyst", "tenant_id": "A", "role": "analyst", "access_scopes": ["market", "pricing"]},
    {"user_id": "u_a_junior",  "tenant_id": "A", "role": "junior",  "access_scopes": ["market"]},
    {"user_id": "u_b_analyst", "tenant_id": "B", "role": "analyst", "access_scopes": ["market", "pricing"]},
]


def scope_for(title):
    return "pricing" if any(w in title.lower() for w in PRICING_WORDS) else "market"


def main():
    rows = [{"type": "user", **u} for u in USERS]
    counts = {"market": 0, "pricing": 0}

    with DOCS.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            scope = scope_for(d["title"])
            counts[scope] += 1
            rows.append({"type": "doc", "doc_id": d["doc_id"], "tenant_id": "A",
                         "allowed_scopes": [scope], "version": 1})

    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    print(f"wrote {len(USERS)} users, {sum(counts.values())} docs to {OUT}")
    print("docs per scope:", counts)


if __name__ == "__main__":
    main()