"""Benchmark v2: one fact per qid, declared look-alikes, new families from split rows, no-answer probes.
  python -m scripts.patch_benchmark && python scripts/check_questions.py
"""
import json
import shutil
from pathlib import Path

SRC = Path("data/processed/miss_answers.jsonl")
PROBES = Path("data/processed/probes.jsonl")

LINK = {"q118": "q117", "q112": "q109", "q109": "q107", "q110": "q121", "q119": "q121",
        "q045": "q095", "q085": "q040"}

EDIT = {
    "q015": {"paraphrases": ["[Q-8534ffec]",
                             "[Q-d19f5697]"],
             "answer": "[A-7e44436e]"},
    "q026": {"paraphrases": ["[Q-7080e596]",
                             "[Q-5ef112a1]"],
             "answer": "[A-a04d6c7d]"},
    "q066": {"answer": "[A-73040457]"},
    "q070": {"paraphrases": ["[Q-0f054f14]",
                             "[Q-9b98c7e4]"],
             "answer": "[A-a28e9ad5]"},
    "q071": {"answer": "[A-173f4d63]"},
    "q083": {"question": "[Q-bbcdba7c]",
             "paraphrases": ["[Q-b27f2aa0]",
                             "[Q-d9568665]"],
             "answer": "[A-27828343]"},
    "q090": {"question": "[Q-72851c66]",
             "answer": "[A-df777d34]"},
    "q091": {"paraphrases": ["[Q-9a85a099]"],
             "answer": "[A-9923d821]"},
    "q097": {"answer": "[A-a1a66d4a]"},
    "q103": {"paraphrases": ["[Q-c9c174c8]",
                             "[Q-fa04faf9]"],
             "answer": "[A-3b2fb80e]"},
    "q109": {"paraphrases": ["[Q-01dd7902]"],
             "answer": "[A-a14c25b0]"},
    "q116": {"answer": "[A-19d09f3b]"},
    "q118": {"paraphrases": ["[Q-f58ef4c2]", "[Q-65a72f23]"],
             "answer": "[A-63f02c35]"},
    "q123": {"paraphrases": ["[Q-98c8dafe]",
                             "[Q-379626c6]"],
             "answer": "[A-75033526]"},
    "q131": {"paraphrases": ["[Q-964816f3]",
                             "[Q-fb49b237]"],
             "answer": "[A-f209ff24]"},
}

NEW = {
    "q135": {"parent": "q118", "question": "[Q-6eeb4275]",
             "paraphrases": ["[Q-ee93dab7]",
                             "[Q-0bbb0f2c]"],
             "answer": "[A-19651b52]"},
    "q136": {"parent": "q131", "question": "[Q-07ba7910]",
             "paraphrases": ["[Q-83047beb]",
                             "[Q-b1ef19c0]"],
             "answer": "[A-52cd787f]"},
    "q137": {"parent": "q083", "question": "[Q-389ea4af]",
             "paraphrases": ["[Q-52b90afb]",
                             "[Q-23b12d99]"],
             "answer": "[A-3b7fbe1d]"},
    "q138": {"parent": "q123", "question": "[Q-34d0488f]",
             "paraphrases": ["[Q-ffe8a0da]",
                             "[Q-f8e1158e]"],
             "answer": "[A-51fc2354]"},
    "q139": {"parent": "q103", "question": "[Q-8b6e741a]",
             "paraphrases": ["[Q-fac21271]",
                             "[Q-ea987f61]"],
             "answer": "[A-1ccdd86b]"},
    "q140": {"parent": "q109", "question": "[Q-9063fa47]",
             "paraphrases": ["[Q-092ef658]",
                             "[Q-13f5ba80]"],
             "answer": "[A-a0dcfe66]"},
    "q141": {"parent": "q091", "question": "[Q-5ff5fa01]",
             "paraphrases": ["[Q-2dfce332]",
                             "[Q-e5810298]"],
             "answer": "[A-3ed5e2cc]"},
    "q142": {"parent": "q015", "question": "[Q-1d4f24c9]",
             "paraphrases": ["[Q-261005c7]",
                             "[Q-3a0a4d5c]"],
             "answer": "[A-05c0289c]"},
    "q143": {"parent": "q026", "question": "[Q-6eff4a32]",
             "paraphrases": ["[Q-587500ca]",
                             "[Q-b49d3056]"],
             "answer": "[A-b8791868]"},
    "q144": {"parent": "q070", "question": "[Q-aff1307d]",
             "paraphrases": ["[Q-6ac0a832]",
                             "[Q-012c9740]"],
             "answer": "[A-da8e7859]"},
    "q145": {"parent": "q071", "question": "[Q-93902fa2]",
             "paraphrases": ["[Q-7743a6af]",
                             "[Q-1222ed48]"],
             "answer": "[A-f125f84c]"},
    "q146": {"parent": "q066", "question": "[Q-cfd8449f]",
             "paraphrases": ["[Q-c7aa99a7]",
                             "[Q-4d445bc2]"],
             "answer": "[A-4c8b5bc6]"},
    "q147": {"parent": "q097", "question": "[Q-24d40b23]",
             "paraphrases": ["[Q-ffc8ed46]",
                             "[Q-47f53475]"],
             "answer": "[A-70a569a6]"},
    "q148": {"parent": "q116", "question": "[Q-56ca1b1f]",
             "paraphrases": ["[Q-1fdd2530]",
                             "[Q-4435eb97]"],
             "answer": "[A-6c72a16e]"},
    "q149": {"parent": "q090", "question": "[Q-745494db]",
             "paraphrases": ["[Q-6a8f117f]",
                             "[Q-5aa07bd2]"],
             "answer": "[A-36a5afcf]"},
}

PROBE_ROWS = [  # answer is NOT in the cache: every hit is wrong
    ("p001", "[Q-da83df4f]", "q005"),
    ("p002", "[Q-57c51810]", "q034"),
    ("p003", "[Q-1840a1ce]", "q037"),
    ("p004", "[Q-a355a734]", "q007"),
    ("p005", "[Q-6d782f01]", "q045"),
    ("p006", "[Q-dad92f6f]", "q035"),
    ("p007", "[Q-fa4189bf]", "q086"),
    ("p008", "[Q-7117d359]", "q113"),
    ("p009", "[Q-3a3ebf3a]", "q030"),
    ("p010", "[Q-76115ac8]", "q018"),
    ("p011", "[Q-caa0015f]", "q112"),
    ("p012", "[Q-3013d2ff]", "q029"),
    ("p013", "[Q-d0cd3ff6]", "q095"),
]


def main():
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    by = {r["qid"]: r for r in rows}
    if any(q in by for q in NEW):
        raise SystemExit("patch already applied")
    shutil.copy(SRC, SRC.with_name("miss_answers.v1.jsonl"))
    for q, fields in EDIT.items():
        by[q].update(fields)
    for q, parent in LINK.items():
        by[q]["hard_negative_of"] = parent
    for q, r in NEW.items():
        parent = by[r.pop("parent")]
        rows.append({"qid": q, **r, "doc_ids": parent["doc_ids"], "hard_negative_of": parent["qid"],
                     "source": "split-v2"})
    SRC.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    PROBES.write_text("".join(json.dumps({"qid": q, "question": t, "probe_of": p}, ensure_ascii=False) + "\n"
                              for q, t, p in PROBE_ROWS), encoding="utf-8")
    print(f"{len(rows)} rows ({len(NEW)} new), {len(PROBE_ROWS)} probes; backup at miss_answers.v1.jsonl")


if __name__ == "__main__":
    main()