"""Check miss_answers.jsonl before benchmarking."""
import json
import sys
from collections import Counter
from pathlib import Path

rows = [json.loads(line) for line in
        Path("data/processed/miss_answers.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()]
acl_docs = {json.loads(line)["doc_id"] for line in
            Path("data/processed/acl.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line).get("type") == "doc"}

errors = []
qids = {row["qid"] for row in rows}
questions = Counter(question.lower().strip() for row in rows
                    for question in [row["question"], *row.get("paraphrases", [])])
answers = Counter(row["answer"].strip() for row in rows)

for row in rows:
    if not row.get("doc_ids"):
        errors.append(f'{row["qid"]}: no doc_ids')
    for doc_id in row.get("doc_ids", []):
        if doc_id not in acl_docs:
            errors.append(f'{row["qid"]}: unknown doc_id {doc_id}')
    parent = row.get("hard_negative_of")
    if parent and parent not in qids:
        errors.append(f'{row["qid"]}: unknown hard_negative_of {parent}')
    if answers[row["answer"].strip()] > 1:
        errors.append(f'{row["qid"]}: answer text is not unique')

for question, count in questions.items():
    if count > 1:
        errors.append(f"Duplicate question text: {question}")

if errors:
    print("\n".join(errors))
    sys.exit(1)

print(f"OK: {len(rows)} question groups, {sum(questions.values())} queries")