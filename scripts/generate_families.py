"""Generate question families (question, paraphrases, look-alikes) from any document set.

For each passage dense in facts, a local LLM writes one family as JSON:
  question     a factual question answered by a specific value in the passage, with its frame
  paraphrases  3 rewordings that ask for exactly the same fact (same frame)
  lookalikes   2 questions that change exactly ONE frame slot (subject, attribute, time, place or a
               qualifier) so the answer differs; each with its own answer from the passage and 2
               paraphrases
The prompt and its worked example are domain-neutral, so this works for any corpus in docs.jsonl
format (doc_id, title, text).

Automatic checks drop families or look-alikes that fail:
  grounded     every number in an answer appears in the passage (or most answer words do)
  different    a look-alike's answer differs from the main answer
  unique       no question or answer text repeats anywhere in the existing or generated data
               (answers must be unique because wrong hits are detected by answer text)
Rows come out in miss_answers.jsonl format with source="generated", so they can be appended to a
question file after a person checks the review file.

Usage:
  python -m scripts.generate_families --passages 30
  python -m scripts.generate_families --passages 5 --out data/generated/try.jsonl   # quick look
"""
import argparse
import json
import random
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from safecache.config import load_config
from safecache.frames import SLOTS, normalize as normalize_frame, normalize_pair, pair_messages
from safecache.llm import ChatLLM, parse_json
from safecache.providers import normalize, read_jsonl
from scripts.eval_scorers import phrasings, pick_device

SYSTEM = ("You write test questions for a question-answering cache. Every question must be answerable "
          "from the passage alone, and must name everything needed to know what it asks (who or what, "
          "when, where), so that it makes sense to someone who has not seen the passage.")

EXAMPLE_PASSAGE = ("Northwind Foods reported net sales of $412 million for the second quarter of 2021, up "
                   "from $371 million a year earlier. First-quarter 2021 net sales were $389 million. The "
                   "company's European unit sold $96 million in the second quarter, while its Asian unit sold "
                   "$58 million.")
EXAMPLE_FAMILY = {
    "question": "[Q-ff22a629]",
    "answer": "$412 million",
    "frame": {"topic": "company earnings", "subject": ["Northwind Foods"], "attribute": "net sales",
              "time": "Q2 2021", "place": None, "qualifiers": []},
    "paraphrases": ["How much did Northwind Foods sell in Q2 2021?",
                    "Northwind Foods' second-quarter 2021 net sales came to how much?",
                    "What were Northwind Foods' net sales for April to June 2021?"],
    "lookalikes": [
        {"question": "[Q-48e3e6be]",
         "answer": "$389 million", "changed_slot": "time",
         "paraphrases": ["How much did Northwind Foods sell in Q1 2021?",
                         "Northwind Foods' first-quarter 2021 net sales came to how much?"]},
        {"question": "[Q-d6ff47c9]",
         "answer": "$96 million", "changed_slot": "subject",
         "paraphrases": ["How much did Northwind Foods' European business sell in Q2 2021?",
                         "Second-quarter 2021 sales of Northwind Foods' European unit were how much?"]},
    ],
}
USER = ("Passage (from \"{title}\"):\n{passage}\n\n"
        "Write one question family as a JSON object with these keys:\n"
        "- question: one factual question answered by a specific value in the passage. Ask about what the "
        "passage reports (events, figures, prices, decisions, dates of events). Do not ask about the "
        "document itself (its title, subject line, sender, recipients, file name or when it was sent). "
        "Name the main entity, the place and the period, so the question is clear without the passage.\n"
        "- answer: the short answer, copied from the passage.\n"
        "- frame: topic, subject (list), attribute, time, place, qualifiers (list) of the question.\n"
        "- paraphrases: 3 rewordings that ask for exactly the same fact. Make them clearly different "
        "from the question and from each other: use synonyms, change the sentence structure, write out "
        "or shorten names where natural. Keep every detail of the question and add no new detail.\n"
        "- lookalikes: 2 questions that reuse most words of the question but change exactly one detail "
        "(the subject, the attribute, the time, the place or a qualifier), so that the correct answer is "
        "a DIFFERENT value that the passage also gives. Give question, answer, changed_slot and "
        "2 paraphrases for each.\n"
        "Return only the JSON object.")


def messages(title, passage):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER.format(title="Quarterly report", passage=EXAMPLE_PASSAGE)},
            {"role": "assistant", "content": json.dumps(EXAMPLE_FAMILY)},
            {"role": "user", "content": USER.format(title=title, passage=passage)}]


# ---------------------------------------------------------------- passages
HEADER = re.compile(r"^\s*(from|to|cc|bcc|sent|date|subject|de|à|objet|envoyé|von|an|betreff|gesendet)\s*:", re.I)
SELF_REFERENCE = re.compile(r"\b(passage|the text|the document|this document|the email|this email|the e-mail|"
                            r"the article|according to the)\b", re.I)


def split_paragraphs(text):
    return [p.strip() for p in re.split(r"\n\s*\n|\n(?=[A-Z])", text) if p.strip()]


def boilerplate(docs, min_docs=3):
    """Paragraphs and lines that repeat across several documents: footers, disclaimers, contact blocks."""
    seen = Counter()
    for d in docs:
        units = {" ".join(u.split()).lower() for u in split_paragraphs(d["text"]) + d["text"].splitlines() if len(u.strip()) > 20}
        seen.update(units)
    return {u for u, n in seen.items() if n >= min_docs}


def clean_text(text, common):
    """Drop email header lines and boilerplate lines or paragraphs."""
    lines = [ln for ln in text.splitlines()
             if not HEADER.match(ln) and " ".join(ln.split()).lower() not in common]
    paras = split_paragraphs("\n".join(lines))
    return "\n\n".join(p for p in paras if " ".join(p.split()).lower() not in common)


def passages_from(doc, min_chars=500, max_chars=1400, common=frozenset()):
    paras = split_paragraphs(clean_text(doc["text"], common))
    chunk, out = "", []
    for p in paras:
        if len(chunk) + len(p) > max_chars and len(chunk) >= min_chars:
            out.append(chunk)
            chunk = ""
        chunk = f"{chunk}\n{p}".strip()
    if len(chunk) >= min_chars:
        out.append(chunk[:max_chars])
    return out


def fact_density(text):
    """Numbers and capitalised words per 100 characters: a domain-neutral sign of concrete facts."""
    nums = len(re.findall(r"\d+(?:[.,]\d+)?", text))
    caps = len(re.findall(r"\b[A-Z][a-z]+", text))
    return (2 * nums + caps) / max(len(text), 1) * 100


# ---------------------------------------------------------------- checks
def numbers(text):
    return {n.replace(",", "") for n in re.findall(r"\d+(?:[.,]\d+)*", text)}


def grounded(answer, passage):
    nums = numbers(answer)
    if nums:
        return nums <= numbers(passage)
    words = [w for w in re.findall(r"[a-z]{3,}", answer.lower())]
    return bool(words) and sum(w in passage.lower() for w in words) / len(words) >= 0.6


def clean_list(v, n):
    return [s.strip() for s in (v or []) if isinstance(s, str) and s.strip()][:n]


def build_family(js, passage, seen_q, seen_a):
    """Validated (base, [lookalikes]) or (None, reason)."""
    if not isinstance(js, dict):
        return None, "not_json"
    q, a = str(js.get("question") or "").strip(), str(js.get("answer") or "").strip()
    paras = clean_list(js.get("paraphrases"), 3)
    if not q or not a or len(paras) < 2:
        return None, "missing_fields"
    if any(SELF_REFERENCE.search(t) for t in [q, *paras]):
        return None, "refers_to_source"
    if not grounded(a, passage):
        return None, "answer_not_in_passage"
    texts = [q, *paras]
    if len({normalize(t) for t in texts}) < len(texts) or any(normalize(t) in seen_q for t in texts):
        return None, "duplicate_question"
    if normalize(a) in seen_a:
        return None, "duplicate_answer"
    base = {"question": q, "paraphrases": paras, "answer": a, "frame": normalize_frame(js.get("frame"))}
    looks, reasons = [], []
    used_q = {normalize(t) for t in texts}
    used_a = {normalize(a)}
    for la in js.get("lookalikes") or []:
        if not isinstance(la, dict):
            reasons.append("lookalike_not_json")
            continue
        lq, lans = str(la.get("question") or "").strip(), str(la.get("answer") or "").strip()
        lp = clean_list(la.get("paraphrases"), 2)
        slot = str(la.get("changed_slot") or "").strip().lower()
        ltexts = [lq, *lp]
        if not lq or not lans or not lp:
            reasons.append("lookalike_missing_fields")
        elif any(SELF_REFERENCE.search(t) for t in ltexts):
            reasons.append("lookalike_refers_to_source")
        elif slot not in SLOTS:
            reasons.append("lookalike_bad_slot")
        elif not grounded(lans, passage):
            reasons.append("lookalike_answer_not_in_passage")
        elif normalize(lans) in used_a or normalize(lans) in seen_a:
            reasons.append("lookalike_same_answer")
        elif any(normalize(t) in used_q or normalize(t) in seen_q for t in ltexts) \
                or len({normalize(t) for t in ltexts}) < len(ltexts):
            reasons.append("lookalike_duplicate_question")
        else:
            looks.append({"question": lq, "paraphrases": lp, "answer": lans, "changed_slot": slot})
            used_q |= {normalize(t) for t in ltexts}
            used_a.add(normalize(lans))
    return (base, looks, reasons), None


def check_family(llm, base, looks, rejected):
    """Paired frame comparison: keep paraphrases the model calls the same information, keep look-alikes
    it calls different (and record which slots differ). Returns (base, looks, None) or (None, None, reason)."""
    pairs = [(base["question"], p) for p in base["paraphrases"]]
    pairs += [(base["question"], la["question"]) for la in looks]
    pairs += [(la["question"], p) for la in looks for p in la["paraphrases"]]
    res = [normalize_pair(parse_json(o)) for o in
           llm.generate([pair_messages(a, b) for a, b in pairs], max_new_tokens=100, batch_size=8)]
    k = 0
    keep = []
    for p in base["paraphrases"]:
        r = res[k]; k += 1
        if r and r["same_information"]:
            keep.append(p)
        else:
            rejected["check_paraphrase_not_same"] += 1
    if len(keep) < 2:
        return None, None, "check_too_few_paraphrases"
    base = {**base, "paraphrases": keep, "topic": (res[0] or {}).get("topic", "")}
    verdicts = res[k:k + len(looks)]
    k += len(looks)
    kept_looks = []
    for la, v in zip(looks, verdicts):
        la_res = res[k:k + len(la["paraphrases"])]
        k += len(la["paraphrases"])
        if not v or v["same_information"] or not v["different_slots"]:
            rejected["check_lookalike_same"] += 1
            continue
        lp = [p for p, r in zip(la["paraphrases"], la_res) if r and r["same_information"]]
        if not lp:
            rejected["check_lookalike_paraphrase_not_same"] += 1
            continue
        kept_looks.append({**la, "paraphrases": lp, "different_slots": v["different_slots"]})
    return base, kept_looks, None


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--passages", type=int, default=30)
    ap.add_argument("--per-doc", type=int, default=2, help="at most this many passages per document")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--include-used-docs", action="store_true",
                    help="also use documents the existing questions already cite")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--qid-prefix", default="g")
    ap.add_argument("--check", action="store_true",
                    help="check every family with the paired frame comparison (same model); drops paraphrases "
                         "it calls different and look-alikes it calls the same. Note: data filtered by a model "
                         "is easier for that same model, so do not use the same model as the judge under test")
    ap.add_argument("--out", help="default data/generated/families_<time>.jsonl")
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = pick_device(args.device)

    docs = read_jsonl(cfg["paths"]["docs"])
    existing = read_jsonl(cfg["paths"]["miss_answers"])
    used_docs = {d for r in existing for d in r.get("doc_ids", [])}
    seen_q = {normalize(t) for r in existing for t in phrasings(r)}
    seen_a = {normalize(r["answer"]) for r in existing}

    common = boilerplate(docs)
    rng = random.Random(args.seed)
    pool = []
    for d in docs:
        if d["doc_id"] in used_docs and not args.include_used_docs:
            continue
        ps = sorted(passages_from(d, common=common), key=fact_density, reverse=True)[: args.per_doc]
        pool += [(d, p) for p in ps if fact_density(p) >= 1.5]
    rng.shuffle(pool)
    pool = pool[: args.passages]
    print(f"{len(common)} boilerplate lines or paragraphs removed (repeated in 3+ documents)")
    print(f"{len(docs)} documents, {len(used_docs)} already used by existing questions; "
          f"{len(pool)} passages selected")

    llm = ChatLLM(args.model, device=device, dtype=args.dtype)
    out_path = Path(args.out or f"data/generated/families_{datetime.now():%Y-%m-%d_%H%M%S}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows, review, rejected = [], [], Counter()
    n_fam = sum(1 for r in existing if str(r["qid"]).startswith(args.qid_prefix))
    t0 = time.perf_counter()
    for i in range(0, len(pool), args.batch_size):
        batch = pool[i:i + args.batch_size]
        outs = llm.generate([messages(d["title"], p) for d, p in batch], max_new_tokens=900,
                            batch_size=args.batch_size)
        for (d, p), raw in zip(batch, outs):
            res, reason = build_family(parse_json(raw), p, seen_q, seen_a)
            if res is None:
                rejected[reason] += 1
                review.append({"doc_id": d["doc_id"], "passage": p, "rejected": reason, "raw": raw[:1500]})
                continue
            base, looks, la_reasons = res
            rejected.update(la_reasons)
            if args.check:
                base, looks, reason = check_family(llm, base, looks, rejected)
                if base is None:
                    rejected[reason] += 1
                    review.append({"doc_id": d["doc_id"], "passage": p, "rejected": reason, "raw": raw[:1500]})
                    continue
            n_fam += 1
            base_qid = f"{args.qid_prefix}{n_fam:04d}"
            meta = {"doc_ids": [d["doc_id"]], "source": "generated", "generator": args.model}
            if args.check:
                meta["checked_by"] = args.model
            rows.append({"qid": base_qid, **base, "hard_negative_of": None, **meta})
            for k, la in enumerate(looks, start=1):
                rows.append({"qid": f"{base_qid}_{k}", **{x: la[x] for x in ("question", "paraphrases", "answer")},
                             "hard_negative_of": base_qid, "changed_slot": la["changed_slot"],
                             **({"different_slots": la["different_slots"]} if "different_slots" in la else {}), **meta})
            for r in rows[-(1 + len(looks)):]:
                seen_q |= {normalize(t) for t in phrasings(r)}
                seen_a.add(normalize(r["answer"]))
            review.append({"doc_id": d["doc_id"], "passage": p, "family": rows[-(1 + len(looks)):]})
        done = min(i + args.batch_size, len(pool))
        print(f"  {done}/{len(pool)} passages, {len(rows)} questions kept, "
              f"{(time.perf_counter() - t0) / done:.0f} s per passage", flush=True)

    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    write_review(out_path.with_suffix(".review.md"), review, args.model)
    fams = sum(r["hard_negative_of"] is None for r in rows)
    looks = len(rows) - fams
    print(f"\nkept {fams} families with {looks} look-alikes ({len(rows)} questions, "
          f"{sum(len(phrasings(r)) for r in rows)} phrasings)")
    print("dropped:", dict(rejected))
    print(f"slots changed by look-alikes: {dict(Counter(r.get('changed_slot') for r in rows if r['hard_negative_of']))}")
    print(f"wrote {out_path} and {out_path.with_suffix('.review.md')}")


def write_review(path, review, model):
    lines = [f"# Generated question families ({model})", "",
             "Check each family: is every answer right, do the paraphrases ask for the same fact, and does "
             "each look-alike ask for a different fact? Delete bad rows from the .jsonl before using it.", ""]
    for k, item in enumerate(review, start=1):
        lines += [f"## Passage {k} ({item['doc_id']})", "", "> " + item["passage"].replace("\n", "\n> "), ""]
        if "rejected" in item:
            lines += [f"Rejected automatically: {item['rejected']}", ""]
            continue
        for r in item["family"]:
            tag = "Question" if r["hard_negative_of"] is None else f"Look-alike ({r['changed_slot']})"
            lines += [f"- {tag} `{r['qid']}`: {r['question']}", f"  - Answer: {r['answer']}"]
            lines += [f"  - Paraphrase: {p}" for p in r["paraphrases"]]
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
