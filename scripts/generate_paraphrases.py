"""Generate extra paraphrases for every question with a local model, so workloads repeat fewer phrasings
word for word. Nothing leaves the machine.

The prompt is domain-neutral. Every rewrite must pass automatic checks before it is kept:
  - not a duplicate of an existing or already generated phrasing (after normalising)
  - 4 to 60 words
  - the same details as the original: the same numbers, months, periods (quarters, halves, full year)
    and capitalised names (safecache/scorer.py's slot rules, English-only; used here only to check data)
Kept and dropped rewrites both go to a review CSV with the reason, so a person can check them. The
checks cannot tell whether a rewrite still asks for the same VALUE (price vs volume, for example):
that is what the human review is for.

  python -m scripts.generate_paraphrases --config configs/local_149.yaml --n 5
Writes data/generated/<questions stem>_aug.jsonl (originals plus kept rewrites, which are also listed in
each row's "generated_paraphrases") and data/generated/<stem>_paraphrase_review.csv.
"""
import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd
import torch

from safecache.config import load_config
from safecache.providers import normalize, read_jsonl
from safecache.scorer import lower_vocab, slot_set
from scripts.analyze_hard_negatives import phrasings

OUT = Path("data/generated")
SYSTEM = "You rewrite questions so that different people could have asked them."
USER = ("Rewrite the question below in {n} different ways. Every rewrite must ask for exactly the same "
        "information: keep every name, number, date, period, place, unit and condition, and do not add or "
        "remove any detail. Vary the wording, the word order and the sentence structure. Write one rewrite "
        "per line, with no numbering and nothing else.\n\nQuestion: {q}")
NUM = re.compile(r"\d+(?:[.,]\d+)*")


def words(text):
    return {re.sub(r"'s$", "", w) for w in re.findall(r"[a-z0-9][a-z0-9'&\-]*", text.lower())}


def details(text, vocab):
    s = slot_set(text, vocab)
    first = (re.findall(r"[A-Za-z0-9][\w'&\-]*", text) or [""])[0].lower()
    names = {re.sub(r"'s$", "", e) for e in s["ent"]} - {first}       # a capitalised first word may be ordinary
    return {"numbers": set(NUM.findall(text)), "month": s["month"], "period": s["period"], "names": names}


def check(orig, new, seen, vocab):
    n_words = len(new.split())
    if not 4 <= n_words <= 60:
        return f"length {n_words} words"
    if normalize(new) in seen:
        return "duplicate"
    a, b = details(orig, vocab), details(new, vocab)
    diff = {k: sorted(a[k] ^ b[k]) for k in ("numbers", "month", "period") if a[k] != b[k]}
    missing = sorted(n for n in a["names"] if n not in words(new))
    added = sorted(n for n in b["names"] - a["names"] if n not in words(orig))
    if missing or added:
        diff["names"] = missing + added
    return f"details differ: {', '.join(diff)} ({diff})" if diff else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local_149.yaml")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--n", type=int, default=5, help="rewrites asked for per question")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = load_config(args.config)
    src = Path(cfg["paths"]["miss_answers"])
    rows = read_jsonl(src)
    all_txt = [t for r in rows for t in phrasings(r)]
    vocab = lower_vocab(all_txt)
    seen = {normalize(t) for t in all_txt}
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(args.device).eval()
    torch.manual_seed(args.seed)

    review, out_rows = [], []
    t0 = time.perf_counter()
    for k, r in enumerate(rows):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER.format(n=args.n, q=r["question"])}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        enc = tok(prompt, return_tensors="pt").to(args.device)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=60 * args.n, do_sample=True, temperature=args.temperature,
                                 top_p=0.95, pad_token_id=tok.eos_token_id)
        text = tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ln).strip().strip('"') for ln in text.splitlines()]
        kept = []
        for ln in [ln for ln in lines if ln]:
            why = check(r["question"], ln, seen, vocab)
            review.append({"qid": r["qid"], "original": r["question"], "rewrite": ln, "kept": not why, "reason": why})
            if not why:
                kept.append(ln)
                seen.add(normalize(ln))
        out_rows.append({**r, "paraphrases": [*r.get("paraphrases", []), *kept], "generated_paraphrases": kept})
        if k % 10 == 0:
            print(f"{k + 1}/{len(rows)} questions, {sum(x['kept'] for x in review)} kept of {len(review)}, "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    aug = OUT / f"{src.stem}_aug.jsonl"
    aug.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")
    df = pd.DataFrame(review)
    df.to_csv(OUT / f"{src.stem}_paraphrase_review.csv", index=False)
    print(f"kept {df.kept.sum()} of {len(df)} rewrites ({df.kept.mean():.0%}); drop reasons:")
    print(df[~df.kept].reason.str.split(":").str[0].value_counts().to_string())
    print(f"wrote {aug} and the review CSV")


if __name__ == "__main__":
    main()
