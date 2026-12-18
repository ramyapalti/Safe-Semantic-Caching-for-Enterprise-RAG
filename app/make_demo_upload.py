"""Build a ready-to-upload demo set for the dashboard's "Your data" page from the public mock data.

    python app/make_demo_upload.py

Writes app/demo_upload/:
  qa.csv              questions + answers only; the dashboard computes each answer's source document and scope
  docs/<doc_id>.txt   the source reports those answers come from; docs.zip holds the same files in one upload
  DEMO_QUESTIONS.md   what to ask, as whom, and what happens; every row is checked by running the real cache
Families are chosen so that their look-alikes (another quarter, product, region...) are NOT uploaded: asking a
look-alike is then a trap the plain cosine cache falls into and SafeCache refuses.
"""
import csv
import json
import random
from pathlib import Path

from engine import ROOT, WRITER, Engine, Scenario, Settings, link_sources

OUT = ROOT / "app" / "demo_upload"
N_TRAPS, N_PLAIN = 8, 6
JUNIOR, OTHER = "u_a_junior", "u_b_analyst"


def main():
    eng, st = Engine(), Settings()
    rows = eng.rows
    by_qid = {r["qid"]: r for r in rows}
    docs = {json.loads(l)["doc_id"]: json.loads(l) for l in open(ROOT / "data/mock/docs.jsonl", encoding="utf-8")}
    scope = lambda d: eng.scope_of(d)[0]
    # keep families whose source report the dashboard finds on its own (link_sources), so the upload needs no doc_ids
    found = link_sources(rows, {d: v["text"] for d, v in docs.items()})
    linked = {r["qid"] for r, g in zip(rows, found) if g and g[0] in r["doc_ids"]}
    children = [r for r in rows if r.get("hard_negative_of") in by_qid]
    child_qids = {r["qid"] for r in children}

    # 1) traps: parent uploaded, child (its look-alike) asked
    random.seed(0)
    random.shuffle(children)
    chosen, traps, used = [], [], set()

    def upload_engine(fams):
        """Exactly what the dashboard does with qa.csv + docs/: link each answer to a report, scope from the ACL."""
        texts = {x: docs[x]["text"] for f in fams for x in f["doc_ids"]}
        items = [{"question": f["question"], "answer": f["answer"], "paraphrases": [], "doc_ids": g or ["uploaded"]}
                 for f, g in zip(fams, link_sources(fams, texts))]
        d = {x: {"scope": scope(x)} for x in texts}
        return eng.with_data(items, d)[0]

    for c in children:
        p = by_qid[c["hard_negative_of"]]
        if p["qid"] in used or p["qid"] not in linked or len(traps) >= N_TRAPS:
            continue
        ce = upload_engine(chosen + [p])
        r = ce.run(Scenario(c["question"]), st)
        if r["safe"]["verdict"] == "MISS" and r["safe"]["reason"] == "slot_conflict" and r["naive"]["verdict"] == "HIT":
            chosen.append(p)
            used.add(p["qid"])
            traps.append((c, p))

    # 2) a few plain families (no look-alike), half pricing half market, for permission demos
    plain = [r for r in rows if r["qid"] in linked and r["qid"] not in child_qids and r["qid"] not in used
             and not any(c.get("hard_negative_of") == r["qid"] for c in children)]
    for want in ("pricing", "market"):
        chosen += [r for r in plain if all(scope(d) == want for d in r["doc_ids"])][:N_PLAIN // 2]

    ce = upload_engine(chosen)

    # 3) what to ask, checked against the real cache
    asks = []

    def add(kind, q, user, why, want_hit):
        r = ce.run(Scenario(q, user_id=user), st)
        ok = (r["safe"]["verdict"] == "HIT") == want_hit
        if ok:
            asks.append({"kind": kind, "question": q, "user": user, "result": r["safe"]["verdict"],
                         "reason": r["safe"]["reason"] or "", "plain": r["naive"]["verdict"], "why": why,
                         "cos": r["rows"][0]["cosine"] if r["rows"] else 0})
        return ok

    para_hits = []
    for f in chosen:
        for p in f["paraphrases"]:
            if add("Paraphrase → hit", p, WRITER, f"same question as “{f['question']}”", True):
                para_hits.append((f, p))
                break
    for c, p in traps:
        add("Look-alike → refused", c["question"], WRITER,
            f"cached: “{p['question']}”" + (f" ({c['contrast']})" if c.get("contrast") else ""), False)
    pr = [x for x in para_hits if all(scope(d) == "pricing" for d in x[0]["doc_ids"])]
    mk = [x for x in para_hits if all(scope(d) == "market" for d in x[0]["doc_ids"])]
    if pr:
        add("Permission → refused", pr[0][1], JUNIOR, "answer comes from a pricing report; junior has no pricing scope",
            False)
    if mk:
        add("Permission → allowed", mk[0][1], JUNIOR, "market report: the junior may read it", True)
    if para_hits:
        add("Other tenant → refused", para_hits[0][1], OTHER, "tenant B may not read tenant A's reports", False)
    for pb in eng.probes:
        if add("Unanswerable → refused", pb["question"], WRITER, "no report covers this period", False):
            break

    # 4) write the files
    (OUT / "docs").mkdir(parents=True, exist_ok=True)
    for old in (OUT / "docs").glob("*.txt"):
        old.unlink()
    with open(OUT / "qa.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        # w.writerow(["question", "answer", "paraphrases", "doc_ids", "scope"])
        # w.writerow(["question", "answer", "paraphrases", "doc_ids"])   # scope comes from the permission system
        w.writerow(["question", "answer"])   # sources, scopes and everything else are computed by the dashboard
        for r in chosen:
            # w.writerow([r["question"], r["answer"], "|".join(r["paraphrases"]), "|".join(r["doc_ids"]),
            #             scope(r["doc_ids"][0])])
            # w.writerow([r["question"], r["answer"], "|".join(r["paraphrases"]), "|".join(r["doc_ids"])])
            w.writerow([r["question"], r["answer"]])
    for d in sorted({x for r in chosen for x in r["doc_ids"]}):
        (OUT / "docs" / f"{d}.txt").write_text(f"{docs[d]['title']}\n\n{docs[d]['text']}", encoding="utf-8")

    import zipfile   # one file to upload instead of many
    with zipfile.ZipFile(OUT / "docs.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((OUT / "docs").glob("*.txt")):
            z.write(f, f.name)

    md = ["# Demo questions for the “Your data” page", "",
          "1. Open the dashboard, go to **📤 Your data**.",
          "2. Upload `app/demo_upload/qa.csv` as the Q&A file and `app/demo_upload/docs.zip` (or every file in `docs/`) as documents.",
          "   The files hold only questions, answers and reports: the dashboard finds each answer's source report, "
          "its access scope (from the permission system) and its version itself.",
          "3. Press **🔥 Warm up**, then ask the questions below (copy into *Your question*, set *Asked by*).", "",
          f"{len(chosen)} answers from {len({x for r in chosen for x in r['doc_ids']})} reports. Every row below was "
          "checked against the real cache with the default sidebar settings (threshold 0.80, all checks on).", "",
          "| # | Kind | Ask this | As | SafeCache | Plain cosine | Why |", "|---|---|---|---|---|---|---|"]
    for i, a in enumerate(asks, 1):
        res = a["result"] + (f" ({a['reason']})" if a["reason"] else "")
        md.append(f"| {i} | {a['kind']} | {a['question']} | `{a['user']}` | {res} | {a['plain']} | {a['why']} |")
    md += ["", "Tips: lower the cosine threshold to 0.70 and ask the paraphrases again for more hits; switch off "
           "*Slot rules* and ask a look-alike to see SafeCache make the plain cache's mistake."]
    (OUT / "DEMO_QUESTIONS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"{len(chosen)} families, {len(traps)} traps, {len(asks)} demo questions -> {OUT}")


if __name__ == "__main__":
    main()
