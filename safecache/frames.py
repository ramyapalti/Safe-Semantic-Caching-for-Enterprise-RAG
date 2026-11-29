"""Question frames: the meaning of a fact-seeking question as a few named slots.

  topic       broad subject area, e.g. "company earnings" or "drug approvals"
  subject     who or what the question is about (people, organisations, products)
  attribute   which value or fact is asked for (price, revenue, closing date, ...)
  time        date or period, or null
  place       location or market, or null
  qualifiers  anything else that changes the answer (unit, basis, version, condition, ...)

Two questions ask for the same fact when no slot conflicts. As with the slot rules, a slot that one
question leaves out is NOT a conflict, because paraphrases often drop details. A word-level conflict
is two filled slots where each value has a content word the other lacks: "April 2010" vs "March 2010"
conflicts, "early April 2010" vs "April 2010" does not (one contains the other).

The extraction prompt is domain-neutral and its examples come from unrelated fields on purpose, so
the same code works for any RAG corpus. The topic can also be passed to the judge as a domain hint.
"""
import hashlib
import re

SLOTS = ("subject", "attribute", "time", "place", "qualifiers")

SYSTEM = ("You read a question and write down exactly what it asks for, as JSON. Copy the details from "
          "the question in short form. Do not answer the question and do not add details that are not in it.")
EXAMPLES = [
    ("What revenue did Apple report for the third quarter of fiscal 2023?",
     '{"topic": "company earnings", "subject": ["Apple"], "attribute": "revenue", '
     '"time": "Q3 fiscal 2023", "place": null, "qualifiers": []}'),
    ("Which migraine drug did the FDA approve in 2020 for adults?",
     '{"topic": "drug approvals", "subject": ["FDA"], "attribute": "approved migraine drug", '
     '"time": "2020", "place": "United States", "qualifiers": ["for adults"]}'),
    ("How long is the warranty on the Model X battery in Europe?",
     '{"topic": "product warranties", "subject": ["Model X battery"], "attribute": "warranty length", '
     '"time": null, "place": "Europe", "qualifiers": []}'),
]
USER = ("Question: {q}\n\nReturn one JSON object with the keys topic, subject (list), attribute, time, "
        "place and qualifiers (list). Use null or [] when the question does not say.")

STOP = set(("a an the of for in on at to by and or from with as is was were be been what which who whom "
            "how much many when where did does do its it this that these those per about into than "
            "reported report announce announced").split())


def prompt_id():
    blob = SYSTEM + USER + "".join(q + a for q, a in EXAMPLES)
    return hashlib.sha256(blob.encode()).hexdigest()[:10]


def frame_messages(question):
    msgs = [{"role": "system", "content": SYSTEM}]
    for q, a in EXAMPLES:
        msgs += [{"role": "user", "content": USER.format(q=q)}, {"role": "assistant", "content": a}]
    return msgs + [{"role": "user", "content": USER.format(q=question)}]


def _as_list(v):
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v if x not in (None, "")]
    return [str(v)] if str(v).strip() and str(v).strip().lower() not in ("null", "none", "n/a") else []


def normalize(frame):
    """Clean an LLM frame into {"topic": str, slot: [values]}. Returns None for an unusable frame."""
    if not isinstance(frame, dict):
        return None
    out = {"topic": str(frame.get("topic") or "").strip()}
    for s in SLOTS:
        out[s] = _as_list(frame.get(s))
    return out


def content_words(values):
    words = set()
    for v in values:
        for w in re.findall(r"[a-z0-9]+", v.lower()):
            if w not in STOP:
                words.add(w[:-1] if len(w) > 3 and w.endswith("s") else w)   # crude plural folding
    return words


def compare(a, b):
    """Slots where both frames are filled and neither value's words contain the other's."""
    conflicts = []
    for s in SLOTS:
        wa, wb = content_words(a[s]), content_words(b[s])
        if wa and wb and not (wa <= wb or wb <= wa):
            conflicts.append(s)
    return conflicts


def slot_text(frame, slot):
    return "; ".join(frame[slot])


# ---------------------------------------------------------------- paired comparison
# Frames written for each question separately copy each question's own words ("Q2 2010" vs
# "April-June 2010", "net income" vs "bottom line"), so comparing them as strings fails on paraphrases.
# Here the model reads BOTH questions and compares them slot by slot, so it can see that differently
# worded values mean the same thing. It also says which detail differs.
PAIR_SYSTEM = ("You compare two questions and decide, detail by detail, whether they ask for the same "
               "information. Treat different wordings of the same thing as the same (for example "
               "\"second quarter of 2023\" and \"April-June 2023\", or \"net income\" and \"net earnings\").")
PAIR_USER = ("Question A: {a}\nQuestion B: {b}\n\n"
             "Return one JSON object with these keys:\n"
             "- topic: the subject area both questions belong to, in 2 to 4 words.\n"
             "- slots: for each of subject, attribute, time, place, qualifiers, one of \"same\", \"different\" "
             "or \"one_missing\" (only one question states it) or \"none\" (neither states it).\n"
             "- same_information: true if one correct answer would fully answer both questions, else false.")
PAIR_EXAMPLES = [
    ("What revenue did Apple report for the third quarter of fiscal 2023?",
     "How much did Apple take in during its fiscal Q3 2023?",
     '{"topic": "company earnings", "slots": {"subject": "same", "attribute": "same", "time": "same", '
     '"place": "none", "qualifiers": "none"}, "same_information": true}'),
    ("What revenue did Apple report for the third quarter of fiscal 2023?",
     "What revenue did Apple report for the second quarter of fiscal 2023?",
     '{"topic": "company earnings", "slots": {"subject": "same", "attribute": "same", "time": "different", '
     '"place": "none", "qualifiers": "none"}, "same_information": false}'),
]
PAIR_VALUES = ("same", "different", "one_missing", "none")


def pair_prompt_id():
    blob = PAIR_SYSTEM + PAIR_USER + "".join(a + b + c for a, b, c in PAIR_EXAMPLES)
    return hashlib.sha256(blob.encode()).hexdigest()[:10]


def pair_messages(a, b):
    msgs = [{"role": "system", "content": PAIR_SYSTEM}]
    for x, y, out in PAIR_EXAMPLES:
        msgs += [{"role": "user", "content": PAIR_USER.format(a=x, b=y)}, {"role": "assistant", "content": out}]
    return msgs + [{"role": "user", "content": PAIR_USER.format(a=a, b=b)}]


def normalize_pair(js):
    """{"topic", "slots": {slot: value}, "same_information": bool, "different_slots": [...]} or None."""
    if not isinstance(js, dict) or not isinstance(js.get("slots"), dict):
        return None
    slots = {s: str(js["slots"].get(s, "none")).strip().lower() for s in SLOTS}
    slots = {s: (v if v in PAIR_VALUES else "none") for s, v in slots.items()}
    same = js.get("same_information")
    if not isinstance(same, bool):
        return None
    return {"topic": str(js.get("topic") or "").strip(), "slots": slots, "same_information": same,
            "different_slots": [s for s in SLOTS if slots[s] == "different"]}
