"""Second-stage check on a cache candidate: does the cached question ask the SAME thing?

Spec strings (usable on the command line):
  none           cosine only
  slots          reject if both questions name a month/period/product/company/... and EACH names
                 a value the other lacks
  slots_strict   reject if both name that slot type and the values differ at all
  ce@0.7         cross-encoder duplicate score (0-1) must be >= 0.7
  slots+ce@0.7   both checks must pass
The lexicon was written while looking at this corpus, so slot results are optimistic.
"""
import re
from collections import defaultdict

import numpy as np

DEFAULT_CE = "cross-encoder/quora-distilroberta-base"   # trained on Quora duplicate questions

LEXICON = {   # slot type -> canonical value -> surface forms (lowercase). Edit freely.
    "product": {
        "ammonia": ["ammonia", "anhydrous ammonia", "nh3"], "urea": ["urea"],
        "dap": ["dap", "diammonium phosphate"], "map": ["map", "monoammonium phosphate"],
        "mop": ["mop", "potash", "muriate of potash"], "sop": ["sop"], "tsp": ["tsp"],
        "npk": ["npk", "npks"], "an": ["ammonium nitrate"], "uan": ["uan"],
        "sulphuric_acid": ["sulphuric acid", "sulfuric acid"], "phosacid": ["phosphoric acid", "phosacid"],
        "sulphur": ["sulphur", "sulfur"], "rock": ["phosphate rock", "rock"], "melamine": ["melamine"],
        "corn": ["corn"], "soybean": ["soybean", "soybeans", "soyabean", "soyabeans"], "wheat": ["wheat"],
    },
    "company": {
        "yara": ["yara"], "mitsubishi": ["mitsubishi"], "mitsui": ["mitsui"],
        "transammonia": ["transammonia", "trammo"], "mosaic": ["mosaic"], "sabic": ["sabic"],
        "qafco": ["qafco"], "pcc": ["pcc"], "mopco": ["mopco"], "uralchem": ["uralchem"],
        "nitrochem": ["nitrochem"], "ocp": ["ocp"], "nfl": ["nfl", "national fertilizers"],
        "rcf": ["rcf"], "ipl": ["ipl"], "iffco": ["iffco", "kisan"], "zuari": ["zuari"],
        "mcfl": ["mcfl"], "ppl": ["ppl", "paradeep phosphates"], "gsfc": ["gsfc"],
        "hindalco": ["hindalco"], "cifc": ["cifc"], "fertinitro": ["fertinitro"],
        "phosphate_holdings": ["phosphate holdings", "mississippi phosphates"],
        "dsm_agro": ["dsm agro"], "dsm_melamine": ["dsm melamine"], "oci": ["oci", "orascom"],
        "allana": ["allana", "allana potash"], "americas_petrogas": ["americas petrogas"],
        "martin_midstream": ["martin midstream"], "koch": ["koch"], "helm": ["helm"],
        "keytrade": ["keytrade"], "eurochem": ["eurochem"], "phosagro": ["phosagro"],
        "phoschem": ["phoschem"], "toaz": ["toaz", "togliatti", "togliatti azot"],
        "stirol": ["stirol", "gorlovka"], "opz": ["opz", "odessa port plant"], "jpmc": ["jpmc"],
        "fertinal": ["fertinal"], "basf": ["basf"], "vale": ["vale"], "kpc": ["kpc"],
        "adnoc": ["adnoc"], "aramco": ["aramco", "saudi aramco"], "kailin": ["kailin"],
        "petrobras": ["petrobras"], "maaden": ["ma'aden", "maaden"], "orica": ["orica"],
        "abu_qir": ["abu qir"], "ebic": ["ebic"], "gavilon": ["gavilon"], "dreymoor": ["dreymoor"],
        "ameropa": ["ameropa"], "apc": ["apc", "arab potash"], "k+s": ["k+s"], "uralkali": ["uralkali"],
        "aft": ["aft"], "ibe": ["ibe"], "pic": ["pic"], "fertil": ["fertil"], "mekatrade": ["mekatrade"],
        "tcp": ["tcp"], "pusri": ["pusri"], "summit": ["summit", "summit prakasa"], "gct": ["gct"],
        "lifosa": ["lifosa"], "cf": ["cf", "cf industries"], "nitratos": ["nitratos del peru"],
        "icec": ["icec"], "gpe": ["gpe", "austrofin", "gazpromexport"], "acron": ["acron", "as bct"],
        "kpa": ["kpa"], "kpi": ["kpi"], "kafco": ["kafco"], "sinochem": ["sinochem"],
        "reliance": ["reliance"],
    },
    "region": {
        "india": ["india", "indian"], "china": ["china", "chinese"], "usa": ["usa", "united states"],
        "us_gulf": ["usa gulf"], "tampa": ["tampa"], "nola": ["nola"], "midwest": ["midwest"],
        "black_sea": ["black sea", "yuzhny", "yuzhnyy"], "baltic": ["baltic", "ventspils", "riga", "klaipeda"],
        "middle_east": ["middle east", "arabian gulf", "gulf"], "iran": ["iran", "iranian"],
        "egypt": ["egypt", "egyptian"], "morocco": ["morocco", "moroccan"], "tunisia": ["tunisia"],
        "jordan": ["jordan", "jordanian"], "israel": ["israel"], "turkey": ["turkey", "turkish"],
        "pakistan": ["pakistan"], "bangladesh": ["bangladesh"], "sri_lanka": ["sri lanka", "sri lankan"],
        "indonesia": ["indonesia", "indonesian"], "malaysia": ["malaysia", "malaysian"],
        "korea": ["korea", "korean", "south korea"], "taiwan": ["taiwan"], "japan": ["japan"],
        "thailand": ["thailand"], "mexico": ["mexico"], "peru": ["peru", "peruvian"],
        "australia": ["australia", "australian"], "trinidad": ["trinidad"], "russia": ["russia", "russian"],
        "ukraine": ["ukraine", "ukrainian"], "qatar": ["qatar", "qatari"], "saudi": ["saudi", "saudi arabia"],
        "kuwait": ["kuwait", "kuwaiti"], "uae": ["uae"], "oman": ["oman"], "togo": ["togo"],
        "wisconsin": ["wisconsin"],
        "europe": ["europe", "european", "nw europe", "northwest europe", "nwe", "west europe"],
        "south_america": ["south america", "south american", "brazil", "brazilian", "argentina", "argentine"],
    },
    "basis": {"fob": ["fob"], "cfr": ["cfr", "c&f"], "cif": ["cif"], "fca": ["fca"], "fot": ["fot"],
              "ex_terminal": ["ex-terminal", "ex terminal"], "daf": ["daf"]},
    "qualifier": {"large": ["large"], "small": ["small"], "spot": ["spot"],
                  "contract": ["contract", "contracts", "contracted"], "lowest": ["lowest", "cheapest"]},
    "instrument": {"credit": ["credit", "tax credit", "tax break", "blenders' credit"],
                   "tariff": ["tariff", "duty", "import duty"]},
    "source": {"icis": ["icis"], "profercy": ["profercy"], "fertecon": ["fertecon"], "tfi": ["tfi"],
               "fitch": ["fitch"], "green_markets": ["green markets"], "fertilizer_week": ["fertilizer week"]},
}

_M = ("january|february|march|april|maymonth|june|july|august|september|october|november|december|"
      "jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec")
ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4}
# calendar quarters, plus Mosaic's fiscal quarters (fiscal year ends May) -- corpus-specific
RANGES = {("jan", "mar"): "q1", ("apr", "jun"): "q2", ("jul", "sep"): "q3", ("oct", "dec"): "q4",
          ("dec", "feb"): "q3", ("mar", "may"): "q4", ("jun", "aug"): "q1", ("sep", "nov"): "q2"}

_ALIAS = {a: (t, canon) for t, d in LEXICON.items() for canon, aliases in d.items() for a in aliases}
_LEX_RX = re.compile(r"(?<!\w)(" + "|".join(re.escape(a) for a in sorted(_ALIAS, key=len, reverse=True))
                     + r")(?!\w)")


def _mon(tok):
    return "may" if tok.startswith("maymonth") else tok[:3]


def _range(m):
    a, b = _mon(m.group(1)), _mon(m.group(2))
    return [("period", RANGES.get((a, b), f"{a}-{b}"))]


def _date(day_first):
    def f(m):
        tok, day = (m.group(2), m.group(1)) if day_first else (m.group(1), m.group(2))
        return [("date", f"{_mon(tok)}-{int(day)}"), ("month", _mon(tok))]
    return f


STEPS = [   # applied in order; each match is blanked so later patterns cannot reuse it
    (re.compile(rf"\b({_M})\.?\s*-\s*({_M})\b"), _range),
    (re.compile(rf"\b({_M})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b"), _date(False)),
    (re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_M})\b"), _date(True)),
    (re.compile(r"\bsemi-annual\b"), lambda m: [("period", "semiannual")]),
    (re.compile(r"\bq([1-4])\b|\b([1-4])q\b"), lambda m: [("period", "q" + (m.group(1) or m.group(2)))]),
    (re.compile(r"\b(first|second|third|fourth)[- ]quarter\b"), lambda m: [("period", f"q{ORD[m.group(1)]}")]),
    (re.compile(r"\b(first|second)[- ]half\b"), lambda m: [("period", f"h{ORD[m.group(1)]}")]),
    (re.compile(r"\bfull[- ]year\b|\bannual\b|\bas a whole\b|\ball of (?:19|20)\d\d\b"), lambda m: [("period", "fy")]),
    (re.compile(r"\byear[- ]to[- ]date\b|\bytd\b|\bnine months\b"), lambda m: [("period", "ytd")]),
    (re.compile(r"\bquarter\b"), lambda m: [("period", "quarter")]),
    (re.compile(rf"\b({_M})\b\.?"), lambda m: [("month", _mon(m.group(1)))]),
    (re.compile(r"\b\d{1,2}-\d{1,2}-\d{1,2}\b"), lambda m: [("grade", m.group(0))]),
    (re.compile(r"\b(\d+(?:\.\d+)?)\s?(?:%|percent)"), lambda m: [("pct", m.group(1))]),
    (re.compile(r"\b(\d{1,3}(?:,\d{3})+)(?=\b|[a-z])|\b(\d+(?:\.\d+)?)\s?(?=(?:million|billion|mt|kt|tonnes?|t)\b)"),
     lambda m: [("qty", (m.group(1) or m.group(2)).replace(",", ""))]),
    (re.compile(r"\b((?:19|20)\d\d)\b"), lambda m: [("year", m.group(1))]),
    (_LEX_RX, lambda m: [_ALIAS[m.group(1)]]),
]


def extract(text):
    """Question text -> {slot type: set of canonical values}."""
    s = re.sub(r"\bMay\b", "maymonth", text)                 # May the month, not 'may' the verb
    s = re.sub(r"\bU\.S\.(?!\w)|\bUS\b", "usa", s)           # US the country, not 'us' the pronoun
    s = s.lower().replace("\u2019", "'")
    found = defaultdict(set)
    for rx, fn in STEPS:
        def repl(m):
            for slot, val in fn(m):
                found[slot].add(val)
            return " "
        s = rx.sub(repl, s)
    return dict(found)


def _wild(x, other):
    """'quarter' without a number matches any numbered quarter on the other side."""
    return x - {"quarter"} if "quarter" in x and other & {"q1", "q2", "q3", "q4"} else x


def conflicts(a, b, strict=False):
    out = []
    for t in sorted(a.keys() & b.keys()):
        x, y = a[t], b[t]
        if t == "period":
            x, y = _wild(x, y), _wild(y, x)
        if not x or not y:
            continue
        if (x != y) if strict else (bool(x - y) and bool(y - x)):
            out.append(f"{t}: {'/'.join(sorted(x))} vs {'/'.join(sorted(y))}")
    return out


class SlotChecker:
    def __init__(self, strict=False):
        self.strict, self._cache = strict, {}

    def slots(self, text):
        if text not in self._cache:
            self._cache[text] = extract(text)
        return self._cache[text]

    def check(self, a, b):
        c = conflicts(self.slots(a), self.slots(b), self.strict)
        return not c, c


class CrossEncoderScorer:
    """Duplicate-question score in [0, 1], averaged over both orders, cached per pair."""

    def __init__(self, model_name=DEFAULT_CE, device=None):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, device=device, max_length=128)
        self.cache = {}

    def _predict(self, pairs):
        s = np.asarray(self.model.predict(pairs, batch_size=32, show_progress_bar=False), dtype=float)
        return 1 / (1 + np.exp(-s)) if (s.min() < 0 or s.max() > 1) else s   # make sure scores are 0-1

    def scores(self, pairs):
        todo = list(dict.fromkeys(p for p in pairs if p not in self.cache))
        if todo:
            fwd = self._predict(todo)
            bwd = self._predict([(b, a) for a, b in todo])
            for p, s1, s2 in zip(todo, fwd, bwd):
                self.cache[p] = float((s1 + s2) / 2)
        return [self.cache[p] for p in pairs]


# class Verifier:
#     def __init__(self, name, slots=None, ce=None, ce_threshold=0.5):
#         self.name, self.slots, self.ce, self.ce_threshold = name, slots, ce, ce_threshold

#     def accept_many(self, pairs):
#         """[(query, cached)] -> [(accepted, ce_score or None, why_rejected)]"""
#         ce_scores = self.ce.scores(pairs) if self.ce else [None] * len(pairs)
#         out = []
#         for (a, b), s in zip(pairs, ce_scores):
#             ok, why = (self.slots.check(a, b) if self.slots else (True, []))
#             if s is not None and s < self.ce_threshold:
#                 ok, why = False, why + [f"ce={s:.2f}"]
#             out.append((ok, s, "; ".join(why)))
#         return out

#     def accept(self, query, cached):
#         return self.accept_many([(query, cached)])[0]

class Verifier:
    def __init__(self, name, slots=None, ce=None, ce_threshold=0.5, ans=None):
        self.name, self.slots, self.ce, self.ce_threshold, self.ans = name, slots, ce, ce_threshold, ans

    def accept_many(self, pairs, answers=None):
        ce_scores = self.ce.scores(pairs) if self.ce else [None] * len(pairs)
        out = []
        for k, ((a, b), s) in enumerate(zip(pairs, ce_scores)):
            ok, why = (self.slots.check(a, b) if self.slots else (True, []))
            if self.ans is not None and answers is not None:
                ok2, why2 = self.ans.check(a, answers[k])
                ok, why = ok and ok2, why + why2
            if s is not None and s < self.ce_threshold:
                ok, why = False, why + [f"ce={s:.2f}"]
            out.append((ok, s, "; ".join(why)))
        return out

    def accept(self, query, cached, answer=None):
        """Check one (query, cached question) pair. SafeCache calls this for every cosine candidate."""
        return self.accept_many([(query, cached)], None if answer is None else [answer])[0]

# in make_verifier: add   ans = None   at the top, a branch
#     elif part == "ans":
#         ans = AnswerChecker()
# and return Verifier(spec, slots, ce, thr, ans=ans)


_SCORERS = {}


# def make_verifier(spec, ce_model=DEFAULT_CE, device=None):
#     if spec in (None, "", "none"):
#         return None
#     slots, ce, thr = None, None, 0.5
#     for part in spec.split("+"):
#         if part == "slots":
#             slots = SlotChecker(strict=False)
#         elif part == "slots_strict":
#             slots = SlotChecker(strict=True)
#         elif part.startswith("ce"):
#             thr = float(part.split("@")[1]) if "@" in part else 0.5
#             if ce_model not in _SCORERS:
#                 _SCORERS[ce_model] = CrossEncoderScorer(ce_model, device)
#             ce = _SCORERS[ce_model]
#         else:
#             raise ValueError(f"unknown verifier part '{part}' in '{spec}'")
#     return Verifier(spec, slots, ce, thr)

def make_verifier(spec, ce_model=DEFAULT_CE, device=None):
    if spec in (None, "", "none"):
        return None
    slots, ce, thr, ans = None, None, 0.5, None
    for part in spec.split("+"):
        if part == "slots":
            slots = SlotChecker(strict=False)
        elif part == "slots_strict":
            slots = SlotChecker(strict=True)
        elif part == "ans":
            ans = AnswerChecker()
        elif part.startswith("ce"):
            thr = float(part.split("@")[1]) if "@" in part else 0.5
            if ce_model not in _SCORERS:
                _SCORERS[ce_model] = CrossEncoderScorer(ce_model, device)
            ce = _SCORERS[ce_model]
        else:
            raise ValueError(f"unknown verifier part '{part}' in '{spec}'")
    return Verifier(spec, slots, ce, thr, ans=ans)


ANSWER_SLOTS = ("date", "month", "period", "year", "basis", "region", "company", "product", "source")


def answer_conflicts(q, a):
    """The query names a value; the cached answer names the same slot type but shares no value.
    'No overlap' (not 'differ') because answers carry comparison values ('versus ... a year earlier')."""
    out = []
    for t in ANSWER_SLOTS:
        x, y = q.get(t, set()), a.get(t, set())
        if t == "period":
            x = _wild(x, y)
        if x and y and not (x & y):
            out.append(f"ans {t}: {'/'.join(sorted(x))} vs {'/'.join(sorted(y))}")
    return out


ASKS = [  # if the query asks for this kind of value, the answer's value of that kind is the answer, not a restatement
    (re.compile(r"\b(when|what date|by when|deadline|closing date|how old|start up|start-up|timeline)\b", re.I),
     {"date", "month", "period", "year"}),
    (re.compile(r"\b(who|which (company|supplier|buyer|seller|producer)|from whom)\b", re.I), {"company"}),
    (re.compile(r"\b(where|which (port|country|region))\b", re.I), {"region"}),
]


class AnswerChecker(SlotChecker):
    def check(self, query, answer):
        skip = set()
        for rx, slots in ASKS:
            if rx.search(query):
                skip |= slots
        q = {t: v for t, v in self.slots(query).items() if t not in skip}
        c = answer_conflicts(q, self.slots(answer))
        return not c, c