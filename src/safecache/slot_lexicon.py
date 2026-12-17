"""Slot rules copied from starship204's `pipeline` branch (safecache/verify.py at d9688cd). Only this
note is new, and the cross-encoder code is left out. Used by scripts/warm_ablation.py.

CORPUS-SPECIFIC: the lexicon was written by reading this corpus (product, company and region names,
and one company's fiscal quarters). It will not carry over to another RAG corpus, so results that
use it are optimistic. scripts/warm_ablation.py reports every configuration with and without it.

  slots          reject if both questions name a month/period/product/company/... and EACH names
                 a value the other lacks
"""
import re
from collections import defaultdict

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

