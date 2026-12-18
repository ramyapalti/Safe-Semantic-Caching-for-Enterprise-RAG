"""Write a mock copy of the benchmark data that can be published.

The real benchmark (data/processed/) is built from paid market-research reports and e-mails, so it cannot
go into a public repository. This script writes the same files with the same fields, sizes and structure,
but every company, report, person, e-mail address, number and sentence in it is invented. It needs no
input data and no model, and the same --seed always gives the same files.

What is kept from the real data:
  - the files and fields: docs.jsonl, miss_answers.jsonl (53 questions), miss_answers_149.jsonl,
    acl.jsonl, bench_seed{0..4}.jsonl, bench149_seed{0..4}.jsonl, probes.jsonl, test_questions_149.csv
  - the sizes: 90 documents over the same week, 149 question families with 460 phrasings, 75 look-alike
    questions (hard_negative_of) on 59 parents, 13 probes, 3 users in 2 tenants
  - the kind of question: prices, volumes, tenders, earnings, freight, contracts, dates, explanations,
    each with paraphrases and look-alikes that change one detail (month, product, region, basis, period...)
  - the vocabulary the slot rules read: generic product, region, basis and month names
What is invented: companies, buyers, report publishers, people, e-mail addresses, programmes, every number.
The streams and the ACL are made by the repo's own scripts (make_bench, make_acl rules) from the mock files.

    python -m scripts.make_mock_data                            # writes data/mock/
    python -m scripts.make_mock_data --compare data/processed   # also prints real vs mock statistics (counts only)
Then run anything with configs/mock.yaml (53 questions) or configs/mock_149.yaml (149 questions).
"""
import argparse
import csv
import json
import random
import statistics
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

from scripts.make_acl import USERS, scope_for
from scripts.make_bench import main as make_stream

# ---------------------------------------------------------------- invented names (any match with a real firm is accidental)
COMPANIES = ["Aldermoor Agro", "Brackwater Nitrogen", "Corvale Phosphates", "Dunholt Fertilizers", "Elmstead Chemicals",
             "Farrowgate Trading", "Harrowfield Agro", "Ilverton Nitrogen", "Jarrowby Minerals", "Kestwick Fertilizers",
             "Lunmere Chemicals", "Marlowe Agrotrade", "Northam Phosphates", "Orrisby Nitrogen", "Pellham Fertilizers",
             "Quarrendon Trading", "Redmarsh Chemicals", "Saltmoor Potash", "Thornbury Agro", "Uffington Nitrogen",
             "Vardholm Fertilizers", "Westerby Trading", "Yarrowdale Chemicals", "Zennor Phosphates", "Ashcombe Potash",
             "Belcaster Agro", "Calloway Nitrogen", "Dorrington Trading", "Esholt Minerals", "Fenwold Fertilizers"]
BUYERS = ["NAFC", "the State Fertilizer Board", "KTPC", "the National Grain Agency", "MFSC", "the Coastal Farmers Union",
          "RFDC", "the Delta Cooperative"]
PUBLISHERS = [  # (title stem, e-mail domain, sender); 'Price' in a title makes make_acl.scope_for() call it 'pricing'
    ("Harlow Price Report _Phosphates", "harlow-reports.example", "Mira Castell"),
    ("Harlow Price Report _Nitrogen", "harlow-reports.example", "Mira Castell"),
    ("Northgate Weekly Price Guide", "northgate.example", "Owen Rydell"),
    ("Kessel Price Update _Potash", "kessel-analytics.example", "Ana Brightwell"),
    ("Kessel Price Update _Sulphur", "kessel-analytics.example", "Ana Brightwell"),
    ("Tamberline Price Monitor", "tamberline.example", "Jonas Vreeland"),
    ("Daily Agri Wire", "agriwire.example", "Lena Marsh"),
    ("Calder Market Update", "calder-markets.example", "Theo Ashdown"),
    ("Brightwater Fertilizer News", "brightwater.example", "Priya Nandakumar"),
]
RECIPIENT = "markets.desk@client.example"
PROGRAMMES = ["the draft emissions bill", "the national fertilizer subsidy review", "the revised import licensing rules",
              "the regional biofuel mandate", "the port fee consultation", "the new nitrogen quota plan"]
REASONS = ["a gas supply cut", "a planned turnaround", "a compressor failure", "weak export demand",
           "a strike at the plant", "high feedstock costs"]

# ---------------------------------------------------------------- generic vocabulary (also what the slot rules read)
SOLIDS = ["urea", "DAP", "MAP", "potash", "TSP", "NPK", "ammonium nitrate", "sulphur"]
LONG = {"DAP": "diammonium phosphate", "MAP": "monoammonium phosphate", "potash": "muriate of potash",
        "TSP": "triple superphosphate", "sulphur": "sulfur"}
CONTRACT_PRODUCTS = ["sulphur", "sulphuric acid", "ammonia", "phosphoric acid"]
ORIGINS = ["the Black Sea", "the Baltic", "the Middle East", "the US Gulf", "Morocco", "China", "Egypt"]
DESTS = ["South Brazil", "India", "Bangladesh", "Pakistan", "Turkey", "northwest Europe", "Indonesia", "Argentina"]
REGIONS = ["Brazil", "India", "northwest Europe", "the Middle East", "the US Gulf", "China", "Southeast Asia"]
COUNTRIES = ["India", "Pakistan", "Bangladesh", "Turkey", "Egypt", "Indonesia"]
PERIODS = ["early April", "late April", "first-half April", "second-half April", "May", "late March"]
MONTHS = ["January", "February", "March", "April"]
QUARTERS = {"Q1": "first-quarter", "Q2": "second-quarter", "Q3": "third-quarter"}
QUARTER_WORDS = {**QUARTERS, "Q4": "fourth-quarter"}   # Q4 only for probes
TENDER_DATES = ["March 22", "March 25", "March 30", "April 1", "April 6", "April 12"]
QUARTER_ENDS = ["February 28", "March 31"]
EVENT_DATES = ["April 12", "April 19", "April 26", "May 3", "May 10"]
PROBE_VALUES = {"period": "June", "month": "June", "quarter": "Q4", "date": "June 2"}   # never used by a family


def cap(s):
    return s[0].upper() + s[1:]


def money(v):
    return f"${v:,}" if isinstance(v, int) else f"${v:,.2f}"


# ---------------------------------------------------------------- the fact kinds
# Each kind: slots(rng) -> dict; swaps: slot (or "kind:<other>") a look-alike may change;
# sentence(f), evidence(f), questions(f) -> 4 to 7 wordings (a family uses up to 4 of them, in its own order),
# answer(f); type: the real 'type' label.
def k_cargo():
    def slots(r):
        return {"company": r.choice(COMPANIES), "product": r.choice(SOLIDS), "origin": r.choice(ORIGINS),
                "dest": r.choice(DESTS), "period": r.choice(PERIODS), "basis": "CFR",
                "size": r.randrange(10_000, 45_001, 5_000), "value": r.randrange(280, 620)}

    def place(f):
        return f["dest"] if f["basis"] == "CFR" else f["origin"]

    def sentence(f):
        if f["basis"] == "CFR":
            return (f"It is understood {f['company']} has sold its {f['period']} {f['size']:,} t {f['product']} cargo "
                    f"from {f['origin']} to buyers in {f['dest']} at around {money(f['value'])} per tonne CFR.")
        return (f"The {f['period']} {f['product']} cargo {f['company']} sold to {f['dest']} nets back around "
                f"{money(f['value'])} per tonne FOB {f['origin']}.")

    def questions(f):
        p, alt, b, pl = f["product"], LONG.get(f["product"], f["product"]), f["basis"], place(f)
        return [f"What {b} {pl} price did {f['company']} get for its {f['period']} {p} cargo to {f['dest']}?",
                f"At what {b} level was {f['company']}'s {f['period']} {alt} cargo to {f['dest']} sold?",
                f"How much per tonne {b} {pl} did {f['company']}'s {f['period']} {p} sale to {f['dest']} work out to?",
                f"{f['company']}'s {f['period']} {p} cargo for {f['dest']} fetched what {b} price?",
                f"Buyers in {f['dest']} paid {f['company']} how much {b} for the {f['period']} {p} parcel?",
                f"What did the {f['period']} {alt} sale by {f['company']} into {f['dest']} work out to on a {b} basis?",
                f"Give the {b} {pl} value of the {p} cargo {f['company']} placed in {f['dest']} for {f['period']}."]

    return dict(slots=slots, swaps=["dest", "product", "period", "basis"], type="price", sentence=sentence,
                evidence=lambda f: f"around {money(f['value'])} per tonne {f['basis']}", questions=questions,
                answer=lambda f: f"Around {money(f['value'])} per tonne {f['basis']} {place(f)} for {f['company']}'s "
                                 f"{f['period']} {f['size']:,} t {f['product']} cargo.")


def k_shipments():
    def slots(r):
        return {"product": r.choice(["urea", "ammonia", "potash", "DAP", "sulphur"]), "origin": r.choice(ORIGINS),
                "month": r.choice(MONTHS), "value": r.randrange(40, 420) * 1_000}

    def sentence(f):
        return f"{cap(f['product'])} shipments from {f['origin']} totalled {f['value']:,} t in {f['month']} 2010."

    def questions(f):
        p, o, m = f["product"], f["origin"], f["month"]
        return [f"How much {p} was shipped from {o} in {m} 2010?",
                f"What volume of {LONG.get(p, p)} left {o} during {m} 2010?",
                f"{m} 2010 {p} shipments from {o} came to how many tonnes?",
                f"How many tonnes of {p} were loaded in {o} in {m} 2010?",
                f"What was the {m} 2010 {p} line-up out of {o}?",
                f"Total {LONG.get(p, p)} exports from {o} for {m} 2010 were how large?",
                f"In {m} 2010, how much {p} went out of {o}?"]

    return dict(slots=slots, swaps=["month", "product", "origin"], type="volume", sentence=sentence,
                evidence=lambda f: f"totalled {f['value']:,} t in {f['month']} 2010", questions=questions,
                answer=lambda f: f"{cap(f['product'])} shipments from {f['origin']} totalled {f['value']:,} t "
                                 f"in {f['month']} 2010.")


def k_tender():
    def slots(r):
        return {"buyer": r.choice(BUYERS), "product": r.choice(["urea", "DAP", "NPK", "potash"]),
                "date": r.choice(TENDER_DATES), "attr": "offers", "n": r.randrange(5, 26),
                "tonnage": r.randrange(25_000, 200_001, 25_000), "price": round(r.uniform(280, 520), 2),
                "company": r.choice(COMPANIES)}

    def sentence(f):
        if f["attr"] == "offers":
            return (f"{f['n']} suppliers put in bids when {f['buyer']} tendered on {f['date']}, 2010 to import "
                    f"{f['tonnage']:,} t of {f['product']}.")
        return (f"The lowest offer in {f['buyer']}'s {f['date']}, 2010 {f['product']} tender came from "
                f"{f['company']} at {money(f['price'])} per tonne CFR.")

    def questions(f):
        b, d, p = f["buyer"], f["date"], f["product"]
        if f["attr"] == "offers":
            return [f"How many suppliers bid in {b}'s {d}, 2010 {p} tender?",
                    f"Number of competing suppliers in the {p} tender {b} ran on {d}?",
                    f"{cap(b)}'s {d} {p} tender drew offers from how many companies?",
                    f"What was the number of offers received in {b}'s {p} import tender of {d}, 2010?",
                    f"Count of bidders in the {p} tender {b} closed on {d}?",
                    f"How much interest did {b}'s {d} {LONG.get(p, p)} tender attract, in number of offers?",
                    f"On {d}, 2010, {b} tendered for {p}; how many companies offered?"]
        return [f"What was the lowest offer in {b}'s {d}, 2010 {p} tender?",
                f"Who made the cheapest offer in the {d} {p} purchase tender held by {b}, and at what price?",
                f"{cap(b)}'s {d} {p} tender: which seller was lowest, and at what level?",
                f"At what price was the lowest offer in {b}'s {p} import tender of {d}, 2010?",
                f"Which company was the low bidder in the {p} tender {b} closed on {d}?",
                f"Name the cheapest seller in {b}'s {d} {LONG.get(p, p)} tender and its price.",
                f"On {d}, 2010, {b} tendered for {p}; who was lowest?"]

    def evidence(f):
        return (f"{f['n']} suppliers put in bids when {f['buyer']} tendered" if f["attr"] == "offers"
                else f"came from {f['company']} at {money(f['price'])} per tonne CFR")

    def answer(f):
        if f["attr"] == "offers":
            return f"{f['n']} suppliers bid in {f['buyer']}'s {f['date']}, 2010 {f['product']} tender."
        return f"{f['company']}, at {money(f['price'])} per tonne CFR, in {f['buyer']}'s {f['date']}, 2010 {f['product']} tender."

    return dict(slots=slots, swaps=["attr", "product", "date"], type="count", sentence=sentence, evidence=evidence,
                questions=questions, answer=answer)


def k_earnings():
    def slots(r):
        return {"company": r.choice(COMPANIES), "end": r.choice(QUARTER_ENDS), "span": "quarter",
                "value": round(r.uniform(15, 400), 1), "eps": round(r.uniform(0.05, 1.8), 2)}

    def what(f):
        return "fiscal quarter" if f["span"] == "quarter" else "nine months"

    def sentence(f):
        return (f"For the {what(f)} ended {f['end']}, 2010, {f['company']} reported net earnings of "
                f"{money(f['value'])} million, or {money(f['eps'])} per diluted share.")

    def questions(f):
        c, e, w = f["company"], f["end"], what(f)
        alt = "three months" if f["span"] == "quarter" else "year to date"
        return [f"What net earnings did {c} report for the {w} ended {e}, 2010?",
                f"How much did {c} earn in the {w} that ended {e}, 2010?",
                f"{c}'s net income for the {alt} to {e}, 2010 came to how much?",
                f"What was {c}'s bottom line for the {w} ended {e}, 2010?",
                f"Net profit at {c} for the {w} to {e}, 2010?",
                f"How profitable was {c} over the {alt} ending {e}, 2010?",
                f"What did {c} post as net earnings for the {w} through {e}, 2010?"]

    return dict(slots=slots, swaps=["span", "end"], type="financial", sentence=sentence,
                evidence=lambda f: f"reported net earnings of {money(f['value'])} million", questions=questions,
                answer=lambda f: f"{f['company']} reported net earnings of {money(f['value'])} million "
                                 f"({money(f['eps'])} per diluted share) for the {what(f)} ended {f['end']}, 2010.")


def k_freight():
    def slots(r):
        return {"product": r.choice(["urea", "DAP", "potash", "sulphur"]), "origin": r.choice(ORIGINS),
                "dest": r.choice(DESTS), "value": r.randrange(12, 75)}

    def questions(f):
        p, o, d = f["product"], f["origin"], f["dest"]
        return [f"What was the freight rate for {p} from {o} to {d}?",
                f"What would it cost per tonne to move {p} from {o} to {d} this week?",
                f"{cap(o)} to {d} {p} freight was indicated at what level?",
                f"What per-tonne freight was quoted for moving {LONG.get(p, p)} from {o} to {d}?",
                f"Shipping cost on the {o}-{d} route for {p}?",
                f"How expensive is it this week to carry {p} to {d} from {o}?",
                f"Which freight level applies to {p} cargoes moving {o} to {d}?"]

    return dict(slots=slots, swaps=["dest", "origin"], type="price",
                sentence=lambda f: f"Freight for {f['product']} from {f['origin']} to {f['dest']} was indicated at "
                                   f"{money(f['value'])} per tonne this week.",
                evidence=lambda f: f"was indicated at {money(f['value'])} per tonne this week", questions=questions,
                answer=lambda f: f"Freight for {f['product']} from {f['origin']} to {f['dest']} was indicated at about "
                                 f"{money(f['value'])} per tonne this week.")


def k_contract():
    def slots(r):
        return {"product": r.choice(CONTRACT_PRODUCTS), "region": r.choice(REGIONS), "quarter": r.choice(list(QUARTERS)),
                "value": r.randrange(40, 520)}

    def questions(f):
        p, g, q = f["product"], f["region"], f["quarter"]
        return [f"What settlement did {q} 2010 {p} contracts reach in {g}?",
                f"What was the {QUARTER_WORDS[q]} 2010 {p} contract price in {g}?",
                f"{cap(g)} {p} contracts for {q} 2010 settled at what price?",
                f"Where did contract prices for {p} in {g} end up for {q} 2010?",
                f"The {g} {p} contract for {q} 2010 was agreed at what level?",
                f"Quarterly {p} contract, {g}, {q} 2010: what was the settlement?",
                f"What did {p} buyers in {g} agree to pay under {q} 2010 contracts?"]

    return dict(slots=slots, swaps=["quarter", "region", "product"], type="price",
                sentence=lambda f: f"{f['quarter']} 2010 {f['product']} contracts in {f['region']} settled at "
                                   f"{money(f['value'])} per tonne.",
                evidence=lambda f: f"contracts in {f['region']} settled at {money(f['value'])} per tonne",
                questions=questions,
                answer=lambda f: f"{f['quarter']} 2010 {f['product']} contracts in {f['region']} settled at "
                                 f"{money(f['value'])} per tonne.")


def k_move():
    def slots(r):
        return {"product": r.choice(["urea", "ammonia", "DAP", "potash", "sulphur", "UAN"]), "region": r.choice(REGIONS),
                "dir": r.choice(["rose", "fell"]), "delta": r.randrange(3, 40), "level": r.randrange(180, 600)}

    def questions(f):
        p, g = f["product"], f["region"]
        return [f"By how much did {p} prices in {g} change week on week?",
                f"How far did {g} {p} prices move this week?",
                f"What was the weekly change in {LONG.get(p, p)} prices in {g}?",
                f"{cap(p)} in {g} moved by how much on the week?",
                f"Did {g} {p} prices go up or down this week, and by how much?",
                f"What was the week-on-week move in the {g} {p} market?",
                f"How did {LONG.get(p, p)} values in {g} shift compared with last week?"]

    return dict(slots=slots, swaps=["region", "product"], type="market_move",
                sentence=lambda f: f"{cap(f['product'])} prices in {f['region']} {f['dir']} {money(f['delta'])} per tonne "
                                   f"week on week to {money(f['level'])} per tonne.",
                evidence=lambda f: f"{f['dir']} {money(f['delta'])} per tonne week on week", questions=questions,
                answer=lambda f: f"{cap(f['product'])} prices in {f['region']} {f['dir']} {money(f['delta'])} per tonne "
                                 f"on the week, to {money(f['level'])} per tonne.")


def k_event():
    def slots(r):
        return {"programme": r.choice(PROGRAMMES), "date": r.choice(EVENT_DATES)}

    def questions(f):
        p = f["programme"]
        return [f"When is {p} expected to be published?", f"In what week was {p} due to come out?",
                f"When will {p} be released?", f"What is the expected publication week for {p}?",
                f"What is the timing for {p}?", f"Which week should {p} appear in?",
                f"By when is {p} due?"]

    return dict(slots=slots, swaps=["programme"], type="date",
                sentence=lambda f: f"{cap(f['programme'])} is expected to be published in the week of {f['date']}, 2010.",
                evidence=lambda f: f"published in the week of {f['date']}, 2010", questions=questions,
                answer=lambda f: f"{cap(f['programme'])} is expected to be published in the week of {f['date']}, 2010.")


def k_outage():
    def slots(r):
        return {"company": r.choice(COMPANIES), "product": r.choice(["urea", "ammonia", "DAP", "ammonium nitrate"]),
                "country": r.choice(COUNTRIES), "reason": r.choice(REASONS), "days": r.randrange(5, 40)}

    def questions(f):
        c, p, k = f["company"], f["product"], f["country"]
        return [f"Why did {c} cut {p} output in {k}?", f"What caused the {p} production cut at {c}'s plant in {k}?",
                f"{c} reduced {p} production in {k} for what reason?",
                f"What is behind {c}'s lower {LONG.get(p, p)} output in {k}?",
                f"Why is {c}'s {k} {p} plant running at reduced rates?",
                f"Explain the drop in {p} production at {c} in {k}.",
                f"What led {c} to curtail {p} in {k}?"]

    return dict(slots=slots, swaps=["product", "country"], type="explanation",
                sentence=lambda f: f"{f['company']} has cut {f['product']} output at its plant in {f['country']} because "
                                   f"of {f['reason']}, for about {f['days']} days.",
                evidence=lambda f: f"because of {f['reason']}, for about {f['days']} days", questions=questions,
                answer=lambda f: f"{f['company']} cut {f['product']} output in {f['country']} because of {f['reason']} "
                                 f"(about {f['days']} days).")


def k_imports():
    def slots(r):
        return {"country": r.choice(COUNTRIES), "product": r.choice(["urea", "DAP", "potash", "ammonia", "sulphur"]),
                "year": r.choice(["2008", "2009"]), "value": round(r.uniform(0.2, 9.5), 2)}

    def questions(f):
        k, p, y = f["country"], f["product"], f["year"]
        return [f"What quantity of {p} did {k} import during {y}?", f"How large were {k}'s {p} imports in {y}?",
                f"{cap(k)} brought in how much {LONG.get(p, p)} during {y}?",
                f"Total {y} {p} imports into {k} came to what?", f"What volume of {p} did {k} buy from abroad in {y}?",
                f"In {y}, how large were {k}'s purchases of imported {p}?",
                f"Give {k}'s {p} import volume for calendar {y}."]

    return dict(slots=slots, swaps=["product", "country", "year"], type="volume",
                sentence=lambda f: f"{cap(f['country'])} imported {f['value']:.2f} million t of {f['product']} in {f['year']}.",
                evidence=lambda f: f"imported {f['value']:.2f} million t of {f['product']}", questions=questions,
                answer=lambda f: f"{cap(f['country'])} imported about {f['value']:.2f} million t of {f['product']} "
                                 f"in {f['year']}.")


def k_capacity():
    def slots(r):
        return {"company": r.choice(COMPANIES), "product": r.choice(["urea", "ammonia", "DAP", "potash", "UAN"]),
                "country": r.choice(COUNTRIES), "value": r.randrange(300, 2_400, 50), "start": r.choice(["2011", "2012", "2013"])}

    def questions(f):
        c, p, k = f["company"], f["product"], f["country"]
        return [f"What is the annual capacity of {c}'s new {p} plant in {k}?",
                f"How big will {c}'s {k} {p} unit be?", f"{c}'s planned {LONG.get(p, p)} plant in {k} can make how much a year?",
                f"What yearly output is {c}'s {p} project in {k} designed for?",
                f"Size of the {p} plant {c} is building in {k}?",
                f"How many tonnes per year will the new {k} {p} facility of {c} produce?",
                f"What nameplate capacity has {c} announced for its {p} plant in {k}?"]

    return dict(slots=slots, swaps=["product", "country"], type="capacity",
                sentence=lambda f: f"{f['company']} said its new {f['product']} plant in {f['country']} will have a capacity "
                                   f"of {f['value']:,},000 t/year, with start-up planned for {f['start']}.",
                evidence=lambda f: f"capacity of {f['value']:,},000 t/year", questions=questions,
                answer=lambda f: f"{f['value']:,},000 t/year; {f['company']} plans to start the {f['country']} "
                                 f"{f['product']} plant in {f['start']}.")


def k_financing():
    def slots(r):
        return {"company": r.choice(COMPANIES), "deal": r.choice(["private placement", "bond issue", "credit facility"]),
                "month": r.choice(MONTHS), "value": r.randrange(20, 900, 5), "rate": round(r.uniform(4, 11), 2)}

    def questions(f):
        c, d, m = f["company"], f["deal"], f["month"]
        return [f"How much did {c} raise in its {m} 2010 {d}?", f"What was the size of {c}'s {d} in {m} 2010?",
                f"{c} closed a {d} in {m} 2010 worth how much?", f"What amount did {c}'s {m} {d} bring in?",
                f"How large was the {d} {c} arranged in {m} 2010?",
                f"Funds raised by {c} through its {m} 2010 {d}?",
                f"In {m} 2010, {c} completed a {d}; for what amount?"]

    return dict(slots=slots, swaps=["deal", "month"], type="financial",
                sentence=lambda f: f"In {f['month']} 2010 {f['company']} completed a {f['deal']} of {money(f['value'])} "
                                   f"million at {f['rate']:.2f}%.",
                evidence=lambda f: f"{f['deal']} of {money(f['value'])} million", questions=questions,
                answer=lambda f: f"{money(f['value'])} million, at {f['rate']:.2f}%, in {f['company']}'s {f['month']} 2010 "
                                 f"{f['deal']}.")


def k_stocks():
    def slots(r):
        return {"region": r.choice(REGIONS), "product": r.choice(["urea", "DAP", "potash", "corn", "wheat"]),
                "date": r.choice(["January 1", "March 1", "April 1"]), "value": r.randrange(150, 9_000, 10)}

    def questions(f):
        g, p, d = f["region"], f["product"], f["date"]
        return [f"How large were {p} stocks in {g} on {d}, 2010?", f"What were {g}'s {p} inventories as of {d}, 2010?",
                f"{cap(p)} stocks held in {g} on {d}, 2010 totalled what?",
                f"How much {LONG.get(p, p)} was in store in {g} at {d}, 2010?",
                f"Inventory level of {p} in {g}, {d}, 2010?",
                f"What quantity of {p} sat in {g} warehouses on {d}, 2010?",
                f"On {d}, 2010, what did {p} inventories in {g} amount to?"]

    return dict(slots=slots, swaps=["date", "product", "region"], type="volume",
                sentence=lambda f: f"{cap(f['product'])} stocks in {f['region']} stood at {f['value']:,},000 t on "
                                   f"{f['date']}, 2010.",
                evidence=lambda f: f"stood at {f['value']:,},000 t on {f['date']}, 2010", questions=questions,
                answer=lambda f: f"{cap(f['product'])} stocks in {f['region']} were {f['value']:,},000 t on {f['date']}, 2010.")


KINDS = {"cargo": k_cargo(), "shipments": k_shipments(), "tender": k_tender(), "earnings": k_earnings(),
         "freight": k_freight(), "contract": k_contract(), "move": k_move(), "event": k_event(), "outage": k_outage(),
         "imports": k_imports(), "capacity": k_capacity(), "financing": k_financing(), "stocks": k_stocks()}
KIND_WEIGHTS = {"cargo": 4, "shipments": 2, "tender": 3, "earnings": 2, "freight": 2, "contract": 2, "move": 2,
                "event": 1, "outage": 1, "imports": 2, "capacity": 1, "financing": 1, "stocks": 2}   # prices dominate, as in the real set
SWAP_VALUES = {"dest": DESTS, "product": None, "period": PERIODS, "basis": ["CFR", "FOB"], "month": MONTHS,
               "origin": ORIGINS, "attr": ["offers", "lowest"], "date": None, "span": ["quarter", "nine months"],
               "end": QUARTER_ENDS, "quarter": list(QUARTERS), "region": REGIONS, "programme": PROGRAMMES,
               "country": COUNTRIES, "year": ["2008", "2009"], "deal": ["private placement", "bond issue",
                                                                         "credit facility"]}
NUMBERS = ("value", "size", "n", "tonnage", "price", "eps", "delta", "level", "days", "rate", "start")


def key(kind, f):
    """Two facts that are asked about with the same words are the same fact."""
    return KINDS[kind]["questions"](f)[0]


def swap(rng, kind, f, slot, seen):
    """A look-alike of fact f: one detail changed, the numbers drawn again. None if no unused value is left."""
    pool = SWAP_VALUES[slot]
    if pool is None:   # product / date: draw from the kind's own slot generator
        pool = sorted({KINDS[kind]["slots"](random.Random(i))[slot] for i in range(200)})
    for v in rng.sample(pool, len(pool)):
        if v == f[slot]:
            continue
        g = {**KINDS[kind]["slots"](rng), **{k: x for k, x in f.items() if k not in NUMBERS}, slot: v}
        if key(kind, g) not in seen:
            return g
    return None


def contrast_label(slot, a, b):
    return f"{a} vs {b}" if slot != "attr" else ("number of sellers vs lowest offer" if a == "offers"
                                                 else "lowest offer vs number of sellers")


# ---------------------------------------------------------------- build
def build_families(rng):
    """149 families: 59 parents with 75 look-alikes (44 x 1, 14 x 2, 1 x 3) and 15 stand-alone questions."""
    sizes = [1] * 44 + [2] * 14 + [3] + [0] * 15
    rng.shuffle(sizes)
    kinds, weights = list(KIND_WEIGHTS), list(KIND_WEIGHTS.values())
    seen, answers, groups = set(), set(), []
    for n_children in sizes:
        while True:
            kind = rng.choices(kinds, weights)[0]
            spec = KINDS[kind]
            parent = spec["slots"](rng)
            if key(kind, parent) in seen or len(spec["swaps"]) < n_children:
                continue
            group, keys = [(kind, parent, None, None)], {key(kind, parent)}
            for slot in rng.sample(spec["swaps"], n_children):
                child = swap(rng, kind, parent, slot, seen | keys)
                if child is None:
                    break
                group.append((kind, child, slot, contrast_label(slot, child[slot], parent[slot])))
                keys.add(key(kind, child))
            texts = [KINDS[k]["answer"](f) for k, f, _, _ in group]
            qs = [KINDS[k]["questions"](f)[0] for k, f, _, _ in group]
            if len(group) == n_children + 1 and not answers & set(texts) and len(set(texts)) == len(texts) \
                    and len(set(qs)) == len(qs):
                break
        seen |= keys
        answers |= set(texts)
        groups.append(group)
    return groups


def doc_times(rng, n):
    start, end = datetime(2010, 3, 29, 8, 11), datetime(2010, 4, 4, 20, 23)
    span = int((end - start).total_seconds() // 60)
    mins = sorted({0, span, *rng.sample(range(1, span), n - 2)})
    return [start + timedelta(minutes=m, seconds=rng.randrange(60)) for m in mins]


FILLER = ["Buyers in {r} remained cautious ahead of {p} shipments.",
          "Producers were not yet showing {p} positions, and most sellers held offers steady.",
          "Trading was thin ahead of the Easter holidays, and few deals were confirmed.",
          "Market participants expect the {r} buying programme to pick up later in the month.",
          "Freight rates were largely unchanged on the week despite firmer bunker costs.",
          "Several traders said {r} demand had been slower than expected for the season.",
          "Talk of fresh enquiries from {r} could not be confirmed by the close.",
          "Inventories at the main ports were reported to be at normal levels for the time of year."]


def paragraph(rng, facts):
    body = [f for f in facts]
    for _ in range(rng.randrange(2, 5)):
        body.append(rng.choice(FILLER).format(r=rng.choice(REGIONS), p=rng.choice(PERIODS)))
    rng.shuffle(body)
    return " ".join(body)   # not wrapped, so every evidence span stays verbatim


def build_docs(rng, groups):
    """90 documents; the asked facts sit in 14 of them, as in the real set. Returns docs and fact -> doc ids."""
    times = doc_times(rng, 90)
    n_email = 58
    is_email = [True] * n_email + [False] * (90 - n_email)
    rng.shuffle(is_email)
    pubs = [PUBLISHERS[i % 6] if i < 60 else PUBLISHERS[6 + i % 3] for i in range(90)]   # 60 pricing, 30 market
    rng.shuffle(pubs)
    qdocs = rng.sample(range(90), 14)
    asked = {key(kind, f) for g in groups for kind, f, _, _ in g}
    fact_doc = {}
    content = {i: [] for i in range(90)}
    for gi, group in enumerate(groups):
        d = qdocs[gi % 14]
        for j, (kind, f, _, _) in enumerate(group):
            content[d].append(KINDS[kind]["sentence"](f))
            fact_doc[(gi, j)] = [d]
    two_doc = rng.sample([(gi, 0) for gi in range(len(groups))], 10)       # 10 facts also in a second report
    for gi, j in two_doc:
        kind, f, _, _ = groups[gi][j]
        other = rng.choice([i for i in qdocs if i != fact_doc[(gi, j)][0]])
        content[other].append(KINDS[kind]["sentence"](f))
        fact_doc[(gi, j)].append(other)
    docs = []
    for i in range(90):
        t, (stem, domain, sender) = times[i], pubs[i]
        target = int(rng.lognormvariate(7.95, 0.7)) + (6000 if i in qdocs else 0)
        sentences = list(content[i])
        rng.shuffle(sentences)
        paras = []
        while sentences or sum(map(len, paras)) < target:
            take = [sentences.pop() for _ in range(min(len(sentences), rng.randrange(1, 4)))]
            extra = []   # unasked facts as colour; never one that contradicts an asked fact
            for k in rng.sample(list(KINDS), rng.randrange(0, 3)):
                g = KINDS[k]["slots"](rng)
                if key(k, g) not in asked:
                    extra.append(KINDS[k]["sentence"](g))
            region = rng.choice(REGIONS + DESTS)
            paras.append(f"{cap(region)}:  " + paragraph(rng, take + extra))
        body = f"{stem.replace(' _', ' ')}\n{t:%d %B %Y}\nPage 1\n\n" + "\n \n".join(paras) + "\n"
        title = f"{t:%Y-%m-%d_%H%M} - {stem}"
        if is_email[i]:
            file = "email.txt"
            bar = "=" * 70
            text = (f"{bar}\nEMAIL DETAILS\n{bar}\nDate: {t:%Y-%m-%d %H:%M:%S}\n"
                    f"From: \"{sender}\" <{sender.split()[0].lower()}@{domain}>\nTo: {RECIPIENT}\n"
                    f"Subject: {stem.replace(' _', ' (')}{')' if ' _' in stem else ''}\n\n{bar}\nBODY\n{bar}\n\n" + body)
        else:
            file = f"{stem.split(' _')[0]} {t.day} {t:%B}.pdf"
            text = body
        folder = "1. Week 5 - March 29, 2010 - April 04, 2010 (90 attachments)"
        docs.append({"doc_id": f"d{i + 1:04d}", "title": title, "file": file, "date": t.isoformat(),
                     "source_path": f"Research_data\\{folder}\\{title}\\{file}", "text": text})
    return docs, fact_doc


def build_rows(rng, groups, fact_doc):
    flat = [(gi, j) for gi, g in enumerate(groups) for j in range(len(g))]
    # n_para = [3] * 53 + rng.sample([0] * 6 + [1] * 32 + [2] * 54 + [3] * 4, 96)
    # The first 53 are the 3-paraphrase legacy set. As in the real file, the 6 questions without a paraphrase are
    # 4 stand-alone questions and 2 look-alikes from different groups, so no look-alike pair is two single phrasings.
    n_para = [3] * 53 + rng.sample([1] * 32 + [2] * 54 + [3] * 4, 90)
    alone = [i for i in range(53, 149) if len(groups[flat[i][0]]) == 1]
    children = {flat[i][0]: i for i in rng.sample(range(53, 149), 96) if flat[i][1] > 0}   # one per group
    for i in sorted(rng.sample(alone, 4) + rng.sample(sorted(children.values()), 2)):
        n_para.insert(i, 0)
    no_evidence = set(range(15)) | set(rng.sample(range(15, 149), 15))           # 119 with evidence, as in the real set
    rows, qid_of = [], {}
    for i, (gi, j) in enumerate(flat):
        kind, f, slot, contrast = groups[gi][j]
        spec = KINDS[kind]
        qs = spec["questions"](f)
        qs = [qs[k] for k in rng.sample(range(len(qs)), len(qs))]
        qid = f"q{i + 1:03d}"
        qid_of[(gi, j)] = qid
        row = {"qid": qid, "question": qs[0], "paraphrases": qs[1:1 + n_para[i]], "answer": spec["answer"](f),
               "doc_ids": [f"d{d + 1:04d}" for d in fact_doc[(gi, j)]]}
        if i < 15:   # the first questions carry the older labels, as in the real file
            row.update(type=spec["type"], hard_negative_of=qid_of[(gi, 0)] if j else None, time_class="anchored",
                       source="split-v2")
        else:
            if j:
                row["hard_negative_of"] = qid_of[(gi, 0)]
                row["contrast"] = contrast
            if i not in no_evidence:
                row["evidence"] = [spec["evidence"](f)]
        rows.append(row)
    # 3 parents also name what separates them from their look-alike, as some real ones do
    parents =[r for r in rows[15:] if "hard_negative_of" not in r and any(c.get("hard_negative_of") == r["qid"] for c in rows)]
    n_extra = max(0, 78 - sum("contrast" in r for r in rows))   # 78 rows name a contrast in the real file
    for r in parents[:n_extra]:
        child = next(c for c in rows if c.get("hard_negative_of") == r["qid"] and c.get("contrast"))
        a, _, b = child["contrast"].partition(" vs ")
        r["contrast"] = f"{b} vs {a}"
    return rows


def build_probes(rng, groups, rows):
    """13 questions that look like a cached family but ask about a period no document covers."""
    probes, used = [], {q for r in rows for q in [r["question"], *r["paraphrases"]]}
    parent_qid, i = {}, 0
    for gi, g in enumerate(groups):   # rows list each group's parent first
        parent_qid[gi], i = f"q{i + 1:03d}", i + len(g)
    candidates = [(gi, g[0][0], g[0][1]) for gi, g in enumerate(groups)]
    rng.shuffle(candidates)
    for gi, kind, f in candidates:
        slot = next((s for s in ("period", "month", "quarter", "date") if s in f), None)
        if slot is None:
            continue
        q = KINDS[kind]["questions"]({**f, slot: PROBE_VALUES[slot]})[0]
        if q in used:
            continue
        probes.append({"qid": f"p{len(probes) + 1:03d}", "question": q,
                       "probe_of": parent_qid[gi]})
        if len(probes) == 13:
            break
    return probes


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_all(out, seed):
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    groups = build_families(rng)
    docs, fact_doc = build_docs(rng, groups)
    rows = build_rows(rng, groups, fact_doc)
    probes = build_probes(rng, groups, rows)
    write_jsonl(out / "docs.jsonl", docs)
    write_jsonl(out / "miss_answers_149.jsonl", rows)
    write_jsonl(out / "miss_answers.jsonl", rows[:53])
    write_jsonl(out / "probes.jsonl", probes)
    acl = [{"type": "user", **u} for u in USERS] + [
        {"type": "doc", "doc_id": d["doc_id"], "tenant_id": "A", "allowed_scopes": [scope_for(d["title"])], "version": 1}
        for d in docs]
    write_jsonl(out / "acl.jsonl", acl)
    for s in range(5):
        make_stream(s, out / f"bench_seed{s}.jsonl", out / "miss_answers.jsonl")
        make_stream(s, out / f"bench149_seed{s}.jsonl", out / "miss_answers_149.jsonl")
    with (out / "test_questions_149.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_id", "question_id", "phrasing", "question", "right_answer", "latency_ms"])
        n = 0
        for r in rows:
            for k, q in enumerate([r["question"], *r["paraphrases"]]):
                n += 1
                w.writerow([f"T{n:03d}", r["qid"], "original" if k == 0 else f"paraphrase_{k}", q, "", ""])


# ---------------------------------------------------------------- checks and statistics
def read_jsonl(path):
    return [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]


def check(out):
    """The rules of scripts/check_questions.py, plus: evidence is verbatim in a cited document."""
    errors = []
    docs = {d["doc_id"]: d["text"] for d in read_jsonl(out / "docs.jsonl")}
    acl_docs = {r["doc_id"] for r in read_jsonl(out / "acl.jsonl") if r["type"] == "doc"}
    for name in ("miss_answers.jsonl", "miss_answers_149.jsonl"):
        rows = read_jsonl(out / name)
        qids = {r["qid"] for r in rows}
        phrasings = Counter(q.lower().strip() for r in rows for q in [r["question"], *r["paraphrases"]])
        answers = Counter(r["answer"].strip() for r in rows)
        for r in rows:
            errors += [f"{name} {r['qid']}: unknown doc {d}" for d in r["doc_ids"] if d not in acl_docs]
            if r.get("hard_negative_of") and r["hard_negative_of"] not in qids:
                errors.append(f"{name} {r['qid']}: unknown hard_negative_of")
            if answers[r["answer"].strip()] > 1:
                errors.append(f"{name} {r['qid']}: answer not unique")
            errors += [f"{name} {r['qid']}: phrasing repeated" for q in [r["question"], *r["paraphrases"]]
                       if phrasings[q.lower().strip()] > 1]
            errors += [f"{name} {r['qid']}: evidence not in its documents" for e in r.get("evidence", [])
                       if not any(e in docs[d] for d in r["doc_ids"])]
    phr = {q for r in read_jsonl(out / "miss_answers_149.jsonl") for q in [r["question"], *r["paraphrases"]]}
    errors += [f"probe {p['qid']} repeats a phrasing" for p in read_jsonl(out / "probes.jsonl") if p["question"] in phr]
    return errors


def stats(folder):
    folder = Path(folder)
    rows, docs = read_jsonl(folder / "miss_answers_149.jsonl"), read_jsonl(folder / "docs.jsonl")
    acl, legacy = read_jsonl(folder / "acl.jsonl"), read_jsonl(folder / "miss_answers.jsonl")
    children = Counter(r["hard_negative_of"] for r in rows if r.get("hard_negative_of"))
    para = Counter(len(r["paraphrases"]) for r in rows)

    def words(texts):
        return round(statistics.mean(len(t.split()) for t in texts), 1)

    def overlap(pairs):   # word Jaccard: how close two phrasings are on the surface
        js = [len(a & b) / len(a | b) for a, b in ((set(x.lower().split()), set(y.lower().split())) for x, y in pairs)]
        return round(statistics.mean(js), 2)

    by_qid = {r["qid"]: r for r in rows}
    return {
        "families (149 set)": len(rows),
        "phrasings": sum(1 + len(r["paraphrases"]) for r in rows),
        "families with 0/1/2/3 paraphrases": "/".join(str(para[k]) for k in range(4)),
        "look-alikes (hard_negative_of)": sum(children.values()),
        "parents with 1/2/3 look-alikes": "/".join(str(Counter(children.values())[k]) for k in (1, 2, 3)),
        "with contrast / evidence": f"{sum('contrast' in r for r in rows)} / {sum('evidence' in r for r in rows)}",
        "families citing 2 documents": sum(len(r["doc_ids"]) == 2 for r in rows),
        "legacy set: families / phrasings": f"{len(legacy)} / {sum(1 + len(r['paraphrases']) for r in legacy)}",
        "documents / cited by a question": f"{len(docs)} / {len({d for r in rows for d in r['doc_ids']})}",
        "documents email / other": f"{sum(d['file'] == 'email.txt' for d in docs)} / {sum(d['file'] != 'email.txt' for d in docs)}",
        "document length, median chars": int(statistics.median(len(d["text"]) for d in docs)),
        "ACL users / pricing docs / market docs": "{} / {} / {}".format(
            sum(r["type"] == "user" for r in acl), sum(r.get("allowed_scopes") == ["pricing"] for r in acl),
            sum(r.get("allowed_scopes") == ["market"] for r in acl)),
        "question words (mean)": words(r["question"] for r in rows),
        "answer words (mean)": words(r["answer"] for r in rows),
        "word overlap question-paraphrase": overlap((r["question"], p) for r in rows for p in r["paraphrases"]),
        "word overlap parent-look-alike": overlap((by_qid[r["hard_negative_of"]]["question"], r["question"])
                                                  for r in rows if r.get("hard_negative_of")),
        "word overlap unrelated pairs": overlap((rows[i]["question"], rows[(i * 37 + 11) % len(rows)]["question"])
                                                for i in range(len(rows))),
        "probes": len(read_jsonl(folder / "probes.jsonl")),
        "stream length (seed 0): 53 / 149 set": "{} / {}".format(len(read_jsonl(folder / "bench_seed0.jsonl")),
                                                                 len(read_jsonl(folder / "bench149_seed0.jsonl"))),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="data/mock")
    ap.add_argument("--seed", type=int, default=2010)
    ap.add_argument("--compare", help="a real data folder (e.g. data/processed): print its statistics next to the mock's")
    args = ap.parse_args()
    out = Path(args.out)
    write_all(out, args.seed)
    errors = check(out)
    print("\n".join(errors) if errors else f"checks passed: {out}")
    mock = stats(out)
    real = stats(args.compare) if args.compare else None
    if args.compare:   # nothing written from the real data may reach the public copy
        text = "".join(p.read_text(encoding="utf-8") for p in out.iterdir() if p.suffix in (".jsonl", ".csv"))
        reused = [f"{r['qid']}: {t!r}" for r in read_jsonl(Path(args.compare) / "miss_answers_149.jsonl")
                  for t in [r["answer"][:30], r["question"][:35], *(x[:35] for x in r["paraphrases"])] if t in text]
        print("real text reused in the mock files: " + (", ".join(reused) if reused else "none"))
        errors += [f"real text reused: {x}" for x in reused]
    width = max(map(len, mock))
    print(f"\n{'':{width}}  {'mock':>14}" + (f"  {'real':>14}" if real else ""))
    for k, v in mock.items():
        print(f"{k:{width}}  {str(v):>14}" + (f"  {str(real[k]):>14}" if real else ""))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
