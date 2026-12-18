"""SafeCache demo: how the cache decides, and the edge cases where a plain semantic cache goes wrong.

    streamlit run app/dashboard.py

Runs on the public mock data (data/mock/, configs/mock_149.yaml) with the project's own cache code.
Judge scores come from app/precompute_judge.py; without them the judge step is shown as "not scored".
"""
import html
import zipfile
import re
import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from engine import WRITER, Engine, Scenario, Settings, link_sources

st.set_page_config(page_title="SafeCache demo", page_icon="🛡️", layout="wide")

# ---------------------------------------------------------------- look and feel
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1300px;}
.hero {padding: 1.4rem 1.6rem; border-radius: 14px; margin-bottom: 1rem;
       background: linear-gradient(120deg, #0f2a44 0%, #1d4e89 60%, #2b6cb0 100%); color: #fff;}
.hero h1 {color: #fff; margin: 0 0 .3rem 0; font-size: 2rem; padding: 0;}
.hero p {color: #dbe7f5; margin: 0; font-size: 1.02rem;}
.explain {background: #f3f6fa; border-left: 4px solid #2b6cb0; padding: .7rem 1rem; border-radius: 6px;
          color: #2d3748; font-size: .93rem; margin: .3rem 0 1rem 0;}
.verdict {border-radius: 12px; padding: 1rem 1.2rem; color: #1a202c;}
.verdict h4 {margin: 0 0 .2rem 0; padding: 0; color: #1a202c;}
.v-hit {background: #e8f6ee; border: 1px solid #9ad5b0;}
.v-wrong {background: #fdecec; border: 1px solid #f1a5a5;}
.v-miss {background: #eef3fb; border: 1px solid #a9c1e6;}
.badge {display: inline-block; padding: .1rem .55rem; border-radius: 999px; font-size: .78rem; font-weight: 600;
        margin-right: .35rem;}
.b-hit {background: #2f855a; color: #fff;} .b-miss {background: #2b6cb0; color: #fff;}
.b-wrong {background: #c53030; color: #fff;} .b-leak {background: #975a16; color: #fff;}
.answer {background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: .6rem .8rem; margin-top: .6rem;
         font-size: .95rem;}
.stage {border-radius: 10px; padding: .7rem .8rem; min-height: 80px; margin-bottom: .6rem; border: 1px solid #e2e8f0; background: #fff;
        color: #1a202c;}
.stage .t {font-weight: 700; font-size: .9rem;} .stage .d {color: #4a5568; font-size: .82rem; margin-top: .25rem;}
.s-ok {border-top: 4px solid #38a169;} .s-fail {border-top: 4px solid #e53e3e; background: #fff8f8;}
.s-skip {border-top: 4px solid #a0aec0; opacity: .7;} .s-info {border-top: 4px solid #3182ce;}
.flow {display: flex; gap: .4rem; flex-wrap: wrap; align-items: center; margin: .6rem 0 1rem 0;}
.flow span.box {background: #fff; border: 1px solid #cbd5e0; border-radius: 8px; padding: .45rem .7rem;
                font-size: .88rem; color: #1a202c;}
.flow span.arrow {color: #718096;}
.journey {display: flex; gap: .3rem; margin: -.3rem 0 1rem 0; flex-wrap: wrap;}
.journey span {font-size: .78rem; color: #718096; padding: .15rem .6rem; border-radius: 999px; background: #f3f6fa;}
.journey span.on {background: #2b6cb0; color: #fff; font-weight: 600;}
[data-testid="stMetric"] {background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: .6rem .8rem;}
[data-testid="stSidebar"] {background: #f7f9fc;}
.stButton button[kind="primary"] {font-weight: 600;}
</style>
""", unsafe_allow_html=True)

REASONS = {
    "no_match": "nothing in the cache is similar enough, so there is nothing to reuse",
    "slot_conflict": "the slot rules found a detail that differs (period, product, place, price basis...)",
    "judge_reject": "the LLM judge said the two questions do not ask for the same thing",
    "access_changed": "this user may not read a report the cached answer was built from",
    "stale_source": "a report the cached answer was built from has been republished since",
}


def explain(text):
    st.markdown(f"<div class='explain'>{text}</div>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the embedder and filling the cache with 149 answers...")
def engine():
    return Engine()


eng = engine()
ss = st.session_state
ss.setdefault("question", eng.rows[0]["paraphrases"][0] if eng.rows[0]["paraphrases"] else eng.rows[0]["question"])
ss.setdefault("user", WRITER)
ss.setdefault("scenario", None)
ss.setdefault("log", [])

# ---------------------------------------------------------------- sidebar: the knobs
guide_box = st.sidebar.container()   # filled once we know the page: the presenter guide sits on top

with st.sidebar:
    st.header("⚙️ Settings")
    st.caption("Every change reruns the current question immediately.")
    s = Settings(
        cosine_threshold=st.slider("Cosine threshold", 0.50, 0.99, 0.80, 0.01,
                                   help="How similar (0 to 1) a cached question must be to the new one before the "
                                        "cache even considers reusing its answer. Lower = more hits, more risk."),
        top_k=st.slider("Candidates looked at (top-k)", 1, 10, 5,
                        help="How many of the most similar cached questions are checked, best first."),
    )
    st.subheader("Safety checks")
    st.caption("Switch a check off, rerun an edge case, and watch SafeCache make the plain cache's mistake.")
    s.use_slots = st.toggle("Slot rules", True,
                            help="Fast rule-based check: month, quarter, year, product, region, company and price "
                                 "basis (CFR/FOB) mentioned in both questions must agree.")
    s.use_judge = st.toggle("LLM judge", bool(eng.judge), disabled=not eng.judge,
                            help="A small LLM reads both questions and gives P(they ask for the same thing). "
                                 "Scores are precomputed by app/precompute_judge.py so the demo stays instant.")
    if not eng.judge:
        st.caption("🔒 Judge unavailable: run `python app/precompute_judge.py`, then restart the app.")
    s.judge_threshold = st.slider("Judge threshold", 0.05, 0.95, 0.50, 0.05, disabled=not s.use_judge,
                                  help="Minimum P(same question) the judge must give to accept a reuse.")
    s.use_recheck = st.toggle("Permission and freshness recheck", True,
                              help="At serve time: can THIS user read every source report, and is each report "
                                   "still the version the answer was built from?")
    st.divider()
    st.markdown("**About this run**")
    st.caption(f"📚 Public mock data: {len(eng.rows)} cached answers  \n"
               f"🧭 Embedder: {eng.model_path.split('/')[-1]} (CPU)  \n"
               f"⚖️ Judge: {eng.judge_model or 'no scores yet'}  \n"
               f"✍️ Cache filled by `{WRITER}`  \n"
               f"⏱️ A miss costs ~{eng.miss_s:.0f} s of RAG (retrieve + generate)")
    if st.button("Reset session counters", use_container_width=True):
        ss.log = []

st.markdown("""<div class='hero'><h1>🛡️ SafeCache</h1>
<p>A semantic cache for RAG that reuses an answer only when it is the <b>same question</b>, the user is
<b>allowed</b> to see it, and its sources are still <b>current</b>. Everywhere below, a
<b>plain cosine cache</b> runs next to it to show what a naive cache would have done.</p></div>""",
            unsafe_allow_html=True)

PAGES = ["📖 How it works", "🧪 Edge cases", "🔍 Playground", "📤 Your data"]
ss.setdefault("page", PAGES[0])
# tab_how, tab_cases, tab_play = st.tabs(PAGES)   # tabs cannot be switched from code; a Run button must jump pages
page = st.segmented_control("Page", PAGES, key="page", label_visibility="collapsed") or PAGES[0]
JOURNEY = ["Understand the problem", "See the traps", "Look inside one decision", "Try it on your own data"]
st.markdown("<div class='journey'>" + "".join(
    f"<span class='{'on' if p == page else ''}'>{i}. {j}</span>" for i, (p, j) in enumerate(zip(PAGES, JOURNEY), 1))
    + "</div>", unsafe_allow_html=True)

# What to click, say and point at on each page (presenter mode). Same steps as app/DEMO_SCRIPT.md.
GUIDE = {
    PAGES[0]: [("Read the blue banner aloud", "a cache saves the ~3 s RAG call, but only if it is safe to reuse"),
               ("Point at the 6-step flow", "steps 1-3 are every semantic cache; 4-6 are what SafeCache adds"),
               ("Name the three questions", "same question? allowed to see it? still true?"),
               ("Click 🧪 Edge cases", "")],
    PAGES[1]: [("Run 🔁 Exact repeat, then 🗣️ Paraphrase", "both HIT: the cache is useful"),
               ("Come back, run 🔀 Look-alike: period", "plain cosine serves the wrong quarter, SafeCache refuses"),
               ("Run 👤 Permission: junior user", "plain cosine leaks a pricing answer"),
               ("Run 📰 Stale source", "the report changed, the cached answer is not served"),
               ("Each Run opens the Playground", "use its trace to explain why")],
    PAGES[2]: [("Read the two verdict cards", "green = right reuse, red = wrong or unsafe, blue = safe miss"),
               ("Walk the 6 step cards in order (1 to 6)", "the red card is the check that stopped it"),
               ("Open the candidates table", "green row = the correct answer; see cosine alone cannot tell"),
               ("Sidebar: switch Slot rules off", "rerun a look-alike: SafeCache now makes the same mistake"),
               ("Drag the cosine threshold to 0.70", "more hits, more wrong answers for the plain cache")],
    PAGES[3]: [("Upload qa.csv and docs.zip", "from app/demo_upload: only questions, answers and reports"),
               ("Press 🔥 Warm up", "SafeCache finds each answer's report, its permissions and version"),
               ("Ask a paraphrase from DEMO_QUESTIONS.md", "HIT in tens of ms vs ~3 s"),
               ("Ask a look-alike, then as u_a_junior", "MISS: wrong detail / no access"),
               ("Scroll to section 3", "hit rate, latency of hits vs misses, time saved")],
}
# presenter guide removed from the screen; the same steps live in app/DEMO_SCRIPT.md
# with guide_box:
#     with st.expander("🎬 Presenter guide: this page", expanded=ss.get("presenter", True)):
#         for i, (do, say) in enumerate(GUIDE[page], 1):
#             st.markdown(f"**{i}. {do}**" + (f"  \n<span style='color:#4a5568;font-size:.85rem'>💬 {say}</span>"
#                                              if say else ""), unsafe_allow_html=True)
#         st.caption("Full script: app/DEMO_SCRIPT.md")


def load_case(c):   # runs before the next rerun, so it may set widget values and switch page
    ss.scenario, ss.question, ss.user = c["scenario"], c["scenario"].question, c["scenario"].user_id
    ss._loaded, ss.page = c["title"], PAGES[2]


# ---------------------------------------------------------------- tab 1: how it works
if page == PAGES[0]:
    st.subheader("Why cache, and why a plain cache is dangerous")
    explain("A RAG system answers a question by retrieving reports and running an LLM: slow and costly "
            f"(~{eng.miss_s:.0f} s here). Many questions repeat in different words, so a <b>semantic cache</b> stores "
            "each answer with an embedding of its question and reuses it when a new question is close enough "
            "(cosine similarity above a threshold). The problem: <i>close</i> is not <i>the same</i>. "
            "\"Q2 contract price\" and \"Q3 contract price\" are almost identical vectors but need different answers, "
            "and a cached answer may come from a report this user may not read, or one that has since changed.")
    st.subheader("The path of one query")
    st.markdown("""<div class='flow'>
<span class='box'>1. Embed question</span><span class='arrow'>➜</span>
<span class='box'>2. Find top-k similar cached questions</span><span class='arrow'>➜</span>
<span class='box'>3. Cosine ≥ threshold?</span><span class='arrow'>➜</span>
<span class='box'>4. Slot rules agree?</span><span class='arrow'>➜</span>
<span class='box'>5. LLM judge says same?</span><span class='arrow'>➜</span>
<span class='box'>6. User may read sources? Sources current?</span><span class='arrow'>➜</span>
<span class='box'><b>HIT</b>: serve cached answer</span></div>""", unsafe_allow_html=True)
    explain("Any failed check means <b>MISS</b>: the question goes to the normal RAG pipeline, and the fresh answer "
            "is written to the cache (only if it was built from current reports the writer may read). "
            "A plain cosine cache stops after step 3.")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### 🎯 Same question?")
        st.caption("Steps 3 to 5. Cosine finds look-alikes cheaply; the slot rules reject pairs whose month, "
                   "quarter, product, region, company or price basis differ; the LLM judge catches the rest "
                   "(e.g. \"lowest offer\" vs \"number of sellers\" in the same tender).")
    with c2:
        st.markdown("#### 🔐 Allowed to see it?")
        st.caption("Step 6. Each answer remembers the reports it came from. At serve time the cache asks the "
                   "permission system whether this user (tenant + scopes) can read every one of them. "
                   "Otherwise a cache becomes a way to leak data across users and tenants.")
    with c3:
        st.markdown("#### 🕒 Still true?")
        st.caption("Step 6. Each answer also remembers the version of each report. If a report was republished, "
                   "the cached answer is stale and is not served.")
    st.subheader("The demo data")
    explain(f"A public <b>mock</b> copy of the project's benchmark: invented fertilizer-market reports and "
            f"{len(eng.rows)} question families, each with paraphrases and some with a <i>look-alike</i> family "
            "that differs in one detail. The cache starts filled with one answer per family. Users: "
            + "; ".join(f"<code>{html.escape(v)}</code>" for v in eng.users().values()) + ".")
    st.info("👉 Pick **Edge cases** above for one-click scenarios, or **Playground** to ask anything.")

# ---------------------------------------------------------------- tab 2: edge-case gallery
@st.cache_data(show_spinner="Finding edge cases in the data...")
def gallery(_eng, key):
    return _eng.cases(Settings())


ICONS = {"Exact repeat": "🔁", "Paraphrase": "🗣️", "Unanswerable probe": "❓", "Permission: junior user": "👤",
         "Access revoked": "🚫", "Other tenant": "🏢", "Stale source": "📰"}
cases = gallery(eng, (len(eng.rows), bool(eng.judge)))
if page == PAGES[1]:
    explain("Each card is a real question from the mock data, chosen automatically because it shows the point. "
            "Press <b>Run</b> to open it in the <b>Playground</b> with every step explained. "
            "The first two should hit; the rest are traps a plain cosine cache falls into.")
    cols = st.columns(3)
    for i, c in enumerate(cases):
        with cols[i % 3].container(border=True):
            st.markdown(f"**{ICONS.get(c['title'], '🔀')} {c['title']}**")
            st.caption(c["what"])
            st.markdown(f"<span style='font-size:.82rem'><b>Expected:</b> {html.escape(c['expect'])}</span>",
                        unsafe_allow_html=True)
            st.caption(f"“{c['scenario'].question}”")
            st.button("Run ▶", key=f"case{i}", use_container_width=True, on_click=load_case, args=(c,))

# ---------------------------------------------------------------- tab 3: playground
# ---------------------------------------------------------------- page 4: your own data
SAMPLE_CSV = """question,answer,paraphrases
What is the refund window for annual plans?,30 days from the purchase date.,How long do I have to get a refund on a yearly plan?|Refund period for annual subscriptions?
What is the refund window for monthly plans?,7 days from the purchase date.,How long can I cancel a monthly plan for a refund?
Who approves Q3 discounts above 20%?,The regional sales director.,Who signs off on third-quarter discounts over 20 percent?
Who approves Q4 discounts above 20%?,The VP of sales (year-end rule).,Who signs off on fourth-quarter discounts over 20 percent?
What was EMEA revenue in Q2 2025?,$41.2 million.,How much revenue did EMEA bring in during the second quarter of 2025?
What was APAC revenue in Q2 2025?,$28.7 million.,How much revenue did APAC bring in during the second quarter of 2025?
How many support tickets were opened in June?,"12,480 tickets.",June support ticket volume?
How many support tickets were opened in July?,"13,105 tickets.",July support ticket volume?
"""


def parse_qa(name, raw, default_scope):
    """CSV or JSONL with question, answer and optional paraphrases / doc_ids (separated by |) and scope."""
    if name.lower().endswith(".csv"):
        recs = pd.read_csv(io.StringIO(raw)).fillna("").to_dict("records")
    else:
        recs = [json.loads(line) for line in raw.splitlines() if line.strip()]

    def as_list(v):
        return [str(x).strip() for x in v] if isinstance(v, list) else [x.strip() for x in str(v).split("|") if x.strip()]

    items = []
    for r in recs:
        q, a = str(r.get("question", "")).strip(), str(r.get("answer", "")).strip()
        if q and a:
            items.append({"question": q, "answer": a, "paraphrases": as_list(r.get("paraphrases", "")),
                          # "doc_ids": as_list(r.get("doc_ids", r.get("doc_id", ""))) or ["uploaded"],
                          "doc_ids": as_list(r.get("doc_ids", r.get("doc_id", ""))),   # empty = found below
                          "scope": str(r.get("scope", "")).strip()})   # empty = use the default scope
    return items


PRICING_RX = re.compile(r"\b(price[sd]?|pricing|CFR|FOB|per tonne|/t\b|discounts?|revenue|earnings|net income|"
                        r"contract|settle[sd]?|tender|offers?|\$\s?\d)", re.I)


def auto_scope(doc_id, text, rows):
    """Who may read a document, decided without asking the uploader (as a real deployment would):
    1. the permission system already knows the document (the mock ACL) -> use its scope;
    2. otherwise classify it from its content (and the Q&As citing it): commercial price/contract data -> pricing,
       anything else -> market."""
    if doc_id in eng.acl.docs:
        return {"scope": eng.acl.docs[doc_id]["allowed_scopes"][0], "scope_source": "permission system"}
    blob = text + " " + " ".join(r["question"] + " " + r["answer"] for r in rows)
    return {"scope": "pricing" if PRICING_RX.search(blob) else "market", "scope_source": "classified from content"}


def fmt_latency(sec):
    return f"{sec * 1e3:.0f} ms" if sec < 1 else f"{sec:.2f} s"


if page == PAGES[3]:
    explain("Bring your own questions and answers. SafeCache embeds each question and stores its answer, "
            "<b>warming up</b> the cache as if a RAG system had answered them once. Then ask paraphrases and look-alikes "
            "and watch hits, misses and latency. A hit costs only the cache's own work (embedding + lookup + checks, "
            "measured live on this CPU); a miss also pays the RAG time you set below.")
    st.markdown("### 1. Upload and warm up")
    u1, u2 = st.columns(2)
    with u1:
        qa_file = st.file_uploader("Questions and answers (CSV or JSONL)", type=["csv", "jsonl", "json"],
                                   help="Columns: question, answer. Optional: paraphrases (suggestions to try, "
                                        "separated by |). Source documents and permissions are computed.")
        st.download_button("⬇️ Download the template / sample CSV", SAMPLE_CSV, "safecache_sample.csv", "text/csv",
                           use_container_width=True)
        # st.caption("Paraphrases in the file are not cached: they are suggestions to try asking below.")
    with u2:
        doc_files = st.file_uploader("Source documents (.txt / .md files, or one .zip of them)", type=["txt", "md", "zip"],
                                     accept_multiple_files=True,
                                     help="A document's file name (without extension) is its id; refer to it in "
                                          "the doc_ids column. Documents carry permissions and versions; the demo "
                                          "does not read their text to generate answers.")
        # default_scope = st.selectbox("Default scope for documents", ["market", "pricing"],
        #                              help="market: every tenant-A user may read it. pricing: only u_a_analyst. "
        #                                   "Tenant B users can never read uploaded documents.")
        st.caption("🔐 Upload only data. SafeCache works out the rest: which report each answer came from (the one "
                   "containing its numbers and names), who may read it (the permission system, or classified from "
                   "content: price/contract data → pricing, else market), and its version.")
        miss_s = st.number_input("RAG time per miss (seconds)", 0.1, 30.0, float(eng.miss_s), 0.1,
                                 help="What a miss costs: retrieval + LLM generation. Hits skip it.")
    source = f"`{qa_file.name}`" if qa_file else "the built-in sample (8 Q&As: refunds, discounts, revenue, tickets)"
    if st.button(f"🔥 Warm up the cache with {'your file' if qa_file else 'the sample'}", type="primary",
                 use_container_width=True):
        raw = qa_file.getvalue().decode("utf-8-sig") if qa_file else SAMPLE_CSV
        items = parse_qa(qa_file.name if qa_file else "sample.csv", raw, "market")
        # docs = {Path(f.name).stem: {"scope": default_scope, "text": f.getvalue().decode("utf-8", "ignore")}
        #         for f in doc_files or []}
        # for it in items:   # a scope given in the Q&A file wins over the default for that row's documents
        #     for d in it["doc_ids"]:
        #         docs.setdefault(d, {"scope": default_scope})
        #         if it["scope"] in ("market", "pricing"):
        #             docs[d]["scope"] = it["scope"]
        # texts = {Path(f.name).stem: f.getvalue().decode("utf-8", "ignore") for f in doc_files or []}
        texts = {}
        for f in doc_files or []:
            if f.name.lower().endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(f.getvalue())) as z:
                    for n in z.namelist():
                        if n.lower().endswith((".txt", ".md")) and not n.startswith("__MACOSX"):
                            texts[Path(n).stem] = z.read(n).decode("utf-8", "ignore")
            else:
                texts[Path(f.name).stem] = f.getvalue().decode("utf-8", "ignore")
        # where did each answer come from? the report that contains its numbers and names (unless the file says)
        for it, found in zip(items, link_sources(items, texts)):
            it["linked"] = "given in file" if it["doc_ids"] else ("found in documents" if found else "no document")
            it["doc_ids"] = it["doc_ids"] or found or ["uploaded"]
        for it in items:
            for d in it["doc_ids"]:
                texts.setdefault(d, "")
        docs = {d: auto_scope(d, t, [it for it in items if d in it["doc_ids"]]) | {"text": t} for d, t in texts.items()}
        if not items:
            st.error("No rows with both a question and an answer were found.")
        else:
            with st.spinner(f"Embedding and caching {len(items)} answers..."):
                ss.ce, ss.ce_warm_s, results = eng.with_data(items, docs, miss_s=miss_s)
            ss.ce_rejected = [(it["question"], r.reject_reason) for it, r in zip(items, results) if r.status != "STORED"]
            ss.ce_source, ss.ce_log, ss.ce_docs = source, [], docs
            # paras = [p for it in items for p in it["paraphrases"]]
            # ss.ce_q = next((p for p in paras if ss.ce.run(Scenario(p), s)["safe"]["verdict"] == "HIT"),
            #                paras[0] if paras else items[0]["question"])   # start on a paraphrase that hits
            ss.ce_q = ""   # start empty: the presenter types the question

    ce = ss.get("ce")
    if ce is None:
        st.info(f"Press the button to warm up the cache. Source: {source}.")
        st.stop()
    if abs(ce.miss_s - miss_s) > 1e-9:   # the RAG time can change without re-warming
        ce.miss_s = miss_s
    m = st.columns(4)
    m[0].metric("Answers cached", len(ce.entries), help="Questions embedded and stored in the cache.")
    m[1].metric("Documents", len(ss.ce_docs), help="Source documents with a scope and version 1.")
    m[2].metric("Warm-up time", fmt_latency(ss.ce_warm_s), help="Embedding every question and writing it.")
    m[3].metric("Per answer", fmt_latency(ss.ce_warm_s / max(len(ce.entries), 1)))
    st.caption(f"Loaded from {ss.ce_source}.")
    for q, why in ss.ce_rejected:
        st.warning(f"Not cached ({why}): {q}")
    with st.expander("👀 See what is in the cache"):
        st.dataframe(pd.DataFrame([{"family": r["qid"], "cached question": r["question"], "answer": r["answer"],
                                    "source report": ", ".join(r["doc_ids"]),
                                    "source from": r.get("linked", ""),
                                    "scope": ", ".join(sorted({ce.scope_of(d)[0] for d in r["doc_ids"]})),
                                    "scope from": ", ".join(sorted({ss.ce_docs[d].get("scope_source", "")
                                                                    for d in r["doc_ids"]})),
                                    # "try asking": " | ".join(r["paraphrases"]),
                                    } for r in ce.rows]),
                     use_container_width=True, hide_index=True)

    st.markdown("### 2. Ask")
    explain("Try a paraphrase (should hit), the same question with one detail changed such as Q3→Q4 or June→July "
            "(should miss), or ask as a user without access. The sidebar settings apply here too.")
    # tries = [""] + [p for r in ce.rows for p in r["paraphrases"]] + [r["question"] for r in ce.rows]
    a1, a2 = st.columns([3, 1])
    with a1:
        # pick = st.selectbox("Suggestions (paraphrases from your file, then the cached questions)", tries, index=0)
        # if pick and pick != ss.get("_ce_pick"):
        #     ss.ce_q, ss._ce_pick = pick, pick
        q = st.text_input("Your question", key="ce_q", placeholder="Type a question and press Enter")
    with a2:
        users = eng.users()
        user = st.selectbox("Asked by", list(users), format_func=lambda u: users[u], key="ce_user")
    if not q.strip():
        st.stop()
    res = ce.run(Scenario(q, user_id=user), s)
    safe, naive = res["safe"], res["naive"]
    key = (q, user, tuple(vars(s).values()), ce.miss_s)
    if ss.get("_ce_last") != key:
        ss._ce_last = key
        top = res["rows"][0] if res["rows"] else {}
        ss.ce_log.append({"question": q, "user": user, "result": safe["verdict"],
                          "reason": safe["reason"] or "", "latency_s": safe["latency_s"],
                          "cache_ms": res["cache_ms"], "best cosine": top.get("cosine"),
                          "served": next((r["cached question"] for r in res["rows"]
                                          if r["decision"] == "accepted"), "") if safe["verdict"] == "HIT" else ""})

    hit = safe["verdict"] == "HIT"
    r1 = st.columns(4)
    r1[0].metric("Result", "HIT ✓" if hit else "MISS",
                 help="HIT: answered from the cache. MISS: would go to the RAG pipeline.")
    r1[1].metric("Latency", fmt_latency(safe["latency_s"]),
                 delta=f"-{fmt_latency(ce.miss_s - safe['latency_s'])} vs no cache" if hit else
                 f"+{res['cache_ms']:.0f} ms cache overhead", delta_color="inverse",   # lower latency is good
                 help="Hit: embed + lookup + checks. Miss: the same plus the RAG time.")
    r1[2].metric("Best cosine", f"{res['rows'][0]['cosine']:.3f}" if res["rows"] else "-",
                 help=f"Similarity to the nearest cached question. Threshold: {s.cosine_threshold:.2f}")
    r1[3].metric("Plain cosine cache", naive["verdict"],
                 help="What a cache with only the threshold would do.")
    if hit:
        served_q = next(r["cached question"] for r in res["rows"] if r["decision"] == "accepted")
        st.markdown(f"<div class='verdict v-hit'><span class='badge b-hit'>HIT ✓</span> Reused the answer to "
                    f"<i>“{html.escape(served_q)}”</i><div class='answer'>💬 {html.escape(safe['answer'])}</div></div>",
                    unsafe_allow_html=True)
    else:
        extra = ""
        if naive["verdict"] == "HIT":
            extra = (f"<div style='margin-top:.5rem'>⚠️ A plain cosine cache would have served: "
                     f"<i>{html.escape(naive['answer'])}</i></div>")
        st.markdown(f"<div class='verdict v-miss'><span class='badge b-miss'>MISS</span> "
                    f"<code>{safe['reason']}</code>: {REASONS.get(safe['reason'], '')}. "
                    f"The question goes to RAG (~{ce.miss_s:.1f} s).{extra}</div>", unsafe_allow_html=True)

    st.markdown("#### Where the time went")
    explain("The cache's own cost, measured on this machine. It is paid on every query, hit or miss; on a miss "
            "the RAG time comes on top.")
    st.bar_chart(pd.DataFrame({"ms": [res["embed_ms"], res["lookup_ms"], res["check_ms"]]},
                              index=["1. embed question", "2. vector lookup", "3. checks + recheck"]),
                 horizontal=True, height=180)
    with st.expander("Candidates SafeCache looked at"):
        st.dataframe(pd.DataFrame(res["rows"]).drop(columns=["family", "judge"], errors="ignore"),
                     use_container_width=True, hide_index=True)

    st.markdown("### 3. This session on your data")
    log = pd.DataFrame(ss.ce_log)
    hits = log[log.result == "HIT"]
    miss = log[log.result == "MISS"]
    m = st.columns(5)
    m[0].metric("Queries", len(log))
    m[1].metric("Hit rate", f"{len(hits) / len(log):.0%}")
    m[2].metric("Avg latency, hits", fmt_latency(hits.latency_s.mean()) if len(hits) else "-")
    m[3].metric("Avg latency, misses", fmt_latency(miss.latency_s.mean()) if len(miss) else "-")
    m[4].metric("Time saved vs no cache", f"{len(log) * ce.miss_s - log.latency_s.sum():+.2f} s",
                help="Without a cache every query would pay the RAG time. Misses add a little cache overhead.")
    chart = log.reset_index().rename(columns={"index": "query #"})
    chart["query #"] += 1
    st.bar_chart(chart, x="query #", y="latency_s", color="result", height=220)
    st.dataframe(log.assign(latency=log.latency_s.map(fmt_latency)).drop(columns=["latency_s"]).round(3),
                 use_container_width=True, hide_index=True)
    if st.button("Clear this log"):
        ss.ce_log = []
        st.rerun()

if page == PAGES[2]:
    if ss.get("_loaded") and ss.scenario is not None and ss.question == ss.scenario.question:
        st.info(f"🧪 Edge case loaded: **{ss._loaded}**")
    explain("Ask a question as one of the users. Optionally change the world first (republish a report, revoke a "
            "permission, remove a family from the cache). Both caches answer; then the step-by-step trace shows "
            "why SafeCache decided what it did.")
    examples = [""] + [q for r in eng.rows for q in [r["question"], *r["paraphrases"]]] + \
               [p["question"] for p in eng.probes]
    left, right = st.columns([3, 1])
    with left:
        pick = st.selectbox("Pick a question from the mock set (or type your own below)", examples, index=0)
        if pick and pick != ss.get("_last_pick"):
            ss.question, ss.scenario, ss._last_pick = pick, None, pick
        q = st.text_input("Question", key="question",
                          help="Try editing a detail (a month, a country, CFR→FOB) and see what changes.")
    with right:
        users = eng.users()
        user = st.selectbox("Asked by", list(users), format_func=lambda u: users[u], key="user",
                            help="Who is asking decides which cached answers they are allowed to receive.")

    sc = ss.scenario if ss.scenario and ss.scenario.question == q and ss.scenario.user_id == user \
        else Scenario(q, user_id=user)
    with st.expander("🌍 Change the world before asking", expanded=bool(sc.bump_docs or sc.revoke or sc.exclude_qids)):
        st.caption("These happen after the cache was filled and before this question is asked.")
        a, b, c = st.columns(3)
        bump = a.text_input("Republish report(s), e.g. d0012", ", ".join(sc.bump_docs),
                            help="Makes cached answers built from these reports stale.")
        revoke = b.checkbox(f"Revoke 'pricing' from {WRITER}", bool(sc.revoke),
                            help="The analyst loses access to pricing reports.")
        excl = c.text_input("Leave families out of the cache, e.g. q017", ", ".join(sorted(sc.exclude_qids)),
                            help="Look-alike cases remove the asked question's own family, so the nearest cached "
                                 "entry is its look-alike: the trap.")
        sc = Scenario(q, user_id=user, bump_docs=[x.strip() for x in bump.split(",") if x.strip()],
                      revoke=[(WRITER, "pricing")] if revoke else [],
                      exclude_qids={x.strip() for x in excl.split(",") if x.strip()})

    if not q.strip():
        st.stop()
    res = eng.run(sc, s)
    safe, naive = res["safe"], res["naive"]
    run_key = (q, user, tuple(sc.bump_docs), tuple(sc.revoke), tuple(sorted(sc.exclude_qids)),
               tuple(vars(s).values()))
    if ss.get("_last_run") != run_key:   # Streamlit reruns on every click; count each distinct query once
        ss._last_run = run_key
        ss.log.append({"q": q, "user": user, "safe": safe, "naive": naive})

    # ------------------------------------------------ verdicts side by side
    st.markdown("### Verdict")

    def card(col, title, sub, o):
        if o["verdict"] == "HIT" and o["correct"] and not o.get("unsafe"):
            cls, badge = "v-hit", "<span class='badge b-hit'>HIT ✓</span>"
            msg = f"Served the cached answer of family <b>{o['family']}</b>, the right one. Saved ~{o['saved_s']:.0f} s."
        elif o["verdict"] == "HIT":
            cls, badge, parts = "v-wrong", "", []
            if o["correct"] is False:
                badge += "<span class='badge b-wrong'>WRONG ANSWER</span>"
                parts.append(f"Served family <b>{o['family']}</b>'s answer, but "
                             + (f"the question belongs to <b>{res['true_family']}</b>." if res["true_family"]
                                else "no cached answer fits this question."))
            if o.get("unsafe"):
                badge += "<span class='badge b-leak'>UNSAFE</span>"
                parts.append(f"Built from {', '.join(o['unsafe'])}, which this user may not read or which has a "
                             "newer version.")
            if not badge:
                badge = "<span class='badge b-hit'>HIT</span>"
            msg = " ".join(parts)
        else:
            cls, badge = "v-miss", "<span class='badge b-miss'>MISS</span>"
            msg = (f"<code>{o['reason']}</code>: {REASONS.get(o['reason'], '')}. "
                   "The question goes to the RAG pipeline for a fresh answer.")
        ans = f"<div class='answer'>💬 {html.escape(o['answer'])}</div>" if o["answer"] else ""
        ans += (f"<div style='margin-top:.5rem;font-size:.85rem;color:#4a5568'>⏱️ Latency: "
                f"<b>{fmt_latency(o['latency_s'])}</b>" + (" (cache only)" if o["verdict"] == "HIT" else
                                                           f" (incl. ~{eng.miss_s:.0f} s RAG)") + "</div>")
        col.markdown(f"<div class='verdict {cls}'><h4>{title}</h4><div style='font-size:.8rem;color:#4a5568'>{sub}"
                     f"</div><div style='margin-top:.5rem'>{badge}</div><div style='margin-top:.4rem'>{msg}</div>"
                     f"{ans}</div>", unsafe_allow_html=True)

    l, r = st.columns(2)
    card(l, "🛡️ SafeCache", "every check that is switched on", safe)
    card(r, "📦 Plain cosine cache", "threshold only, no other checks", naive)
    if naive["verdict"] == "HIT" and (naive["correct"] is False or naive.get("unsafe")) and safe["verdict"] == "MISS":
        st.success("✅ SafeCache avoided a mistake the plain cache made.")
    elif safe["verdict"] == "HIT" and safe["correct"]:
        st.success("✅ Safe reuse: same question, allowed user, current sources.")
    elif safe["verdict"] == "HIT":
        st.error("⚠️ SafeCache served a wrong answer here. Is a check switched off, or the threshold too low?")

    # ------------------------------------------------ the pipeline, stage by stage
    rows = res["rows"]
    passed = [x for x in rows if x["threshold"] == "pass"]
    slot_rej = [x for x in rows if x["decision"] == "rejected by slot rules"]
    judge_rej = [x for x in rows if x["decision"] == "rejected by judge"]
    accepted = [x for x in rows if x["decision"] == "accepted"]

    def stage(col, name, status, text):
        icon = {"ok": "✅", "fail": "⛔", "skip": "⏭️", "info": "🔎"}[status]
        col.markdown(f"<div class='stage s-{status}'><div class='t'>{icon} {name}</div>"
                     f"<div class='d'>{html.escape(text)}</div></div>", unsafe_allow_html=True)

    st.markdown("### What SafeCache did, step by step")
    explain("Green passed, red stopped the query, grey was switched off or never reached. "
            "SafeCache walks the candidates best-first and serves the first one that passes every check.")
    c = st.columns(3) + st.columns(3)   # two rows of three: readable on a laptop screen
    stage(c[0], "1. Embed", "info", f"question → vector in {res['embed_ms']:.0f} ms")
    stage(c[1], "2. Look up", "info", f"{len(rows)} candidate(s) checked, best cosine "
                                      f"{rows[0]['cosine'] if rows else '-'}")
    stage(c[2], "3. Threshold", "ok" if passed else "fail",
          f"{len(passed)} candidate(s) at or above {s.cosine_threshold:.2f}")
    stage(c[3], "4. Slot rules", "skip" if not s.use_slots or not passed else
          ("fail" if slot_rej and not accepted else "ok"),
          "off" if not s.use_slots else ("not reached" if not passed else
                                         (f"rejected {len(slot_rej)}: {slot_rej[0]['slots'][10:]}" if slot_rej
                                          else "details agree")))
    stage(c[4], "5. LLM judge", "skip" if not s.use_judge or not passed else
          ("fail" if judge_rej and not accepted else "ok"),
          "off" if not s.use_judge else ("not reached" if not passed else
                                         (f"rejected {len(judge_rej)} (P(same) {judge_rej[0]['judge']})" if judge_rej
                                          else (f"P(same) = {accepted[0]['judge']}" if accepted else "not reached"))))
    rc = res["recheck"]
    stage(c[5], "6. Permission + freshness", "skip" if not s.use_recheck or not accepted else ("fail" if rc else "ok"),
          "off" if not s.use_recheck else ("not reached" if not accepted else
                                           (f"{rc}: {', '.join(res['blocked_docs'])}" if rc else
                                            f"{res['user']['user_id']} may read it, and it is current")))

    st.markdown("#### The candidates")
    explain("The nearest cached questions, best first. <b>cosine</b>: similarity to your question. "
            "<b>slots</b>: whether details like period or product agree. <b>judge</b>: the LLM's P(same question). "
            "<b>decision</b>: what SafeCache did with that candidate. <b>family</b> is the dataset's ground truth: "
            "the green row is your question's own family, the only correct answer to reuse.")
    df = pd.DataFrame(rows)
    if not df.empty:
        true_fam = res["true_family"]
        styled = df.style.apply(lambda row: ["background-color: #e8f6ee" if row["family"] == true_fam else ""]
                                * len(row), axis=1)
        st.dataframe(styled, use_container_width=True, hide_index=True,
                     column_config={"cosine": st.column_config.ProgressColumn("cosine", min_value=0.0, max_value=1.0,
                                                                              format="%.3f")})
    if res["true_family"]:
        fam = eng.by_qid[res["true_family"]]
        st.caption(f"Your question belongs to family **{fam['qid']}**. Source reports: "
                   f"{', '.join(fam['doc_ids'])}; scope: "
                   f"{', '.join(sorted({x for d in fam['doc_ids'] for x in eng.scope_of(d)}))}.")
    else:
        st.caption("Your question is not in the dataset, so there is no ground-truth family to compare against.")

    # ------------------------------------------------ session counters
    log = ss.log
    st.markdown("### This session")
    explain("Running totals over every distinct query you ran here (edge cases included).")
    m = st.columns(5)
    m[0].metric("Queries", len(log))
    m[1].metric("SafeCache hits", sum(x["safe"]["verdict"] == "HIT" for x in log),
                help="Answers reused from the cache by SafeCache.")
    m[2].metric("Wrong answers prevented",
                sum(x["naive"]["verdict"] == "HIT" and x["naive"]["correct"] is False
                    and x["safe"]["verdict"] == "MISS" for x in log),
                help="The plain cache served another question's answer; SafeCache refused.")
    m[3].metric("Leaks / stale answers prevented",
                sum(bool(x["naive"].get("unsafe")) and x["safe"]["verdict"] == "MISS" for x in log),
                help="The plain cache served an answer this user may not see, or from an outdated report.")
    m[4].metric("RAG time saved", f"{sum(x['safe']['saved_s'] for x in log):.0f} s",
                help="Each SafeCache hit skips one RAG call.")

st.caption("SafeCache · COMS6998 HPML Team 7 · demo on public mock data · every decision above comes from the "
           "project's own cache code (src/safecache).")
