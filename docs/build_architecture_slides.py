"""Build the 2-slide SafeCache architecture and results draft."""
import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

OUT = sys.argv[1]

INK = RGBColor(0x1F, 0x2A, 0x30)      # main text
MUTED = RGBColor(0x5B, 0x67, 0x70)    # captions
TEAL = RGBColor(0x0F, 0x6E, 0x72)     # ours / headers
TEAL_LT = RGBColor(0xDC, 0xEE, 0xED)  # ours row fill
CARD = RGBColor(0xF2, 0xF5, 0xF6)     # card background
GREY_LT = RGBColor(0xE6, 0xE9, 0xEB)  # baseline row fill
AMBER = RGBColor(0xB8, 0x6E, 0x00)    # TBD text
AMBER_LT = RGBColor(0xFF, 0xF1, 0xD6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD = "Cambria"
BODY = "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, paras, size=11, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, margin=0.0, name=None):
    """paras: list of paragraphs; each paragraph is a str or a list of (text, {opts}) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(margin))
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        runs = [(para, {})] if isinstance(para, str) else para
        for t, o in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = o.get("color", color)
        if isinstance(para, list) and para and para[0][1].get("space_after") is not None:
            p.space_after = Pt(para[0][1]["space_after"])
    return tb


def box(slide, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    if name:
        s.name = name
    return s


def badge(slide, x, y, label, d=0.42):
    c = box(slide, x, y, d, d, TEAL, shape=MSO_SHAPE.OVAL)
    tf = c.text_frame
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = HEAD, Pt(16), True, WHITE


def chips(slide, x, y, items, h=0.36, gap=0.16, size=10, fill=WHITE, color=INK, max_w=None):
    """A row of rounded chips joined by arrows. items: list of (label, width)."""
    cx = x
    for i, (label, w) in enumerate(items):
        s = box(slide, cx, y, w, h, fill, radius=0.25)
        s.line.color.rgb = TEAL
        s.line.width = Pt(0.75)
        tf = s.text_frame
        for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, side, Inches(0.03))
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = label
        r.font.name, r.font.size, r.font.color.rgb = BODY, Pt(size), color
        cx += w
        if i < len(items) - 1:
            a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(cx + 0.03), Inches(y + h / 2 - 0.06),
                                       Inches(gap - 0.06), Inches(0.12))
            a.fill.solid()
            a.fill.fore_color.rgb = TEAL
            a.line.fill.background()
            cx += gap


def table(slide, x, y, col_w, rows, size=10, row_h=0.3, fills=None, header_fill=TEAL, name=None, aligns=None):
    """rows[0] is the header. A cell is a str or (str, {color, bold})."""
    shp = slide.shapes.add_table(len(rows), len(col_w), Inches(x), Inches(y), Inches(sum(col_w)),
                                 Inches(row_h * len(rows)))
    if name:
        shp.name = name
    t = shp.table
    t.horz_banding = False
    t.first_row = True
    for j, w in enumerate(col_w):
        t.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, cell_v in enumerate(row):
            val, o = (cell_v, {}) if isinstance(cell_v, str) else cell_v
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.025)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = header_fill
            else:
                c.fill.fore_color.rgb = (fills or {}).get(i, WHITE)
            if o.get("fill") is not None:
                c.fill.fore_color.rgb = o["fill"]
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            if aligns:
                p.alignment = aligns[j]
            if o.get("align") is not None:
                p.alignment = o["align"]
            r = p.add_run()
            r.text = val
            r.font.name = BODY
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", i == 0)
            r.font.color.rgb = WHITE if i == 0 else o.get("color", INK)
    return t


def frame(slide, title, subtitle, page):
    text(slide, 0.5, 0.28, 12.33, 0.6, [title], size=28, bold=True, font=HEAD, color=INK, name="Title")
    text(slide, 0.5, 0.86, 12.33, 0.35, [subtitle], size=12, color=MUTED, name="Subtitle")
    text(slide, 0.5, 7.08, 9.0, 0.28, ["SafeCache  |  draft for review, 2026-12-15  |  numbers measured on one 2010 corpus"],
         size=9, color=MUTED, name="Footer")
    text(slide, 11.83, 7.08, 1.0, 0.28, [str(page)], size=9, color=MUTED, align=PP_ALIGN.RIGHT, name="Page")


TBD = ("TBD", {"color": AMBER, "bold": True})

# ---------------------------------------------------------------- slide 1
s1 = prs.slides.add_slide(BLANK)
frame(s1, "SafeCache: from today's pipeline to a safe semantic cache",
      "Read left to right. Cells show correct hits (wrong hits), as shares of all queries. Thresholds keep wrong hits "
      "under 5% and are chosen on other look-alike families than the ones tested.", 1)

TOP, BOT = 1.38, 6.92
COLS = [(0.5, 3.15), (3.9, 4.35), (8.5, 4.33)]
for (cx, cw) in COLS:
    box(s1, cx, TOP, cw, BOT - TOP, CARD, radius=0.03)

# Part 1 -------------------------------------------------------------
x, w = COLS[0]
badge(s1, x + 0.18, TOP + 0.16, "1")
text(s1, x + 0.7, TOP + 0.1, w - 0.8, 0.55, ["Data and the company's", "pipeline today"], size=14, bold=True,
     font=HEAD, color=TEAL)
stats = [("149", "questions"), ("460", "phrasings: 149 originals\n+ 311 paraphrases"), ("74", "look-alike families"),
         ("90", "source documents")]
for k, (num, lab) in enumerate(stats):
    sx = x + 0.18 + (k % 2) * 1.45
    sy = TOP + 0.85 + (k // 2) * 1.05
    text(s1, sx, sy, 1.4, 0.45, [num], size=26, bold=True, font=HEAD, color=TEAL)
    text(s1, sx, sy + 0.45, 1.4, 0.55, lab.split("\n"), size=10, color=MUTED)
text(s1, x + 0.18, TOP + 3.0, w - 0.36, 0.9,
     ["A look-alike reads almost the same as another question but has a different answer, e.g. the same price "
      "in March and in April.", ""], size=10, color=INK)
box(s1, x + 0.15, TOP + 3.75, w - 0.3, 1.62, WHITE, radius=0.05)
text(s1, x + 0.28, TOP + 3.82, w - 0.5, 0.3, ["Company pipeline (cosine + judge)"], size=11, bold=True, color=INK)
table(s1, x + 0.28, TOP + 4.15, [1.55, 1.05], [
    ["Metric", "Value"],
    ["Accuracy (460 questions)", TBD],
    ["Latency p50 / p95", TBD],
    ["Time to first token", TBD],
], size=10, row_h=0.28)

# Part 2 -------------------------------------------------------------
x, w = COLS[1]
badge(s1, x + 0.18, TOP + 0.16, "2")
text(s1, x + 0.7, TOP + 0.1, w - 0.8, 0.55, ["Same warm cache, no size limit:", "baseline against ours"], size=14,
     bold=True, font=HEAD, color=TEAL)
text(s1, x + 0.2, TOP + 0.78, 0.85, 0.36, ["Baseline"], size=10, bold=True, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
chips(s1, x + 1.0, TOP + 0.78, [("Cosine top 5", 1.05), ("Qwen3-4B judge", 1.2)])
text(s1, x + 0.2, TOP + 1.22, 0.85, 0.36, ["Ours"], size=10, bold=True, color=TEAL, anchor=MSO_ANCHOR.MIDDLE)
chips(s1, x + 1.0, TOP + 1.22, [("Cosine top 5", 1.05), ("Slot rules", 0.85), ("Qwen3-4B judge", 1.2)],
      fill=TEAL_LT)
table(s1, x + 0.15, TOP + 1.78, [1.5, 0.92, 0.92, 0.71], [
    ["Setup", "Test A", "Test B", "Judge ms / query"],
    ["Cosine only", "7.4% (5.0%)", "n/a", "0"],
    ["Baseline: cosine + judge", "83.7% (5.9%)", "59.5% (1.3%)", "37"],
    [("Ours: + slot rules", {"bold": True}), ("87.6% (4.8%)", {"bold": True}), ("83.3% (4.5%)", {"bold": True}),
     ("18", {"bold": True})],
    ["Upper bound: true look-alike labels + judge", "94.3% (1.3%)", "n/a", "n/a"],
], size=10, row_h=0.4, fills={2: GREY_LT, 3: TEAL_LT})
box(s1, x + 0.15, TOP + 3.92, w - 0.3, 0.55, WHITE, radius=0.08)
text(s1, x + 0.28, TOP + 3.94, w - 0.5, 0.52,
     [[("Ours: ", {"bold": True, "color": TEAL}), ("4 to 24 points more correct hits within the 5% limit, "
       "and in test B half the judge calls (2.46 against 5.0 per query).", {})]], size=11, anchor=MSO_ANCHOR.MIDDLE)
text(s1, x + 0.18, TOP + 4.6, w - 0.36, 0.9, [
    "Test A: every other phrasing cached, 460 queries (Shubham, starship204). Test B: the 149 originals cached, "
    "311 paraphrase queries (Ramya, Rishabh). Compare within a column: the tests differ in what is cached, the "
    "prompt and the thresholds. Judge ms = calls per query x 7.45 ms per call (Qwen3-4B, vLLM fp16, NVIDIA H200). "
    "Lookup (embed + search) takes 7.9 ms; judge time comes on top. End-to-end latency: TBD, needs the company's RAG time."],
    size=9, color=MUTED)

# Part 3 -------------------------------------------------------------
x, w = COLS[2]
badge(s1, x + 0.18, TOP + 0.16, "3")
text(s1, x + 0.7, TOP + 0.1, w - 0.8, 0.55, ["Real use: ours from an empty", "cache to a full one"], size=14,
     bold=True, font=HEAD, color=TEAL)
chips(s1, x + 0.15, TOP + 0.76, [("Cosine top 5", 0.8), ("Slot rules", 0.68), ("4B judge", 0.62),
                                 ("Miss: RAG, save", 0.95), ("Full: evict", 0.68)], size=9, gap=0.1,
      fill=TEAL_LT)
text(s1, x + 0.18, TOP + 1.18, w - 0.36, 0.3,
     [[("Empty cache at the start, no size limit ", {"bold": True}),
       ("(460-query streams)", {"color": MUTED})]], size=10)
table(s1, x + 0.15, TOP + 1.46, [2.73, 1.3], [
    ["Setup (best possible: 67.6%)", "Correct (wrong)"],
    ["Baseline: cosine + judge", "51.8% (5.6%)"],
    [("Ours", {"bold": True}), ("55.4% (3.7%)", {"bold": True})],
    ["  + check 2% of hits at random", "54.1% (3.6%)"],
    ["  + check if judge is sure but alone", "32.4% (3.5%)"],
    [("  + check if judge is unsure", {"color": TEAL, "bold": True}), ("43.1% (1.1%)", {"color": TEAL, "bold": True})],
], size=10, row_h=0.24, fills={1: GREY_LT, 2: TEAL_LT})
text(s1, x + 0.18, TOP + 2.96, w - 0.36, 0.3,
     [[("Warm cache, limited space ", {"bold": True}),
       ("(5,000 queries)", {"color": MUTED})]], size=10)
table(s1, x + 0.15, TOP + 3.24, [1.72, 0.77, 0.77, 0.77], [
    ["Cache holds", "10%", "25%", "50%"],
    ["Baseline: cosine + judge", "49.0 (0.6)", "64.0 (1.3)", "77.3 (2.4)"],
    [("Ours", {"bold": True}), ("49.9 (0.5)", {"bold": True}), ("65.3 (0.9)", {"bold": True}),
     ("78.7 (1.6)", {"bold": True})],
    ["  + random 2%", "49.3 (0.5)", "64.5 (0.9)", "77.8 (1.4)"],
    ["  + sure but alone", "35.2 (0.5)", "47.0 (0.9)", "57.6 (1.4)"],
    [("  + judge unsure", {"color": TEAL, "bold": True}), ("44.1 (0.0)", {"color": TEAL, "bold": True}),
     ("57.9 (0.1)", {"color": TEAL, "bold": True}), ("69.9 (0.5)", {"color": TEAL, "bold": True})],
], size=10, row_h=0.24, fills={1: GREY_LT, 2: TEAL_LT})
text(s1, x + 0.18, TOP + 4.74, w - 0.36, 0.8, [
    [("H200, vLLM fp16, one query at a time: a hit takes 29 ms p50 (51 ms p95), 22 ms of it the judge; "
      "a miss adds 8 ms p50 (76 ms p95) before RAG.",
      {"color": INK, "space_after": 2})],
    "Cache size: share of the 149 questions. All rows evict by group-aware GDSF. A check runs RAG and saves the "
    "new answer if it differs. Sure but alone: score > 0.9 and 2 of the top 3 below 0.5. Unsure: score < 0.01."],
    size=9, color=MUTED)

s1.notes_slide.notes_text_frame.text = (
    "Sources. Part 1: data/processed/miss_answers_149.jsonl; company numbers come from the main team's run of "
    "dt/test_questions_149.csv. Part 2, test A: results/local/warm/2026-12-12_141604 (warm-cache-ablation), "
    "matches starship204's diagnostic.py on pipeline. Test B: judge branch, "
    "results/h200_149/judge_canon/summary/variants.md on h200_testing_1512 (vLLM fp16, cosine+slots blend vs "
    "judge only; same numbers as the L4 run). H200 latency: results/h200_149/report/tables/canon_h200_vs_l4.csv "
    "(Qwen3-4B vLLM fp16 batch-1 p50 7.45 ms) and profile_timings.csv (hit path 7.9 ms = embed 7.7 + lookup 0.2).  Part 3: Rishabh's H200 run of sv-main h200/run_all.sh (code 87816dd), branch h200_testing_1512, "
    "results/h200_part3/2026-12-16_004827_vllm-fp16: accuracy from replay_summary.md, latency from live_summary.md "
    "(bench, ours, no check) and timing.csv. The HF bf16 run (2026-12-15_233245_hf-bf16) gives the same accuracy "
    "and about twice the latency (hit 57 ms p50, judge 50 ms per candidate). H200 judge scores match the laptop "
    "(Spearman 0.998, at most 0.3% of decisions flip at any threshold). Laptop numbers, for comparison: "
    "results/local/end_to_end/2026-12-12_170137, 2026-12-15_125535 and 2026-12-15_125606; the unsure rule gave "
    "45.9/59.0/71.1 there, 1 to 2 points above the H200, because a few scores sit near 0.01. Ours = starship204's "
    "setup: cosine >= 0.6 top 5, slot rules, Qwen3-4B judge-min, P(Yes) >= 1e-8. Slot rules are written for this "
    "corpus; without them the 4B judge gets 51.7% (5.7%) on the cold streams.")

# ---------------------------------------------------------------- slide 2
s2 = prs.slides.add_slide(BLANK)
frame(s2, "Everything we ran, and what each test showed",
      "All branches as of 2026-12-15. Correct (wrong) are shares of all queries. q = questions.", 2)

G = {"color": MUTED}
rows = [
    ["#", "Experiment", "Who, branch", "Setup", "Main result"],
    ["1", "Cosine threshold only", "Shubham, h200", "53 q, 212-query streams, empty start",
     "No threshold works: 0.70 gives 40.6% (38.4% wrong); 0.95 gives 6.5% (5.6%)"],
    ["2", "Learned scorer, Learn-then-Test", "Shubham, scoring-experiments", "53 q, warm cache",
     "37.2% at the 5% limit (cosine 3.2%); the limit broke in 3 of 6 held-out splits"],
    ["3", "First judge tests", "Shubham, scoring-experiments", "53 q, warm cache",
     "Qwen3-4B 44.0%, Qwen3-0.6B 34.1% at 5%; paired prompt as good but 15x slower"],
    ["4", "Judge models and quantization", "Ramya, Rishabh; H200", "149 q, streams, held out",
     "Qwen2.5-1.5B 31.6%, Qwen2.5-3B 27.4% at 5%; int8, 4-bit no gain; vLLM 6 to 7 ms"],
    ["5", "Slot rules + 4B judge (min prompt)", "starship204, pipeline", "149 q, warm cache and streams",
     "Warm 87.6% (4.8%), same on the H200; streams 55.4% (3.6%); 8B files not saved"],
    ["6", "Judge sweep: 5 models x 5 precisions", "Ramya, Rishabh; H200", "149 originals cached, 311 queries",
     "8B 89.7% (5.1%) at 5%, 86.5% (1.9%) at 2%; 4B 83.3% (4.5%), 75.9% (1.9%). Precision barely matters; "
     "vLLM 7 to 9 ms per call, HF int8 125 ms"],
    ["7", "Which checks to combine (grid)", "Shubham, warm-cache-ablation", "149 q, warm cache, 3 judge sizes",
     "No judge: cosine 7.4%, + slots 40.9%, + scorer 59.8%; with the 4B judge 83 to 88%"],
    ["8", "Empty cache at the start", "Shubham, warm-cache-ablation", "460-query streams, 3 seeds",
     "Ours 55.4% (3.6%), judge alone 51.7% (5.7%), no judge 30.4% (4.4%); best 67.6%"],
    ["9", "Limited cache space", "Shubham, warm-cache-ablation", "5,000 queries, cache holds 10 to 50%",
     "Group-aware GDSF beats first-in-first-out by 7 to 13 points; save every miss"],
    ["10", "Spot checks", "Shubham, warm-cache-ablation", "Rerun RAG on some hits",
     "Random 2%: wrong 4.3% to 1.7%. Judge unsure (score < 0.01): wrong 3.6% to 1.1%, 12 points fewer "
     "hits. Sure but alone: 23 points fewer, few catches"],
    ["11", "Generated paraphrases", "Shubham, warm-cache-ablation", "Qwen3-4B, 626 of 745 kept",
     "Cache policy ranking unchanged; the paraphrases still need a human review"],
    ["12", "Safety and scale", "Rishabh; H200", "Stale docs, access rules, 1M entries",
     "No stale or unauthorized answer served; lookup over 1M entries 0.7 to 1.1 ms"],
    ["13", "Rows 8 to 10 rerun on the H200", "Rishabh; H200", "sv-main h200/, vLLM fp16 and HF bf16",
     "Same accuracy as the laptop (scores agree, rank corr. 0.998). vLLM: hit 29 ms p50, judge 23 ms per "
     "candidate, miss adds 8 ms; HF about 2x slower"],
]
fills = {i: (CARD if i % 2 == 0 else WHITE) for i in range(1, len(rows))}
table(s2, 0.5, 1.3, [0.38, 2.3, 2.15, 2.45, 5.05], rows, size=10, row_h=0.34, fills=fills,
      aligns=[PP_ALIGN.CENTER] + [PP_ALIGN.LEFT] * 4)

box(s2, 0.5, 6.5, 12.33, 0.48, TEAL_LT, radius=0.1)
text(s2, 0.68, 6.51, 12.0, 0.46,
     [[("Takeaways: ", {"bold": True, "color": TEAL}),
       ("the 4B judge gives most of the gain; slot rules add about 4 points but fit only this corpus; save every "
        "miss, evict by group-aware GDSF; spot-check the hits the judge is unsure of.", {})]],
     size=11, anchor=MSO_ANCHOR.MIDDLE)

s2.notes_slide.notes_text_frame.text = (
    "Row sources: 1 h200 results/h200/cuda_fp32_torch baseline_summary.csv; 2-3 scoring-experiments (Nov 29); "
    "4 h200_testing_1512 results/h200_149/report/REPORT.md section 6; 5 pipeline results.zip, H200 check in "
    "REPORT.md section 11; 6 results/h200_149/judge_canon/summary (top_settings.md); 7-11 warm-cache-ablation "
    "docs/warm_cache_and_capacity.md and results/local (laptop only); 12 REPORT.md sections 4 and 8a; "
    "13 h200_testing_1512 results/h200_part3 (2026-12-16_004827_vllm-fp16 and 2026-12-15_233245_hf-bf16). The L4 runs (judge branch, results/gcp_l4_149) gave the same quality.")

prs.save(OUT)
print("saved", OUT)
