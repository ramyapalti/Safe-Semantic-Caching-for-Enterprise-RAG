"""Large, plain-language versions of the experiment figures.

Reads what scripts/experiments.py saved (no GPU, no judge, a few seconds) and writes
results/experiments/clear/: one PNG per finding and README.md explaining each in plain words.

  python -m scripts.plot_clear
"""
import argparse
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from safecache.config import load_config
from safecache.providers import read_jsonl
from safecache.verify import SlotChecker
from scripts.analyze_hard_negatives import phrasings

IN = Path("results/experiments")
OUT = IN / "clear"

# one meaning per color, in every figure
BLUE, LBLUE, NAVY = "#1f6fbf", "#9cc3ea", "#0b3d75"      # right answers / the judge
RED, ORANGE = "#c0392b", "#e08a1e"                         # wrong answers
GREEN = "#2e7d32"
DARK, GREY, LGREY, PALE = "#4a555e", "#8f9aa3", "#c5ccd2", "#e9ecef"   # today / limits / not answered
DARK_FILLS = {BLUE, NAVY, RED, ORANGE, GREEN, DARK, GREY}

plt.rcParams.update({"font.size": 16, "axes.labelsize": 16, "xtick.labelsize": 15, "ytick.labelsize": 15,
                     "legend.fontsize": 15, "axes.spines.top": False, "axes.spines.right": False})
NOTES = []


# ------------------------------------------------------------------ helpers
def wrap(text, width):
    return "\n".join(textwrap.fill(part, width) for part in text.split("\n"))


def new(title, subtitle=None, size=(13, 7)):
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    fig.suptitle(wrap(title, 62), x=0.01, ha="left", fontsize=21, fontweight="bold")
    if subtitle:
        ax.set_title(wrap(subtitle, 92), loc="left", fontsize=15, color=DARK, pad=16)
    return fig, ax


def save(fig, name, title, what, read, means):
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)
    NOTES.append(dict(file=f"{name}.png", title=title, what=what, read=read, means=means))
    print("wrote", name)


def bar_labels(ax, bars, texts, size=16):
    ax.bar_label(bars, labels=texts, padding=5, fontsize=size)


def legend_below(fig, ncol):
    fig.legend(loc="outside lower center", ncol=ncol, frameon=False)


def percent_axis(ax, axis="x", top=100):
    ticks = list(range(0, top + 1, 20))
    (ax.set_xticks if axis == "x" else ax.set_yticks)(ticks, [f"{t}%" for t in ticks])


def stacked(ax, names, segments, min_label=4):
    """Horizontal 100% bars. segments: [(values, color, legend label)]. First name is the top bar."""
    y = np.arange(len(names))[::-1]
    left = np.zeros(len(names))
    for vals, color, label in segments:
        vals = np.asarray(vals, float)
        ax.barh(y, vals, left=left, color=color, label=label, height=0.62)
        for yy, l, v in zip(y, left, vals):
            if v >= min_label:
                ax.text(l + v / 2, yy, f"{v:.0f}%", ha="center", va="center", fontsize=15,
                        color="white" if color in DARK_FILLS else DARK)
        left += vals
    ax.set_yticks(y, names)
    return y


def spread(ys, gap):
    """Push direct labels apart so they do not overlap."""
    out, order = np.array(ys, float), np.argsort(ys)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def wres(S, pipe, cap):
    for r in S["warm"]["results"]:
        if r["pipeline"] == pipe and abs(float(r["cap"]) - cap) < 1e-9:
            return 100 * r["cv_correct"]
    return float("nan")


# ------------------------------------------------------------------ 0. how the cache works
def fig_pipeline():
    title = "How the cache answers a question"
    fig, ax = plt.subplots(figsize=(16, 7), layout="constrained")
    fig.suptitle(title, x=0.01, ha="left", fontsize=21, fontweight="bold")
    ax.set_title("A wrong answer means the cache served the stored answer of a different question.",
                 loc="left", fontsize=15, color=DARK, pad=16)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")
    steps = [("A user asks\na question", PALE, DARK),
             ("Find the 5 most\nsimilar stored\nquestions", LBLUE, DARK),
             ("Slot check:\ndo dates, products\nor companies clash?", LBLUE, DARK),
             ("Judge (small LLM):\nsame question?\nanswer still fits?", BLUE, "white"),
             ("Serve the\nstored answer\n(fast)", GREEN, "white")]
    xs, y, w, h = [9, 29.5, 50, 70.5, 91], 40, 15, 17
    for (txt, fc, tc), x in zip(steps, xs):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.6", fc=fc, ec="none"))
        ax.text(x, y, txt, ha="center", va="center", fontsize=15, color=tc)
    arrow = dict(arrowstyle="-|>", lw=2.5, color=DARK, mutation_scale=22)
    for a, b in zip(xs[:-1], xs[1:]):
        ax.annotate("", xy=(b - w / 2 - 0.9, y), xytext=(a + w / 2 + 0.9, y), arrowprops=arrow)
    rag_y, rag_h = 9, 10
    ax.add_patch(FancyBboxPatch((20, rag_y - rag_h / 2), 60, rag_h, boxstyle="round,pad=0.6", fc="#f2c38a", ec="none"))
    ax.text(50, rag_y, "Otherwise: ask the RAG system (slow), answer the user,\nand store the new answer in the cache",
            ha="center", va="center", fontsize=15, color=DARK)
    for x in xs[1:4]:
        ax.annotate("", xy=(x, rag_y + rag_h / 2 + 0.9), xytext=(x, y - h / 2 - 0.9), arrowprops=arrow)
        ax.text(x + 1.2, (y - h / 2 + rag_y + rag_h / 2) / 2, "no", fontsize=16, color=RED, va="center")
    save(fig, "00_how_the_cache_works", title,
         "The steps a question goes through. Arrows to the right mean 'passed this step'.",
         "Each check can only say 'no', which sends the question to the slow RAG system. The settings we tune are "
         "the cosine cutoff (how similar a stored question must be to be considered) and the judge's threshold "
         "(how sure the judge must be).",
         "Every figure below changes one of these steps and counts right answers, wrong answers and questions "
         "that were not answered from the cache.")


# ------------------------------------------------------------------ 1. the real ceiling
def fig_ceiling(S):
    W, ST = S["warm"], S["stream"]
    op_t = S.get("stream_op", [0.6])[0]
    best = ST["best_possible"].get(str(op_t), ST["best_possible"]["0.6"])
    judge, today, naive, warm = ST["judge_op"], ST["today"], ST["naive_ceiling"], W["best_possible"]
    rows = [("Earlier test: best possible\n(every answer already stored)", warm, "#d5dadf"),
            ("Live stream: if every repeated\nquestion were answered", naive, LGREY),
            ("Live stream: best possible", best, GREY),
            ("Live stream: with the judge", judge, BLUE),
            ("Live stream: today's cache", today, DARK)]
    title = (f"In a live stream the judge answers {judge:.0f}% of questions correctly; "
             f"no checker could do better than {best:.0f}%")
    fig, ax = new(title, f"Share of all questions answered correctly from the cache. In the live stream "
                         f"{100 - naive:.0f}% of questions are asked for the first time, so their answer cannot "
                         f"be stored yet.", size=(14, 7))
    y = np.arange(len(rows))[::-1]
    bars = ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.62)
    bar_labels(ax, bars, [f"{r[1]:.0f}%" for r in rows])
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 108)
    percent_axis(ax, "x")
    ax.set_xlabel("questions answered correctly")
    save(fig, "01_the_real_ceiling", title,
         "The earlier figures said 93% is the best possible. That comes from a test where every question's "
         "answer is already stored. In real use the cache starts empty and fills up as questions arrive.",
         "Grey bars are limits (the most any method could reach). Blue is the judge, dark grey is today's cache. "
         "Longer is better.",
         f"Compare the judge with the live-stream limit ({best:.0f}%), not with 93%: it reaches "
         f"{100 * judge / best:.0f}% of what is possible. Today's cache reaches {today:.0f}% because its strict "
         f"cutoff (0.87) throws away most paraphrases before any check sees them.")


# ------------------------------------------------------------------ 2. where every question goes
def fig_outcomes(S):
    D = S["stream"]["decomposition"]
    names = ["Today's cache\n(cutoff 0.87)", "Cutoff 0.6,\nno judge", "Judge:\nlenient", "Judge:\nbalanced",
             "Judge:\nstrict"]
    right, w_old, w_new, miss, rag = [], [], [], [], []
    for d in D:
        r = d["reachable"]
        right.append(100 * r * d["right_if_cached"])
        w_old.append(100 * r * d["wrong_if_cached"])
        w_new.append(100 * (1 - r) * d["wrong_if_not_cached"])
        miss.append(100 * r - right[-1] - w_old[-1])
        rag.append(100 * (1 - r) - w_new[-1])
    k = 2                                                       # lenient judge
    share_new = 100 * w_new[k] / max(w_old[k] + w_new[k], 1e-9)
    title = f"With the judge, {share_new:.0f}% of wrong answers go to questions asked for the first time"
    fig, ax = new(title, "Every question in the live stream (460 per stream, mean of 5 streams), by what "
                         "happened to it", size=(14, 8))
    y = stacked(ax, names, [(right, BLUE, "right answer served"),
                            (w_old, RED, "wrong answer, although the right one was stored"),
                            (w_new, ORANGE, "wrong answer to a first-time question"),
                            (miss, LGREY, "not answered, although the answer was stored"),
                            (rag, PALE, "first-time question, correctly sent to RAG")])
    for yy, a, b in zip(y, w_old, w_new):
        ax.text(102, yy, f"wrong:\n{a + b:.1f}%", va="center", fontsize=15, color=RED, fontweight="bold")
    ax.set_xlim(0, 116)
    percent_axis(ax, "x")
    ax.set_xlabel("share of all questions")
    legend_below(fig, 2)
    save(fig, "02_where_every_question_goes", title,
         "Each bar is one setting. It splits all questions of the live stream into five groups.",
         "Blue = the right stored answer was served. Red and orange = a wrong answer was served (the red number "
         "on the right is the total). Grey = not answered from the cache; the question went to RAG. The palest "
         "part is questions asked for the first time, which nothing could have answered.",
         f"Lowering the cutoff without a judge answers more, but {w_old[1] + w_new[1]:.0f}% of answers are wrong. "
         f"The judge keeps wrong answers low. Orange is the riskiest case: the right answer is not stored yet, so "
         f"anything served is wrong. The earlier test never measured it. 'Balanced' (judge P(Yes) at least 0.01) "
         f"serves {right[3]:.0f}% right with {w_old[3] + w_new[3]:.1f}% wrong. Lenient, balanced and strict use "
         f"judge thresholds of 0.00000001, 0.01 and 0.5.")


# ------------------------------------------------------------------ 3. honest thresholds
def fig_thresholds(S):
    T = S["stream"]["thresholds"]["judge"]
    groups = [("Wrong answers kept\nunder 5%", "0.05"), ("Wrong answers kept\nunder 1%", "0.01")]
    ins = [100 * T[c]["insample_correct"] for _, c in groups]
    cv = [100 * T[c]["cv_correct"] for _, c in groups]
    ins_w = [100 * T[c]["insample_wrong"] for _, c in groups]
    cv_w = [100 * T[c]["cv_wrong"] for _, c in groups]
    title = f"Thresholds tuned on other questions work just as well: {cv[0]:.0f}% vs {ins[0]:.0f}% right"
    fig, ax = new(title, "The judge in the live stream. Its thresholds are tuned either on the same questions it "
                         "is then tested on (optimistic) or on different questions (honest).")
    x, w = np.arange(2), 0.36
    b1 = ax.bar(x - w / 2, ins, w, color=LBLUE, label="tuned on the same questions")
    b2 = ax.bar(x + w / 2, cv, w, color=BLUE, label="tuned on different questions (honest)")
    bar_labels(ax, b1, [f"{c:.0f}% right\n{v:.1f}% wrong" for c, v in zip(ins, ins_w)], 15)
    bar_labels(ax, b2, [f"{c:.0f}% right\n{v:.1f}% wrong" for c, v in zip(cv, cv_w)], 15)
    ax.set_xticks(x, [g[0] for g in groups])
    ax.set_ylim(0, 80)
    percent_axis(ax, "y", 80)
    ax.set_ylabel("questions answered correctly")
    legend_below(fig, 2)
    save(fig, "03_thresholds_hold_up", title,
         "Whether the judge's results are inflated because its thresholds were chosen by looking at the test "
         "questions.",
         "Light = thresholds chosen on the same questions. Dark = chosen on other question groups, then tested "
         "here. If the two bars match, the numbers are not inflated.",
         f"They match at the 5% limit and differ by {ins[1] - cv[1]:.0f} points at 1%, so the judge's numbers can "
         f"be trusted.")


# ------------------------------------------------------------------ 4. paraphrase density
def fig_density(S):
    dd = pd.read_csv(IN / "density.csv")
    dd["m"] = dd["m"].astype(str)
    g = dd.groupby("m")[["best", "today", "judge"]].mean()
    cols = ["1", "all"]
    names = ["Only 1 phrasing of each\nquestion stored\n(like real use)", "Every other phrasing\nstored\n(earlier test)"]
    diff = g.loc["all", "judge"] - g.loc["1", "judge"]
    title = (f"Storing every paraphrase adds only {diff:.0f} points for the judge "
             f"({g.loc['1', 'judge']:.0f}% vs {g.loc['all', 'judge']:.0f}%)")
    fig, ax = new(title, "Earlier test setup (every question's answer is stored); only the number of stored "
                         "phrasings per question changes.")
    x, w = np.arange(2), 0.26
    for k, (col, label, color) in enumerate([("best", "best possible", GREY), ("judge", "with the judge", BLUE),
                                             ("today", "today's cache", DARK)]):
        vals = [g.loc[c, col] for c in cols]
        bar_labels(ax, ax.bar(x + (k - 1) * w, vals, w, color=color, label=label), [f"{v:.0f}%" for v in vals])
    ax.set_xticks(x, names)
    ax.set_ylim(0, 105)
    percent_axis(ax, "y")
    ax.set_ylabel("questions answered correctly")
    legend_below(fig, 3)
    save(fig, "04_more_paraphrases_barely_help", title,
         "In the earlier test a question could match any of its other phrasings. A real cache usually holds only "
         "the first phrasing it saw. Here we store just one phrasing per question and compare.",
         "Left group = like real use, right group = the earlier test. Compare bars of the same color.",
         "The drop is small. So the earlier test was not optimistic because of extra paraphrases; the big "
         "difference (figure 1) comes from questions asked for the first time.")


# ------------------------------------------------------------------ 5. repetition
def fig_traffic(S, n_q):
    T = pd.read_csv(IN / "traffic.csv")
    m = T.groupby(["pipeline", "ratio"])[["right", "wrong"]].mean() * 100
    series = [("best possible", "Best possible", GREY, "--"), ("judge", "With the judge", BLUE, "-"),
              ("today", "Today's cache", DARK, "-")]
    gap = float((m.loc["best possible", "right"] - m.loc["judge", "right"]).max())
    wrong = m.loc["judge", "wrong"]
    title = ("The more often questions repeat, the more the cache can answer; "
             f"the judge stays within {gap:.0f} points of the best possible")
    fig, ax = new(title, f"Simulated streams of different lengths. The judge serves "
                         f"{wrong.min():.1f}-{wrong.max():.1f}% wrong answers at every length.")
    ends = []
    for key, label, color, ls in series:
        v = m.loc[key, "right"]
        ax.plot(v.index, v.values, ls, marker="o", color=color, lw=3, ms=9)
        ends.append((float(v.values[-1]), label, color, float(v.index[-1])))
    for (val, label, color, xe), yl in zip(ends, spread([e[0] for e in ends], 5)):
        ax.text(xe * 1.12, yl, label, va="center", fontsize=16, color=color, fontweight="bold")
    if "bench_queries" in S:
        xb = S["bench_queries"] / n_q
        ax.axvline(xb, color=LGREY, lw=2, ls=":")
        ax.text(xb * 1.04, 6, "our benchmark", fontsize=15, color=DARK)
    ax.set_xscale("log", base=2)
    ratios = sorted(T["ratio"].unique())
    ax.set_xticks(ratios, [f"{r:g}" for r in ratios])
    ax.set_xlim(min(ratios) * 0.85, max(ratios) * 3.2)
    ax.set_ylim(0, 100)
    percent_axis(ax, "y")
    ax.set_xlabel(f"how often each question is asked, on average (stream length / {n_q} questions)")
    ax.set_ylabel("questions answered correctly")
    save(fig, "05_more_repeats_more_answers", title,
         "How the results depend on how often the same question comes back. The benchmark asks each question "
         "about 3 times, which is what sets the 68% limit.",
         "Each line is one method; higher is better. The dotted vertical line is our benchmark.",
         "The limit is set by the traffic, not by the cache, so always report results next to the limit. In "
         "these simulated streams a question can come back with the exact same wording, which makes them "
         "slightly easier than the benchmark.")


# ------------------------------------------------------------------ 6. write policy
def fig_write_policy():
    wp = pd.read_csv(IN / "write_policy.csv").iloc[:2]
    names = ["Store only when the cache\nmisses (today's rule)", "Also store questions the\njudge confidently matched"]
    r, w_ = wp["right"].to_numpy(), wp["wrong"].to_numpy()
    title = (f"Also storing confidently matched questions does not help: {r[0]:.0f}% to {r[1]:.0f}% right, "
             f"{w_[0]:.1f}% to {w_[1]:.1f}% wrong")
    fig, ax = new(title, "The judge in the live stream; only the rule for what gets stored changes.")
    x, w = np.arange(2), 0.36
    bar_labels(ax, ax.bar(x - w / 2, r, w, color=BLUE, label="right answers"), [f"{v:.0f}%" for v in r])
    bar_labels(ax, ax.bar(x + w / 2, w_, w, color=RED, label="wrong answers"), [f"{v:.1f}%" for v in w_])
    ax.set_xticks(x, names)
    ax.set_ylim(0, 75)
    percent_axis(ax, "y", 60)
    ax.set_ylabel("share of all questions")
    legend_below(fig, 2)
    save(fig, "06_storing_more_does_not_help", title,
         "An idea to fill the cache faster: when the judge matches a new question with high confidence, also "
         "store the new wording.",
         "Blue = right answers, red = wrong answers, for the current rule (left) and the idea (right).",
         "No gain and slightly more wrong answers, as figure 4 predicts. Drop the idea.")


# ------------------------------------------------------------------ 7. prompts
def fig_prompts(S):
    keys = ["strict_q", "plain_q", "fewshot_q", "strict_a", "combined"]
    names = ["Compare the questions\n(current prompt)", "Compare the questions,\nshorter prompt",
             "Compare the questions,\nwith 5 examples", "Compare the question\nwith the stored answer",
             "Question, stored question\nand answer in one prompt"]
    vals = [wres(S, k, 0.05) for k in keys]
    best = S["warm"]["best_possible"]
    title = f"All five judge prompts give about the same result: {min(vals):.0f}-{max(vals):.0f}% right"
    fig, ax = new(title, "Earlier test setup. Wrong answers kept under 5%; thresholds tuned on other questions.",
                  size=(14, 7.5))
    y = np.arange(len(keys))[::-1]
    bar_labels(ax, ax.barh(y, vals, color=BLUE, height=0.6), [f"{v:.0f}%" for v in vals])
    ax.axvline(best, ls="--", color=GREY, lw=2)
    ax.text(best - 1, y.max() + 0.55, f"best possible {best:.0f}%", ha="right", fontsize=15, color=DARK)
    ax.set_yticks(y, names)
    ax.set_xlim(0, 105)
    ax.set_ylim(-0.6, len(keys) - 0.1)
    percent_axis(ax, "x")
    ax.set_xlabel("questions answered correctly")
    save(fig, "07_prompt_wording_does_not_matter", title,
         "Five ways of asking the judge the same thing.",
         "Each bar is one prompt; longer is better. The dashed line is the most any method could reach.",
         "Differences of 1-2 points are noise with 149 questions. Rewording the prompt is not worth more time.")


# ------------------------------------------------------------------ 8. judge confidence
def fig_confidence(P):
    groups = [("Question check:\ntrue paraphrases", P["same"], "strict_q"),
              ("Question check:\nlook-alikes", P["lookalike"], "strict_q"),
              ("Answer check:\ntrue paraphrases", P["same"], "strict_a"),
              ("Answer check:\nlook-alikes", P["lookalike"], "strict_a")]
    yes, mid, no = [], [], []
    for _, mask, col in groups:
        s = P.loc[mask.astype(bool), col].to_numpy()
        yes.append(100 * (s >= 0.9).mean())
        no.append(100 * (s <= 0.1).mean())
        mid.append(100 - yes[-1] - no[-1])
    title = f"The judge is confidently wrong about {yes[1]:.0f}% of look-alikes"
    fig, ax = new(title, "What the judge says for each pair it checks (earlier test setup). 'Sure' means a "
                         "probability of 0.9 or more for one side.", size=(14, 7))
    stacked(ax, [g[0] for g in groups], [(yes, BLUE, "sure: same question"), (mid, LGREY, "unsure"),
                                         (no, DARK, "sure: different question")])
    ax.set_xlim(0, 100)
    percent_axis(ax, "x")
    ax.set_xlabel("share of pairs")
    legend_below(fig, 3)
    save(fig, "08_confident_mistakes", title,
         "How sure the judge is, for true paraphrases (should be 'same') and for look-alikes (should be "
         "'different').",
         "Blue = the judge is sure the two questions are the same. Dark = sure they are different. A perfect judge "
         "is all blue on the paraphrase rows and all dark on the look-alike rows.",
         "The blue part of the look-alike rows is the problem. The judge is sure about those, in the same way "
         "it is sure about true paraphrases, so no threshold can separate them. That is also why the chosen "
         "threshold is so extreme (P(Yes) of 0.00000001): it only trims the dark side. Fixing these needs a "
         "better judge or extra information, not a different threshold.")


# ------------------------------------------------------------------ 9. two checks
def fig_overlap(S, P):
    lt, bl = S["warm"]["lookalikes_let_through"], S["warm"]["paraphrases_blocked"]
    n_look, n_same = int(P["lookalike"].astype(bool).sum()), int(P["same"].astype(bool).sum())
    q, a, both = "question check only", "answer check only", "both checks"
    through = [100 * (lt[q] + lt[both]) / n_look, 100 * (lt[a] + lt[both]) / n_look, 100 * lt[both] / n_look]
    blocked = [100 * (bl[q] + bl[both]) / n_same, 100 * (bl[a] + bl[both]) / n_same,
               100 * (bl[q] + bl[a] + bl[both]) / n_same]
    single = (through[0] + through[1]) / 2
    title = (f"Requiring both checks lets through {through[2]:.0f}% of look-alikes instead of about "
             f"{single:.0f}%, but blocks more true paraphrases")
    fig, ax = new(title, "Each check on its own is set to accept 9 in 10 true paraphrases (earlier test setup).")
    x, w = np.arange(3), 0.36
    bar_labels(ax, ax.bar(x - w / 2, through, w, color=RED, label="look-alikes let through (bad)"),
               [f"{v:.0f}%" for v in through])
    bar_labels(ax, ax.bar(x + w / 2, blocked, w, color=GREY, label="true paraphrases blocked (lost hits)"),
               [f"{v:.0f}%" for v in blocked])
    ax.set_xticks(x, ["Compare the\nquestions only", "Check the stored\nanswer only", "Both checks\nmust say yes"])
    ax.set_ylim(0, max(through + blocked) * 1.25)
    ax.set_ylabel("share of pairs (%)")
    legend_below(fig, 2)
    save(fig, "09_two_checks_catch_different_mistakes", title,
         "Whether the question check and the answer check make the same mistakes.",
         "Red = look-alikes that get through (lower is better). Grey = true paraphrases wrongly blocked (lower is "
         "better).",
         "The two checks miss different look-alikes, so requiring both lets through far fewer. The price is "
         "blocking more true paraphrases. Whether that is worth it depends on how strict the limit on wrong "
         "answers is (next figure).")


# ------------------------------------------------------------------ 10. strict limits
def fig_caps(S):
    caps, labels = [0.005, 0.01, 0.02, 0.05], ["0.5%", "1%", "2%", "5%"]
    series = [("today", "today's cache", DARK), ("strict_q", "judge: compares the questions", BLUE),
              ("2d", "judge: questions and the stored answer", NAVY)]
    v = {k: [wres(S, k, c) for c in caps] for k, *_ in series}
    title = (f"When wrong answers must stay under 1%, also checking the stored answer raises right answers "
             f"from {v['strict_q'][1]:.0f}% to {v['2d'][1]:.0f}%")
    fig, ax = new(title, "Earlier test setup; thresholds tuned on other questions; each check has its own "
                         "threshold.", size=(14, 7))
    x, w = np.arange(len(caps)), 0.27
    for k, (key, label, color) in enumerate(series):
        bar_labels(ax, ax.bar(x + (k - 1) * w, v[key], w, color=color, label=label),
                   [f"{t:.0f}%" for t in v[key]], 15)
    ax.set_xticks(x, labels)
    ax.set_xlabel("limit on wrong answers (share of all questions)")
    ax.set_ylim(0, 105)
    percent_axis(ax, "y")
    ax.set_ylabel("questions answered correctly")
    legend_below(fig, 3)
    save(fig, "10_answer_check_helps_when_strict", title,
         "Right answers for different limits on wrong answers, from very strict (0.5%) to loose (5%).",
         "Each group is one limit. Within a group, compare the dark-blue bar (both checks) with the blue bar "
         "(questions only).",
         "At the loose 5% limit used before, both judges tie, which is why the answer check looked useless. At "
         "strict limits it clearly helps. If the cache should rarely be wrong, keep both checks.")


# ------------------------------------------------------------------ 11. wrong stored answers
def fig_corrupted(S):
    c = S["warm"]["corrupted_served_pct"]
    keys = ["strict_q", "strict_a", "min", "combined"]
    names = ["Compare the\nquestions only", "Check the\nstored answer", "Both checks\n(current)",
             "One prompt with\nquestion + answer"]
    vals = [c[k] for k in keys]
    title = (f"If the stored answer is wrong, comparing questions still serves it {vals[0]:.0f}% of the time; "
             f"checking the answer cuts that to {vals[1]:.0f}%")
    fig, ax = new(title, "Test: in matching pairs we swap the stored answer for another question's answer. "
                         "Each check is set to serve 9 in 10 correct pairs.")
    bar_labels(ax, ax.bar(np.arange(4), vals, 0.55, color=RED), [f"{v:.0f}%" for v in vals])
    ax.set_xticks(np.arange(4), names)
    ax.set_ylim(0, 105)
    percent_axis(ax, "y")
    ax.set_ylabel("wrong stored answers still served")
    save(fig, "11_catching_a_wrong_stored_answer", title,
         "In real use the stored answer comes from RAG and can itself be wrong. In our benchmark it is always "
         "right, so this was never tested.",
         "Each bar is how often a wrong stored answer still gets served. Lower is better.",
         "Comparing questions cannot see the answer, so it serves almost all wrong stored answers. Only checks "
         "that read the answer protect against this.")


# ------------------------------------------------------------------ 12. do answers state the detail
def fig_answer_detail(S, P, cfg):
    rows = read_jsonl(cfg["paths"]["miss_answers"])
    qid_of = {}
    for r in rows:
        for t in phrasings(r):
            qid_of.setdefault(t, r["qid"])
    answer = {r["qid"]: r["answer"] for r in rows}
    thr = S["warm"]["matched_thresholds"]
    sc = SlotChecker()
    L = P[P["lookalike"].astype(bool)].copy()
    cat = []
    for q, c in zip(L["query"], L["cached"]):
        a, b = sc.slots(q), sc.slots(c)
        diff = {t for t in set(a) | set(b) if a.get(t, set()) != b.get(t, set())}
        ans = set(sc.slots(answer.get(qid_of.get(c), "")))
        cat.append(2 if not diff else 0 if diff & ans else 1)
    L["cat"] = cat
    L["q_through"] = L["strict_q"] >= thr["strict_q"]
    L["a_through"] = L["strict_a"] >= thr["strict_a"]
    base = ["Stored answer names\nthe detail that differs", "Stored answer does\nnot mention it",
            "Slot rules see\nno difference"]
    share = [100 * (L["cat"] == k).mean() for k in range(3)]
    qv = [100 * L.loc[L["cat"] == k, "q_through"].mean() if (L["cat"] == k).any() else 0 for k in range(3)]
    av = [100 * L.loc[L["cat"] == k, "a_through"].mean() if (L["cat"] == k).any() else 0 for k in range(3)]
    title = (f"Even when the stored answer names the detail that differs, the answer check lets through "
             f"{av[0]:.0f}% of look-alikes (questions only: {qv[0]:.0f}%)")
    fig, ax = new(title, "Look-alike pairs, grouped by what the stored answer says. Each check is set to accept "
                         "9 in 10 true paraphrases.", size=(14, 7))
    x, w = np.arange(3), 0.36
    bar_labels(ax, ax.bar(x - w / 2, qv, w, color=BLUE, label="compare the questions"), [f"{v:.0f}%" for v in qv])
    bar_labels(ax, ax.bar(x + w / 2, av, w, color=ORANGE, label="check the stored answer"), [f"{v:.0f}%" for v in av])
    ax.set_xticks(x, [f"{n}\n({s:.0f}% of look-alikes)" for n, s in zip(base, share)])
    ax.set_ylim(0, max(qv + av) * 1.3)
    ax.set_ylabel("look-alikes let through (%)")
    legend_below(fig, 2)
    save(fig, "12_answer_check_does_not_use_the_detail", title,
         "Whether the stored answers even contain the detail (period, price basis, company, ...) that tells two "
         "look-alike questions apart.",
         "Three groups of look-alike pairs; the percentage under each label is its size. Bars show how many "
         "look-alikes each check lets through; lower is better.",
         "Most stored answers do state the differing detail, yet the answer check does not use it better than "
         "the question check. That is a limit of the 4B judge, not missing information. The last group (the "
         "slot rules see no difference) is the hardest for both checks; read those pairs by hand, some may be "
         "labelling mistakes.")


# ------------------------------------------------------------------ README
GLOSSARY = """**Words used in these figures**

- **Question / query**: something a user asks.
- **Paraphrase**: the same question in different words. Same answer, so the cache should reuse it.
- **Look-alike**: a different question that reads almost the same (for example Q2 instead of Q3). Different
  answer; serving it is a **wrong answer**.
- **Right answer**: the cache served the stored answer of the same question. **Not answered**: the question went
  to the slow RAG system instead.
- **Cosine cutoff**: how similar (0 to 1) a stored question must be to be considered at all.
- **Slot check**: simple rules that reject a match when the two questions name different dates, products or
  companies.
- **Judge**: a small language model (Qwen3-4B) that reads both questions (and, for the answer check, the stored
  answer) and says Yes or No, with a probability P(Yes).
- **Earlier test** ("warm cache"): every question's answer is already stored; each phrasing takes a turn as the
  query. This is what figures 1-4 of the research update used.
- **Live stream**: 460 questions in random order; the cache starts empty and stores an answer whenever it
  misses. Closer to real use.
- **"Wrong answers kept under 5%"**: we pick the settings that answer the most questions while serving a wrong
  answer to at most 5% of all questions.
"""


def write_readme():
    lines = ["# What the experiments show", "", GLOSSARY, ""]
    for k, n in enumerate(NOTES):
        lines += [f"## {k}. {n['title']}", "", f"![{n['file']}]({n['file']})", "",
                  f"**What it shows.** {n['what']}", "", f"**How to read it.** {n['read']}", "",
                  f"**What it means.** {n['means']}", ""]
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    S = json.loads((IN / "summary.json").read_text(encoding="utf-8"))
    P = pd.read_csv(IN / "warm_pairs.csv")
    n_q = len(read_jsonl(cfg["paths"]["miss_answers"]))
    jobs = [fig_pipeline, lambda: fig_ceiling(S), lambda: fig_outcomes(S), lambda: fig_thresholds(S),
            lambda: fig_density(S), lambda: fig_traffic(S, n_q), fig_write_policy, lambda: fig_prompts(S),
            lambda: fig_confidence(P), lambda: fig_overlap(S, P), lambda: fig_caps(S), lambda: fig_corrupted(S),
            lambda: fig_answer_detail(S, P, cfg)]
    for job in jobs:
        try:
            job()
        except Exception as e:                       # one missing input should not stop the others
            print("skipped a figure:", repr(e))
    write_readme()
    print(f"wrote {len(NOTES)} figures and README.md to {OUT}/")


if __name__ == "__main__":
    main()