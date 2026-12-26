# Final project lesson: question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

CLIN = ["North", "South", "East", "West"]
PD = "import pandas as pd\nimport numpy as np\n"

def visits(rng, n=10, messy=False):
    cs = [rng.choice(CLIN[:3]) for _ in range(n)]
    if messy: cs = [c if rng.random() < .6 else rng.choice([c.lower(), " " + c, c + " ", c.upper()]) for c in cs]
    return {"clinic": cs, "hour": [rng.randint(8, 17) for _ in range(n)], "wait_min": [rng.randint(5, 120) for _ in range(n)], "visit_id": list(range(1, n + 1))}
def src(d): return PD + f"df = pd.DataFrame({d!r})"

# ---------------- multiple choice ----------------
@mcq_t("load")
def m_question(rng):
    good = rng.choice(["What share of visits wait more than 60 minutes?", "What is the average wait per clinic?", "Which hour has the longest average wait?"])
    return finish(rng, "m_question", "Which is a clear, measurable analysis question?", "", good, ["Are patients unhappy?", "Is the clinic doing badly?", "What does the data say?"], "A clear question has a number as its answer.")
@mcq_t("load")
def m_counts(rng):
    d = visits(rng, 8, messy=True); setup = src(d); e = "df['clinic'].nunique()"
    return finish(rng, "m_counts", f"Clinic names were typed by hand: {sorted(set(d['clinic']))}. What is `df['clinic'].nunique()` before cleaning?", setup, run(setup, e),
                  [repr(len(set(c.strip().title() for c in d["clinic"]))), "3" if run(setup, e) != "3" else "4", repr(len(d["clinic"]))], "Before cleaning, every spelling and stray space counts as a different value.")
@mcq_t("load")
def m_na(rng):
    d = visits(rng, 8); k = rng.randint(1, 3)
    for i in rng.sample(range(8), k): d["wait_min"][i] = None
    setup = src(d)
    return finish(rng, "m_na", "What is `int(df['wait_min'].isna().sum())`?", setup, repr(k), [repr(8 - k), "0", repr(k + 1)], "isna marks the gaps and sum counts them.")
@mcq_t("clean")
def m_strip(rng):
    c = rng.choice(CLIN); v = rng.choice([c.lower() + " ", " " + c.upper(), c]); setup = PD + f"s = pd.Series([{v!r}])"
    return finish(rng, "m_strip", f"What is `s.str.strip().str.title()[0]` for `{v!r}`?", setup, repr(c), [repr(v.strip()), repr(v.title()), repr(c.lower())], "strip removes the spaces, title gives one capital at the start.")
@mcq_t("clean")
def m_dupes(rng):
    n = rng.randint(5, 8); k = rng.randint(1, 3); ids = list(range(1, n + 1)) + rng.sample(range(1, n + 1), k); setup = PD + f"df = pd.DataFrame({{'visit_id': {ids!r}}})"
    return finish(rng, "m_dupes", "What is `len(df.drop_duplicates(subset='visit_id'))`?", setup, repr(n), [repr(n + k), repr(n - k), repr(k)], "Each visit_id is kept once.")
@mcq_t("clean")
def m_decide(rng):
    return finish(rng, "m_decide", "Some waits are missing because the patients left before being seen. What is the honest choice?", "", "Count them and leave them out of averages", ["Fill them with the average wait", "Fill them with 0 minutes", "Remove the whole wait column"],
                  "Their wait is unknown; leaving unseen is itself a finding to report.")
@mcq_t("analyse")
def m_share(rng):
    a, n1, b, n2 = rng.randint(10, 40), 100, rng.randint(20, 90), 300
    return finish(rng, "m_share", f"Clinic A: {a} of {n1} visits waited over an hour. Clinic B: {b} of {n2}. Which has the bigger share?", "",
                  "A" if a / n1 > b / n2 else "B", ["B" if a / n1 > b / n2 else "A", "They are the same", "It cannot be told"], f"Compare shares: {a}/{n1} = {a / n1:.2f} and {b}/{n2} = {b / n2:.2f}.")
@mcq_t("analyse")
def m_group(rng):
    d = visits(rng, 9); setup = src(d); c = rng.choice(d["clinic"]); e = rng.choice([f"round(float(df.groupby('clinic')['wait_min'].mean()[{c!r}]), 1)", f"round(float((df.loc[df['clinic'] == {c!r}, 'wait_min'] > 60).mean()), 2)"])
    return finish(rng, "m_group", f"What is `{e}`?", setup, run(setup, e), [repr(round(sum(d["wait_min"]) / 9, 1)), "0.0", "1.0"], "Filter or group by clinic first, then summarise.")
@mcq_t("analyse")
def m_median(rng):
    xs = [rng.randint(8, 15) for _ in range(5)] + [rng.randint(150, 240)]; setup = PD + f"w = pd.Series({xs!r})"; e = rng.choice(["float(w.median())", "round(float(w.mean()), 1)"])
    return finish(rng, "m_median", f"One patient waited a very long time. What is `{e}`?", setup, run(setup, e), [run(setup, "float(w.median())") if "mean" in e else run(setup, "round(float(w.mean()), 1)"), repr(max(xs)), repr(min(xs))],
                  "One extreme value pulls the mean up a lot but barely moves the median.")
@mcq_t("report")
def m_title(rng):
    return finish(rng, "m_title", "Which chart title is best for the report?", "", "South keeps patients waiting longest", ["Chart 1", "Average wait by clinic (data)", "Results"], "A title that states the finding answers the question on its own.")
@mcq_t("report")
def m_chart(rng):
    return finish(rng, "m_chart", "Which chart compares the average wait of four clinics best?", "", "Sorted bars", ["A pie chart", "A line chart", "A scatter plot"], "Bars compare a value across categories; sorting shows the ranking.")
@mcq_t("report")
def m_fmt(rng):
    x = round(rng.uniform(0.05, 0.6), 3); setup = f"x = {x}"
    return finish(rng, "m_fmt", f"Which gives `{x:.0%}` from `x = {x}`?", setup, "f'{x:.0%}'", ["f'{x:.0f}%'", "str(x) + '%'", "f'{x * 100}'"], "The % format multiplies by 100 and adds the sign.")

# ---------------- coding tasks ----------------
@code_t("load")
def k_load(rng):
    d = visits(rng, 6); text = "clinic,hour,wait_min,visit_id\n" + "".join(f"{c},{h},{w},{i}\n" for c, h, w, i in zip(*d.values()))
    return task("k_load", "Load and look", "Read `text` into `df` with `pd.read_csv(io.StringIO(text))`. Set `rows` to the number of rows and `longest` to the longest wait.",
                PD + f"import io\ntext = {text!r}", "import pandas as pd\nimport io\n", [["int(rows)", 6, "rows should be 6."], ["int(longest)", max(d["wait_min"]), "longest is wrong."]],
                "len(df), df['wait_min'].max()", "import pandas as pd\nimport io\ndf = pd.read_csv(io.StringIO(text))\nrows = len(df)\nlongest = df['wait_min'].max()")
@code_t("load")
def k_check(rng):
    d = visits(rng, 10, messy=True)
    for i in rng.sample(range(10), 2): d["wait_min"][i] = None
    return task("k_check", "Check the data", "Set `gaps` to the number of missing waits and `spellings` to the number of different clinic values **before** any cleaning.",
                src(d), "", [["int(gaps)", 2, "gaps should be 2."], ["int(spellings)", len(set(d["clinic"])), "spellings is wrong."]], "isna().sum(); nunique()", "gaps = df['wait_min'].isna().sum()\nspellings = df['clinic'].nunique()")
@code_t("clean")
def k_clean(rng):
    d = visits(rng, 8, messy=True); dup = rng.randint(0, 7); neg = rng.choice([i for i in range(8) if i != dup])
    d2 = {k: v[:] for k, v in d.items()}; d2["wait_min"][neg] = -5
    for k in d2: d2[k].append(d2[k][dup])
    keep = [i for i in range(8) if i != neg]; exp_c = [d2["clinic"][i].strip().title() for i in keep]
    return task("k_clean", "Clean the visits", "Clean `df`: tidy clinic names with `.str.strip().str.title()`, drop duplicate `visit_id`s, and remove negative waits. Keep the result in `df`.",
                src(d2), "", [["df['clinic'].tolist()", exp_c, "The cleaned clinic column is wrong."], ["int(len(df))", 7, "df should have 7 rows."]],
                "drop_duplicates(subset='visit_id'); df[df['wait_min'] >= 0]", "df['clinic'] = df['clinic'].str.strip().str.title()\ndf = df.drop_duplicates(subset='visit_id')\ndf = df[df['wait_min'] >= 0]")
@code_t("clean")
def k_unseen(rng):
    d = visits(rng, 9); k = rng.randint(1, 3)
    for i in rng.sample(range(9), k): d["wait_min"][i] = None
    known = [w for w in d["wait_min"] if w is not None]
    return task("k_unseen", "Report the gaps", "Set `left` to the number of visits with no wait recorded and `avg` to the average of the known waits, rounded to 1 decimal. Do not fill the gaps.",
                src(d), "", [["int(left)", k, f"left should be {k}."], ["round(float(avg), 1)", round(sum(known) / len(known), 1), "avg is wrong."]], "isna().sum(); mean() skips gaps", "left = df['wait_min'].isna().sum()\navg = round(df['wait_min'].mean(), 1)")
@code_t("analyse")
def k_summary(rng):
    d = visits(rng, 12); exp = {}
    for c in sorted(set(d["clinic"])):
        ws = [w for x, w in zip(d["clinic"], d["wait_min"]) if x == c]; exp[c] = round(sum(1 for w in ws if w > 60) / len(ws), 2)
    return task("k_summary", "Share of long waits", "Set `over_60` to the share of visits with a wait above 60 minutes, per clinic, rounded to 2 decimals.",
                src(d), "", [["{k: round(float(v), 2) for k, v in over_60.items()}", exp, "over_60 is wrong."]], "df.groupby('clinic')['wait_min'].apply(lambda w: (w > 60).mean()).round(2)",
                "over_60 = df.groupby('clinic')['wait_min'].apply(lambda w: (w > 60).mean()).round(2)")
@code_t("analyse")
def k_hour(rng):
    d = visits(rng, 14); by = {}
    for h, w in zip(d["hour"], d["wait_min"]): by.setdefault(h, []).append(w)
    m = {h: sum(v) / len(v) for h, v in by.items()}; best = max(sorted(m), key=lambda h: m[h])
    return task("k_hour", "The worst hour", "Set `worst` to the hour with the highest average wait.", src(d), "", [["int(worst)", best, f"worst should be {best}."]],
                "df.groupby('hour')['wait_min'].mean().idxmax()", "worst = df.groupby('hour')['wait_min'].mean().idxmax()")
@code_t("report")
def k_headline(rng):
    d = visits(rng, 10); m = {}
    for c in set(d["clinic"]): ws = [w for x, w in zip(d["clinic"], d["wait_min"]) if x == c]; m[c] = sum(ws) / len(ws)
    top = max(sorted(m), key=lambda c: m[c]); exp = f"{top} has the longest average wait: {m[top]:.1f} minutes."
    return task("k_headline", "Write the headline", "Set `headline` to a sentence like `'South has the longest average wait: 47.5 minutes.'`, using the clinic with the highest average and its average to 1 decimal.",
                src(d), "", [["headline", exp, f"headline should be {exp!r}."]], "avg = df.groupby('clinic')['wait_min'].mean(); avg.idxmax(), avg.max()",
                "avg = df.groupby('clinic')['wait_min'].mean()\nheadline = f\"{avg.idxmax()} has the longest average wait: {avg.max():.1f} minutes.\"")
@code_t("report")
def k_chart(rng):
    d = visits(rng, 12); k = len(set(d["clinic"]))
    return task("k_chart", "The report chart", "Draw horizontal bars of the average wait per clinic, sorted from shortest to longest, with the x label `average wait (minutes)` and a title that states the finding (any non-empty title).",
                "import matplotlib\nmatplotlib.use('agg')\nimport matplotlib.pyplot as plt\nplt.close('all')\n" + src(d), "import matplotlib.pyplot as plt\n",
                [["len(__import__('matplotlib.pyplot').pyplot.gca().patches)", k, f"Draw one bar per clinic ({k})."], ["[p.get_width() for p in __import__('matplotlib.pyplot').pyplot.gca().patches] == sorted(p.get_width() for p in __import__('matplotlib.pyplot').pyplot.gca().patches)", True, "Sort the bars from shortest to longest."],
                 ["__import__('matplotlib.pyplot').pyplot.gca().get_xlabel()", "average wait (minutes)", "Set the x label."], ["bool(__import__('matplotlib.pyplot').pyplot.gca().get_title())", True, "Give the chart a title."]],
                "avg = df.groupby('clinic')['wait_min'].mean().sort_values(); plt.barh(avg.index, avg.values)", "import matplotlib.pyplot as plt\navg = df.groupby('clinic')['wait_min'].mean().sort_values()\nplt.barh(avg.index, avg.values)\nplt.xlabel('average wait (minutes)')\nplt.title(f'{avg.index[-1]} keeps patients waiting longest')")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
