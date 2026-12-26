# Charts lesson: question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

MPL = "import matplotlib\nmatplotlib.use('agg')\nimport matplotlib.pyplot as plt\nplt.close('all')\n"
AX = "__import__('matplotlib.pyplot').pyplot.gca()"
FIG = "__import__('matplotlib.pyplot').pyplot.gcf()"

# ---------------- multiple choice ----------------
@mcq_t("line")
def m_which(rng):
    q, a, w = rng.choice([("a patient's temperature every hour for two days", "A line chart", ["A bar chart", "A histogram", "A pie chart"]),
                          ("the number of patients in each of six wards", "A bar chart", ["A line chart", "A scatter plot", "A histogram"]),
                          ("how 1,000 waiting times are spread", "A histogram", ["A line chart", "A bar per patient", "A pie chart"]),
                          ("whether taller patients weigh more", "A scatter plot", ["A pie chart", "A line chart", "A bar chart"])])
    return finish(rng, "m_which", f"Which chart best shows {q}?", "", a, w, "Line for change over time, bar for comparing groups, histogram for a spread, scatter for a relationship.")
@mcq_t("line")
def m_lines(rng):
    k = rng.randint(1, 4); setup = MPL + "".join(f"plt.plot([1, 2, 3], [{i}, {i + 1}, {i + 2}])\n" for i in range(k))
    return finish(rng, "m_lines", f"After {k} call(s) to `plt.plot` on the same axes, how many lines does `len(plt.gca().lines)` count?", setup, repr(k), [repr(k + 1), "1" if k != 1 else "2", "0"], "Each plt.plot call adds a line to the current axes.")
@mcq_t("line")
def m_legend(rng):
    return finish(rng, "m_legend", "Two lines were drawn with `label='Ward A'` and `label='Ward B'`. What shows those names on the chart?", "", "plt.legend()", ["plt.title()", "plt.label()", "plt.names()"], "label names a line; plt.legend() draws the key that shows those names.")
@mcq_t("bar")
def m_bars(rng):
    n = rng.randint(3, 7); setup = MPL + f"plt.bar([str(i) for i in range({n})], list(range(1, {n + 1})))"
    return finish(rng, "m_bars", f"After `plt.bar` with {n} categories, what is `len(plt.gca().patches)`?", setup, repr(n), [repr(n - 1), repr(n + 1), "1"], "Each category gets one bar (a patch).")
@mcq_t("bar")
def m_zero(rng):
    return finish(rng, "m_zero", "A bar chart's value axis starts at 90 instead of 0. What is the problem?", "", "Small gaps look huge", ["The bars cannot be drawn at all", "The labels on the axis disappear", "The colours of the bars change"], "Readers compare bar lengths; cutting the axis makes them misleading.")
@mcq_t("bar")
def m_barh(rng):
    return finish(rng, "m_barh", "Your categories are long medicine names. Which function fits them best?", "", "plt.barh", ["plt.plot", "plt.hist", "plt.scatter"], "Horizontal bars leave room for long labels.")
@mcq_t("dist")
def m_bins(rng):
    b = rng.choice([5, 10, 20]); setup = MPL + f"import numpy as np\ncounts, edges, _ = plt.hist(np.arange(100), bins={b})"; e = rng.choice(["len(counts)", "len(edges)", "int(counts.sum())"])
    return finish(rng, "m_bins", f"`plt.hist(np.arange(100), bins={b})`. What is `{e}`?", setup, run(setup, e), [repr(b - 1), repr(100 // b), "50"], "bins sets the number of ranges; there is one more edge than bins; the counts add up to all the values.")
@mcq_t("dist")
def m_cause(rng):
    return finish(rng, "m_cause", "A scatter plot shows ice-cream sales and sunburn cases rising together. What can you conclude?", "", "They move together; the cause is unknown", ["Eating ice cream causes sunburn", "Sunburn makes people buy more ice cream", "The data must be wrong somewhere"],
                  "Both rise with sunny weather; a scatter plot shows a relationship, not a cause.")
@mcq_t("dist")
def m_scatter(rng):
    n = rng.randint(10, 60); setup = MPL + f"import numpy as np\npts = plt.scatter(np.arange({n}), np.arange({n}))"
    return finish(rng, "m_scatter", f"How many dots does `plt.scatter` draw for {n} pairs?", setup, repr(n), [repr(n // 2), "1", repr(n * 2)], "A scatter plot draws one dot per (x, y) pair.")
@mcq_t("layout")
def m_grid(rng):
    r, c = rng.randint(1, 3), rng.randint(2, 4); setup = MPL + f"fig, axes = plt.subplots({r}, {c})"
    return finish(rng, "m_grid", f"`plt.subplots({r}, {c})`. What is `len(fig.axes)`?", setup, repr(r * c), [repr(r + c), repr(r), repr(c)], "A grid of rows × columns gives that many axes.")
@mcq_t("layout")
def m_axmethod(rng):
    return finish(rng, "m_axmethod", "With `fig, ax = plt.subplots()`, how do you set the chart's title?", "", "ax.set_title('...')", ["ax.title = '...'", "fig.title('...')", "plt.ax.title('...')"], "Axes methods use set_: set_title, set_xlabel, set_ylabel.")
@mcq_t("layout")
def m_tight(rng):
    return finish(rng, "m_tight", "The labels of two side-by-side charts overlap. Which call fixes it?", "", "fig.tight_layout()", ["plt.legend()", "plt.close()", "fig.clear()"], "tight_layout spaces the axes so labels fit.")

# ---------------- coding tasks ----------------
@code_t("line")
def k_line(rng):
    d = ["Mon", "Tue", "Wed", "Thu", "Fri"]; p = [rng.randint(30, 70) for _ in d]
    return task("k_line", "A labelled line chart", "Draw a line chart of `patients` against `days`, titled `Patients per day`, with the y label `patients`.",
                MPL + f"days = {d!r}\npatients = {p!r}", "import matplotlib.pyplot as plt\n",
                [[f"len({AX}.lines)", 1, "Draw one line with plt.plot."], [f"list({AX}.lines[0].get_ydata())", p, "The line should show patients."], [f"{AX}.get_title()", "Patients per day", "Set the title."], [f"{AX}.get_ylabel()", "patients", "Set the y label."]],
                "plt.plot(days, patients); plt.title(...); plt.ylabel(...)", "import matplotlib.pyplot as plt\nplt.plot(days, patients)\nplt.title('Patients per day')\nplt.ylabel('patients')")
@code_t("line")
def k_two(rng):
    h = list(range(8, 14)); a = [rng.randint(60, 100) for _ in h]; b = [rng.randint(60, 100) for _ in h]
    return task("k_two", "Two lines and a legend", "Plot `ward_a` and `ward_b` against `hours` as two lines labelled `Ward A` and `Ward B`, and show a legend.",
                MPL + f"hours = {h!r}\nward_a = {a!r}\nward_b = {b!r}", "import matplotlib.pyplot as plt\n",
                [[f"len({AX}.lines)", 2, "Draw two lines."], [f"sorted(l.get_label() for l in {AX}.lines)", ["Ward A", "Ward B"], "Label the lines Ward A and Ward B."], [f"{AX}.get_legend() is not None", True, "Show a legend with plt.legend()."]],
                "plt.plot(hours, ward_a, label='Ward A'), the same for B, then plt.legend()", "import matplotlib.pyplot as plt\nplt.plot(hours, ward_a, label='Ward A')\nplt.plot(hours, ward_b, label='Ward B')\nplt.legend()")
@code_t("bar")
def k_bar(rng):
    w = ["A1", "B2", "C3", "D4"]; n = [rng.randint(5, 30) for _ in w]
    return task("k_bar", "Bars per ward", "Draw a bar chart of `patients` for each ward in `wards`, with the y label `patients`.",
                MPL + f"wards = {w!r}\npatients = {n!r}", "import matplotlib.pyplot as plt\n",
                [[f"len({AX}.patches)", 4, "Draw one bar per ward."], [f"[round(p.get_height()) for p in {AX}.patches]", n, "Bar heights should be the patients."], [f"{AX}.get_ylabel()", "patients", "Set the y label."]],
                "plt.bar(wards, patients); plt.ylabel('patients')", "import matplotlib.pyplot as plt\nplt.bar(wards, patients)\nplt.ylabel('patients')")
@code_t("bar")
def k_sorted(rng):
    m = {k: rng.randint(50, 400) for k in rng.sample(["paracetamol", "insulin", "amoxicillin", "omeprazole", "metformin"], 4)}; order = sorted(m, key=m.get)
    return task("k_sorted", "Sorted horizontal bars", "Draw horizontal bars of `sales` sorted from smallest to largest (so the biggest is at the top), with the x label `boxes`.",
                MPL + f"sales = {m!r}", "import matplotlib.pyplot as plt\n",
                [[f"[round(p.get_width()) for p in {AX}.patches]", [m[k] for k in order], "Bars should be sorted from smallest to largest."], [f"{AX}.get_xlabel()", "boxes", "Set the x label."]],
                "order = sorted(sales, key=sales.get); plt.barh(order, [sales[k] for k in order])", "import matplotlib.pyplot as plt\norder = sorted(sales, key=sales.get)\nplt.barh(order, [sales[k] for k in order])\nplt.xlabel('boxes')")
@code_t("dist")
def k_hist(rng):
    s, b = rng.randint(1, 50), rng.choice([10, 15, 20])
    return task("k_hist", "A histogram", f"Draw a histogram of `bp` with {b} bins, and a dashed vertical line at 140 with `plt.axvline`.",
                MPL + f"import numpy as np\nbp = np.random.default_rng({s}).normal(120, 15, 300)", "import matplotlib.pyplot as plt\n",
                [[f"len({AX}.patches)", b, f"Use {b} bins."], [f"int(sum(p.get_height() for p in {AX}.patches))", 300, "The histogram should count all 300 values."], [f"any(list(l.get_xdata()) == [140, 140] for l in {AX}.lines)", True, "Add plt.axvline(140)."]],
                f"plt.hist(bp, bins={b}); plt.axvline(140, linestyle='--')", f"import matplotlib.pyplot as plt\nplt.hist(bp, bins={b})\nplt.axvline(140, linestyle='--')")
@code_t("dist")
def k_scatter(rng):
    import numpy as _np
    n = rng.randint(20, 50); _g = _np.random.default_rng(n); _a = _g.integers(20, 85, n); _b = 95 + 0.6 * _a + _g.normal(0, 10, n); _r = round(float(_np.corrcoef(_a, _b)[0, 1]), 2)
    return task("k_scatter", "A scatter plot", "Draw a scatter plot of `bp` against `age`, label the axes `age` and `blood pressure`, and set `r` to their correlation rounded to 2 decimals (`np.corrcoef`).",
                MPL + f"import numpy as np\nrng = np.random.default_rng({n})\nage = rng.integers(20, 85, {n})\nbp = 95 + 0.6 * age + rng.normal(0, 10, {n})", "import matplotlib.pyplot as plt\n",
                [[f"len({AX}.collections[0].get_offsets())", n, "Draw one dot per patient."], [f"({AX}.get_xlabel(), {AX}.get_ylabel())", ["age", "blood pressure"], "Label both axes."], ["round(float(r), 2)", _r, f"r should be {_r}."]],
                "plt.scatter(age, bp); r = round(np.corrcoef(age, bp)[0, 1], 2)", "import matplotlib.pyplot as plt\nplt.scatter(age, bp)\nplt.xlabel('age')\nplt.ylabel('blood pressure')\nr = round(np.corrcoef(age, bp)[0, 1], 2)")
@code_t("layout")
def k_sub(rng):
    p = [rng.randint(30, 70) for _ in range(4)]; w = [rng.randint(5, 30) for _ in range(3)]
    return task("k_sub", "Two charts side by side", "Make `fig, (ax1, ax2)` with `plt.subplots(1, 2)`. On `ax1` plot `patients` as a line titled `Per day`; on `ax2` draw bars of `beds` for `wards` titled `Per ward`.",
                MPL + f"patients = {p!r}\nwards = ['A1', 'B2', 'C3']\nbeds = {w!r}", "import matplotlib.pyplot as plt\n",
                [["len(fig.axes)", 2, "The figure should hold two axes."], ["(fig.axes[0].get_title(), fig.axes[1].get_title())", ["Per day", "Per ward"], "Set both titles."], ["(len(fig.axes[0].lines), len(fig.axes[1].patches))", [1, 3], "A line on the first, three bars on the second."]],
                "fig, (ax1, ax2) = plt.subplots(1, 2); ax1.plot(...); ax1.set_title(...)", "import matplotlib.pyplot as plt\nfig, (ax1, ax2) = plt.subplots(1, 2)\nax1.plot(patients)\nax1.set_title('Per day')\nax2.bar(wards, beds)\nax2.set_title('Per ward')")
@code_t("layout")
def k_pandas(rng):
    d = {"ward": [rng.choice(["A1", "B2", "C3"]) for _ in range(8)], "days": [rng.randint(1, 14) for _ in range(8)]}
    k = len(set(d["ward"]))
    return task("k_pandas", "Plot from pandas", "Draw a bar chart of the average `days` per `ward` straight from pandas, with `.plot(kind='bar')` on the result of a `groupby`.",
                MPL + f"import pandas as pd\ndf = pd.DataFrame({d!r})", "import matplotlib.pyplot as plt\n",
                [[f"len({AX}.patches)", k, f"There should be one bar per ward ({k})."], [f"[round(p.get_height(), 2) for p in {AX}.patches]", [round(sum(x for x, w in zip(d['days'], d['ward']) if w == u) / d['ward'].count(u), 2) for u in sorted(set(d['ward']))], "Bars should be the mean days per ward."]],
                "df.groupby('ward')['days'].mean().plot(kind='bar')", "import matplotlib.pyplot as plt\ndf.groupby('ward')['days'].mean().plot(kind='bar')")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
