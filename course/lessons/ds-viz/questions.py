# Data Science lesson 4 (charts that tell the truth): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m

PD = "import pandas as pd\nimport numpy as np\n"
MPL = "import matplotlib\nmatplotlib.use('agg')\nimport matplotlib.pyplot as plt\nplt.close('all')\n"
AX = "__import__('matplotlib.pyplot').pyplot.gca()"
DEPTS = ["cardio", "ortho", "neuro", "general", "renal", "oncology"]
def ev(setup, expr): return eval(run(setup, expr))

# ---------------- multiple choice ----------------
QS = [("how monthly admissions changed over two years", "line chart"), ("which of 8 wards has the highest readmission rate", "sorted bar chart"),
      ("how long deliveries take across 3,000 orders", "histogram"), ("whether longer distances mean slower deliveries", "scatter plot"),
      ("how delivery times are spread in each of 4 regions", "box plots side by side"), ("which of 6 similar products earns the largest share of revenue", "sorted bar chart")]
@mcq_t("choose")
def m_chart(rng):
    q, a = rng.choice(QS)
    opts = ["line chart", "sorted bar chart", "histogram", "scatter plot", "box plots side by side", "pie chart"]
    return finish(rng, "m_chart", f"Which chart best answers this question: *{q}*?", "", a, rng.sample([o for o in opts if o != a], 3),
                  "Time: line. Compare categories: sorted bars. Distribution: histogram or box plots. Relationship: scatter. Many similar shares: bars, not a pie.")
@mcq_t("choose")
def m_line(rng):
    return finish(rng, "m_line", "Why is a line chart wrong for comparing readmissions across departments?", "", "A line implies an order between them",
                  ["Lines cannot show percentages", "Line charts need at least 12 points", "Departments must be shown as a pie"], "Lines connect points in order, which suggests a trend between categories that has no order.")
@mcq_t("choose")
def m_box(rng):
    return finish(rng, "m_box", "In a box plot, what does the box cover?", "", "The middle half of the data, Q1 to Q3",
                  ["The whole range of the data", "The mean plus or minus one std", "Only the outliers"], "The box runs from the first to the third quartile; the line inside is the median.")
@mcq_t("choose")
def m_horiz(rng):
    return finish(rng, "m_horiz", "Twelve categories have long names. Which layout reads best?", "", "Horizontal bars, sorted by value",
                  ["Vertical bars with tilted labels", "A line chart in alphabetical order", "A pie chart with a legend"], "Names are easy to read along horizontal bars, and sorting puts the answer at the top.")
@mcq_t("honest")
def m_zero(rng):
    kind, a = rng.choice([("bar chart", "Yes: bars are read by length"), ("line chart of body temperature", "No: lines are read by position and slope")])
    return finish(rng, "m_zero", f"Must the y axis of a **{kind}** start at zero?", "", a,
                  [x for x in ["Yes: bars are read by length", "No: lines are read by position and slope", "Yes: every chart must start at zero", "No: no chart needs to start at zero"] if x != a],
                  "Bars encode size as length, so they start at 0. Lines encode position and slope, so a narrow range is honest.")
@mcq_t("honest")
def m_index(rng):
    a0, a1 = rng.choice([(20000, 38000), (5000, 7500), (1200, 3000)]); b0 = rng.randint(300, 500); b1 = round(b0 * rng.choice([1.1, 1.2, 1.3]))
    ia, ib = round(a1 / a0 * 100, 1), round(b1 / b0 * 100, 1)
    return finish(rng, "m_index", f"Spend went from {a0:,} to {a1:,} and signups from {b0} to {b1}. Indexed to 100 at the start, where does each end?", "",
                  f"spend {ia:g}, signups {ib:g}", [f"spend {a1 / 100:g}, signups {b1 / 100:g}", f"spend {ib:g}, signups {ia:g}", "both at 100"],
                  "Divide each value by its first value and multiply by 100.")
@mcq_t("honest")
def m_area(rng):
    k = rng.choice([2, 3]);
    return finish(rng, "m_area", f"A bubble's diameter is multiplied by {k} to show a value {k} times larger. How much bigger does it look?", "", f"About {k * k} times",
                  [f"{k} times", f"{k ** 3} times", "The same"], f"Area grows with the square of the diameter: {k} × {k} = {k * k}.")
@mcq_t("honest")
def m_window(rng):
    return finish(rng, "m_window", "Waiting times rise every winter and fall every spring. A chart of the last 8 weeks shows them rising. What should be shown?", "",
                  "Several years, so the seasonal pattern is visible", ["Only the last 8 weeks", "Only the weeks when they fell", "One bar for the average"], "A window shorter than the season turns a normal rise into a false alarm.")
@mcq_t("honest")
def m_dual(rng):
    return finish(rng, "m_dual", "Why are charts with two y axes risky?", "", "Each axis can be stretched to make any two lines match",
                  ["matplotlib cannot draw them", "They can only show two months", "They always start at zero"], "Independent scales let you line up unrelated series. Index to 100 or use two panels.")
@mcq_t("perception")
def m_rank(rng):
    pairs = [("position on a shared axis", "colour shade"), ("length of bars", "area of circles"), ("position on a shared axis", "angle of pie slices"), ("length of bars", "colour shade")]
    a, b = rng.choice(pairs)
    return finish(rng, "m_rank", f"Which do people read more accurately: **{a}** or **{b}**?", "", a, [b, "They are equally accurate", "It depends only on the colours"],
                  "Cleveland and McGill's ranking: position, then length, then angle and slope, then area, then colour.")
@mcq_t("perception")
def m_scheme(rng):
    case, a = rng.choice([("rates from low to high across regions", "sequential"), ("how far each region is above or below average", "diverging"), ("three unordered product lines", "qualitative")])
    return finish(rng, "m_scheme", f"Which colour scheme fits **{case}**?", "", a, [x for x in ["sequential", "diverging", "qualitative", "a rainbow of every hue"] if x != a],
                  "Ordered values: sequential. Above and below a reference: diverging. A few unordered categories: qualitative.")
@mcq_t("perception")
def m_multiples(rng):
    return finish(rng, "m_multiples", "Why must small multiples share their axes?", "", "So shapes and levels can be compared fairly",
                  ["So they fit on one page", "So they draw faster", "So each shows its own range"], "Different scales make a small change look as big as a large one.")
@mcq_t("perception")
def m_highlight(rng):
    return finish(rng, "m_highlight", "One region out of six is the story. How should the bars be coloured?", "", "Grey for five, one strong colour for that region",
                  ["A different colour for every bar", "Red and green alternating", "All in the same bright colour"], "Colour should mean something: neutral for context, one colour for the point.")
@mcq_t("annotate")
def m_title(rng):
    good = rng.choice(["Ward B's readmissions doubled in Q1 2026", "Phone bookings miss twice as often as online ones", "Cancellations fell after the new onboarding"])
    return finish(rng, "m_title", "Which is the best title for a chart in a presentation?", "", good, ["Readmissions by ward, Q1 2026", "Chart 3: booking data", "A look at the numbers"],
                  "A title that states the finding tells readers what to see.")
@mcq_t("annotate")
def m_ratio(rng):
    r = {"online": round(rng.uniform(0.06, 0.09), 2), "walk-in": round(rng.uniform(0.10, 0.12), 2), "phone": round(rng.uniform(0.15, 0.2), 2)}
    setup = f"r = {r!r}\nratio = round(max(r.values()) / min(r.values()), 1)"
    v = round(max(r.values()) / min(r.values()), 1)
    return finish(rng, "m_ratio", "The title says '<top> bookings miss <ratio>x as often as <bottom> ones'. What is `ratio`?", setup + "\nratio", str(v),
                  [str(round(v + 0.5, 1)), str(round(max(r.values()) - min(r.values()), 2)), str(round(1 / v, 1))], "Highest rate divided by lowest rate, rounded to 1.")
@mcq_t("annotate")
def m_label(rng):
    return finish(rng, "m_label", "Why label lines directly at their ends instead of using a legend?", "", "Readers do not have to match colours to names",
                  ["Legends cannot be drawn in matplotlib", "It makes the chart load faster", "It removes the need for a title"], "A label next to the line is read in one glance.")
@mcq_t("uncertainty")
def m_halfw(rng):
    k, n = rng.choice([(40, 500), (17, 100), (2, 10), (30, 200), (9, 50)]); p = k / n; h = round(1.96 * _m.sqrt(p * (1 - p) / n), 3)
    return finish(rng, "m_halfw", f"A rate is {k} out of {n}. What is the rough 95% half-width, 1.96 × sqrt(p(1 − p)/n)?", "", f"{h}",
                  [f"{round(_m.sqrt(p * (1 - p) / n), 3)}", f"{round(1.96 * p / n, 3)}", f"{round(1.96 * _m.sqrt(p * (1 - p)), 3)}"], f"p = {p:.3f}; sqrt(p(1 − p)/n) = {_m.sqrt(p * (1 - p) / n):.4f}; × 1.96 = {h}.")
@mcq_t("uncertainty")
def m_overlap(rng):
    return finish(rng, "m_overlap", "Two bars differ but their error bars overlap a lot. What should you conclude?", "", "The difference may well be chance",
                  ["The difference is definitely real", "The error bars must be wrong", "The taller bar is the real one"], "Large overlap means the data fits no real difference; a test checks it properly.")
@mcq_t("uncertainty")
def m_shrink(rng):
    f = rng.choice([4, 9, 16]); r = int(_m.sqrt(f))
    return finish(rng, "m_shrink", f"A survey is made {f} times bigger. How does the 95% range of a rate change?", "", f"It gets {r} times narrower",
                  [f"It gets {f} times narrower", "It stays the same", f"It gets {r} times wider"], f"The range shrinks with the square root of n: sqrt({f}) = {r}.")

# ---------------- coding ----------------
@code_t("choose")
def k_sorted(rng):
    v = dict(zip(rng.sample(DEPTS, 5), rng.sample(range(5, 40), 5))); order = sorted(v, key=v.get)
    return task("k_sorted", "Sorted horizontal bars", "Draw a horizontal bar chart (`plt.barh`) of `rates`, sorted so the **largest bar is at the top** (smallest first in the data you pass).",
                MPL + f"rates = {v!r}", "import matplotlib.pyplot as plt\n", [[f"len({AX}.patches)", 5, "Draw one bar per department."], [f"[round(p.get_width()) for p in {AX}.patches]", [v[k] for k in order], "Bars should be sorted from smallest to largest, so the largest is at the top."]],
                "s = sorted(rates.items(), key=lambda kv: kv[1]); plt.barh([k for k, v in s], [v for k, v in s])", "import matplotlib.pyplot as plt\ns = sorted(rates.items(), key=lambda kv: kv[1])\nplt.barh([k for k, v in s], [v for k, v in s])")
@code_t("choose")
def k_hist(rng):
    xs = [rng.randint(1, 14) for _ in range(40)]; b = rng.choice([7, 10, 14])
    return task("k_hist", "A histogram for a distribution", f"Draw a histogram of `days` with {b} bins and the x label `delivery time (days)`.",
                MPL + f"days = {xs!r}", "import matplotlib.pyplot as plt\n", [[f"len({AX}.patches)", b, f"Use bins={b}."], [f"sum(round(p.get_height()) for p in {AX}.patches)", 40, "The histogram should count all 40 orders."], [f"{AX}.get_xlabel()", "delivery time (days)", "Set the x label."]],
                f"plt.hist(days, bins={b})", f"import matplotlib.pyplot as plt\nplt.hist(days, bins={b})\nplt.xlabel('delivery time (days)')")
@code_t("honest")
def k_zero(rng):
    a = round(rng.uniform(3.5, 5), 1); b = round(a - rng.choice([0.2, 0.3, 0.4]), 1)
    return task("k_zero", "Fix a truncated bar chart", "This chart's y axis starts near the values, which exaggerates the fall. Fix it so the axis starts at 0 (keep the top limit).",
                MPL + f"fig, ax = plt.subplots()\nax.bar(['2025', '2026'], [{a}, {b}])\nax.set_ylim({b - 0.1:.1f}, {a + 0.2:.1f})", "", [[f"round({AX}.get_ylim()[0], 6)", 0.0, "The y axis should start at 0."], [f"round({AX}.get_ylim()[1], 1)", round(a + 0.2, 1), "Keep the top limit."]],
                "ax.set_ylim(0, ...) or ax.set_ylim(bottom=0)", "ax.set_ylim(bottom=0)")
@code_t("honest")
def k_index(rng):
    sp = [rng.randint(15, 25) * 1000]; su = [rng.randint(350, 450)]
    for _ in range(4): sp.append(sp[-1] + rng.randint(1, 8) * 1000); su.append(su[-1] + rng.randint(5, 30))
    setup = PD + f"d = pd.DataFrame({{'ad_spend': {sp}, 'signups': {su}}})"
    return task("k_index", "Index two series to 100", "Set `idx` to `d` divided by its first row and multiplied by 100, rounded to 1. Set `gap` to the final spend index minus the final signups index (rounded to 1).",
                setup, "idx = \ngap = ", [["idx.values.tolist()", ev(setup, "(d / d.iloc[0] * 100).round(1).values.tolist()"), "idx is wrong."], ["float(gap)", ev(setup, "float(round((d / d.iloc[0] * 100).round(1).iloc[-1, 0] - (d / d.iloc[0] * 100).round(1).iloc[-1, 1], 1))"), "gap is wrong."]],
                "(d / d.iloc[0] * 100).round(1)", "idx = (d / d.iloc[0] * 100).round(1)\ngap = round(idx.iloc[-1, 0] - idx.iloc[-1, 1], 1)")
@code_t("honest")
def k_bubble(rng):
    v = sorted(rng.sample(range(10, 400), 4))
    return task("k_bubble", "Scale bubbles by area", "Bubble areas must be proportional to `values`. Set `radius` to a list where the first bubble has radius 1 and each other radius is `sqrt(value / values[0])`, rounded to 3.",
                f"import math\nvalues = {v}", "radius = ", [["radius", [round(_m.sqrt(x / v[0]), 3) for x in v], "radius is wrong: radius grows with the square root of the value."]],
                "[round(math.sqrt(x / values[0]), 3) for x in values]", "radius = [round(math.sqrt(x / values[0]), 3) for x in values]")
@code_t("perception")
def k_highlight(rng):
    regs = ["north", "south", "east", "west", "central", "mountain"]; v = [rng.randint(10, 16) for _ in regs]; i = rng.randrange(6); v[i] = rng.randint(25, 35)
    return task("k_highlight", "One colour for the story", f"Set `colors` to a list with `'grey'` for every region except the one with the highest value, which gets `'red'`. Then draw `plt.bar(regions, values, color=colors)`.",
                MPL + f"regions = {regs!r}\nvalues = {v!r}", "import matplotlib.pyplot as plt\ncolors = \n", [["colors", ["red" if k == i else "grey" for k in range(6)], "colors is wrong."], [f"len({AX}.patches)", 6, "Draw the six bars."]],
                "['red' if x == max(values) else 'grey' for x in values]", "import matplotlib.pyplot as plt\ncolors = ['red' if x == max(values) else 'grey' for x in values]\nplt.bar(regions, values, color=colors)")
@code_t("perception")
def k_spines(rng):
    return task("k_spines", "Remove what carries no data", "Hide the top and right spines (borders) of `ax`.",
                MPL + "fig, ax = plt.subplots()\nax.bar(['A1', 'B2', 'C3'], [14, 21, 9])", "", [["sorted(s for s, sp in ax.spines.items() if sp.get_visible())", ["bottom", "left"], "Only the bottom and left spines should stay visible."]],
                "ax.spines['top'].set_visible(False)", "ax.spines['top'].set_visible(False)\nax.spines['right'].set_visible(False)")
@code_t("perception")
def k_shared(rng):
    regs = rng.sample(["city", "north", "south", "mountain"], 3); data = {r: [round(rng.uniform(1.5, 6), 1) for _ in range(6)] for r in regs}
    return task("k_shared", "Small multiples with shared axes", "Make `fig, axs` with `plt.subplots(1, 3, sharey=True)` and draw one line per region in its own panel, in the order of `data`. Give each panel its region as the title.",
                MPL + f"data = {data!r}", "import matplotlib.pyplot as plt\n", [["len(axs)", 3, "Make three panels."], ["[a.get_title() for a in axs]", regs, "Each panel's title should be its region."], ["[list(a.lines[0].get_ydata()) for a in axs]", [data[r] for r in regs], "Each panel should draw its region's values."], ["len(set(a.get_ylim() for a in axs))", 1, "The panels must share the y axis."]],
                "fig, axs = plt.subplots(1, 3, sharey=True); for ax, (r, ys) in zip(axs, data.items()): ...", "import matplotlib.pyplot as plt\nfig, axs = plt.subplots(1, 3, sharey=True)\nfor ax, (r, ys) in zip(axs, data.items()):\n    ax.plot(ys)\n    ax.set_title(r)")
@code_t("annotate")
def k_title(rng):
    r = dict(zip(["online", "walk-in", "phone"], rng.sample([round(x / 100, 2) for x in range(6, 21)], 3)))
    top, bot = max(r, key=r.get), min(r, key=r.get); ratio = round(r[top] / r[bot], 1)
    return task("k_title", "A title computed from the data", "Set `title` to `'<Top> bookings miss <ratio>x as often as <bottom> ones'`, where top is the channel with the highest rate (capitalised), bottom the lowest, and ratio the highest rate over the lowest rounded to 1.",
                f"r = {r!r}", "title = ", [["title", f"{top.capitalize()} bookings miss {ratio}x as often as {bot} ones", "title is wrong."]],
                "top = max(r, key=r.get); ratio = round(r[top] / r[bottom], 1); f-string", "top = max(r, key=r.get)\nbottom = min(r, key=r.get)\nratio = round(r[top] / r[bottom], 1)\ntitle = f'{top.capitalize()} bookings miss {ratio}x as often as {bottom} ones'")
@code_t("annotate")
def k_annot(rng):
    ys = [round(rng.uniform(11, 13), 1) for _ in range(4)] + [round(rng.uniform(8, 9.5), 1) for _ in range(8)]; at = rng.choice([3.5, 4.5])
    return task("k_annot", "Mark the event", f"Plot `cancel` against `months`, draw a vertical dashed line at x = {at} with `ax.axvline`, and add the text `new onboarding` with `ax.annotate` or `ax.text`.",
                MPL + f"months = list(range(1, 13))\ncancel = {ys!r}\nfig, ax = plt.subplots()", "", [[f"len(ax.lines)", 2, "Draw the series and one vertical line."], [f"any(list(l.get_xdata()) == [{at}, {at}] for l in ax.lines)", True, f"Add a vertical line at {at}."], ["any(t.get_text() == 'new onboarding' for t in ax.texts)", True, "Add the text 'new onboarding'."]],
                f"ax.axvline({at}, ls='--'); ax.text(x, y, 'new onboarding')", f"ax.plot(months, cancel)\nax.axvline({at}, ls='--')\nax.text({at + 0.2}, max(cancel), 'new onboarding')")
@code_t("uncertainty")
def k_ci(rng):
    g = {"online": (rng.randint(30, 60), rng.choice([400, 500, 600])), "phone": (rng.randint(10, 25), rng.choice([80, 100, 120])), "walk-in": (rng.randint(1, 4), rng.choice([10, 12, 15]))}
    want = {k: round(1.96 * _m.sqrt((a / n) * (1 - a / n) / n), 3) for k, (a, n) in g.items()}
    return task("k_ci", "Rough 95% ranges", "For each group `(no_shows, n)`, set `half` to a dictionary from group to `1.96 × sqrt(p(1 − p)/n)` with p = no_shows / n, rounded to 3, and `widest` to the group with the widest range.",
                f"import math\ngroups = {g!r}", "half = \nwidest = ", [["half", want, "half is wrong."], ["widest", max(want, key=want.get), "widest is wrong."]],
                "p = k / n; 1.96 * math.sqrt(p * (1 - p) / n)", "half = {}\nfor g, (k, n) in groups.items():\n    p = k / n\n    half[g] = round(1.96 * math.sqrt(p * (1 - p) / n), 3)\nwidest = max(half, key=half.get)")
@code_t("uncertainty")
def k_errorbar(rng):
    p = [round(rng.uniform(0.05, 0.3), 2) for _ in range(3)]; e = [round(rng.uniform(0.01, 0.12), 2) for _ in range(3)]
    return task("k_errorbar", "Draw error bars", "Draw the three rates as points with error bars: `plt.errorbar(groups, rates, yerr=half, fmt='o')`, and set the y label `no-show rate`.",
                MPL + f"groups = ['online', 'phone', 'walk-in']\nrates = {p}\nhalf = {e}", "import matplotlib.pyplot as plt\n", [[f"len({AX}.containers)", 1, "Draw one errorbar container."], [f"[round(float(y), 2) for y in {AX}.lines[0].get_ydata()]", p, "The points should be the rates."], [f"{AX}.get_ylabel()", "no-show rate", "Set the y label."]],
                "plt.errorbar(groups, rates, yerr=half, fmt='o')", "import matplotlib.pyplot as plt\nplt.errorbar(groups, rates, yerr=half, fmt='o')\nplt.ylabel('no-show rate')")
@code_t("uncertainty")
def k_same_mean(rng):
    m = rng.choice([6.0, 7.5, 8.0]); a = [round(m + rng.choice([-0.1, 0, 0.1]), 1) for _ in range(4)]; a.append(round(5 * m - sum(a), 1))
    b = [round(m - 2.5, 1), round(m - 2.4, 1), round(m + 2.5, 1), round(m + 2.4, 1), m]
    return task("k_same_mean", "Same mean, different stories", "Set `means` to a tuple of the two group means (rounded to 2) and `spreads` to a tuple of max minus min for each group (rounded to 1).",
                f"a = {a}\nb = {b}", "means = \nspreads = ", [["list(means)", [round(sum(a) / 5, 2), round(sum(b) / 5, 2)], "means is wrong."], ["list(spreads)", [round(max(a) - min(a), 1), round(max(b) - min(b), 1)], "spreads is wrong."]],
                "(round(sum(a) / len(a), 2), ...)", "means = (round(sum(a) / len(a), 2), round(sum(b) / len(b), 2))\nspreads = (round(max(a) - min(a), 1), round(max(b) - min(b), 1))")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
