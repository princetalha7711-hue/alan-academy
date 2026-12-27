=== why | Why charts matter
A table of a thousand numbers hides what a chart shows at a glance: a trend going up, one ward far busier than the others, an outlier that is probably a typing error. **matplotlib** is Python's main charting library; pandas and most other tools draw with it.

```python
import matplotlib.pyplot as plt
days = ["Mon", "Tue", "Wed", "Thu", "Fri"]
patients = [42, 51, 38, 60, 55]
plt.plot(days, patients, marker="o")
plt.title("Patients per day")
plt.ylabel("patients")
plt.show()
```

Press Run and the chart appears under the code. The first run also loads matplotlib, so it takes longer.

?check | What is the main reason to draw a chart instead of showing a table? | Charts are always more exact than tables | Patterns show at a glance | Tables cannot hold numbers | Charts use less memory to store | 1 | A good chart makes trends, comparisons and odd values visible immediately; the table still holds the exact numbers.

=== line | Line charts for trends
A **line chart** shows how something changes over an ordered axis, usually time. `plt.plot(x, y)` draws it; call it again to add more lines, and `label` with `plt.legend()` names them:

```python
import matplotlib.pyplot as plt
hours = list(range(8, 18))
ward_a = [72, 75, 80, 86, 90, 88, 84, 79, 76, 74]
ward_b = [68, 70, 69, 73, 78, 85, 92, 96, 90, 84]
plt.plot(hours, ward_a, label="Ward A")
plt.plot(hours, ward_b, label="Ward B", linestyle="--")
plt.xlabel("hour of day")
plt.ylabel("average heart rate (bpm)")
plt.title("Heart rate through the day")
plt.legend()
plt.show()
```

!def Figure and axes | A **figure** is the whole picture; **axes** are one chart inside it, with its own x and y axis. `plt.plot`, `plt.title` and the other `plt.` functions draw on the current axes.

---
Always label your axes with what they measure and their unit, and give the chart a title that says what it shows. A chart without labels makes the reader guess.

Use a line chart only when the x values have an order (hours, days, years). For categories without an order, such as wards or products, use a bar chart.

?check | Which data suits a line chart best? | Sales for each of five products | Daily temperature over a month | The share of each blood type | Ages of 200 patients | 1 | A line chart shows change along an ordered axis such as time.

---
**The parts of a chart.** Every matplotlib chart is built from the same parts, and knowing their names makes the documentation (and error messages) readable:

```figure The parts of a matplotlib chart, labelled
fig, ax = plt.subplots(figsize=(6.4, 3.6))
days = np.arange(1, 15); adm = np.array([18, 22, 19, 25, 30, 21, 17, 24, 28, 26, 31, 29, 22, 20])
ax.plot(days, adm, marker="o", color="#2F5BD3", label="admissions")
ax.axhline(adm.mean(), color="#9AA3AF", ls="--", label="average")
ax.set_title("Daily admissions, March 2026"); ax.set_xlabel("day of the month"); ax.set_ylabel("patients")
ax.legend(loc="upper left", frameon=False)
kw = dict(fontsize=8.5, color="#B42318", xycoords="axes fraction", textcoords="axes fraction", annotation_clip=False, arrowprops=dict(arrowstyle="->", color="#B42318"))
ax.annotate("title", xy=(0.62, 1.03), xytext=(0.80, 1.10), **kw)
ax.annotate("legend", xy=(0.24, 0.92), xytext=(0.36, 0.99), **kw)
ax.annotate("y-axis label", xy=(-0.085, 0.42), xytext=(0.04, 0.10), **kw)
ax.annotate("tick label", xy=(0.69, -0.05), xytext=(0.80, 0.10), **kw)
ax.annotate("line drawn by plot", xy=(5, 30), xytext=(6.2, 33.5), xycoords="data", textcoords="data", fontsize=8.5, color="#B42318", arrowprops=dict(arrowstyle="->", color="#B42318"))
ax.set_ylim(14, 35)
```

| Part | Set with (object style) | pyplot style |
|---|---|---|
| figure: the whole picture | `fig, ax = plt.subplots(figsize=(8, 4))` | `plt.figure(figsize=...)` |
| axes: one chart | `ax` | the "current" axes |
| title | `ax.set_title("...")` | `plt.title("...")` |
| axis labels | `ax.set_xlabel`, `ax.set_ylabel` | `plt.xlabel`, `plt.ylabel` |
| limits | `ax.set_ylim(0, 40)` | `plt.ylim(0, 40)` |
| legend | `ax.legend()` (needs `label=` on each line) | `plt.legend()` |
| reference line | `ax.axhline(y)`, `ax.axvline(x)` | `plt.axhline(y)` |
| note | `ax.annotate("text", xy=(x, y))` | `plt.annotate(...)` |

---
**Two ways to write matplotlib.** Short scripts often use the **pyplot** style (`plt.plot`, `plt.title`), which draws on whichever chart is current. The **object** style (`fig, ax = plt.subplots()`, then `ax.plot`, `ax.set_title`) says exactly which chart you are drawing on. It is what professionals use, and the only clear way to work with several charts at once (section 4). Learn to read both; write the object style.

```python
import matplotlib.pyplot as plt
days = list(range(1, 8))
adm = [18, 22, 19, 25, 30, 21, 17]
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(days, adm, marker="o", label="admissions")
ax.axhline(sum(adm) / len(adm), ls="--", color="gray", label="average")
ax.set_title("Admissions per day")
ax.set_xlabel("day"); ax.set_ylabel("patients")
ax.set_ylim(0, 35)
ax.legend()
best = adm.index(max(adm))
ax.annotate("busiest day", xy=(days[best], adm[best]), xytext=(days[best] + 0.6, 33),
            arrowprops={"arrowstyle": "->"})
```

**When a line chart is right.** Use a line when the x axis is **ordered and continuous**: time, dose, age. The line says "these points are connected". For separate categories (wards, cities) the line would invent a trend between unrelated things; use bars.

```figure Two series on one line chart, with a legend and the comparison made obvious
fig, ax = plt.subplots(figsize=(6.4, 3.2))
m = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
ax.plot(m, [410, 395, 430, 460, 455, 480], marker="o", color="#2F5BD3", label="2026")
ax.plot(m, [380, 370, 390, 400, 410, 405], marker="o", color="#9AA3AF", label="2025")
ax.set_title("Monthly admissions: 2026 is above 2025 every month"); ax.set_ylabel("patients"); ax.set_ylim(0, 520); ax.legend(frameon=False)
```

The best titles say the **finding** ("2026 is above 2025 every month"), not just the topic ("Admissions"). A reader should get the point from the title alone.

?check | Which data suits a line chart? | The number of patients in each of five wards | A patient's temperature each hour | The share of patients by blood group | The costs of ten different drugs | 1 | A line connects points along an ordered, continuous axis such as time. Wards, blood groups and drugs are separate categories: use bars.

---
drill | line

=== bar | Bar charts for comparing groups
A **bar chart** compares a number across categories. `plt.bar` draws vertical bars and `plt.barh` horizontal ones, which fit long names better:

```python
import matplotlib.pyplot as plt
wards = ["A1", "B2", "C3", "D4"]
patients = [18, 26, 11, 21]
plt.bar(wards, patients, color="#2E7D6B")
plt.ylabel("patients")
plt.title("Patients per ward today")
for i, n in enumerate(patients):
    plt.text(i, n + 0.5, str(n), ha="center")
plt.show()
```

!def Bar chart | Bars whose length shows a value for each category. Bars should start at zero, so their lengths can be compared fairly.

---
Sort the bars by value so the ranking is easy to read, and use one colour unless colour means something:

```python
import matplotlib.pyplot as plt
meds = {"paracetamol": 340, "insulin": 120, "amoxicillin": 210, "omeprazole": 95, "metformin": 180}
order = sorted(meds, key=meds.get)
plt.barh(order, [meds[m] for m in order], color="#2E7D6B")
plt.xlabel("boxes sold this month")
plt.title("Best-selling medicines")
plt.show()
```

?check | Why should a bar chart's value axis start at zero? | It looks a lot nicer | Lengths compare fairly | matplotlib always requires it | So more bars fit in the chart | 1 | People read the length of a bar; a cut-off axis makes small differences look huge.

---
**Honest bars start at zero.** A bar's length is its message, so the value axis must start at **zero**. Starting it higher makes small differences look huge, one of the most common ways charts mislead:

```figure The same data with an honest axis (left) and a truncated one (right)
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3))
w, v = ["A1", "B2", "C3"], [91, 94, 93]
a.bar(w, v, color="#2F5BD3"); a.set_ylim(0, 100); a.set_title("Axis from 0: about the same")
b.bar(w, v, color="#B42318"); b.set_ylim(90, 94.5); b.set_title("Axis from 90: looks very different")
for ax in (a, b): ax.set_ylabel("% beds used")
```

Line charts may zoom in on a range, because a line's message is its **shape**, not its length; bars may not.

**Sort the bars, and go horizontal for long names.** Unsorted bars make the reader do the sorting. Sorting by value shows the ranking at a glance, and horizontal bars (`barh`) leave room for long labels:

```python
import matplotlib.pyplot as plt
wards = ["Cardiology", "Maternity", "Surgery", "Emergency", "Paediatrics"]
waits = [42, 18, 35, 67, 22]
pairs = sorted(zip(waits, wards))                 # smallest first: barh draws it at the bottom
values, names = zip(*pairs)
fig, ax = plt.subplots(figsize=(6, 3))
bars = ax.barh(names, values, color="#2F5BD3")
ax.bar_label(bars, fmt="%d min")                  # value labels on the bars
ax.set_title("Emergency has the longest wait")
ax.set_xlabel("average wait (minutes)")
```

---
**Groups side by side, or stacked.** To compare two series across categories, put bars **side by side** (shift each series by half a bar width), or **stack** them when the total matters as much as the parts:

```python
import matplotlib.pyplot as plt
import numpy as np
wards = ["A1", "B2", "C3"]
y25, y26 = np.array([120, 95, 80]), np.array([135, 90, 98])
x = np.arange(len(wards)); w = 0.38
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3))
ax1.bar(x - w / 2, y25, w, label="2025", color="#9AA3AF")
ax1.bar(x + w / 2, y26, w, label="2026", color="#2F5BD3")
ax1.set_xticks(x, wards); ax1.legend(); ax1.set_title("Side by side")
ax2.bar(wards, y25, label="planned", color="#9AA3AF")
ax2.bar(wards, y26 - y25.clip(max=y26), bottom=y25, label="extra", color="#2F5BD3")
ax2.legend(); ax2.set_title("Stacked")
```

**Pie charts** are hard to read: people judge angles badly, and slices of similar size look the same. A sorted bar chart almost always shows the same shares more clearly. If you must use a pie, keep it to two or three slices.

```figure The same shares as a pie and as sorted bars: the bars show the order instantly
fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3))
lab, val = ["O+", "A+", "B+", "AB+", "O-"], [34, 31, 22, 8, 5]
a.pie(val, labels=lab, colors=["#2F5BD3", "#6E8FE6", "#A9BDF2", "#D6E0FA", "#9AA3AF"]); a.set_title("Pie: which is bigger, O+ or A+?")
b.barh(lab[::-1], val[::-1], color="#2F5BD3"); b.set_title("Bars: O+ 34%, A+ 31%"); b.set_xlabel("% of patients")
```

?check | A bar chart of bed use in three wards has its y axis starting at 90%. What is the problem? | Nothing: it shows the differences more clearly | Bar lengths exaggerate small differences | Bars cannot show percentages | The bars should be sorted alphabetically | 1 | A bar's length is its message, so the axis must start at 0. A truncated axis turns 91% against 94% into bars of very different lengths.

---
drill | bar

=== dist | Histograms and scatter plots
A **histogram** shows how values are spread: it counts how many fall in each range (bin). A **scatter plot** shows the relationship between two measurements, one dot per item:

```python
import matplotlib.pyplot as plt
import numpy as np
rng = np.random.default_rng(1)
bp = rng.normal(120, 15, 500)
plt.hist(bp, bins=20, color="#2E7D6B", edgecolor="white")
plt.axvline(140, color="#C0392B", linestyle="--", label="high (140)")
plt.xlabel("systolic blood pressure")
plt.ylabel("patients")
plt.legend()
plt.show()
```

!def Histogram and scatter | `plt.hist(values, bins=n)` counts values in `n` equal ranges and draws a bar for each. `plt.scatter(x, y)` draws one dot per pair, to show whether two things rise or fall together.

---
```python
import matplotlib.pyplot as plt
import numpy as np
rng = np.random.default_rng(7)
age = rng.integers(20, 85, 120)
bp = 95 + 0.6 * age + rng.normal(0, 10, 120)
plt.scatter(age, bp, alpha=0.6)
plt.xlabel("age (years)")
plt.ylabel("systolic blood pressure")
plt.title("Blood pressure rises with age")
plt.show()
print("correlation:", round(np.corrcoef(age, bp)[0, 1], 2))
```

A scatter plot shows a relationship, not a cause: older patients here have higher blood pressure, but the chart alone cannot say why.

?check | Which chart shows how 500 blood pressure readings are spread? | A line chart | A histogram | A pie chart | A bar per patient | 1 | A histogram groups the readings into ranges and shows how many fall in each.

---
**Choosing the number of bins.** A histogram's shape depends on its bins: too few hide the shape, too many turn it into noise. Try a few values; `bins="auto"` lets NumPy choose a sensible number from the data.

```figure The same 500 waiting times with 5, 20 and 80 bins
rng = np.random.default_rng(4); x = rng.gamma(2, 15, 500)
fig, axs = plt.subplots(1, 3, figsize=(8.4, 2.6), sharey=False)
for ax, b in zip(axs, [5, 20, 80]):
    ax.hist(x, bins=b, color="#2F5BD3", edgecolor="white"); ax.set_title(f"bins={b}"); ax.set_xlabel("minutes")
axs[0].set_ylabel("patients")
```

Five bins hide the long right tail; eighty make random bumps look meaningful. Twenty shows the real shape: most waits are short, a few are very long.

**Box plots** summarise a distribution in five numbers: the median (line), the quartiles (box), the typical range (whiskers) and outliers (dots), the 1.5 × IQR rule from NumPy lesson 5. They are best for **comparing groups**:

```python
import matplotlib.pyplot as plt
import numpy as np
rng = np.random.default_rng(5)
stays = {"A1": rng.gamma(2, 2, 80), "B2": rng.gamma(3, 2, 80), "C3": rng.gamma(1.5, 2, 80)}
fig, ax = plt.subplots(figsize=(6, 3))
ax.boxplot(list(stays.values()))
ax.set_xticklabels(stays.keys())
ax.set_title("Length of stay by ward"); ax.set_ylabel("days")
```

---
**Scatter plots for relationships.** A scatter plot shows how two numbers vary together, one dot per item. Add a colour for a third variable, transparency (`alpha`) when dots overlap, and a fitted line to show the trend:

```python
import matplotlib.pyplot as plt
import numpy as np
rng = np.random.default_rng(6)
age = rng.integers(20, 85, 150)
bp = 95 + 0.6 * age + rng.normal(0, 9, 150)
smoker = rng.random(150) < 0.3
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.scatter(age[~smoker], bp[~smoker], alpha=0.6, label="non-smoker", color="#9AA3AF")
ax.scatter(age[smoker], bp[smoker], alpha=0.8, label="smoker", color="#B42318")
slope, intercept = np.polyfit(age, bp, 1)
xs = np.array([20, 85]); ax.plot(xs, intercept + slope * xs, color="#16171B", label=f"trend: +{slope:.2f} per year")
ax.set_xlabel("age"); ax.set_ylabel("systolic BP"); ax.legend(); ax.set_title("Blood pressure rises with age")
print("correlation:", round(np.corrcoef(age, bp)[0, 1], 2))
```

```figure Which chart for which question
fig, axs = plt.subplots(1, 4, figsize=(9, 2.2)); rng = np.random.default_rng(8)
axs[0].plot([1, 2, 3, 4, 5], [3, 4, 3.5, 5, 6], marker="o", color="#2F5BD3"); axs[0].set_title("change over time:\nline")
axs[1].barh(["C", "B", "A"], [2, 4, 6], color="#2F5BD3"); axs[1].set_title("compare groups:\nbars")
axs[2].hist(rng.normal(0, 1, 300), bins=15, color="#2F5BD3", edgecolor="white"); axs[2].set_title("shape of one variable:\nhistogram")
x = rng.normal(0, 1, 60); axs[3].scatter(x, x + rng.normal(0, .5, 60), s=10, color="#2F5BD3"); axs[3].set_title("two variables:\nscatter")
for ax in axs: ax.set_xticks([]); ax.set_yticks([])
```

?check | You want to compare the spread of hospital stays across five wards. Which chart? | Five pie charts | Box plots side by side | One line chart of the five wards | A scatter plot of ward against stay | 1 | Box plots show each group's median, quartiles and outliers side by side, made for comparing distributions.

---
drill | dist

=== layout | Several charts and pandas plotting
`plt.subplots` makes a figure with several axes, so related charts sit side by side. Each axes has methods like `ax.plot`, `ax.bar` and `ax.set_title`:

```python
import matplotlib.pyplot as plt
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5))
ax1.plot([1, 2, 3, 4], [42, 51, 38, 60], marker="o")
ax1.set_title("Patients per day")
ax1.set_xlabel("day")
ax2.bar(["A1", "B2", "C3"], [18, 26, 11])
ax2.set_title("Patients per ward")
fig.tight_layout()
plt.show()
```

!def subplots | `fig, axes = plt.subplots(rows, cols)` makes a figure with a grid of axes. Draw on each with its own methods (`ax.plot`, `ax.set_title`, `ax.set_xlabel`), then `fig.tight_layout()` stops labels overlapping.

---
pandas can draw straight from a table, using matplotlib underneath. This is the fastest way to look at data while you explore:

```python
import pandas as pd
import matplotlib.pyplot as plt
df = pd.DataFrame({"ward": ["A1", "B2", "A1", "C3", "B2", "B2"], "days": [3, 9, 5, 2, 12, 8]})
df.groupby("ward")["days"].mean().plot(kind="bar", title="Average stay by ward")
plt.ylabel("days")
plt.show()
```

?check | `fig, axes = plt.subplots(2, 3)`. How many charts does the figure hold? | 2 | 3 | 5 | 6 | 3 | A grid of 2 rows and 3 columns holds 6 axes.

---
**Grids of charts.** `plt.subplots(rows, cols)` returns the figure and an array of axes, one per chart. Index it like a NumPy array, or loop over `axes.flat`. `sharex`/`sharey` give the charts the same scale, which makes them comparable; `fig.tight_layout()` stops labels overlapping:

```python
import matplotlib.pyplot as plt
import numpy as np
rng = np.random.default_rng(7)
wards = ["A1", "B2", "C3", "D4"]
fig, axes = plt.subplots(2, 2, figsize=(7, 4.5), sharex=True, sharey=True)
for ax, ward in zip(axes.flat, wards):
    ax.plot(np.arange(1, 31), rng.poisson(20, 30).cumsum(), color="#2F5BD3")
    ax.set_title(f"Ward {ward}")
fig.suptitle("Cumulative admissions in March", fontweight="bold")
fig.supxlabel("day"); fig.supylabel("patients")
fig.tight_layout()
```

This pattern, one small chart per group with shared axes, is called **small multiples**. It is often clearer than one chart crowded with four lines.

---
**Charts straight from pandas.** A DataFrame or Series has a `.plot()` method that uses matplotlib underneath and fills in labels from the column names. It returns an axes object, so you can keep customising with the methods above:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
rng = np.random.default_rng(9)
days = pd.date_range("2026-03-01", periods=30, freq="D")
df = pd.DataFrame({"A1": rng.poisson(20, 30), "B2": rng.poisson(14, 30)}, index=days)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3))
df.rolling(7).mean().plot(ax=ax1, title="7-day average admissions")
ax1.set_ylabel("patients")
df.sum().sort_values().plot.barh(ax=ax2, title="Total in March")
fig.tight_layout()
```

**Saving figures.** `fig.savefig("chart.png", dpi=200, bbox_inches="tight")` writes the file; use PNG for slides and the web, and SVG or PDF for print (they stay sharp at any size).

**Colour with care.** Use one colour for most bars and a **highlight** colour for the item the reader should notice. Avoid red and green together (about 1 in 12 men cannot tell them apart), and do not use colour as the only way to tell series apart: add labels or line styles.

```figure One highlight colour tells the reader where to look
fig, ax = plt.subplots(figsize=(6, 2.8))
w = ["Paediatrics", "Maternity", "Surgery", "Cardiology", "Emergency"]; v = [22, 18, 35, 42, 67]
ax.barh(w, v, color=["#C9CDD3"] * 4 + ["#B42318"])
ax.set_title("Emergency waits are 60% longer than any other ward"); ax.set_xlabel("average wait (minutes)")
```

?check | Four wards' daily admissions on one crowded chart are hard to read. What layout helps most? | A 3-D chart with all four lines in it | Four small charts with shared axes | One pie chart per ward, side by side | A single bar chart of the four totals | 1 | Small multiples (one chart per ward, same scale) separate the lines while keeping them comparable.

---
drill | layout

=== mistakes | Mistakes to watch for
- **No labels or units.** Every axis says what it measures; every chart has a title.
- **A line chart for categories.** Lines suggest an order; use bars for wards, products or countries.
- **Bars that do not start at zero.** It exaggerates differences.
- **Too many colours.** Use one colour, and add a second only to highlight something.
- **Pie charts with many slices.** Hard to compare; a sorted bar chart is almost always clearer.
- **Reading cause into a scatter plot.** It shows that two things move together, not why.
- **Charts drawn on top of each other.** Start a new figure with `plt.figure()`, or use `subplots`.
- **Bars not starting at zero.** Keep the value axis at 0 for bars.
- **Lines across categories.** Use lines for ordered x values only.
- **Pie charts with many slices.** Use sorted bars.
- **A topic title.** Make the title state the finding.
- **Too many or too few bins.** Try a few, or `bins="auto"`.
- **Different scales on charts meant to be compared.** Use `sharex`/`sharey`.
- **Colour alone to tell series apart, or red with green.** Add labels and use a highlight colour.

=== summary | Summary
| Task | Code |
|---|---|
| trend | `plt.plot(x, y, label="...")`, `plt.legend()` |
| compare groups | `plt.bar(cats, vals)`, `plt.barh(...)` |
| spread | `plt.hist(values, bins=20)` |
| relationship | `plt.scatter(x, y)` |
| labels | `plt.title`, `plt.xlabel`, `plt.ylabel`, `plt.text` |
| reference line | `plt.axvline(x)`, `plt.axhline(y)` |
| several charts | `fig, (a, b) = plt.subplots(1, 2)`, `ax.set_title`, `fig.tight_layout()` |
| from pandas | `series.plot(kind="bar")`, `df.plot(x="a", y="b")` |

**Interview questions.** *How do you choose a chart type?* By the question: change over time is a line, comparing groups is a bar, a distribution is a histogram, a relationship is a scatter. *What is the difference between `plt.plot` and `ax.plot`?* plt draws on the current axes; ax.plot draws on a specific axes, which is clearer with several charts. *Why can a chart mislead?* A cut-off axis, uneven scales or too much decoration can make small differences look large.
| parts | figure, axes, title, labels, legend, ticks; object style `fig, ax = plt.subplots()` |
| line | ordered x; `axhline`, `annotate`; the title says the finding |
| bars | start at 0; sort; `barh` for long names; side by side or stacked; avoid pies |
| distributions | histogram bins; box plots for groups; scatter with `alpha` and `np.polyfit` |
| layout | `plt.subplots(r, c, sharex, sharey)`, `axes.flat`, `suptitle`, `tight_layout`; small multiples |
| pandas | `df.plot()`, `.plot.barh()`; `fig.savefig(..., dpi=200, bbox_inches="tight")` |

=== exam | Charts exam
You have studied every part of charts. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the clinic dashboard
Put everything together. Write one function, `dashboard(visits)`, that takes a pandas DataFrame with the columns `day` (1 to 7), `ward` and `wait` (minutes waited) and returns a matplotlib figure with **three** charts side by side:

1. A **line** chart of the number of visits per day, titled `"Visits per day"`.
2. A **bar** chart of the average wait per ward, titled `"Average wait by ward"`, wards sorted from longest to shortest wait.
3. A **histogram** of all waits with 10 bins, titled `"Waiting times"`.

Every chart needs an x label and a y label. Return the figure (`fig`) from `plt.subplots`; do not change `visits`. Press **Run the tests** to check it, and run `dashboard(visits)` in an example box to see it.

project | dashboard
<!-- deepened -->
