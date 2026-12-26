@@ line
**The parts of a chart.** Every matplotlib chart is built from the same parts, and knowing their names makes the documentation (and error messages) readable:

```figure The parts of a matplotlib chart, labelled
fig, ax = plt.subplots(figsize=(6.4, 3.6))
days = np.arange(1, 15); adm = np.array([18, 22, 19, 25, 30, 21, 17, 24, 28, 26, 31, 29, 22, 20])
ax.plot(days, adm, marker="o", color="#2F5BD3", label="admissions")
ax.axhline(adm.mean(), color="#9AA3AF", ls="--", label="average")
ax.set_title("Daily admissions, March 2026"); ax.set_xlabel("day of the month"); ax.set_ylabel("patients")
ax.legend(loc="upper left", frameon=False)
kw = dict(fontsize=8.5, color="#B42318", arrowprops=dict(arrowstyle="->", color="#B42318"))
ax.annotate("title", xy=(7.5, 34.2), xytext=(11.5, 36.5), annotation_clip=False, **kw)
ax.annotate("line (plot)", xy=(5, 30), xytext=(6.5, 34), **kw)
ax.annotate("legend", xy=(2.3, 31.3), xytext=(4.0, 33.8), **kw)
ax.annotate("y label", xy=(-0.2, 24), xytext=(1.5, 14.5), annotation_clip=False, **kw)
ax.annotate("tick label", xy=(10, 15.4), xytext=(11, 13.5), annotation_clip=False, **kw)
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

?check | Which data suits a line chart? | Number of patients in each of five wards | A patient's temperature every hour for two days | The share of patients by blood group | Costs of ten different drugs | 1 | A line connects points along an ordered, continuous axis such as time. Wards, blood groups and drugs are separate categories: use bars.

@@ bar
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

@@ dist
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
ax.boxplot(list(stays.values()), tick_labels=list(stays.keys()))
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

@@ layout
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
rng = np.random.default_rng(9)
days = pd.date_range("2026-03-01", periods=30, freq="D")
df = pd.DataFrame({"A1": rng.poisson(20, 30), "B2": rng.poisson(14, 30)}, index=days)
ax = df.rolling(7).mean().plot(figsize=(6, 3), title="7-day average admissions")
ax.set_ylabel("patients")
ax2 = df.sum().sort_values().plot.barh(figsize=(5, 2), title="Total in March")
```

**Saving figures.** `fig.savefig("chart.png", dpi=200, bbox_inches="tight")` writes the file; use PNG for slides and the web, and SVG or PDF for print (they stay sharp at any size).

**Colour with care.** Use one colour for most bars and a **highlight** colour for the item the reader should notice. Avoid red and green together (about 1 in 12 men cannot tell them apart), and do not use colour as the only way to tell series apart: add labels or line styles.

```figure One highlight colour tells the reader where to look
fig, ax = plt.subplots(figsize=(6, 2.8))
w = ["Paediatrics", "Maternity", "Surgery", "Cardiology", "Emergency"]; v = [22, 18, 35, 42, 67]
ax.barh(w, v, color=["#C9CDD3"] * 4 + ["#B42318"])
ax.set_title("Emergency waits are 60% longer than any other ward"); ax.set_xlabel("average wait (minutes)")
```

?check | Four wards' daily admissions on one crowded chart are hard to read. What layout helps most? | A 3-D chart with all four lines | Four small charts with shared axes | One pie chart per ward | A single bar chart of the totals | 1 | Small multiples (one chart per ward, same scale) separate the lines while keeping them comparable.

@@ mistakes
- **Bars not starting at zero.** Keep the value axis at 0 for bars.
- **Lines across categories.** Use lines for ordered x values only.
- **Pie charts with many slices.** Use sorted bars.
- **A topic title.** Make the title state the finding.
- **Too many or too few bins.** Try a few, or `bins="auto"`.
- **Different scales on charts meant to be compared.** Use `sharex`/`sharey`.
- **Colour alone to tell series apart, or red with green.** Add labels and use a highlight colour.

@@ summary
| parts | figure, axes, title, labels, legend, ticks; object style `fig, ax = plt.subplots()` |
| line | ordered x; `axhline`, `annotate`; the title says the finding |
| bars | start at 0; sort; `barh` for long names; side by side or stacked; avoid pies |
| distributions | histogram bins; box plots for groups; scatter with `alpha` and `np.polyfit` |
| layout | `plt.subplots(r, c, sharex, sharey)`, `axes.flat`, `suptitle`, `tight_layout`; small multiples |
| pandas | `df.plot()`, `.plot.barh()`; `fig.savefig(..., dpi=200, bbox_inches="tight")` |
