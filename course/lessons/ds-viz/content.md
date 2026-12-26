=== why | A chart is an argument
Two newspapers report the same number: a hospital's infection rate fell from 4.2% to 3.9% in a year. One shows a bar chart whose axis starts at 3.8%: the second bar looks less than half the height of the first, as if infections were cut by more than half. The other shows the same two bars starting at zero: they look almost the same. Both charts use correct numbers. Only one tells the truth about **how big** the change was.

```figure The same two numbers, shown two ways
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
for ax, lo, t in [(axs[0], 3.8, "axis starts at 3.8%"), (axs[1], 0, "axis starts at 0")]:
    ax.bar(["2025", "2026"], [4.2, 3.9], color=["#9AA3AF", "#2F5BD3"], width=.55)
    ax.set_ylim(lo, 4.4); ax.set_title(t, fontsize=10); ax.set_ylabel("infection rate (%)")
fig.tight_layout()
```

A chart is not decoration. It is an argument about the data, and people believe what they see before they read the numbers. This lesson is about making charts that are **honest**, **easy to read** and **say one thing clearly**.

!def Data visualisation | Showing data as positions, lengths, colours and shapes so that people can see patterns, comparisons and changes faster than they could by reading numbers. A good chart answers one question, honestly, at a glance.

?check | Both charts above use correct numbers. What makes the left one misleading? | It uses the wrong colours for the bars, so the two years look too different | Its axis exaggerates how big the fall looks | It has fewer bars than the right one | It does not label the years | 1 | A bar's length is read as its size. Starting the axis at 3.8% makes a 7% relative fall look like a cut of more than half.

---
This lesson assumes you can draw a line, bar, scatter and histogram with matplotlib (Python Foundations lesson 26). Here the question is not *how* to draw a chart but **which chart, and how to make it honest and clear**:

| Topic | The question it answers |
|---|---|
| choosing | which chart fits my question? |
| honesty | could this chart make someone believe something false? |
| perception | will people read the comparison I care about easily? |
| annotation | does the chart say what it means, without me there to explain? |
| uncertainty | does the chart show how sure we are? |

?check | What is the main question this lesson is about? | How to install and import matplotlib | Which chart to use and how to make it honest | How to make charts look more colourful | How to export charts as PDF files and send them to other people by email | 1 | The mechanics come from Python Foundations. This lesson is about choosing charts and making them honest and clear.

=== choose | Choosing the right chart
Start from the **question**, not from the chart types you know. Most analysis questions fall into five families, and each has a chart that answers it best:

| Question | Example | Best default |
|---|---|---|
| comparison across categories | which ward has the most readmissions? | sorted bar chart |
| change over time | how have admissions moved this year? | line chart |
| distribution | how long do deliveries take? | histogram or box plot |
| relationship | do longer distances mean slower delivery? | scatter plot |
| part of a whole | what share of revenue comes from each product? | bar chart of shares (pie only for 2 to 3 parts) |

!def Chart choice | Picking the chart type from the question being asked: bars to compare categories, lines for change over time, histograms or box plots for distributions, scatter plots for relationships, and bars of shares for parts of a whole.

```figure Four questions, four charts
rng = np.random.default_rng(7)
fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.3))
w = ["C3", "A1", "D4", "B2"]; v = [9, 14, 21, 27]
axs[0].barh(w, v, color="#2F5BD3"); axs[0].set_title("compare", fontsize=9)
m = np.arange(1, 13); axs[1].plot(m, 40 + 3 * np.sin(m / 2) + m, color="#2F5BD3"); axs[1].set_title("change over time", fontsize=9)
axs[2].hist(rng.gamma(2, 1.2, 400), bins=20, color="#2F5BD3"); axs[2].set_title("distribution", fontsize=9)
x = rng.uniform(0, 30, 60); axs[3].scatter(x, x / 7 + rng.normal(0, .6, 60), s=8, color="#2F5BD3"); axs[3].set_title("relationship", fontsize=9)
for a in axs: a.set_xticks([]); a.tick_params(labelsize=7)
fig.tight_layout()
```

?check | You want to show how monthly no-show rates changed over two years. Which chart? | A pie chart of the months | A line chart | A scatter plot of two years | A histogram of rates | 1 | Change over time is a line chart: time on the x axis, the rate on the y axis, points joined in order.

---
**Bars compare; lines connect.** A line between two points says "this flows into that", which is true for months but false for categories. Joining wards A, B, C with a line suggests a trend from A to C that does not exist. Use bars (or dots) for categories, and lines only when the x axis is ordered in time or another continuous quantity.

```figure Lines imply an order. Categories have none
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5))
w = ["cardio", "ortho", "neuro", "general"]; v = [18, 11, 24, 15]
axs[0].plot(w, v, marker="o", color="#B42318"); axs[0].set_title("a line suggests a trend", fontsize=9)
s = sorted(zip(v, w)); axs[1].barh([b for a, b in s], [a for a, b in s], color="#2F5BD3"); axs[1].set_title("sorted bars compare", fontsize=9)
for a in axs: a.tick_params(labelsize=8)
fig.tight_layout()
```

For many categories with long names, turn the bars **horizontal**: names are easier to read along the bars than tilted under them. And **sort** the bars by value unless the categories have a natural order (age bands, months, sizes): a sorted chart answers "which is biggest?" without the reader having to search.

?check | You compare readmission rates across 12 hospital departments with long names. What is the best default? | A line chart in alphabetical order | Horizontal bars, sorted by rate | A pie chart with 12 slices | Vertical bars with tilted labels, in random order | 1 | Horizontal bars keep long names readable, and sorting puts the answer to "which is highest?" at the top.

---
For distributions, a **histogram** shows the whole shape, and a **box plot** summarises it with the median, quartiles and outliers. Box plots are best for comparing distributions across several groups side by side.

```figure Box plots compare distributions across groups
rng = np.random.default_rng(3)
data = [rng.gamma(2, 1, 200) + 1, rng.gamma(2.5, 1.1, 200) + 1, rng.gamma(4, 2.2, 60) + 4]
fig, ax = plt.subplots(figsize=(6.4, 2.7))
ax.boxplot(data, vert=False, widths=.5, medianprops=dict(color="#B42318", lw=2), flierprops=dict(marker=".", markersize=4, markeredgecolor="#6B7280"))
ax.set_yticks([1, 2, 3], ["city", "north", "mountain"]); ax.set_xlabel("delivery time (days)")
ax.set_title("Mountain deliveries are slower and more spread out", fontsize=10)
```

The box covers the middle half (Q1 to Q3), the red line is the median, and the dots beyond the whiskers are outliers by Tukey's rule (lesson 3).

?check | What does the box in a box plot cover? | The whole range from minimum to maximum | The middle half of the data, from Q1 to Q3 | The mean plus and minus one standard deviation | Only the outliers | 1 | The box runs from the first to the third quartile, so it holds the middle 50% of values; the line inside is the median.

---
**Pie charts** show parts of a whole, but people are poor at comparing angles. With more than three slices, or slices of similar size, a bar chart of shares is easier to read. If you use a pie, keep it to two or three parts.

```figure Five similar shares: which slice is biggest?
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.7))
lab = ["ads", "search", "friend", "store", "email"]; sh = [0.23, 0.21, 0.20, 0.19, 0.17]
axs[0].pie(sh, labels=lab, colors=["#2F5BD3", "#5B7FE0", "#8FA8EA", "#BFCDF3", "#E2E8F9"], textprops=dict(fontsize=8))
o = np.argsort(sh); axs[1].barh([lab[i] for i in o], [sh[i] for i in o], color="#2F5BD3")
axs[1].xaxis.set_major_formatter(lambda x, p: f"{x:.0%}"); axs[1].tick_params(labelsize=8)
fig.tight_layout()
```

?check | You must show the share of revenue from 7 product lines of similar size. Which chart? | A pie chart with 7 slices | A sorted bar chart of shares | A 3D pie chart, for emphasis | A line chart of the shares | 1 | With many similar parts, angles are hard to compare. Sorted bars make the ranking and the sizes clear.

---
drill | choose

=== honest | Honest axes and fair windows
A chart can lie with correct numbers. The most common ways, and the fix for each:

| Trick | Effect | Fix |
|---|---|---|
| bar axis not starting at zero | small differences look huge | bars always start at 0 |
| cherry-picked time window | a fall looks like a rise, or a blip like a trend | show enough history; say why the window was chosen |
| two y axes | any two lines can be made to "match" | index both to 100, or use two panels |
| stretched or squashed aspect | a trend looks steep or flat | keep a sensible aspect; let the data, not the shape, speak |
| uneven intervals | gaps in time look like smooth change | use a real time axis; mark missing periods |
| areas or 3D for size | a 2× number looks 4× as big | use length (bars), not area or volume |

!def Truncated axis | An axis that does not start at zero. For bar charts it is misleading, because readers compare bar lengths. For line charts it is often fine, because readers compare positions and slopes, not lengths.

**Bars start at zero; lines need not.** A line chart of body temperature between 36 and 40 °C is perfectly honest: starting at 0 °C would flatten every fever into a straight line. A bar is a length, so a bar chart must start at 0.

```python
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots()
ax.bar(["2025", "2026"], [4.2, 3.9])
print("default y axis starts at:", ax.get_ylim()[0])
ax.set_ylim(3.8, 4.4)
print("after set_ylim:", ax.get_ylim(), "<- misleading for bars")
```

matplotlib starts bar axes at 0 by default. Truncation is something someone chose to do; when you see it, ask why.

?check | When is it fine for an axis not to start at zero? | For bar charts of small changes | For a line chart where positions and slopes matter | Never: every chart of any kind must start at zero, or readers are misled | Only when the numbers are percentages | 1 | Lines are read by position and slope, so a narrow range is honest and often necessary. Bars are read by length and must start at 0.

---
The **time window** is a choice, and choosing it decides the story. A share price, a crime rate or a hospital's waiting list can look like it is rising or falling depending on where the chart starts.

```figure The same series, two windows
rng = np.random.default_rng(11)
t = np.arange(60); y = 50 - 0.25 * t + 4 * np.sin(t / 4) + rng.normal(0, 1.2, 60)
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.6))
axs[0].plot(t[44:53], y[44:53], color="#B42318", marker="o", ms=3); axs[0].set_title("last 9 months: rising?", fontsize=9)
axs[1].plot(t, y, color="#2F5BD3"); axs[1].axvspan(44, 52, color="#B42318", alpha=.12); axs[1].set_title("5 years: falling, with a seasonal wave", fontsize=9)
for a in axs: a.set_xlabel("month", fontsize=8); a.tick_params(labelsize=7)
fig.tight_layout()
```

Show enough history to include at least one full cycle of any season, and say why the window starts where it does ("since the new policy in March 2025").

?check | A chart of the last 8 weeks shows waiting times rising, but each winter they rise and then fall. What should the chart show? | Only the last 8 weeks, since they are the newest | Several years, so the seasonal pattern is visible | Only the weeks where waiting times fell | The average of all the weeks as one single bar, so the trend is hidden | 1 | A window shorter than the seasonal cycle can turn a normal winter rise into a false alarm. Show enough history to see the pattern.

---
**Two y axes** let you put any two series on one chart and make them look related, because you can stretch each axis until the lines overlap. The honest alternative is to **index** both series to 100 at the same start, so the chart shows their percentage changes on one scale.

```python
import pandas as pd
d = pd.DataFrame({"month": ["Jan", "Feb", "Mar", "Apr", "May"],
                  "ad_spend": [20000, 24000, 30000, 31000, 38000],
                  "signups": [410, 430, 445, 450, 470]})
idx = d[["ad_spend", "signups"]] / d[["ad_spend", "signups"]].iloc[0] * 100
d[["spend_idx", "signups_idx"]] = idx.round(1)
print(d)
```

Ad spend rose 90% while signups rose about 15%. On a chart with two y axes the two lines could be made to rise together; indexed to 100, the gap is obvious.

!def Index to 100 | Dividing every value of a series by its first value and multiplying by 100, so all series start at 100 and the chart shows relative change on one shared scale.

```anim Indexing two series to 100
import pandas as pd
d = pd.DataFrame({"ad_spend": [20000, 24000, 30000, 38000], "signups": [410, 430, 445, 470]}, index=["Jan", "Feb", "Mar", "Apr"])
i = (d / d.iloc[0] * 100).round(1)
F("Two series on very different scales: money and people.", T("d"), P("d", d))
F("Take the first row as the base: 20,000 and 410.", T("base = d.iloc[0]"), P("d", d, hl=[(0, 0), (0, 1)]))
F("Divide every value by its base and multiply by 100. April spend: 38,000 / 20,000 × 100 = 190.", T("d / d.iloc[0] * 100"), P("indexed", i, mark=[(3, 0)]))
F("Both start at 100. Spend is up 90%, signups about 15%: now one axis compares them fairly.", T("one shared scale"), P("indexed", i, mark=[(3, 0), (3, 1)]))
```

?check | A dashboard shows revenue and staff numbers on two y axes, and the lines move together. What is the honest check? | Trust it, since both lines come from real data | Index both to 100 and plot them on one axis | Swap the two axes from left to right | Add a third y axis for profit | 1 | Two axes can be stretched to make any lines match. Indexed to the same start, the real relative changes are visible.

---
**Area and volume exaggerate.** If a circle's radius is doubled to show a doubled number, its area quadruples, and readers see four times as much. Use length (bars) to show size, or scale areas to the value (not the radius) if you must use bubbles.

```python
import math
value_a, value_b = 100, 200
wrong_radius = 1, 2
right_radius = 1, math.sqrt(value_b / value_a)
area = lambda r: math.pi * r ** 2
print("radius doubled -> area ratio:", round(area(wrong_radius[1]) / area(wrong_radius[0]), 2))
print("radius x sqrt(2) -> area ratio:", round(area(right_radius[1]) / area(right_radius[0]), 2))
```

?check | A bubble chart doubles each bubble's diameter to show a doubled value. How much bigger does the bubble look? | Twice as big | About four times as big | The same size | Eight times as big, because the bubble is a sphere with three dimensions | 1 | Area grows with the square of the diameter: doubling the diameter makes the area four times larger.

---
drill | honest

=== perception | How people read charts
People read some visual encodings much more accurately than others. Research by Cleveland and McGill (1984), repeated many times since, gives roughly this ranking, from most to least accurate:

| Rank | Encoding | Example |
|---|---|---|
| 1 | position on a shared scale | dots or bar ends along one axis |
| 2 | length | bars |
| 3 | angle, slope | pie slices, line slopes |
| 4 | area | bubbles, treemaps |
| 5 | colour shade, saturation | heatmaps, choropleth maps |

Put the comparison that matters most into the most accurate encoding. If the question is "is ward A higher than ward B?", show it as position or length on one axis, not as two colours on a map.

!def Visual encoding | The way a number is turned into something visible: a position, a length, an angle, an area or a colour. Position and length are read most accurately; area and colour least.

?check | You need readers to compare 6 values precisely. Which encoding is best? | Shades of one colour in a heatmap, from very light to very dark | Positions along a shared axis, such as dots or bars | Areas of circles in a bubble chart | Angles of slices in a pie chart | 1 | Position on a common scale is read most accurately, followed by length. Colour and area are much harder to compare precisely.

---
**Colour should mean something.** Use one neutral colour for everything, and one strong colour for the thing you want people to notice. A rainbow of colours for categories that have no order makes readers look for a meaning that is not there.

```figure Grey for context, one colour for the point
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.6))
d = ["north", "south", "east", "west", "central", "mountain"]; v = [12, 14, 11, 13, 15, 31]
axs[0].bar(d, v, color=["#E4572E", "#F3A712", "#29335C", "#669BBC", "#A8C686", "#7B2D26"]); axs[0].set_title("every bar a colour", fontsize=9)
axs[1].bar(d, v, color=["#B0B7C3"] * 5 + ["#B42318"]); axs[1].set_title("one colour: mountain is the story", fontsize=9)
for a in axs: a.tick_params(labelsize=7, axis="x", rotation=30)
fig.tight_layout()
```

Use **sequential** colours (light to dark of one hue) for ordered values like rates, **diverging** colours (two hues meeting at a neutral middle) for values above and below a reference, and **qualitative** colours only for a few unordered categories. About 1 in 12 men has red-green colour blindness, so never rely on red versus green alone: add labels, shapes or position.

?check | A map shows how much each region is above or below the national average. Which colour scheme fits? | A rainbow of many hues | A diverging scheme with neutral at the average | A random qualitative palette, with a different hue for every single region | One colour for every region | 1 | Values on both sides of a reference point need a diverging scheme: two hues growing darker away from a neutral middle.

---
**Small multiples** beat busy charts. Ten lines on one chart become a tangle; ten small charts with the same axes, one per group, let the eye compare shapes quickly. Keep the axes identical across panels, or the comparison is false.

```figure Small multiples: one panel per region, shared axes
rng = np.random.default_rng(5)
regs = ["city", "north", "south", "mountain"]
fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.2), sharey=True)
for a, r, k in zip(axs, regs, [0.0, 0.2, -0.1, 1.2]):
    t = np.arange(12); a.plot(t, 2.4 + k * t / 6 + rng.normal(0, .12, 12), color="#2F5BD3")
    a.set_title(r, fontsize=9); a.set_xticks([]); a.tick_params(labelsize=7)
axs[0].set_ylabel("avg days", fontsize=8)
fig.tight_layout()
```

?check | Why must small multiples share the same axes? | So the panels fit on one page | So the shapes and levels can be compared fairly | So matplotlib draws them faster | So that each panel can show its own different range of values for its group | 1 | If each panel has its own scale, a small change can look as big as a large one. Shared axes make the comparison honest.

---
Finally, **remove what does not carry data**: heavy grid lines, borders, 3D effects, shadows, background images, legends that repeat what the labels already say. Edward Tufte called the useful part of a chart its *data ink*. More data ink and less decoration means the pattern stands out.

```python
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots()
ax.bar(["A1", "B2", "C3"], [14, 21, 9], color="#2F5BD3")
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
ax.tick_params(length=0)
print("visible spines:", [s for s, sp in ax.spines.items() if sp.get_visible()])
```

?check | Which change usually makes a chart clearer? | Adding a 3D effect to the bars | Removing heavy borders and grid lines | Adding a background picture | Giving every bar a soft shadow so the bars stand out from the white background | 1 | Elements that carry no data compete with the data for attention. Removing them lets the pattern stand out.

---
drill | perception

=== annotate | Titles that say what it means
The single most useful habit in data visualisation: **write the finding as the title**. "Delivery times by region" describes the chart; "Mountain deliveries take four times as long" tells the reader what to see. Most people read the title and glance at the shape, and that should be enough.

| Descriptive title | Finding as title |
|---|---|
| No-show rate by booking channel | Phone bookings miss twice as often as online ones |
| Monthly cancellations, 2025 to 2026 | Cancellations fell after the new onboarding in March |
| HbA1c by programme | Programme patients' HbA1c fell 0.3 points more |

!def Action title | A chart title written as a sentence that states the finding, such as "Phone bookings miss twice as often". It tells the reader what the chart shows, so the chart works without the analyst there to explain it.

```python
import pandas as pd
r = pd.Series({"online": 0.08, "walk-in": 0.11, "phone": 0.17})
top, bottom = r.idxmax(), r.idxmin()
ratio = r.max() / r.min()
title = f"{top.capitalize()} bookings miss {ratio:.1f}x as often as {bottom} ones"
print(title)
```

The title above is computed from the data, so it stays true when the numbers change. Dashboards that refresh every day should build their titles the same way.

?check | Which is the better chart title for a presentation? | Readmissions by ward, Q1 2026 | Ward B's readmissions doubled in Q1 2026 | Chart 3: readmission data | A look at readmissions across all wards of the hospital, by month | 1 | A title that states the finding tells the reader what to notice, so the chart works even when nobody is there to explain it.

---
**Label directly.** A legend makes readers look back and forth between colours and names. Put the label next to the line or bar it belongs to, and add the key number where the eye already is.

```figure Direct labels instead of a legend
fig, ax = plt.subplots(figsize=(6.4, 2.8))
m = np.arange(1, 13)
for name, y, c in [("phone", 0.17 - 0.002 * m, "#B42318"), ("walk-in", 0.11 + 0 * m, "#9AA3AF"), ("online", 0.09 - 0.001 * m, "#9AA3AF")]:
    ax.plot(m, y, color=c, lw=2)
    ax.text(12.3, y[-1], f"{name} {y[-1]:.0%}", va="center", fontsize=9, color=c)
ax.set_xlim(1, 14.2); ax.set_xticks([1, 4, 7, 10, 12], ["Jan", "Apr", "Jul", "Oct", "Dec"])
ax.yaxis.set_major_formatter(lambda x, p: f"{x:.0%}"); ax.set_title("Phone bookings still miss most often", fontsize=10)
```

?check | Why label lines directly instead of using a legend? | Legends cannot be made in matplotlib | Readers do not have to match colours to names | Direct labels make the chart load faster | It removes the need for a title, because every line already has its own name | 1 | A legend forces the reader to look back and forth. A label at the end of each line is read in one glance.

---
**Annotate the event.** If something happened (a price change, a new policy, a system outage), mark it on the chart with a line and a few words. Readers should not have to know the history to understand the shape.

```python
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
months = list(range(1, 13))
cancel = [12, 12.4, 11.9, 9.6, 9.1, 9.3, 8.9, 9.0, 8.7, 8.8, 8.6, 8.5]
fig, ax = plt.subplots()
ax.plot(months, cancel)
ax.axvline(3.5, color="grey", ls="--")
ax.annotate("new onboarding", xy=(3.5, 11.5), xytext=(5, 11.8), arrowprops=dict(arrowstyle="->"))
ax.set_title("Cancellations fell after the new onboarding in April")
print(len(ax.lines), "lines,", len(ax.texts), "annotation")
```

?check | Cancellations dropped in April when a new onboarding launched. How should the chart show this? | Leave it to the reader to know the date | Mark April with a line and a short label | Use a completely different chart type for April, so it stands out from the rest | Remove the months before April | 1 | An annotation explains the shape where the reader sees it, without needing extra knowledge.

---
drill | annotate

=== uncertainty | Showing how sure we are
A bar for a group of 5 people and a bar for a group of 5,000 look equally solid. Charts hide uncertainty unless you show it. Three simple ways:

| Method | Shows | Use when |
|---|---|---|
| show n | how many rows are behind each value | always, in labels or a note |
| error bars or bands | a range the true value probably lies in | comparing means or rates |
| show the raw data | every point, not only the summary | small samples |

!def Error bar | A line through a bar or point showing a range around the estimate, such as a 95% confidence interval. Overlapping intervals are a warning that the difference may be due to chance.

```python
import math
groups = {"online": (40, 500), "phone": (17, 100), "walk-in": (2, 10)}
for g, (no_show, n) in groups.items():
    p = no_show / n
    se = math.sqrt(p * (1 - p) / n)
    print(f"{g:8} n={n:4}  rate {p:.0%}  roughly ±{1.96 * se:.0%}")
```

Walk-in's 20% comes from only 10 appointments, so its range is ±25 points: it could be anything from 0% to 45%. Lesson 6 explains where the 1.96 and the formula come from; for now, notice how fast the range shrinks as n grows.

```figure The same rates, with their uncertainty
fig, ax = plt.subplots(figsize=(6.4, 2.6))
g = ["online", "phone", "walk-in"]; n = np.array([500, 100, 10]); p = np.array([40, 17, 2]) / n
e = 1.96 * np.sqrt(p * (1 - p) / n)
ax.errorbar(p, g, xerr=e, fmt="o", color="#2F5BD3", capsize=4)
for pi, gi, ni in zip(p, g, n): ax.annotate(f"n={ni}", (pi, gi), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8, color="#6B7280")
ax.xaxis.set_major_formatter(lambda x, pp: f"{x:.0%}"); ax.set_xlim(-0.05, 0.5)
ax.set_title("Walk-in looks worst, but rests on only 10 visits", fontsize=10)
```

?check | Two bars differ, but their error bars overlap a lot. What should you conclude? | The difference is definitely real | The difference may well be chance | The error bars must be wrong | The bigger bar is always the real one | 1 | Large overlap means the data is consistent with no real difference. A test (lesson 7) can check it properly.

---
**Show the data, not only the mean.** For small groups, plot every point next to the summary. A mean of 7.5 from five patients can hide two very different stories.

```python
a = [7.4, 7.5, 7.6, 7.5, 7.5]
b = [5.0, 5.1, 10.0, 9.9, 7.5]
mean = lambda xs: sum(xs) / len(xs)
print("A mean:", mean(a), " spread:", round(max(a) - min(a), 1))
print("B mean:", mean(b), " spread:", round(max(b) - min(b), 1))
```

Both groups have a mean of 7.5. In A everyone is similar; in B there are two groups of patients doing very differently. A bar of the mean shows the two groups as identical; a strip of dots shows the truth.

?check | Two groups of 6 patients have the same mean. How do you show they are different? | Draw two bars of the mean | Plot every patient's value as a dot | Use a pie chart of the two means | Round both means to whole numbers so that the small difference becomes visible | 1 | With few points, showing every value reveals spread and clusters that a single mean hides.

---
**Forecasts need ranges.** A forecast line on its own suggests certainty. Draw a shaded band for the likely range, getting wider the further ahead it goes, so readers see how much the future could differ.

```figure A forecast with its widening range
rng = np.random.default_rng(1)
t = np.arange(24); y = 100 + 1.5 * t + rng.normal(0, 3, 24)
f = np.arange(23, 36); fy = 100 + 1.5 * f; w = 4 + 1.4 * (f - 23)
fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.plot(t, y, color="#2F5BD3", label="actual"); ax.plot(f, fy, color="#2F5BD3", ls="--")
ax.fill_between(f, fy - w, fy + w, color="#2F5BD3", alpha=.15)
ax.text(30, fy[-3] + w[-3] + 2, "likely range", fontsize=8, color="#2F5BD3")
ax.set_title("Orders will probably reach 130 to 175 a day by next December", fontsize=10); ax.set_xlabel("month", fontsize=8)
```

?check | Why does a forecast's range get wider further into the future? | Charts look better with a widening band | Uncertainty grows the further ahead you predict | The data gets noisier over time | Forecasts are always wrong far ahead, so the band is there to hide the mistakes | 1 | Small errors in the trend add up over time, so the further ahead the forecast, the wider the range of likely values.

---
drill | uncertainty

=== mistakes | Mistakes to watch for
- **Bar charts that do not start at zero.** Readers compare lengths; start bars at 0.
- **Lines between categories.** Lines imply an order; use bars or dots for categories.
- **Unsorted bars.** Sort by value unless the categories have a natural order.
- **Pies with many slices.** Use sorted bars of shares instead.
- **Two y axes.** Index series to 100 or use two panels.
- **A cherry-picked window.** Show enough history to see seasons and trends.
- **Colour without meaning.** Grey for context, one colour for the story; never red versus green alone.
- **Descriptive titles.** Write the finding as the title.
- **Hiding uncertainty.** Show n, error bars or the raw points.

=== summary | Summary
| Idea | Remember |
|---|---|
| choosing | compare: sorted bars; time: line; distribution: histogram or box plot; relationship: scatter |
| honest axes | bars start at 0; lines need not |
| time window | long enough to show seasons; say why it starts there |
| two y axes | index both series to 100 instead |
| area | doubling a diameter quadruples the area; use length |
| perception | position > length > angle > area > colour |
| colour | sequential, diverging or qualitative; one highlight colour |
| small multiples | one panel per group, identical axes |
| action title | the finding as a sentence |
| uncertainty | show n, error bars, raw points and forecast ranges |

**Interview questions.** *When is it acceptable to truncate an axis?* For line charts and scatter plots, where position and slope carry the meaning; never for bar charts, where length is the meaning. *What is wrong with dual-axis charts?* Each axis can be stretched to make any two lines look related; index to a common base or use two panels. *How would you show that a group's average rests on very little data?* Show n, add an error bar, or plot the individual points.

=== exam | Data visualisation exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: prepare an honest chart
A hospital wants a chart of readmission rates by department for its board. Write the functions that prepare the data honestly, before anything is drawn.

1. `rates(rows)`: rows are dictionaries such as `{"dept": "cardio", "readmitted": 12, "patients": 150}`. Return a list of `(dept, rate)` tuples sorted from highest rate to lowest, with rates rounded to 3.
2. `top_with_other(pairs, k)`: from a list of `(name, value)` pairs, keep the `k` largest and add one pair `("other", total of the rest)`, rounded to 3. If there are `k` or fewer pairs, return them sorted largest first with no "other".
3. `index_100(xs)`: a list with every value divided by the first value and multiplied by 100, rounded to 1.
4. `ci_half_width(k, n)`: the rough 95% range for a rate of `k` out of `n`: `1.96 × sqrt(p × (1 − p) / n)` with `p = k / n`, rounded to 3.
5. `action_title(pairs)`: from `(dept, rate)` pairs, the title `"<Highest> has the highest readmission rate: <rate as a whole percent>"`, for example `"Cardio has the highest readmission rate: 8%"`. Capitalise the first letter of the department.

project | viz
