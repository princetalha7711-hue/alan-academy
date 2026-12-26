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
drill | layout

=== mistakes | Mistakes to watch for
- **No labels or units.** Every axis says what it measures; every chart has a title.
- **A line chart for categories.** Lines suggest an order; use bars for wards, products or countries.
- **Bars that do not start at zero.** It exaggerates differences.
- **Too many colours.** Use one colour, and add a second only to highlight something.
- **Pie charts with many slices.** Hard to compare; a sorted bar chart is almost always clearer.
- **Reading cause into a scatter plot.** It shows that two things move together, not why.
- **Charts drawn on top of each other.** Start a new figure with `plt.figure()`, or use `subplots`.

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
