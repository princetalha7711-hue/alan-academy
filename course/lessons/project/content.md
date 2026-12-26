=== why | The final project: a real analysis from start to finish
This lesson puts the whole course together in the way data work is really done. A clinic network asks you a question: **which clinics keep patients waiting too long, and when?** You get their raw visit log, messy as real data always is, and you deliver an answer they can act on.

Every analysis follows the same five steps. Each section of this lesson is one of them, with practice tasks on fresh data each time:

1. **Ask**: turn a vague worry into questions with clear answers.
2. **Load**: read the data and check what you actually have.
3. **Clean**: fix types, gaps, duplicates and typing errors.
4. **Analyse**: group, compare and find the pattern.
5. **Report**: a chart and a few sentences a manager can read in a minute.

```python
import pandas as pd
import io
raw = """clinic,date,hour,wait_min,seen
North,2026-11-02,9,12,yes
north ,2026-11-02,10,35,yes
South,2026-11-02,9,,no
East,2026-11-03,14,48,yes
South,2026-11-03,11,95,yes
"""
df = pd.read_csv(io.StringIO(raw))
print(df)
print(df.dtypes)
```

Look closely: `north ` has a different spelling and a space, and one wait is missing. Those are exactly the problems you will fix.

?check | What is the first step of an analysis? | Draw a chart of everything | Write clear questions | Train a machine-learning model | Delete all the bad-looking rows | 1 | Without a clear question you cannot tell which data matters or when you are done.

=== load | Ask and load
"Patients wait too long" is a worry, not a question. Make it measurable: *What is the average wait per clinic? What share of visits wait more than 60 minutes? Which hours are worst?* Each has a number as its answer.

Then load the data and **look before you trust it**: size, columns, types, gaps, and a few rows.

```python
import pandas as pd
import numpy as np
rng = np.random.default_rng(3)
n = 300
df = pd.DataFrame({
    "clinic": rng.choice(["North", "South", "East", "north", " South"], n, p=[.3, .3, .25, .1, .05]),
    "hour": rng.integers(8, 18, n),
    "wait_min": np.round(rng.gamma(2, 15, n)),
})
df.loc[rng.choice(n, 12, replace=False), "wait_min"] = np.nan
print(df.shape)
print(df.isna().sum())
print(df["clinic"].value_counts())
print(df["wait_min"].describe().round(1))
```

!def Data check | The first look at a new dataset: its shape, column types, missing values per column, value counts of category columns, and the range of number columns. It tells you what needs cleaning before any analysis.

---
The value counts show the problem straight away: `north` and ` South` are the same clinics typed differently. If you grouped now, you would get five clinics instead of three, and wrong averages.

?check | `value_counts()` shows "South" 90 and " South" 15. What does that tell you? | There are two different South clinics | One clinic, typed two ways | South certainly has 105 patients | Nothing useful about the data | 1 | A stray space makes a different value. It must be cleaned before grouping.

---
**From a vague worry to questions with answers.** "Waits are too long" cannot be answered. "Which clinics have a median wait above 30 minutes?" and "Which hours of the day have the longest waits?" can. Good analysis questions share three features:

| A good question | Weak version | Better version |
|---|---|---|
| names a **measure** | "are waits bad?" | "what is the median wait?" |
| names a **comparison** | "look at the clinics" | "which clinic's median is highest?" |
| names a **threshold or decision** | "is it a problem?" | "which clinics have more than 20% of waits over 60 minutes?" |

Write the questions down **before** you look at the data, and agree them with whoever asked. Then you know which columns matter, and when you are finished.

---
**Know what each column means.** A **data dictionary** records, for each column, what it means, its type and unit, and which values are allowed. You write it from the data's documentation (or by asking), then check the data against it. Many errors are found here, before any analysis:

```python
import pandas as pd
import io
raw = """clinic,date,hour,wait_min,seen
North,2026-11-02,9,12,yes
north ,2026-11-02,10,35,yes
South,2026-11-02,9,,no
East,2026-11-03,25,48,yes
South,2026-11-03,11,-5,yes
"""
df = pd.read_csv(io.StringIO(raw))
dictionary = {
    "clinic": "clinic name: North, South or East",
    "date": "visit date, YYYY-MM-DD",
    "hour": "hour of arrival, 0 to 23",
    "wait_min": "minutes from arrival to being seen, 0 or more; blank if not seen",
    "seen": "yes / no",
}
for col, meaning in dictionary.items():
    print(f"{col:<9} {str(df[col].dtype):<8} {meaning}")
print("hours outside 0-23:", df.loc[~df["hour"].between(0, 23), "hour"].tolist())
print("negative waits:", df.loc[df["wait_min"] < 0, "wait_min"].tolist())
print("clinic spellings:", sorted(df["clinic"].unique()))
```

```anim The first look at a new dataset, in order
F("Step 1: size. How many rows and columns arrived, and is that what was expected?", T("df.shape"), P("check", ["shape", "dtypes", "gaps", "categories", "ranges"], hl=[(0, 0)]))
F("Step 2: types. Are numbers numbers and dates dates? A text 'wait' column means something unreadable is in it.", T("df.dtypes"), P("check", ["shape", "dtypes", "gaps", "categories", "ranges"], hl=[(0, 1)], ghost=[(0, 0)]))
F("Step 3: gaps per column, and step 4: the spellings of every category. 'North' and 'north ' are the same clinic.", T("df.isna().sum()\ndf['clinic'].value_counts()"), P("check", ["shape", "dtypes", "gaps", "categories", "ranges"], hl=[(0, 2), (0, 3)], ghost=[(0, 0), (0, 1)]))
F("Step 5: ranges. Compare min and max with the data dictionary: an hour of 25 or a wait of −5 cannot be real.", T("df.describe()"), P("check", ["shape", "dtypes", "gaps", "categories", "ranges"], mark=[(0, 4)], ghost=[(0, 0), (0, 1), (0, 2), (0, 3)]))
```

?check | Which is the best analysis question for a clinic manager? | Are our waiting times bad compared with others? | Which clinics have a median wait over 30 minutes? | What does the waiting-time data look like overall? | Can we use machine learning on the waiting times? | 1 | It names a measure (the median wait), a comparison (by clinic) and a threshold (30 minutes), so it has a clear answer.

---
drill | load

=== clean | Clean
Cleaning is where most of the time in real projects goes. Fix one problem at a time, and check after each fix:

```python
import pandas as pd
import numpy as np
df = pd.DataFrame({"clinic": ["North", "north ", " South", "South", "East", "East", "East"],
                   "wait_min": [12, 35, np.nan, 95, 48, 48, -5],
                   "visit_id": [1, 2, 3, 4, 5, 5, 6]})
df["clinic"] = df["clinic"].str.strip().str.title()     # one spelling per clinic
df = df.drop_duplicates(subset="visit_id")              # the same visit logged twice
df = df[df["wait_min"].isna() | (df["wait_min"] >= 0)]  # a negative wait is impossible
print(df)
print(df["clinic"].value_counts().to_dict())
```

!def Cleaning rule | A written decision about one data problem: what it is, how you fix it, and how many rows it affected. Writing the rules down makes the analysis repeatable and honest.

---
Missing waits need a decision. Patients who left before being seen have no wait time; filling them with the average would hide the very problem the clinic asked about. Here the honest choice is to **keep them out of the averages and count them separately**:

```python
import pandas as pd
import numpy as np
df = pd.DataFrame({"clinic": ["North", "North", "South", "South", "East"], "wait_min": [12, 35, np.nan, 95, 48]})
left = df["wait_min"].isna().sum()
print("left before being seen:", left)
print(df["wait_min"].mean())         # pandas skips the gap
```

?check | Waits are missing because those patients left before being seen. What should you do? | Fill each one with the average wait | Count them; skip them in averages | Fill every one of them with 0 | Delete the whole wait column | 1 | Their wait is unknown, not average and not zero; leaving is itself an important finding.

---
**A cleaning log.** Every change to the data is a decision someone may question later ("why are there fewer rows than in the file?"). Keep a **log**: for each rule, what it fixes and how many rows it affected. It makes the analysis honest and repeatable:

```python
import pandas as pd
import io
import numpy as np
raw = """clinic,date,hour,wait_min,seen
North,2026-11-02,9,12,yes
north ,2026-11-02,10,35,yes
North,2026-11-02,10,35,yes
South,2026-11-02,9,,no
East,2026-11-03,25,48,yes
South,2026-11-03,11,-5,yes
East,2026-11-03,14,abc,yes
"""
df = pd.read_csv(io.StringIO(raw))
log = []
def step(name, before, after):
    log.append((name, before - after if before != after else 0))
n = len(df); df["clinic"] = df["clinic"].str.strip().str.title(); log.append(("tidy clinic names", int((pd.read_csv(io.StringIO(raw))["clinic"] != df["clinic"]).sum())))
n = len(df); df = df.drop_duplicates(); step("drop exact duplicates", n, len(df))
df["wait_min"] = pd.to_numeric(df["wait_min"], errors="coerce")
bad = (df["wait_min"] < 0) | ~df["hour"].between(0, 23)
log.append(("impossible hour or wait -> removed", int(bad.sum()))); df = df[~bad]
log.append(("wait missing (not seen or unreadable)", int(df["wait_min"].isna().sum())))
for rule, rows in log:
    print(f"{rule:<40} {rows} rows")
print(len(df), "rows left")
```

---
**Decide, do not just delete.** For each problem there are usually several reasonable choices, and they change the answer. State the choice and the reason:

| Problem | Options | A reasonable choice here |
|---|---|---|
| wait missing because the patient left unseen | drop; fill with median; keep as a separate count | keep the row, count "left unseen" separately: it is a finding in itself |
| unreadable wait ("abc") | drop; fill | treat as missing and log it |
| negative wait | fix the sign; drop | drop: we cannot know the real value |
| duplicate rows | keep; drop | drop exact duplicates only |
| a wait of 600 minutes | drop; cap; keep | keep and flag: long waits are what the study is about |

The last row matters most: in a study of **long** waits, deleting long waits as "outliers" would delete the answer. Only remove values that are impossible, not values that are inconvenient.

?check | A study is about long waits. Several waits are over 5 hours but possible. What should cleaning do with them? | Delete them as outliers before the analysis | Keep, flag and report them | Replace them with the median wait of the clinic | Cap them at 60 minutes so they fit | 1 | Possible extreme values are exactly what the study is looking for. Removing or capping them would hide the problem.

---
drill | clean

=== analyse | Analyse
Now answer each question with a few lines of pandas. Group by clinic for averages and shares; group by hour to find the worst times:

```python
import pandas as pd
import numpy as np
rng = np.random.default_rng(5)
n = 400
df = pd.DataFrame({"clinic": rng.choice(["North", "South", "East"], n), "hour": rng.integers(8, 18, n)})
df["wait_min"] = np.round(rng.gamma(2, 12, n) + np.where(df["clinic"] == "South", 20, 0) + np.where(df["hour"] >= 15, 15, 0))
summary = df.groupby("clinic").agg(visits=("wait_min", "size"), avg_wait=("wait_min", "mean"),
                                   over_60=("wait_min", lambda w: (w > 60).mean()))
print(summary.round(2).sort_values("avg_wait", ascending=False))
print(df.groupby("hour")["wait_min"].mean().round(1).idxmax(), "is the worst hour")
```

!def Share | The fraction of rows that meet a condition, worked out as the mean of a True/False column: `(w > 60).mean()`. Shares compare fairly between groups of different sizes, where counts do not.

---
Averages can hide a lot. Check the **median** and a high **percentile** too: a clinic with mostly short waits and a few very long ones has a high average but a normal median.

```python
import pandas as pd
w = pd.Series([10, 12, 15, 11, 14, 180])
print(round(w.mean(), 1), w.median(), w.quantile(0.9))
```

?check | Clinic A had 30 of 100 visits over 60 minutes; Clinic B had 45 of 300. Which has the bigger share of long waits? | B, because 45 is more than 30 | A: 30% against 15% | They are the same | It cannot be told | 1 | Compare shares, not counts: 30/100 is 0.30 and 45/300 is 0.15.

---
**Medians, shares and the right comparison.** Waiting times are skewed: most are short, a few are very long. The **median** describes a typical wait; the **share of waits over a limit** describes how often patients wait too long; the **90th percentile** describes the long tail. Reporting all three gives a full picture:

```python
import pandas as pd
import numpy as np
rng = np.random.default_rng(10)
n = 600
df = pd.DataFrame({"clinic": rng.choice(["North", "South", "East"], n, p=[0.4, 0.35, 0.25]),
                   "hour": rng.integers(8, 18, n)})
base = df["clinic"].map({"North": 14, "South": 22, "East": 30})
peak = np.where(df["hour"].between(10, 12), 1.6, 1.0)
df["wait_min"] = np.round(rng.gamma(2, base * peak / 2)).astype(int)
summary = df.groupby("clinic")["wait_min"].agg(
    visits="size", median="median", p90=lambda s: s.quantile(0.9), over_60=lambda s: (s > 60).mean())
print(summary.round(2).sort_values("median", ascending=False))
```

```figure Mean versus median for skewed waiting times
rng = np.random.default_rng(10); x = rng.gamma(2, 11, 600)
fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.hist(x, bins=40, color="#C9CDD3", edgecolor="white")
ax.axvline(np.median(x), color="#2F5BD3", lw=2, label=f"median {np.median(x):.0f} min")
ax.axvline(x.mean(), color="#B42318", lw=2, ls="--", label=f"mean {x.mean():.0f} min")
ax.axvline(np.percentile(x, 90), color="#16171B", lw=1.5, ls=":", label=f"90th percentile {np.percentile(x, 90):.0f} min")
ax.legend(frameon=False); ax.set_xlabel("wait (minutes)"); ax.set_ylabel("visits"); ax.set_title("A few long waits pull the mean above the median")
```

---
**Look for when, not only where.** A clinic may be fine most of the day and overwhelmed at one time. A pivot table of clinic × hour finds it at once, and dividing by the clinic's own median shows *relative* peaks:

```python
import pandas as pd
import numpy as np
rng = np.random.default_rng(10)
n = 600
df = pd.DataFrame({"clinic": rng.choice(["North", "South", "East"], n), "hour": rng.integers(8, 18, n)})
base = df["clinic"].map({"North": 14, "South": 22, "East": 30})
df["wait_min"] = np.round(rng.gamma(2, base * np.where(df["hour"].between(10, 12), 1.6, 1.0) / 2))
grid = df.pivot_table(index="clinic", columns="hour", values="wait_min", aggfunc="median")
print(grid.round(0))
worst = grid.stack().idxmax()
print("worst clinic and hour:", worst, grid.stack().max())
```

**Check that a difference is real.** With few visits, a clinic's median can be high by chance. Show the number of visits next to every figure, and for important comparisons use the bootstrap from NumPy lesson 6 to see how much a median could vary.

?check | Waiting times are strongly right-skewed. Which pair of figures best describes them? | The mean and the longest single wait | The median and the share over 60 minutes | The shortest and the longest single waits | The mean and the total minutes waited by all | 1 | The median gives a typical wait that one long wait does not distort, and the share over a limit shows how often patients wait too long.

---
drill | analyse

=== report | Report
The last step is the one people see. A good report answers the question in its first sentence, shows **one** clear chart, and gives the numbers behind it:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
rng = np.random.default_rng(5)
n = 400
df = pd.DataFrame({"clinic": rng.choice(["North", "South", "East"], n), "hour": rng.integers(8, 18, n)})
df["wait_min"] = np.round(rng.gamma(2, 12, n) + np.where(df["clinic"] == "South", 20, 0) + np.where(df["hour"] >= 15, 15, 0))
avg = df.groupby("clinic")["wait_min"].mean().sort_values()
plt.barh(avg.index, avg.values, color=["#9DB8B0", "#9DB8B0", "#C0392B"])
plt.xlabel("average wait (minutes)")
plt.title("South keeps patients waiting longest")
plt.show()
worst = avg.idxmax()
share = (df.loc[df["clinic"] == worst, "wait_min"] > 60).mean()
print(f"{worst} has the longest average wait, {avg.max():.0f} minutes; {share:.0%} of its visits wait over an hour.")
```

!def Headline | The one sentence that answers the question, with its key number. The chart's title says the same thing, so a reader who looks only at the chart still gets the answer.

---
Notice the chart choices: bars sorted, one colour for the clinic that matters, a title that states the finding rather than "Average wait by clinic". Finish with what you could **not** answer, such as patients who left without a recorded wait, so nobody over-reads the result.

?check | What should the title of the report chart say? | "Chart 1" | The finding: "South waits longest" | The name of the data file it came from | Only the date that the data was collected | 1 | A title that states the finding makes the chart answer the question on its own.

---
**The shape of a short report.** A manager reads the first two lines and looks at one chart. Put the answer there:

1. **Headline**: the answer with its key number. *"East clinic keeps patients waiting longest: a median of 28 minutes, and 1 visit in 5 waits over an hour."*
2. **Chart**: one chart whose title says the same thing.
3. **Detail**: two or three supporting findings (the 10–12 o'clock peak; how many left unseen).
4. **Caveats**: what the data cannot tell you (one month only; waits not recorded for walk-outs).
5. **Next step**: one recommendation tied to the finding (extra staff at East from 10 to 12).

```figure A report chart: the title is the headline, one bar highlighted, values labelled
fig, ax = plt.subplots(figsize=(6.4, 2.6))
c = ["North", "South", "East"]; v = [12, 19, 28]
bars = ax.barh(c, v, color=["#C9CDD3", "#C9CDD3", "#B42318"]); ax.bar_label(bars, fmt="%d min", padding=3)
ax.set_title("East keeps patients waiting longest", loc="left", fontweight="bold"); ax.set_xlabel("median wait (minutes)"); ax.set_xlim(0, 33)
```

---
**Write numbers people can use.** Round to what matters (a median of 28 minutes, not 27.83), give shares as percentages or "1 in 5", and always say what each number is a fraction **of**:

```python
visits, over_60, unseen = 612, 121, 37
share = over_60 / visits
print(f"{share:.0%} of visits ({over_60} of {visits}) waited over an hour, about 1 in {round(1 / share)}.")
print(f"{unseen} patients ({unseen / visits:.1%}) left without being seen.")
```

**Make it repeatable.** Put loading, cleaning, analysis and the chart into functions (lesson 9), so next month's data runs through the same steps with one call. A report that can be re-run is worth far more than one that was made by hand once.

```anim From question to report: the five steps
F("Ask: write questions with a measure, a comparison and a threshold.", T("Which clinics have a median wait above 30 minutes?"), P("step", ["ask", "load", "clean", "analyse", "report"], hl=[(0, 0)]))
F("Load and check: shape, types, gaps, categories and ranges, against the data dictionary.", T("df.shape, df.dtypes, df.isna().sum()"), P("step", ["ask", "load", "clean", "analyse", "report"], hl=[(0, 1)], ghost=[(0, 0)]))
F("Clean with a log: each rule and the number of rows it changed. Remove only impossible values.", T("log.append((rule, rows))"), P("step", ["ask", "load", "clean", "analyse", "report"], hl=[(0, 2)], ghost=[(0, 0), (0, 1)]))
F("Analyse: medians, shares over the limit and percentiles per group, with the number of visits.", T("groupby('clinic').agg(...)"), P("step", ["ask", "load", "clean", "analyse", "report"], hl=[(0, 3)], ghost=[(0, 0), (0, 1), (0, 2)]))
F("Report: a headline with its number, one chart that says the same, caveats and a next step.", T("East: median 28 min, 1 in 5 over an hour"), P("step", ["ask", "load", "clean", "analyse", "report"], mark=[(0, 4)], ghost=[(0, 0), (0, 1), (0, 2), (0, 3)]))
```

?check | Where should the main finding of a report appear? | In the last paragraph, after the method | In the headline and the chart title | Only in a table at the end | In the caveats section | 1 | Readers often read only the first lines and look at one chart, so the answer and its key number go there.

---
drill | report

=== mistakes | Mistakes to watch for
- **Starting without a question.** You will make charts nobody needs. Write the questions first.
- **Trusting the data at first sight.** Always check types, gaps, value counts and ranges.
- **Grouping before cleaning categories.** "North" and "north " become two clinics.
- **Filling gaps out of habit.** Ask why each value is missing; sometimes the gap is the finding.
- **Comparing counts between groups of different sizes.** Compare shares or averages.
- **Only reporting the average.** Look at the median and high percentiles too.
- **A report without a headline.** The first sentence must answer the question.
- **No written question.** Write measurable questions first.
- **No data dictionary.** Check every column against what it should contain.
- **Silent cleaning.** Log every rule and the rows it changed.
- **Deleting the answer.** Do not remove extreme but possible values from a study about extremes.
- **Means for skewed data.** Report medians, shares over a limit and percentiles.
- **Small groups.** Show the number of visits next to every figure.
- **A report without a headline.** Lead with the answer and its number.

=== summary | Summary
| Step | What you do | Key tools |
|---|---|---|
| ask | turn a worry into measurable questions | plain words |
| load | read and look | `read_csv`, `shape`, `isna().sum()`, `value_counts()`, `describe()` |
| clean | fix one problem at a time, write the rule down | `.str.strip().str.title()`, `drop_duplicates`, `to_numeric`, filters |
| analyse | group, compare shares and averages | `groupby().agg()`, `(x > k).mean()`, `median`, `quantile` |
| report | one headline, one chart, the numbers | `plt.barh`, f-strings |

**Interview questions.** *Walk me through how you would analyse a new dataset.* Clarify the question, load and check the data, clean with written rules, analyse with groupby and the right measures, report a headline with one chart and its limits. *How do you handle missing values?* Find out why they are missing, then drop, fill or report them separately depending on what the gap means. *Why use shares instead of counts?* Groups have different sizes; shares compare fairly.
| questions | a measure, a comparison and a threshold |
| data dictionary | meaning, type, unit and allowed values per column |
| cleaning log | each rule and the number of rows it affected; remove only the impossible |
| analysis | median, share over a limit, 90th percentile, counts; clinic × hour pivots |
| report | headline, one chart, details, caveats, next step; repeatable functions |

=== exam | Final exam
You have finished Python Foundations. To complete the course, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Capstone: the clinic waiting-time study
Do the whole study as functions, so it can be run again next month on new data.

1. `load(text)`: read CSV text with the columns `clinic, hour, wait_min, visit_id` into a DataFrame.
2. `clean(df)`: return a copy with clinic names stripped and in title case, duplicate `visit_id`s removed (keep the first), and negative waits removed. Keep rows with a missing wait.
3. `left_unseen(df)`: the number of visits with a missing wait.
4. `summary(df)`: a DataFrame indexed by clinic with the columns `visits` (rows, including missing waits), `avg_wait` (rounded to 1) and `over_60` (share of visits with a known wait above 60, rounded to 2), sorted by `avg_wait` from highest to lowest.
5. `worst_hour(df)`: the hour with the highest average wait.
6. `headline(df)`: a sentence like `"South has the longest average wait: 47.5 minutes."` built from `summary`.

project | capstone
<!-- deepened -->
