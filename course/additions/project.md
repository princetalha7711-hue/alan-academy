@@ load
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

?check | Which is the best analysis question for a clinic manager? | Are our waits bad? | Which clinics have a median wait above 30 minutes? | What does the data look like? | Can we use machine learning on the waits? | 1 | It names a measure (the median wait), a comparison (by clinic) and a threshold (30 minutes), so it has a clear answer.

@@ clean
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

?check | A study is about long waits. Several waits are over 5 hours but possible. What should cleaning do with them? | Delete them as outliers | Keep them, flag them and report them | Replace them with the median wait | Cap them at 60 minutes | 1 | Possible extreme values are exactly what the study is looking for. Removing or capping them would hide the problem.

@@ analyse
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

?check | Waiting times are strongly right-skewed. Which pair of figures best describes them? | The mean and the maximum | The median and the share over 60 minutes | The minimum and the maximum | The mean and the total minutes | 1 | The median gives a typical wait that one long wait does not distort, and the share over a limit shows how often patients wait too long.

@@ report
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

@@ mistakes
- **No written question.** Write measurable questions first.
- **No data dictionary.** Check every column against what it should contain.
- **Silent cleaning.** Log every rule and the rows it changed.
- **Deleting the answer.** Do not remove extreme but possible values from a study about extremes.
- **Means for skewed data.** Report medians, shares over a limit and percentiles.
- **Small groups.** Show the number of visits next to every figure.
- **A report without a headline.** Lead with the answer and its number.

@@ summary
| questions | a measure, a comparison and a threshold |
| data dictionary | meaning, type, unit and allowed values per column |
| cleaning log | each rule and the number of rows it affected; remove only the impossible |
| analysis | median, share over a limit, 90th percentile, counts; clinic × hour pivots |
| report | headline, one chart, details, caveats, next step; repeatable functions |
