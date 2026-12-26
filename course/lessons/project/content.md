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

?check | What should the title of the report chart say? | "Chart 1" | The finding, e.g. "South waits longest" | The name of the data file it came from | Only the date the data was collected | 1 | A title that states the finding makes the chart answer the question on its own.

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

=== summary | Summary
| Step | What you do | Key tools |
|---|---|---|
| ask | turn a worry into measurable questions | plain words |
| load | read and look | `read_csv`, `shape`, `isna().sum()`, `value_counts()`, `describe()` |
| clean | fix one problem at a time, write the rule down | `.str.strip().str.title()`, `drop_duplicates`, `to_numeric`, filters |
| analyse | group, compare shares and averages | `groupby().agg()`, `(x > k).mean()`, `median`, `quantile` |
| report | one headline, one chart, the numbers | `plt.barh`, f-strings |

**Interview questions.** *Walk me through how you would analyse a new dataset.* Clarify the question, load and check the data, clean with written rules, analyse with groupby and the right measures, report a headline with one chart and its limits. *How do you handle missing values?* Find out why they are missing, then drop, fill or report them separately depending on what the gap means. *Why use shares instead of counts?* Groups have different sizes; shares compare fairly.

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
