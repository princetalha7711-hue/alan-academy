=== why | Making the columns you need
Raw data rarely has the column that answers your question. The file has admission and discharge dates; you need the **length of stay**. It has weight and height; you need **BMI**. It has ages; you need **age groups**. It has free-text notes; you need a **flag** for "diabetic". Creating these columns is called **feature engineering**, and in machine learning good features often matter more than the choice of model.

This lesson covers four kinds of new column:

| Kind | Example | Tools |
|---|---|---|
| calculations | cost per day, BMI | arithmetic on columns, `assign` |
| categories from rules | age group, risk level | `map`, `np.where`, `np.select`, `pd.cut`, `pd.qcut` |
| from text | first name, "is diabetic" | `.str` methods |
| from dates | length of stay, weekday, month | `pd.to_datetime`, `.dt` |

```python
import pandas as pd
df = pd.DataFrame({"patient": ["P1", "P2", "P3"], "age": [34, 71, 58],
                   "admitted": pd.to_datetime(["2026-03-01", "2026-03-02", "2026-03-04"]),
                   "discharged": pd.to_datetime(["2026-03-04", "2026-03-11", "2026-03-16"]),
                   "cost": [45000, 120000, 98000]})
df["days"] = (df["discharged"] - df["admitted"]).dt.days
df["per_day"] = (df["cost"] / df["days"]).round(0)
df["older"] = df["age"] >= 65
df["weekday"] = df["admitted"].dt.day_name()
print(df)
```

?check | What is feature engineering? | Choosing the fastest computer for a model | Making useful new columns from raw data | Removing every column with missing values | Renaming columns to shorter names | 1 | It means turning raw columns into the measurements that answer the question, such as length of stay from two dates.

=== calc | Calculated columns
Assigning to a new name creates a column. Arithmetic between columns works row by row, vectorised, exactly as in NumPy:

```python
import pandas as pd
df = pd.DataFrame({"weight": [70, 82, 55], "height": [1.75, 1.80, 1.62], "price": [450, 1200, 980], "qty": [2, 1, 3]})
df["bmi"] = (df["weight"] / df["height"] ** 2).round(1)
df["total"] = df["price"] * df["qty"]
df["with_tax"] = df["total"] * 1.17
df["share"] = (df["total"] / df["total"].sum()).round(3)     # a column against a single number
print(df)
```

The last line divides each total by the grand total: a Series by a single number, which broadcasts to every row.

`assign` does the same, but returns a **new** table, which lets you chain several steps without changing the original. Inside `assign`, a `lambda d:` refers to the table as it is at that step, so a later column can use an earlier one:

```python
import pandas as pd
df = pd.DataFrame({"weight": [70, 82, 55], "height": [175, 180, 162]})
out = (df
       .assign(height_m=lambda d: d["height"] / 100)
       .assign(bmi=lambda d: (d["weight"] / d["height_m"] ** 2).round(1)))
print(out)
print(df.columns.tolist())      # the original is unchanged
```

?check | After `out = df.assign(bmi=...)`, does `df` have a `bmi` column? | Yes: assign adds it to df in place | No: assign returns a new table | Only if df already had one | Yes, but only after the next line | 1 | assign returns a new DataFrame and leaves df unchanged, which makes it safe to chain.

---
Sometimes the rule is too complex for one formula. `apply` runs your own function on every value of a column, or with `axis=1` on every **row**:

```python
import pandas as pd
df = pd.DataFrame({"sys": [118, 145, 132, 160], "dia": [76, 95, 84, 102]})
def stage(row):
    if row["sys"] >= 140 or row["dia"] >= 90:
        return "high"
    if row["sys"] >= 120:
        return "elevated"
    return "normal"
df["bp_stage"] = df.apply(stage, axis=1)
df["sys_kpa"] = df["sys"].apply(lambda v: round(v * 0.1333, 1))
print(df)
```

`apply` is flexible but slow: it calls a Python function once per row, so on a million rows it can take seconds or minutes, where vectorised code takes milliseconds. Use it for complex logic on small tables, and prefer the vectorised tools in the next section when you can.

```python
import pandas as pd
import numpy as np
import time
n = 200_000
df = pd.DataFrame({"a": np.arange(n), "b": np.arange(n)})
t = time.time(); x = df.apply(lambda r: r["a"] + r["b"], axis=1); slow = time.time() - t
t = time.time(); y = df["a"] + df["b"]; fast = time.time() - t
print((x == y).all(), f"apply {slow:.2f} s, vectorised {fast:.4f} s")
```

!def Vectorised column | A new column computed with operations on whole columns, such as `df["a"] / df["b"]` or `np.where(...)`. It runs in compiled code and is far faster than `apply`, which calls a Python function once per value or row.

?check | You need a column that is `price * qty` for 5 million rows. Which is best? | `df.apply(lambda r: r["price"] * r["qty"], axis=1)` | `df["price"] * df["qty"]` | A for loop over `df.iterrows()` | `df["price"].apply(lambda p: p * df["qty"])` | 1 | Column arithmetic is vectorised and runs in compiled code. apply and loops run Python once per row.

---
drill | calc

=== rules | Categories from rules
Turning numbers or codes into categories is one of the most common jobs. Each kind of rule has a matching tool.

**A lookup table**: `map` with a dictionary swaps each value for its partner. Values not in the dictionary become NaN, which shows you codes you forgot:

```python
import pandas as pd
code = pd.Series(["A1", "B2", "A1", "C3", "D9"])
names = {"A1": "Cardiology", "B2": "Surgery", "C3": "Maternity"}
print(code.map(names))                 # D9 is not in the table: NaN
print(code.map(names).fillna("Other"))
```

**One condition, two outcomes**: `np.where(condition, if_true, if_false)`:

```python
import pandas as pd
import numpy as np
df = pd.DataFrame({"age": [34, 71, 58, 80]})
df["group"] = np.where(df["age"] >= 65, "older", "younger")
print(df)
```

---
**Several conditions in order**: `np.select(conditions, choices, default)` checks the conditions in order and takes the choice of the **first** one that is True:

```python
import pandas as pd
import numpy as np
df = pd.DataFrame({"sys": [118, 145, 132, 160, 125], "dia": [76, 95, 84, 102, 92]})
conds = [(df["sys"] >= 140) | (df["dia"] >= 90),
         df["sys"] >= 120]
df["stage"] = np.select(conds, ["high", "elevated"], default="normal")
print(df)
```

This gives the same result as the `apply` version above, in one vectorised step.

**Ranges of a number**: `pd.cut` puts numbers into bins you choose; `pd.qcut` makes bins with (about) the same **number of rows** in each, using quantiles:

```python
import pandas as pd
age = pd.Series([4, 17, 25, 38, 52, 64, 71, 89])
groups = pd.cut(age, bins=[0, 17, 39, 64, 120], labels=["child", "young adult", "adult", "older"])
print(pd.DataFrame({"age": age, "group": groups}))
print(groups.value_counts().sort_index())
quart = pd.qcut(age, q=4, labels=["Q1", "Q2", "Q3", "Q4"])
print(quart.value_counts().sort_index())       # two in each
```

```anim pd.cut puts each number into a range
age = pd.Series([4, 17, 25, 38, 52, 64, 71, 89]); g = pd.cut(age, bins=[0, 17, 39, 64, 120], labels=["child", "young", "adult", "older"])
F("Eight ages. The bins are (0, 17], (17, 39], (39, 64] and (64, 120]: each includes its right edge.", T("bins=[0, 17, 39, 64, 120]"), P("age", age.to_frame("age").T))
F("4 and 17 fall in (0, 17]: child. Note that 17 is included, because the right edge belongs to the bin.", T("pd.cut(age, bins, labels=[...])"), P("age", age.to_frame("age").T, hl=[(0, 0), (0, 1)]), O("→"), P("group", g.astype(str).to_frame("group").T, hl=[(0, 0), (0, 1)]))
F("25 and 38 fall in (17, 39]; 52 and 64 in (39, 64].", T("pd.cut(age, bins, labels=[...])"), P("age", age.to_frame("age").T, hl=[(0, 2), (0, 3), (0, 4), (0, 5)]), O("→"), P("group", g.astype(str).to_frame("group").T, hl=[(0, 2), (0, 3), (0, 4), (0, 5)]))
F("71 and 89 fall in (64, 120]: older. Every age now has a label.", T("pd.cut(age, bins, labels=[...])"), P("group", g.astype(str).to_frame("group").T, mark=np.ones((1, 8), bool)))
```

By default `pd.cut` bins include their **right** edge, written `(17, 39]`. Pass `right=False` to include the left edge instead, `[18, 40)`. A value outside every bin becomes NaN, so make the outer edges wide enough.

!def pd.cut and pd.qcut | `pd.cut(x, bins, labels)` assigns each value to a range you choose (right edge included by default). `pd.qcut(x, q, labels)` chooses the ranges so that each holds about the same number of values. Both return a categorical column.

?check | With `pd.cut(age, bins=[0, 17, 64, 120])`, which bin holds an age of exactly 17? | (17, 64], because 17 is a left edge | (0, 17] | None: 17 is on an edge, so it becomes NaN | Both bins share it | 1 | By default each bin includes its right edge, so 17 belongs to (0, 17].

---
drill | rules

=== strings | Features from text
The `.str` tools from lesson 3 also build new columns. A text column can give a flag, a length, a part, or a combination:

```python
import pandas as pd
df = pd.DataFrame({"name": ["Asha Khan", "Bilal Ahmed", "Chen Li"],
                   "notes": ["Type 2 diabetic, on insulin", "post-op check", "Diabetic; hypertension"],
                   "email": ["asha@clinic.pk", "bilal@mail.com", "chen@clinic.pk"]})
df["first"] = df["name"].str.split(" ").str[0]
df["last"] = df["name"].str.split(" ").str[-1]
df["diabetic"] = df["notes"].str.contains("diabet", case=False)
df["note_len"] = df["notes"].str.len()
df["domain"] = df["email"].str.split("@").str[1]
df["staff"] = df["domain"].eq("clinic.pk")
df["label"] = df["last"].str.upper() + ", " + df["first"]
print(df.drop(columns=["notes", "email"]))
```

Adding text columns with `+` joins them row by row. To mix in numbers, convert them first with `.astype(str)`:

```python
import pandas as pd
df = pd.DataFrame({"ward": ["A1", "B2"], "bed": [3, 12]})
df["bed_id"] = df["ward"] + "-" + df["bed"].astype(str).str.zfill(2)    # zfill pads with zeros
print(df)
```

---
For text that names categories, it is often useful to turn each category into its own 0/1 column, called **one-hot encoding**. Models need numbers, and this is how a ward or a city becomes numbers without pretending that one category is "bigger" than another:

```python
import pandas as pd
df = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4"], "ward": ["A1", "B2", "A1", "C3"]})
print(pd.get_dummies(df, columns=["ward"], dtype=int))
symptoms = pd.Series(["fever|cough", "cough", "fever|rash"])
print(symptoms.str.get_dummies(sep="|"))       # several labels in one cell
```

```anim One-hot encoding a category column
df = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4"], "ward": ["A1", "B2", "A1", "C3"]})
oh = pd.get_dummies(df, columns=["ward"], dtype=int)
F("A ward column with three categories. A model cannot use text directly.", T("df"), P("df", df, hl=[(r, 1) for r in range(4)]))
F("`pd.get_dummies` makes one column per ward. Each row has 1 in its own ward's column and 0 elsewhere.", T("pd.get_dummies(df, columns=['ward'], dtype=int)"), P("one-hot", oh, mark=(oh.to_numpy() == 1)))
F("P1 and P3 are in A1, so `ward_A1` is 1 for them. No ward is treated as larger than another: each is its own yes/no column.", T("ward_A1"), P("one-hot", oh, hl=[(0, 1), (2, 1)]))
```

?check | Why one-hot encode a ward column instead of numbering the wards 1, 2, 3? | It uses less memory than storing numbers | Numbers suggest ward 3 is more than ward 1 | Models cannot read whole numbers like 3 | It sorts the wards into alphabetical order | 1 | Numbering imposes a false order and size. One 0/1 column per category treats each as its own yes/no feature.

---
drill | strings

=== dates | Dates and times
Dates are only useful as **datetime** values, not text. `pd.to_datetime` converts text to dates; give a `format` when you know it, which is faster and avoids day-month mix-ups. Format codes: `%Y` year, `%m` month, `%d` day, `%H` hour, `%M` minute.

```python
import pandas as pd
s = pd.Series(["01/03/2026", "15/03/2026", "02/04/2026"])
d = pd.to_datetime(s, format="%d/%m/%Y")
print(d)
print(pd.to_datetime("2026-03-15 14:30"))
print(pd.to_datetime(pd.Series(["2026-03-01", "not a date"]), errors="coerce"))
```

The `.dt` accessor reads parts of each date, like `.str` for text:

| Attribute | Gives |
|---|---|
| `.dt.year`, `.dt.month`, `.dt.day` | parts of the date |
| `.dt.day_name()`, `.dt.dayofweek` | "Monday" ..., 0 = Monday |
| `.dt.hour` | hour of the day |
| `.dt.quarter`, `.dt.isocalendar().week` | quarter, week number |
| `.dt.date`, `.dt.normalize()` | drop the time |
| `.dt.strftime("%b %Y")` | format as text, e.g. "Mar 2026" |
| `.dt.to_period("M")` | the month as a period, for grouping |

```python
import pandas as pd
adm = pd.Series(pd.to_datetime(["2026-03-01 08:15", "2026-03-07 22:40", "2026-04-12 14:05"]))
out = pd.DataFrame({"when": adm, "month": adm.dt.month, "weekday": adm.dt.day_name(),
                    "weekend": adm.dt.dayofweek >= 5, "night": (adm.dt.hour >= 22) | (adm.dt.hour < 6),
                    "label": adm.dt.strftime("%d %b"), "period": adm.dt.to_period("M")})
print(out)
```

---
Subtracting two dates gives a **timedelta**, a length of time. `.dt.days` turns it into a number of days; adding a `pd.Timedelta` or a `pd.DateOffset` moves a date:

```python
import pandas as pd
df = pd.DataFrame({"admitted": pd.to_datetime(["2026-03-01", "2026-03-02", "2026-03-04"]),
                   "discharged": pd.to_datetime(["2026-03-04", "2026-03-11", None])})
df["stay"] = df["discharged"] - df["admitted"]
df["days"] = df["stay"].dt.days                         # NaN where still in hospital
df["follow_up"] = df["admitted"] + pd.Timedelta(days=30)
df["next_month"] = df["admitted"] + pd.DateOffset(months=1)
today = pd.Timestamp("2026-03-20")
df["days_so_far"] = (today - df["admitted"]).dt.days
print(df)
```

```anim Subtracting dates gives a length of time
df = pd.DataFrame({"admitted": pd.to_datetime(["2026-03-01", "2026-03-02", "2026-03-04"]), "discharged": pd.to_datetime(["2026-03-04", "2026-03-11", "2026-03-16"])})
d = df.assign(admitted=df["admitted"].dt.strftime("%d %b"), discharged=df["discharged"].dt.strftime("%d %b"))
F("Admission and discharge dates for three patients.", T("df"), P("df", d))
F("`df['discharged'] - df['admitted']` subtracts row by row. The result is a timedelta: a length of time, such as '3 days'.", T("stay = df['discharged'] - df['admitted']"), P("df", d), O("→"), P("stay", (df["discharged"] - df["admitted"]).astype(str).to_frame("stay"), hl=np.ones((3, 1), bool)))
F("`.dt.days` turns each length into a plain number of days, ready for averages and charts.", T("stay.dt.days"), P("days", (df["discharged"] - df["admitted"]).dt.days.to_frame("days"), mark=np.ones((3, 1), bool)))
```

`pd.date_range` makes a regular sequence of dates, for example every day of a month, which is how you find days with no admissions:

```python
import pandas as pd
days = pd.date_range("2026-03-01", "2026-03-07", freq="D")
seen = pd.to_datetime(["2026-03-01", "2026-03-02", "2026-03-04", "2026-03-07"])
print(days.difference(seen))              # days with no admissions
print(pd.date_range("2026-01-31", periods=4, freq="ME"))   # month ends
```

!def datetime and timedelta | A datetime is a point in time (pandas `Timestamp`, dtype `datetime64`); a timedelta is a length of time. Subtracting two datetimes gives a timedelta; `.dt.days` turns it into a number. Read parts of dates with the `.dt` accessor; convert text with `pd.to_datetime`, ideally with a `format`.

?check | `df["out"] - df["in"]` gives values like "9 days". Which turns them into numbers you can average? | `.astype(int)`, which keeps the days | `.dt.days` | `.str.extract(r"(\d+)")`, then convert | `pd.to_numeric(...)` on the difference | 1 | The difference is a timedelta; .dt.days gives its whole number of days.

---
drill | dates

=== mistakes | Mistakes to watch for
- **apply for simple maths.** Use column arithmetic, `np.where`, `np.select`; keep `apply` for complex logic.
- **Forgetting that `assign` returns a new table.** Assign the result.
- **map dropping values.** Codes missing from the dictionary become NaN: check with `isna()`.
- **np.select order.** The first True condition wins; put the most specific first.
- **pd.cut edges.** Right edges are included by default; values outside the bins become NaN.
- **Joining text and numbers.** Convert numbers with `.astype(str)` first.
- **Numbering categories** for a model; one-hot encode them instead.
- **Dates left as text.** Convert with `pd.to_datetime(..., format=...)`; `.dt` fails on text.
- **Timedelta arithmetic.** Use `.dt.days` before averaging stays.

=== summary | Summary
| Idea | Remember |
|---|---|
| new column | `df["c"] = df["a"] * df["b"]`; `assign(c=lambda d: ...)` returns a new table |
| apply | flexible but slow; `axis=1` for rows |
| lookups | `map(dict)`; unknown codes become NaN |
| rules | `np.where` (2 outcomes), `np.select` (first True wins), `pd.cut` (your ranges), `pd.qcut` (equal counts) |
| text features | `.str.contains`, `.str.split().str[i]`, `.str.len`, `+` to join, `zfill` |
| one-hot | `pd.get_dummies(df, columns=[...], dtype=int)`, `.str.get_dummies(sep)` |
| dates | `pd.to_datetime(..., format=...)`, `.dt.year/.month/.day_name()/.hour`, `strftime`, `to_period` |
| durations | date − date = timedelta; `.dt.days`; `+ pd.Timedelta(days=n)`, `pd.DateOffset(months=n)` |
| sequences | `pd.date_range(start, end, freq)` |

**Interview questions.** *How do you create a column from several conditions without a loop?* `np.select(conditions, choices, default)`. *What is the difference between `pd.cut` and `pd.qcut`?* cut uses ranges you choose; qcut chooses ranges so each bin has about the same number of rows. *How do you compute length of stay in days?* Convert both columns with `pd.to_datetime`, subtract, and take `.dt.days`.

=== exam | New columns exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: features for a readmission model
`df` has columns `patient`, `name`, `age`, `ward`, `notes`, `admitted` and `discharged` (dates as text, `YYYY-MM-DD`, discharged may be empty). Write `features(df)`, which returns a **new** table (do not change `df`) with these extra columns:

1. `days`: length of stay in days (NaN if not discharged).
2. `age_group`: `pd.cut` of age with bins `[0, 39, 64, 120]` and labels `"under 40"`, `"40-64"`, `"65+"`, as text (use `.astype(str)`).
3. `diabetic`: True if the notes contain "diabet" in any capitals.
4. `weekend`: True if the admission was on a Saturday or Sunday.
5. `surname`: the last word of the name, in upper case.
6. One 0/1 column per ward, named `ward_<ward>`, replacing the `ward` column.

project | features
