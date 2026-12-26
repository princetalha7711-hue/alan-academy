=== why | Why cleaning comes first
Data scientists often say that 80% of the work is cleaning. Real files have blank cells, numbers stored as text, the same ward written as "B2", " b2" and "B-2", duplicate rows from a double export, impossible values like an age of 250, and dates in three formats. Any of these silently ruins an average, a group count or a model.

Cleaning is not one function. It is a checklist you go through after the first look (lesson 1), fixing each problem in a way you can explain:

| Problem | Symptom | Tools |
|---|---|---|
| missing values | NaN in `isna().sum()` | `dropna`, `fillna`, `ffill`, `interpolate` |
| wrong types | numbers as `object`, dates as text | `astype`, `pd.to_numeric`, `pd.to_datetime` |
| messy text | spaces, capitals, spelling variants | `.str.strip`, `.str.lower`, `.str.replace`, `replace` |
| duplicates | `duplicated().sum() > 0` | `drop_duplicates` |
| impossible or extreme values | odd min or max in `describe()` | conditions, `clip`, the IQR rule |

```python
import pandas as pd
import numpy as np
raw = pd.DataFrame({
    "patient": ["P1", "P2", "P2", "P3", "P4"],
    "ward": [" b2", "A1 ", "A1 ", "B-2", "c3"],
    "age": ["34", "71", "71", "n/a", "250"],
    "cost": [45000, np.nan, np.nan, 98000, 18000],
})
print(raw)
print(raw.dtypes)
```

Every column of this small table has a problem. By the end of the lesson you can fix all of them.

?check | Why does cleaning matter before any analysis? | It makes the file smaller so it loads faster | Messy values silently give wrong results | pandas refuses to compute anything on raw data | It is only needed for files in Excel format | 1 | Problems like text numbers, spelling variants and duplicates do not raise errors: they quietly produce wrong results.

=== missing | Missing values
pandas marks a missing value as `NaN` (for numbers and text) or `NaT` (for dates). `isna()` finds them; `notna()` is the opposite. Summaries such as `mean` and `sum` **skip** NaN by default in pandas, unlike plain NumPy, so a column with gaps still has an average. But `count()` counts only real values, and the rows with gaps may be special.

```python
import pandas as pd
import numpy as np
df = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4"], "age": [34, np.nan, 58, 29],
                   "cost": [45000, 120000, np.nan, np.nan]})
print(df.isna())
print(df.isna().sum())            # gaps per column
print(df.isna().mean().round(2))  # share of gaps per column
print(df["cost"].mean(), df["cost"].count(), len(df))   # mean of the 2 real costs
print(df[df["cost"].isna()])      # look at the rows with gaps
```

Before fixing gaps, ask **why** they are missing. A missing discharge date may mean the patient is still in hospital; a missing cost may mean the bill has not been made. Filling either with an average would be wrong.

---
There are three ways to deal with gaps:

**1. Drop.** `dropna()` removes rows with any gap; options make it more precise:

```python
import pandas as pd
import numpy as np
df = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4"], "age": [34, np.nan, 58, np.nan],
                   "cost": [45000, 120000, np.nan, np.nan]})
print(df.dropna())                          # rows with no gaps at all
print(df.dropna(subset=["cost"]))           # rows that have a cost
print(df.dropna(how="all", subset=["age", "cost"]))   # drop only rows missing both
print(df.dropna(thresh=2))                  # keep rows with at least 2 real values
print(df.dropna(axis=1))                    # drop columns with any gap
```

**2. Fill with a value.** `fillna` takes one value, or a dictionary of values per column. The median is a common choice for numbers, because outliers do not move it:

```python
import pandas as pd
import numpy as np
df = pd.DataFrame({"ward": ["A1", None, "B2"], "age": [34, np.nan, 58], "visits": [2, np.nan, 1]})
print(df.fillna({"ward": "unknown", "age": df["age"].median(), "visits": 0}))
```

**3. Fill from neighbours.** For readings in time order, carry the last value forward with `ffill`, or draw a straight line between neighbours with `interpolate`:

```python
import pandas as pd
import numpy as np
hr = pd.Series([72, np.nan, np.nan, 80, np.nan, 76])
print(hr.ffill().tolist())
print(hr.interpolate().tolist())
```

```anim Three ways to fill a gap
s = pd.Series([72.0, np.nan, np.nan, 80.0, 76.0])
F("Heart rates taken in time order, with two readings missing.", T("hr"), P("hr", s.to_frame("hr").T, hl=s.isna().to_numpy().reshape(1, -1)))
F("`fillna(hr.median())` puts the same value, the median of the real readings (76), in every gap.", T("hr.fillna(hr.median())"), P("filled", s.fillna(s.median()).to_frame("hr").T, mark=s.isna().to_numpy().reshape(1, -1)))
F("`ffill()` carries the last real reading forward: both gaps become 72.", T("hr.ffill()"), P("ffill", s.ffill().to_frame("hr").T, mark=s.isna().to_numpy().reshape(1, -1)))
F("`interpolate()` draws a straight line from 72 to 80: the gaps become 74.67 and 77.33.", T("hr.interpolate()"), P("interpolate", s.interpolate().round(2).to_frame("hr").T, mark=s.isna().to_numpy().reshape(1, -1)))
```

!def Missing values | Cells with no value, shown as NaN (or NaT for dates). Find them with `isna()`. Deal with them by dropping (`dropna`, with `subset`, `how`, `thresh`), filling with a value (`fillna`, often the median or a label like "unknown"), or filling from neighbours (`ffill`, `interpolate`) for ordered data. Always look at why they are missing first.

?check | A column of daily weights has a few gaps. Which fill keeps the trend between the days on either side? | `fillna(0)`, which marks the gaps clearly | `interpolate()` | `dropna()`, which removes the gaps | `fillna(df["weight"].max())` | 1 | interpolate draws a straight line between the known neighbours, so filled values follow the trend. Filling with 0 or the max would distort it.

---
drill | missing

=== types | Fixing types
A column's dtype decides what you can do with it. Numbers stored as text cannot be averaged; dates stored as text cannot be compared or grouped by month. `astype` converts when every value is valid; `pd.to_numeric` and `pd.to_datetime` handle messy values.

```python
import pandas as pd
df = pd.DataFrame({"age": ["34", "71", "n/a", "58"], "cost": ["45,000", "120,000", "98,000", "-"],
                   "admitted": ["2026-03-01", "2026-03-02", "not known", "2026-03-04"]})
print(df.dtypes)
try:
    df["age"].astype(int)
except ValueError as e:
    print("ValueError:", e)
df["age"] = pd.to_numeric(df["age"], errors="coerce")          # bad values become NaN
df["cost"] = pd.to_numeric(df["cost"].str.replace(",", ""), errors="coerce")
df["admitted"] = pd.to_datetime(df["admitted"], errors="coerce")  # bad dates become NaT
print(df)
print(df.dtypes)
```

`errors="coerce"` turns anything that cannot be converted into a gap instead of stopping with an error. That is usually what you want, but **count what you lost**: compare `isna().sum()` before and after, and look at the values that failed.

```python
import pandas as pd
age = pd.Series(["34", "71", "seventy", "58", "n/a"])
num = pd.to_numeric(age, errors="coerce")
print(age[num.isna()].tolist())          # exactly the values that could not be read
```

```anim to_numeric with errors='coerce'
raw = pd.Series(["34", "71", "n/a", "58", "seventy"])
num = pd.to_numeric(raw, errors="coerce")
F("Ages arrived as text. Two of them are not numbers.", T("raw.dtype   # object (text)"), P("raw", raw.to_frame("age").T))
F("`astype(int)` would stop at the first bad value with a ValueError, and convert nothing.", T("raw.astype(int)   # ValueError"), P("raw", raw.to_frame("age").T, hl=[(0, 2)]))
F("`pd.to_numeric(raw, errors='coerce')` converts what it can and turns the rest into NaN.", T("pd.to_numeric(raw, errors='coerce')"), P("num", num.to_frame("age").T, mark=num.notna().to_numpy().reshape(1, -1), hl=num.isna().to_numpy().reshape(1, -1)))
F("`raw[num.isna()]` shows exactly which values failed, so you can check them by hand.", T("raw[num.isna()]"), P("failed", raw[num.isna()].to_frame("age").T, hl=np.ones((1, 2), bool)))
```

?check | `pd.to_numeric(s, errors="coerce")` meets the value "n/a". What does it give for it? | 0, a safe default | NaN | The text "n/a", unchanged | It raises a ValueError | 1 | coerce turns every value that cannot be read as a number into NaN, and converts the rest.

---
Other conversions you will need:

```python
import pandas as pd
df = pd.DataFrame({"discharged": ["yes", "no", "Yes", "NO"], "ward": ["A1", "B2", "A1", "C3"],
                   "visits": [2.0, 1.0, 3.0, 4.0]})
df["discharged"] = df["discharged"].str.lower().map({"yes": True, "no": False})
df["visits"] = df["visits"].astype(int)          # safe: no gaps, all whole
df["ward"] = df["ward"].astype("category")
print(df.dtypes)
s = pd.Series([1, None, 3]).astype("Int64")      # capital I: whole numbers that allow gaps
print(s, s.dtype)
```

`"Int64"` with a capital I is pandas' nullable integer type: whole numbers that can still have gaps (shown as `<NA>`), instead of turning the column into floats.

?check | You need whole-number visit counts that still allow missing values. Which dtype? | `int64`, which allows NaN | `"Int64"` (capital I) | `float64`, the only option | `"category"` | 1 | Plain int64 cannot hold NaN. The nullable "Int64" type keeps whole numbers and marks gaps as <NA>.

---
drill | types

=== text | Cleaning text
Text columns collect invisible problems: spaces before and after, different capitals, different spellings. To pandas, "B2", " b2" and "B-2" are three different wards, so every count and group splits them.

The `.str` accessor applies Python string methods to every value of a column at once, and skips NaN:

| Method | Does |
|---|---|
| `.str.strip()` | removes spaces at both ends |
| `.str.lower()`, `.str.upper()`, `.str.title()` | change capitals |
| `.str.replace(old, new)` | replace text (`regex=True` for patterns) |
| `.str.contains(text)` | True/False: does it contain the text? (`case=False` ignores capitals) |
| `.str.startswith(t)`, `.str.endswith(t)` | True/False tests |
| `.str.len()` | number of characters |
| `.str.split(sep)`, `.str[0]` | split into parts; take a part |
| `.str.extract(pattern)` | pull out the part matching a pattern |

```python
import pandas as pd
ward = pd.Series([" b2", "A1 ", "B-2", "c3", "a1"])
print(ward.value_counts())                     # five "different" wards
clean = ward.str.strip().str.upper().str.replace("-", "")
print(clean.value_counts())                    # three real wards
```

```anim Cleaning text step by step
w = pd.Series([" b2", "A1 ", "B-2", "c3", "a1"])
F("Five ward names that should be three wards. pandas counts five different values.", T("ward.nunique()   # 5"), P("ward", w.to_frame("ward").T))
s1 = w.str.strip()
F("`.str.strip()` removes the spaces at both ends.", T("ward.str.strip()"), P("strip", s1.to_frame("ward").T, mark=[(0, 0), (0, 1)]))
s2 = s1.str.upper()
F("`.str.upper()` makes the capitals the same.", T(".str.upper()"), P("upper", s2.to_frame("ward").T, mark=[(0, 0), (0, 3), (0, 4)]))
s3 = s2.str.replace("-", "")
F("`.str.replace('-', '')` removes the dash. Now there are three wards: A1, B2 and C3.", T(".str.replace('-', '')   # nunique() is 3"), P("clean", s3.to_frame("ward").T, mark=[(0, 2)]))
```

---
`.str.extract` with a **regular expression** pulls out structured parts. You do not need to master regular expressions yet; a few patterns cover most cases: `\d+` is one or more digits, `[A-Z]` one capital letter, and brackets `( )` mark the part to keep.

```python
import pandas as pd
notes = pd.Series(["BP 120/80, HR 72", "HR 95; BP 135/90", "no reading", "BP 118/76 HR 64"])
print(notes.str.extract(r"HR (\d+)"))                 # the heart rate number
bp = notes.str.extract(r"BP (\d+)/(\d+)")             # two parts, two columns
bp.columns = ["sys", "dia"]
print(bp.astype(float))
codes = pd.Series(["WARD-A1", "ward-b2", "Ward-C3"])
print(codes.str.split("-").str[1].str.upper())        # the part after the dash
names = pd.Series(["Asha Khan", "Bilal Ahmed"])
print(names.str.split(" ", expand=True))              # first and last name columns
```

`replace` (without `.str`) swaps **whole** values, which is the right tool for fixing a known list of variants:

```python
import pandas as pd
city = pd.Series(["Lahore", "LHR", "lahore", "Karachi", "KHI"])
print(city.str.title().replace({"Lhr": "Lahore", "Khi": "Karachi"}).value_counts())
```

!def The .str accessor | Applies string methods to every value of a text column at once, skipping NaN: `strip`, `lower`, `upper`, `replace`, `contains`, `startswith`, `len`, `split`, `extract` and more. Cleaning text usually chains several: `s.str.strip().str.upper()`.

?check | `s = pd.Series(["Ward A", "ward a ", "WARD A"])`. Which gives one distinct value? | `s.str.lower()`, which fixes the capitals | `s.str.strip().str.lower()` | `s.str.strip()`, which removes the spaces | `s.replace("ward a", "Ward A")`, a direct swap | 1 | The values differ in both spaces and capitals, so you need strip and lower together.

---
drill | text

=== dupes | Duplicates
Duplicate rows come from double exports, merged files and repeated form submissions. They inflate every count and total. `duplicated()` marks each row that repeats an **earlier** row; `drop_duplicates()` removes them.

```python
import pandas as pd
df = pd.DataFrame({"patient": ["P1", "P2", "P2", "P3", "P3"], "ward": ["A1", "B2", "B2", "C3", "A1"],
                   "visit": ["2026-03-01", "2026-03-02", "2026-03-02", "2026-03-04", "2026-03-09"]})
print(df.duplicated().tolist())             # exact copies of an earlier row
print(df.drop_duplicates())
print(df.duplicated(subset=["patient"]).tolist())       # same patient, any other columns
print(df.drop_duplicates(subset=["patient"], keep="last"))   # keep each patient's latest row
print(df[df.duplicated(subset=["patient"], keep=False)])     # show every row involved
```

```anim duplicated marks repeats of earlier rows
df = pd.DataFrame({"patient": ["P1", "P2", "P2", "P3", "P3"], "ward": ["A1", "B2", "B2", "C3", "A1"]})
d = df.duplicated()
F("Five rows. Row 2 is an exact copy of row 1; rows 3 and 4 are the same patient in different wards.", T("df"), P("df", df))
F("`df.duplicated()` marks a row True when it repeats an earlier row exactly. Only row 2 is marked.", T("df.duplicated()"), P("df", df, hl=[(2, 0), (2, 1)]), O("→"), P("duplicated", d.to_frame("dup"), mark=d.to_numpy().reshape(-1, 1)))
d2 = df.duplicated(subset=["patient"])
F("With `subset=['patient']`, only the patient column is compared. Row 4 repeats P3, so it is marked too.", T("df.duplicated(subset=['patient'])"), P("df", df, hl=[(2, 0), (4, 0)]), O("→"), P("duplicated", d2.to_frame("dup"), mark=d2.to_numpy().reshape(-1, 1)))
F("`drop_duplicates(subset=['patient'])` keeps the first row of each patient. `keep='last'` would keep the last instead.", T("df.drop_duplicates(subset=['patient'])"), P("result", df.drop_duplicates(subset=["patient"]), mark=np.ones((3, 2), bool)))
```

Deciding what counts as a duplicate is a data question. Two admissions of the same patient on different days are **not** duplicates; the same admission exported twice is. Choose `subset` to match: often an id plus a date.

?check | `df.drop_duplicates(subset=["patient"], keep="last")` keeps which row for each patient? | The first row that patient appears in | The last row that patient appears in | Every row of patients who appear once | No rows of repeated patients | 1 | keep="last" keeps the final occurrence of each patient; keep="first" (the default) keeps the first.

---
drill | dupes

=== values | Impossible and extreme values
A value can have the right type and still be wrong: an age of 250, a negative cost, a temperature of 3.7 (a missed decimal point). Check every numeric column's minimum and maximum against what is possible, and decide what to do with each kind of problem.

```python
import pandas as pd
import numpy as np
df = pd.DataFrame({"age": [34, 250, 58, -1, 71], "temp": [36.8, 3.72, 37.1, 39.2, 38.0],
                   "cost": [45000, 120000, -500, 18000, 60000]})
print(df.describe().loc[["min", "max"]])
bad_age = ~df["age"].between(0, 120)
print(df[bad_age])
df.loc[bad_age, "age"] = np.nan                          # impossible: mark as missing
df.loc[df["temp"] < 10, "temp"] = df["temp"] * 10        # a known slip: fix it
df["cost"] = df["cost"].clip(lower=0)                    # negative costs become 0
print(df)
```

Impossible values (outside what can exist) are errors: mark them missing or fix them if you know the cause. **Extreme** values that are possible (a 90-day stay, a very large bill) are real and often the most important rows. Do not delete them just because they are unusual; flag them, and use robust summaries such as the median.

---
The **IQR rule** from NumPy lesson 5 flags values that are unusually far from the middle:

```python
import pandas as pd
cost = pd.Series([45000, 52000, 48000, 61000, 39000, 55000, 410000, 47000])
q1, q3 = cost.quantile([0.25, 0.75])
iqr = q3 - q1
outlier = (cost < q1 - 1.5 * iqr) | (cost > q3 + 1.5 * iqr)
print(cost[outlier])
flagged = pd.DataFrame({"cost": cost, "outlier": outlier})
print(flagged)
print(round(cost.mean()), round(cost.median()), round(cost[~outlier].mean()))
```

Finish every cleaning job with **checks** that would fail if something went wrong. An `assert` stops the code with a clear message when its condition is False, so bad data never reaches the analysis:

```python
import pandas as pd
df = pd.DataFrame({"patient": ["P1", "P2", "P3"], "age": [34, 71, 58], "ward": ["A1", "B2", "C3"]})
assert df["patient"].is_unique, "patient ids must be unique"
assert df["age"].between(0, 120).all(), "ages must be 0 to 120"
assert df["ward"].isin(["A1", "B2", "C3"]).all(), "unknown ward"
assert df.notna().all().all(), "no gaps allowed"
print("all checks passed")
```

!def Outlier | A value far from the rest. An **impossible** value (outside what can exist) is an error to fix or mark missing. A **possible but extreme** value is real data: flag it (for example with the 1.5 × IQR rule) and report robust summaries, rather than deleting it.

?check | A hospital stay of 95 days appears in the data. It is rare but possible. What is the best action? | Delete it, because it is an outlier in the data | Keep it, flag it, and report the median too | Replace it with the mean stay of all patients | Change it to the longest normal stay instead | 1 | Possible extreme values are real and often important. Flag them and use summaries that resist outliers.

---
drill | values

=== mistakes | Mistakes to watch for
- **Filling before asking why.** A gap can carry meaning (still in hospital, not billed yet).
- **Filling with the mean when there are outliers.** Use the median.
- **`dropna()` with no arguments** can throw away most of a table; use `subset`.
- **`astype(int)` on messy text.** Use `pd.to_numeric(..., errors="coerce")`, then count the NaNs it made.
- **Commas and currency signs** in numbers: remove them with `.str.replace` first.
- **Forgetting `.str`.** `s.lower()` fails on a Series; write `s.str.lower()`.
- **Duplicates defined too broadly.** Choose the `subset` that really means "the same record".
- **Deleting real extremes.** Flag possible outliers; fix or mark only impossible values.
- **No checks at the end.** Finish with `assert`s on ids, ranges and categories.

=== summary | Summary
| Idea | Remember |
|---|---|
| find gaps | `isna().sum()`, `isna().mean()`; pandas summaries skip NaN |
| drop | `dropna(subset=..., how=..., thresh=...)` |
| fill | `fillna(value or dict)`, median for numbers; `ffill`, `interpolate` for ordered data |
| types | `astype`; `pd.to_numeric(..., errors="coerce")`; `pd.to_datetime(..., errors="coerce")`; `"Int64"`; `map` for yes/no |
| text | `.str.strip().str.upper()`, `.str.replace`, `.str.contains`, `.str.split`, `.str.extract`; `replace({...})` for variants |
| duplicates | `duplicated(subset, keep)`, `drop_duplicates(subset, keep)` |
| values | `between`, `clip`, IQR rule; fix impossible values, flag extreme ones |
| checks | `assert` on uniqueness, ranges, categories and gaps |

**Interview questions.** *How would you handle missing values in a dataset?* First find out why they are missing; then drop rows where the value is essential, fill with a robust value (median, a label) or from neighbours for time series, and record what you did. *What does `errors="coerce"` do?* Turns values that cannot be converted into NaN instead of raising an error. *Should you remove outliers?* Remove or fix impossible values; keep and flag possible extreme values, and use robust statistics.

=== exam | Cleaning exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: cleaning the admissions export
The raw admissions table has columns `pid`, `ward`, `age`, `days` and `cost`, with every kind of problem from this lesson. Write `clean(df)`, which returns a **new** cleaned table and does not change `df`:

1. Remove exact duplicate rows.
2. Ward names: strip spaces, make them upper case, and remove dashes (so " b-2" becomes "B2").
3. `age` and `days` arrive as text: convert them to numbers, with unreadable values becoming NaN.
4. Ages outside 0 to 120 become NaN.
5. Drop rows with a missing `cost`.
6. Fill missing ages with the median age of the remaining rows.
7. Return the rows with a fresh 0, 1, 2 index.

Then write `report(df)`, which returns a dictionary with `"rows"` (int), `"wards"` (a sorted list of distinct wards) and `"median_cost"` (float) for a cleaned table.

project | clean
