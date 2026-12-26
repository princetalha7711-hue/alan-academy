=== why | Split, apply, combine
Almost every report answers a question **per group**: average stay per ward, admissions per month, cost per diagnosis, readmission rate per doctor. pandas does this with `groupby`, and it always works in three steps:

1. **Split** the rows into groups by the value of one or more columns.
2. **Apply** a calculation to each group separately: a sum, a mean, a count.
3. **Combine** the results into a new table, one row per group.

```python
import pandas as pd
df = pd.DataFrame({"ward": ["A1", "B2", "A1", "C3", "B2", "A1"],
                   "days": [3, 9, 12, 2, 5, 4],
                   "cost": [45000, 120000, 98000, 18000, 60000, 52000]})
print(df.groupby("ward")["days"].mean())
print(df.groupby("ward").agg(patients=("days", "size"), avg_days=("days", "mean"), total_cost=("cost", "sum")))
```

```anim Split, apply, combine
df = pd.DataFrame({"ward": ["A1", "B2", "A1", "C3", "B2", "A1"], "days": [3, 9, 12, 2, 5, 4]})
F("Six patients in three wards. We want the average stay per ward.", T("df.groupby('ward')['days'].mean()"), P("df", df))
F("Split: rows are gathered by ward. A1 has three rows, B2 two, C3 one.", T("split by ward"), P("A1", df[df.ward == "A1"], hl=np.ones((3, 2), bool)), P("B2", df[df.ward == "B2"], mark=np.ones((2, 2), bool)), P("C3", df[df.ward == "C3"]))
F("Apply: the mean is computed for each group on its own. A1: (3 + 12 + 4) / 3 = 6.33.", T("mean of each group"), P("A1", df[df.ward == "A1"][["days"]], hl=np.ones((3, 1), bool)), O("→"), P("", round(df[df.ward == "A1"].days.mean(), 2), hl=True), P("B2", df[df.ward == "B2"][["days"]], mark=np.ones((2, 1), bool)), O("→"), P("", 7.0, mark=True))
F("Combine: one row per group, with the group names as the index.", T("df.groupby('ward')['days'].mean()"), P("result", df.groupby("ward")["days"].mean().round(2).to_frame(), mark=np.ones((3, 1), bool)))
```

?check | In `df.groupby("ward")["days"].mean()`, what is the index of the result? | 0, 1, 2 for each row of the original | The ward names | The days values | The means, sorted from low to high | 1 | groupby puts each group's label in the index of the result: one row per ward.

=== basic | Grouping basics
The pattern is `df.groupby(key)[column].function()`. Common functions: `sum`, `mean`, `median`, `min`, `max`, `std`, `count`, `size`, `nunique`, `first`, `last`.

```python
import pandas as pd
import numpy as np
df = pd.DataFrame({"ward": ["A1", "B2", "A1", "C3", "B2", "A1"],
                   "doctor": ["Ali", "Sara", "Ali", "Omar", "Sara", "Hina"],
                   "days": [3, 9, 12, 2, np.nan, 4],
                   "cost": [45000, 120000, 98000, 18000, 60000, 52000]})
print(df.groupby("ward")["cost"].sum())
print(df.groupby("ward")["days"].mean().round(1))
print(df.groupby("ward")["doctor"].nunique())
print(df.groupby("ward").size())              # rows per group
print(df.groupby("ward")["days"].count())     # non-missing values per group
```

Note the difference between the last two. `size()` counts **rows**; `count()` counts **non-missing values** in a column. B2 has two rows but only one recorded stay. When you want "how many patients", use `size()`.

---
Group by **several columns** with a list. The result has one row per combination, with a two-level index (a **MultiIndex**). `reset_index()` turns the group labels back into ordinary columns, which is usually what you want for a report or a chart:

```python
import pandas as pd
df = pd.DataFrame({"ward": ["A1", "B2", "A1", "C3", "B2", "A1"],
                   "sex": ["F", "M", "M", "F", "F", "F"],
                   "days": [3, 9, 12, 2, 5, 4]})
g = df.groupby(["ward", "sex"])["days"].mean()
print(g)
print(g.reset_index())
print(df.groupby(["ward", "sex"], as_index=False)["days"].mean())   # the same, in one step
print(g.loc[("A1", "F")])                                          # one combination
```

Sort the result like any Series: `.sort_values(ascending=False)` ranks groups, and `.head(3)` gives the top three.

```python
import pandas as pd
df = pd.DataFrame({"ward": ["A1", "B2", "A1", "C3", "B2", "A1"], "cost": [45000, 120000, 98000, 18000, 60000, 52000]})
print(df.groupby("ward")["cost"].sum().sort_values(ascending=False))
print(df["ward"].value_counts())    # a shortcut for groupby(...).size(), sorted
```

!def groupby | `df.groupby(keys)` splits the rows into groups that share the same value(s) of the keys. Selecting a column and calling a function (`sum`, `mean`, `size`, ...) computes it per group and returns one row per group, with the keys as the index. `as_index=False` or `reset_index()` makes the keys ordinary columns.

?check | Ward B2 has 3 rows, and one of them has no `days` value. What do `size()` and `["days"].count()` give for B2? | 3 and 3 | 3 and 2 | 2 and 2 | 2 and 3 | 1 | size counts all rows in the group; count counts only the non-missing days values.

---
drill | basic

=== agg | Several summaries at once
`agg` computes several summaries in one step. Pass a list of functions for one column, or use **named aggregation**, `new_name=(column, function)`, which gives clear column names. Named aggregation is the form to use in real reports:

```python
import pandas as pd
df = pd.DataFrame({"ward": ["A1", "B2", "A1", "C3", "B2", "A1"],
                   "days": [3, 9, 12, 2, 5, 4],
                   "cost": [45000, 120000, 98000, 18000, 60000, 52000]})
print(df.groupby("ward")["days"].agg(["mean", "max", "count"]))
report = df.groupby("ward").agg(
    patients=("days", "size"),
    avg_days=("days", "mean"),
    longest=("days", "max"),
    total_cost=("cost", "sum"),
    median_cost=("cost", "median"),
).round(1)
print(report)
print(report.sort_values("total_cost", ascending=False))
```

```anim Named aggregation builds a report table
df = pd.DataFrame({"ward": ["A1", "B2", "A1", "C3", "B2", "A1"], "days": [3, 9, 12, 2, 5, 4], "cost": [45, 120, 98, 18, 60, 52]})
r = df.groupby("ward").agg(patients=("days", "size"), avg_days=("days", "mean"), total_cost=("cost", "sum")).round(2)
F("Costs here are in thousands. We want three numbers per ward.", T("df"), P("df", df))
F("`patients=('days', 'size')`: count the rows of each ward.", T("patients=('days', 'size')"), P("report", r[["patients"]], mark=np.ones((3, 1), bool)))
F("`avg_days=('days', 'mean')`: the average stay in each ward.", T("avg_days=('days', 'mean')"), P("report", r[["patients", "avg_days"]], mark=[(0, 1), (1, 1), (2, 1)]))
F("`total_cost=('cost', 'sum')`: each ward's total cost. One `agg` call built the whole report, with readable column names.", T("total_cost=('cost', 'sum')"), P("report", r, mark=[(0, 2), (1, 2), (2, 2)]))
```

---
Your own function works too. It receives each group's values as a Series and must return one number:

```python
import pandas as pd
df = pd.DataFrame({"ward": ["A1", "B2", "A1", "C3", "B2", "A1"], "days": [3, 9, 12, 2, 5, 4]})
def share_long(s):
    return (s > 7).mean()            # share of stays over a week
print(df.groupby("ward")["days"].agg(share_long).round(2))
print(df.groupby("ward")["days"].agg(lambda s: s.max() - s.min()))     # range per ward
```

A **rate** per group is just the mean of a True/False column, because True counts as 1. This is how readmission rates, conversion rates and error rates are computed:

```python
import pandas as pd
df = pd.DataFrame({"doctor": ["Ali", "Sara", "Ali", "Omar", "Sara", "Ali", "Omar"],
                   "readmitted": [True, False, False, True, False, True, False]})
rate = df.groupby("doctor")["readmitted"].agg(rate="mean", patients="size")
print(rate.sort_values("rate", ascending=False))
```

Be careful with small groups: a doctor with 2 patients and 1 readmission has a 50% rate, which says almost nothing. Always show the group size next to a rate.

?check | Which gives each doctor's readmission rate, if `readmitted` is True/False? | `df.groupby("doctor")["readmitted"].sum()` | `df.groupby("doctor")["readmitted"].mean()` | `df.groupby("doctor")["readmitted"].size()` | `df["readmitted"].value_counts(normalize=True)` | 1 | The mean of True/False values is the share of True: the rate. sum gives a count, not a rate.

---
drill | agg

=== transform | Group values on every row
`agg` gives **one row per group**. Often you instead want each original row to carry a value from its group: "this patient's cost compared with the average in their ward". `transform` does this: it computes the group summary and broadcasts it back to every row of the group, keeping the original shape.

```python
import pandas as pd
df = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4", "P5", "P6"], "ward": ["A1", "B2", "A1", "C3", "B2", "A1"],
                   "cost": [45000, 120000, 98000, 18000, 60000, 52000]})
df["ward_avg"] = df.groupby("ward")["cost"].transform("mean").round(0)
df["vs_ward"] = (df["cost"] - df["ward_avg"]).round(0)
df["share_of_ward"] = (df["cost"] / df.groupby("ward")["cost"].transform("sum")).round(2)
print(df)
```

```anim agg gives one row per group; transform gives one value per row
df = pd.DataFrame({"ward": ["A1", "B2", "A1", "C3", "B2", "A1"], "cost": [45, 120, 98, 18, 60, 52]})
F("Six costs (in thousands) in three wards.", T("df"), P("df", df))
F("`agg('mean')` gives one row per ward: three rows.", T("df.groupby('ward')['cost'].agg('mean')"), P("agg", df.groupby("ward")["cost"].mean().round(1).to_frame(), mark=np.ones((3, 1), bool)))
F("`transform('mean')` puts each ward's mean on every row of that ward. The result has six values, lined up with the original rows.", T("df.groupby('ward')['cost'].transform('mean')"), P("df", df, hl=[(0, 0), (2, 0), (5, 0)]), O("→"), P("transform", df.groupby("ward")["cost"].transform("mean").round(1).to_frame("ward_avg"), hl=[(0, 0), (2, 0), (5, 0)]))
F("Now each row can be compared with its own ward: cost minus ward average.", T("df['cost'] - ward_avg"), P("df", df.assign(ward_avg=df.groupby("ward")["cost"].transform("mean").round(1), diff=(df["cost"] - df.groupby("ward")["cost"].transform("mean")).round(1)), mark=[(r, 3) for r in range(6)]))
```

!def transform | `df.groupby(keys)[col].transform(func)` computes a group summary and returns it on **every** row of the group, with the same index and length as the original. Use it for "compared with my group" columns: differences from the group mean, shares of the group total, filling gaps with the group median.

?check | `df` has 1,000 rows in 5 wards. How many values does `df.groupby("ward")["cost"].transform("mean")` return? | 5, one per ward | 1,000 | 1, the overall mean | 5 × 1,000 | 1 | transform returns one value per original row, so it can be added as a column; agg would return 5.

---
Three more group tools:

```python
import pandas as pd
import numpy as np
df = pd.DataFrame({"ward": ["A1", "B2", "A1", "C3", "B2", "A1"], "cost": [45000, 120000, np.nan, 18000, 60000, 52000],
                   "days": [3, 9, 12, 2, 5, 4]})
# fill each gap with its own ward's median, not the overall median
df["cost"] = df["cost"].fillna(df.groupby("ward")["cost"].transform("median"))
# rank within each ward: 1 = longest stay in that ward
df["rank_in_ward"] = df.groupby("ward")["days"].rank(ascending=False, method="min").astype(int)
print(df)
# keep only wards with at least 2 patients
print(df.groupby("ward").filter(lambda g: len(g) >= 2))
# the top row of each group: the longest stay per ward
print(df.sort_values("days", ascending=False).groupby("ward").head(1))
```

The last pattern (sort, then `groupby(...).head(n)`) gives the top n rows of every group, for example each ward's three most expensive patients.

?check | Which fills missing costs with the median cost of the patient's own ward? | `df["cost"].fillna(df["cost"].median())` | `df["cost"].fillna(df.groupby("ward")["cost"].transform("median"))` | `df.groupby("ward")["cost"].median()` | `df["cost"].fillna(df.groupby("ward")["cost"].agg("median"), axis=0)` | 1 | transform gives each row its ward's median, lined up with the rows, so fillna can use it. agg would give only one value per ward, which does not line up.

---
drill | transform

=== pivot | Pivot tables and crosstabs
A **pivot table** is a grouped summary laid out as a grid: one key down the rows, another across the columns, a summary in each cell. It is the same as `groupby` with two keys, then `unstack`, but easier to read and write:

```python
import pandas as pd
df = pd.DataFrame({"ward": ["A1", "B2", "A1", "C3", "B2", "A1", "C3", "B2"],
                   "month": ["Jan", "Jan", "Feb", "Feb", "Feb", "Mar", "Mar", "Mar"],
                   "cost": [45, 120, 98, 18, 60, 52, 30, 75]})
p = df.pivot_table(index="ward", columns="month", values="cost", aggfunc="sum", fill_value=0)
print(p)
print(p[["Jan", "Feb", "Mar"]])                     # put the months in order
print(df.pivot_table(index="ward", columns="month", values="cost", aggfunc="sum", margins=True))  # with totals
print(df.groupby(["ward", "month"])["cost"].sum().unstack(fill_value=0))   # the same grid
```

```anim A pivot table: one key down, one across
df = pd.DataFrame({"ward": ["A1", "B2", "A1", "C3", "B2", "A1"], "month": ["Jan", "Jan", "Feb", "Feb", "Feb", "Mar"], "cost": [45, 120, 98, 18, 60, 52]})
p = df.pivot_table(index="ward", columns="month", values="cost", aggfunc="sum", fill_value=0)[["Jan", "Feb", "Mar"]]
F("Costs by ward and month, one row per bill.", T("df"), P("df", df))
F("`index='ward'` puts the wards down the side; `columns='month'` puts the months across the top.", T("pivot_table(index='ward', columns='month', values='cost', aggfunc='sum')"), P("pivot", p, hl=np.zeros(p.shape, bool)))
F("Each cell is the sum of cost for that ward in that month. A1 in Feb: 98.", T("cell = sum of cost for (ward, month)"), P("pivot", p, hl=[(0, 1)]))
F("Combinations with no rows, such as C3 in January, would be NaN; `fill_value=0` shows 0.", T("fill_value=0"), P("pivot", p, mark=(p.to_numpy() == 0)))
```

`pd.crosstab` counts how often each **combination** of two categories appears, and with `normalize` turns counts into shares:

```python
import pandas as pd
df = pd.DataFrame({"ward": ["A1", "B2", "A1", "C3", "B2", "A1", "C3", "B2"],
                   "readmitted": ["no", "yes", "no", "no", "yes", "yes", "no", "no"]})
print(pd.crosstab(df["ward"], df["readmitted"]))
print(pd.crosstab(df["ward"], df["readmitted"], normalize="index").round(2))   # share within each ward
```

`normalize="index"` makes each row add up to 1, so you read "of ward B2's patients, 67% were readmitted".

!def Pivot table | A grid summary: `df.pivot_table(index=row_key, columns=col_key, values=col, aggfunc=func)` puts one key down the rows, another across the columns, and the summary of `values` for each combination in the cells. `pd.crosstab` counts combinations of two categories; `normalize="index"` turns counts into row shares.

?check | You want the share of each ward's patients who were readmitted. Which call? | `pd.crosstab(df["ward"], df["readmitted"])` | `pd.crosstab(df["ward"], df["readmitted"], normalize="index")` | `df.pivot_table(index="readmitted", values="ward")` | `pd.crosstab(df["ward"], df["readmitted"], normalize="columns")` | 1 | normalize="index" divides each row by its total, giving shares within each ward. Plain crosstab gives counts; value_counts ignores the wards.

---
drill | pivot

=== mistakes | Mistakes to watch for
- **size versus count.** size counts rows; count skips missing values.
- **Forgetting reset_index.** Group keys end up in the index; use `as_index=False` or `reset_index()` for a flat table.
- **Unnamed agg columns.** Use named aggregation: `new=(col, func)`.
- **agg where you need transform.** For a column on every row, use transform; agg gives one row per group.
- **Overall fill instead of group fill.** Fill gaps with the group's median via transform when groups differ.
- **Rates from tiny groups.** Always show the group size next to a rate.
- **Months in alphabetical order.** Reorder pivot columns, or use month numbers or periods.
- **NaN cells in pivots.** Pass `fill_value=0` when a missing combination means zero.

=== summary | Summary
| Idea | Remember |
|---|---|
| groupby | split, apply, combine; `df.groupby(key)[col].func()` |
| several keys | a list of keys gives a MultiIndex; `reset_index()` or `as_index=False` |
| size / count | rows per group / non-missing values per group |
| agg | list of functions, or named: `agg(n=("days", "size"), avg=("days", "mean"))` |
| own functions | `agg(lambda s: ...)`; rates are means of True/False |
| transform | the group value on every row; differences from the group, shares, group fills |
| more | `rank` within groups, `filter` groups, sort then `groupby(...).head(n)` |
| pivot_table | `index`, `columns`, `values`, `aggfunc`, `fill_value`, `margins` |
| crosstab | counts of two categories; `normalize="index"` for shares |

**Interview questions.** *Explain split-apply-combine.* Rows are split into groups by a key, a function is applied to each group, and the results are combined into one table. *What is the difference between agg and transform?* agg returns one row per group; transform returns a value for every original row, aligned with the input. *How do you compute a rate per group?* The mean of a boolean column within each group, shown with the group size.

=== exam | Grouping exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the hospital management report
`df` has one row per admission with columns `patient`, `ward`, `doctor`, `month`, `days`, `cost` and `readmitted` (True/False). Write these functions, none of which may change `df`:

1. `ward_report(df)`: one row per ward (wards as the index) with columns `patients` (rows), `avg_days` (rounded to 1) and `total_cost`, sorted by `total_cost`, highest first.
2. `doctor_rates(df, min_patients)`: each doctor's readmission rate (rounded to 2) as a Series, only for doctors with at least `min_patients` patients, highest rate first.
3. `with_ward_avg(df)`: a copy of `df` with a column `vs_ward`: the patient's cost minus the average cost in their ward, rounded to 0.
4. `monthly_grid(df)`: a pivot table of total cost with wards down the side and months across, missing combinations as 0.
5. `top_per_ward(df)`: for each ward, the patient id with the longest stay, as a dictionary from ward to patient.

project | report
