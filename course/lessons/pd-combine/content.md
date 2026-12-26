=== why | Data lives in several tables
A hospital does not keep everything in one file. Patients are in one table (id, name, date of birth), admissions in another (patient id, ward, dates), bills in a third, and wards in a fourth (ward code, name, capacity). This is deliberate: storing each fact once avoids contradictions. But to answer "average bill per ward name for patients over 65", you must **combine** tables.

There are three ways to combine, for three situations:

| Situation | Tool | Picture |
|---|---|---|
| tables share a key column (patient id) | `merge` (a join) | match rows side by side by key |
| tables have the same columns (January, February) | `concat` | stack one under the other |
| one table, but the wrong shape (wide vs long) | `melt`, `pivot` | turn columns into rows or back |

```python
import pandas as pd
patients = pd.DataFrame({"pid": ["P1", "P2", "P3"], "name": ["Asha", "Bilal", "Chen"], "age": [34, 71, 58]})
admissions = pd.DataFrame({"pid": ["P1", "P2", "P2", "P4"], "ward": ["A1", "B2", "C3", "A1"], "cost": [45000, 120000, 98000, 18000]})
print(admissions.merge(patients, on="pid", how="left"))
jan = pd.DataFrame({"ward": ["A1", "B2"], "cost": [45, 120]})
feb = pd.DataFrame({"ward": ["A1", "C3"], "cost": [98, 18]})
print(pd.concat([jan, feb], ignore_index=True))
```

?check | You have January's and February's sales, with the same columns. Which tool combines them? | `merge`, joining on the product column | `concat`, stacking one under the other | `melt`, turning columns into rows | `pivot`, spreading months across | 1 | Tables with the same columns are stacked with concat. merge matches rows from different tables by a key.

=== merge | Merging tables on a key
`left.merge(right, on="key", how=...)` lines up rows that have the same key value and puts their columns side by side. The `how` argument decides what happens to keys found in only one table:

| how | Keeps | Missing values |
|---|---|---|
| `"inner"` (default) | only keys in **both** tables | none from the join |
| `"left"` | every row of the left table | NaN where the right has no match |
| `"right"` | every row of the right table | NaN where the left has no match |
| `"outer"` | every key from either table | NaN on whichever side is missing |

```python
import pandas as pd
adm = pd.DataFrame({"pid": ["P1", "P2", "P4"], "ward": ["A1", "B2", "A1"]})
pat = pd.DataFrame({"pid": ["P1", "P2", "P3"], "age": [34, 71, 58]})
for how in ["inner", "left", "right", "outer"]:
    print(how)
    print(adm.merge(pat, on="pid", how=how))
```

```anim Inner, left and outer joins
adm = pd.DataFrame({"pid": ["P1", "P2", "P4"], "ward": ["A1", "B2", "A1"]}); pat = pd.DataFrame({"pid": ["P1", "P2", "P3"], "age": [34, 71, 58]})
F("Admissions (left) and patients (right). P1 and P2 are in both; P4 has no patient record; P3 has no admission.", T("adm.merge(pat, on='pid', how=...)"), P("adm", adm, hl=[(0, 0), (1, 0)]), P("pat", pat, hl=[(0, 0), (1, 0)]))
F("`how='inner'` keeps only keys found in both tables: P1 and P2.", T("how='inner'"), P("inner", adm.merge(pat, on="pid", how="inner"), mark=np.ones((2, 3), bool)))
F("`how='left'` keeps every admission. P4 has no match, so its age is NaN.", T("how='left'"), P("left", adm.merge(pat, on="pid", how="left"), hl=[(2, 2)], mark=[(0, 0), (1, 0), (2, 0)]))
F("`how='outer'` keeps every key from either table: P4 has no age, P3 has no ward.", T("how='outer'"), P("outer", adm.merge(pat, on="pid", how="outer"), hl=[(2, 1), (3, 2)]))
```

!def merge (join) | `left.merge(right, on=key, how=...)` matches rows of two tables by equal key values and joins their columns. `inner` keeps keys in both, `left` keeps all left rows, `right` all right rows, `outer` all keys. Unmatched cells become NaN. Use `left_on`/`right_on` when the key columns have different names.

?check | Every admission must stay in the result, even if the patient record is missing. Which `how`? | `"inner"`, the default join | `"left"`, with admissions as the left table | `"right"`, with admissions as the left table | `"outer"`, which keeps everything | 1 | A left join keeps every row of the left table. inner would drop admissions without a patient record.

---
When the key columns have different names, use `left_on` and `right_on`. When both tables have a column with the same name that is not the key, pandas adds suffixes `_x` and `_y`; choose clearer ones with `suffixes`:

```python
import pandas as pd
adm = pd.DataFrame({"patient_id": ["P1", "P2"], "date": ["2026-03-01", "2026-03-02"], "ward": ["A1", "B2"]})
pat = pd.DataFrame({"pid": ["P1", "P2"], "date": ["1991-05-12", "1955-01-30"]})
m = adm.merge(pat, left_on="patient_id", right_on="pid", suffixes=("_admitted", "_born"))
print(m)
wards = pd.DataFrame({"code": ["A1", "B2"], "ward_name": ["Cardiology", "Surgery"]})
print(m.merge(wards, left_on="ward", right_on="code").drop(columns=["pid", "code"]))
```

`indicator=True` adds a `_merge` column saying where each row came from (`both`, `left_only`, `right_only`). It is the quickest way to find records that failed to match:

```python
import pandas as pd
adm = pd.DataFrame({"pid": ["P1", "P2", "P4"], "ward": ["A1", "B2", "A1"]})
pat = pd.DataFrame({"pid": ["P1", "P2", "P3"], "age": [34, 71, 58]})
m = adm.merge(pat, on="pid", how="outer", indicator=True)
print(m)
print(m["_merge"].value_counts())
print(m.loc[m["_merge"] == "left_only", "pid"].tolist(), "have no patient record")
```

?check | After `adm.merge(pat, on="pid", how="outer", indicator=True)`, what does `_merge == "right_only"` mean? | The admission has no patient record | The patient has no admission | The row matched in both tables | The key was missing in both | 1 | right_only rows come only from the right table (patients): patients with no matching admission.

---
The most dangerous merge bug is **row multiplication**. If a key appears several times on **both** sides, every pair is matched: 3 rows × 2 rows for the same key give 6. Totals then silently double or triple.

```python
import pandas as pd
adm = pd.DataFrame({"pid": ["P1", "P1", "P1"], "cost": [100, 200, 300]})
notes = pd.DataFrame({"pid": ["P1", "P1"], "note": ["allergy", "diabetic"]})
m = adm.merge(notes, on="pid")
print(len(adm), "×", len(notes), "→", len(m), "rows")
print(adm["cost"].sum(), "became", m["cost"].sum())
try:
    adm.merge(notes, on="pid", validate="many_to_one")
except Exception as e:
    print(type(e).__name__, ":", str(e)[:60])
```

`validate` makes pandas check your assumption and stop with an error if it is false: `"one_to_one"` (each key once on both sides), `"many_to_one"` (the right side has each key once, the usual case when adding details from a lookup table), `"one_to_many"`. Also compare `len()` before and after every merge.

```anim A key repeated on both sides multiplies rows
adm = pd.DataFrame({"pid": ["P1", "P1", "P1"], "cost": [100, 200, 300]}); notes = pd.DataFrame({"pid": ["P1", "P1"], "note": ["allergy", "diabetic"]})
F("Three bills for P1, and two notes for P1. Both tables repeat the key.", T("adm.merge(notes, on='pid')"), P("adm", adm), P("notes", notes))
F("Each of the 3 bills is matched with each of the 2 notes: 3 × 2 = 6 rows.", T("len(result)   # 6"), P("result", adm.merge(notes, on="pid"), hl=np.ones((6, 3), bool)))
F("Every bill now appears twice, so the total cost doubles from 600 to 1200. No error is raised.", T("result['cost'].sum()   # 1200, not 600"), P("result", adm.merge(notes, on="pid"), hl=[(r, 1) for r in range(6)]), O("sum →"), P("", 1200, hl=True))
```

!def Row multiplication | When a key appears several times in both tables, merge returns every pair: m rows × n rows for that key. Totals inflate without any error. Guard against it with `validate="many_to_one"` (or the relationship you expect) and by comparing row counts before and after.

?check | A left table of 1,000 admissions is merged with a ward lookup table. The result has 1,240 rows. What most likely happened? | The merge added rows for the missing wards | Some ward codes repeat in the lookup table | 240 admissions had no ward and were copied | The left join removed the duplicate rows | 1 | A lookup table should have each key once. Repeated codes multiply the matching admissions. validate="many_to_one" would catch this.

---
drill | merge

=== concat | Stacking tables
`pd.concat(list_of_tables)` stacks tables **under each other**. Columns are matched by name; a column missing from one table is filled with NaN. `ignore_index=True` gives a fresh 0, 1, 2 index; `keys` labels where each part came from.

```python
import pandas as pd
jan = pd.DataFrame({"ward": ["A1", "B2"], "cost": [45, 120]})
feb = pd.DataFrame({"ward": ["A1", "C3"], "cost": [98, 18], "note": ["", "late"]})
print(pd.concat([jan, feb]))                         # old index labels repeat: 0, 1, 0, 1
print(pd.concat([jan, feb], ignore_index=True))      # 0, 1, 2, 3; jan has no note: NaN
both = pd.concat([jan, feb], keys=["Jan", "Feb"], names=["month", None]).reset_index(level="month")
print(both)
```

```anim concat stacks tables, matching columns by name
jan = pd.DataFrame({"ward": ["A1", "B2"], "cost": [45, 120]}); feb = pd.DataFrame({"ward": ["A1", "C3"], "cost": [98, 18], "note": ["ok", "late"]})
F("January and February. February has an extra column, note.", T("pd.concat([jan, feb], ignore_index=True)"), P("jan", jan), P("feb", feb))
c = pd.concat([jan, feb], ignore_index=True)
F("concat puts February's rows under January's. ward and cost line up by name.", T("pd.concat([jan, feb], ignore_index=True)"), P("result", c, hl=[(r, c2) for r in (0, 1) for c2 in (0, 1)], mark=[(r, c2) for r in (2, 3) for c2 in (0, 1, 2)]))
F("January has no note column, so its rows get NaN there. `ignore_index=True` gave the rows a fresh index 0 to 3.", T("NaN where a table lacks a column"), P("result", c, hl=[(0, 2), (1, 2)]))
```

`axis=1` puts tables **side by side**, lined up by index. This is less common, because `merge` is usually clearer for side-by-side work, but it is useful for Series that share an index:

```python
import pandas as pd
cost = pd.Series({"A1": 140, "B2": 120}, name="cost")
beds = pd.Series({"A1": 20, "B2": 12, "C3": 8}, name="beds")
print(pd.concat([cost, beds], axis=1))        # C3 has no cost: NaN
```

As with NumPy, do not concatenate inside a loop. Collect the pieces in a list and call `pd.concat` once:

```python
import pandas as pd
import io
files = {"jan": "ward,cost\nA1,45\nB2,120\n", "feb": "ward,cost\nA1,98\n", "mar": "ward,cost\nC3,30\n"}
parts = []
for month, text in files.items():
    part = pd.read_csv(io.StringIO(text))
    part["month"] = month
    parts.append(part)
year = pd.concat(parts, ignore_index=True)
print(year)
```

?check | `pd.concat([a, b])` gives an index of 0, 1, 2, 0, 1. How do you get 0 to 4? | Sort the result with `sort_index()` | Pass `ignore_index=True` | Use `merge` instead of concat | Pass `axis=1` to stack sideways | 1 | concat keeps each table's own index labels; ignore_index=True numbers the result afresh.

---
drill | concat

=== reshape | Wide and long tables
The same data can be laid out two ways. **Wide**: one row per item, one column per measurement or period (easy for people to read). **Long** (or "tidy"): one row per item **and** measurement, with a column saying which measurement it is (easy for computers: groupby, charts, models).

| Wide | | | | Long | | |
|---|---|---|---|---|---|---|
| ward | Jan | Feb | | ward | month | cost |
| A1 | 45 | 98 | | A1 | Jan | 45 |
| B2 | 120 | 60 | | A1 | Feb | 98 |
| | | | | B2 | Jan | 120 |
| | | | | B2 | Feb | 60 |

`melt` turns wide into long; `pivot` (or `pivot_table`) turns long into wide.

```python
import pandas as pd
wide = pd.DataFrame({"ward": ["A1", "B2"], "Jan": [45, 120], "Feb": [98, 60], "Mar": [52, 75]})
long = wide.melt(id_vars="ward", var_name="month", value_name="cost")
print(long)
print(long.groupby("month")["cost"].sum())        # easy once the data is long
back = long.pivot(index="ward", columns="month", values="cost")
print(back[["Jan", "Feb", "Mar"]])
```

```anim melt turns columns into rows
wide = pd.DataFrame({"ward": ["A1", "B2"], "Jan": [45, 120], "Feb": [98, 60]})
long = wide.melt(id_vars="ward", var_name="month", value_name="cost")
F("A wide table: one row per ward, one column per month.", T("wide"), P("wide", wide))
F("`melt(id_vars='ward')` keeps ward as it is and turns every other column into rows. Each month column becomes a value in a new `month` column.", T("wide.melt(id_vars='ward', var_name='month', value_name='cost')"), P("wide", wide, hl=[(0, 1), (1, 1)]), O("→"), P("long", long, hl=[(0, 1), (1, 1), (0, 2), (1, 2)]))
F("February's column becomes the next two rows. Two wards × two months give four rows.", T("4 rows: one per ward and month"), P("wide", wide, mark=[(0, 2), (1, 2)]), O("→"), P("long", long, mark=[(2, 1), (3, 1), (2, 2), (3, 2)]))
F("`long.pivot(index='ward', columns='month', values='cost')` turns it back into the wide table.", T("long.pivot(index='ward', columns='month', values='cost')"), P("back", long.pivot(index="ward", columns="month", values="cost")[["Jan", "Feb"]], mark=np.ones((2, 2), bool)))
```

!def melt and pivot | `df.melt(id_vars, var_name, value_name)` turns a wide table (one column per measurement) into a long one (one row per item and measurement). `df.pivot(index, columns, values)` does the reverse. Long tables suit groupby, charts and models; wide tables suit reading.

?check | A table has columns `patient`, `hr_mon`, `hr_tue`, `hr_wed`. You want one row per patient and day. Which call? | `df.pivot(index="patient", columns="hr_mon")` | `df.melt(id_vars="patient", var_name="day", value_name="hr")` | `pd.concat([df["hr_mon"], df["hr_tue"], df["hr_wed"]], axis=1)` | `df.groupby("patient")[["hr_mon", "hr_tue"]].sum()` | 1 | melt keeps patient and turns the three day columns into rows, with the day name in a new column.

---
`pivot` needs each (index, column) pair to appear **once**; if a pair repeats, it raises *"Index contains duplicate entries"*. Then use `pivot_table` with an `aggfunc`, which combines the repeats (lesson 5):

```python
import pandas as pd
long = pd.DataFrame({"ward": ["A1", "A1", "B2"], "month": ["Jan", "Jan", "Jan"], "cost": [45, 30, 120]})
try:
    long.pivot(index="ward", columns="month", values="cost")
except ValueError as e:
    print("ValueError:", e)
print(long.pivot_table(index="ward", columns="month", values="cost", aggfunc="sum"))
```

`stack` and `unstack` move a level between the columns and the index. `unstack` is the one you will use most, to spread the inner group of a two-key groupby across columns:

```python
import pandas as pd
df = pd.DataFrame({"ward": ["A1", "A1", "B2", "B2"], "sex": ["F", "M", "F", "M"], "days": [4, 6, 9, 7]})
g = df.groupby(["ward", "sex"])["days"].mean()
print(g.unstack())          # sex across the columns
print(g.unstack().stack())  # and back
```

?check | `long.pivot(index="ward", columns="month", values="cost")` raises "Index contains duplicate entries". What should you use? | `long.melt()`, which removes duplicates | `long.pivot_table(..., aggfunc="sum")` | `pd.concat([long, long])` | `long.pivot()` with `ignore_index=True` | 1 | pivot needs each ward and month pair once. pivot_table combines repeated pairs with the aggfunc.

---
drill | reshape

=== mistakes | Mistakes to watch for
- **The default inner join drops rows.** Choose `how` on purpose; usually `left` from the main table.
- **Row multiplication.** Duplicated keys on both sides multiply rows; use `validate` and compare `len()` before and after.
- **Keys that look equal but are not.** "P1" and "P1 ", or "p1": clean keys (lesson 3) before merging; also check both keys have the same dtype (a number 1 never matches the text "1").
- **_x and _y columns.** Give `suffixes`, or drop the duplicated column first.
- **Repeated index after concat.** Pass `ignore_index=True`.
- **concat in a loop.** Collect pieces in a list, concat once.
- **pivot with repeated pairs.** Use `pivot_table` with an `aggfunc`.
- **Wide data for groupby.** Melt it to long first.

=== summary | Summary
| Idea | Remember |
|---|---|
| merge | `left.merge(right, on=key, how=...)`; inner, left, right, outer |
| other keys | `left_on`, `right_on`, `suffixes` |
| checking | `indicator=True` and `_merge`; `validate="many_to_one"`; `len()` before and after |
| concat | `pd.concat([a, b], ignore_index=True)`; `keys=` to label; `axis=1` for side by side |
| wide → long | `melt(id_vars, var_name, value_name)` |
| long → wide | `pivot(index, columns, values)`; `pivot_table(..., aggfunc)` when pairs repeat |
| stack / unstack | move a level between index and columns |

**Interview questions.** *What is the difference between an inner and a left join?* Inner keeps only keys present in both tables; left keeps every row of the left table, with NaN where the right has no match. *Why might a merge increase the number of rows?* A key appears more than once on both sides, so every pair is returned; validate the relationship. *What is tidy (long) data?* One row per observation and one column per variable, which suits grouping and plotting.

=== exam | Combining tables exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: one table from four
The hospital's data is in four tables: `patients` (`pid`, `age`), `admissions` (`pid`, `ward`, `cost`), `wards` (`code`, `ward_name`) and a wide table `monthly` (`ward`, then one column per month of costs). Write these functions:

1. `full(admissions, patients, wards)`: every admission, with the patient's age and the ward's name added (`left` joins; ward `code` matches admission `ward`; drop the extra `code` column). Use `validate="many_to_one"` on both joins.
2. `unmatched(admissions, patients)`: the sorted list of patient ids in admissions that have no patient record.
3. `year(parts)`: `parts` is a dictionary from month name to a table of that month's admissions; return one table with a `month` column added and a fresh index.
4. `to_long(monthly)`: the monthly table in long form, with columns `ward`, `month`, `cost`.
5. `to_wide(long)`: back to one row per ward (wards as the index) and one column per month.

project | joins
