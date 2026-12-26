=== why | Asking a table questions
Most analysis is a sequence of questions to a table. Which patients are over 65? What were the costs in ward B2? Who are the ten longest stays? What is patient P0042's record? Every one of these is **selection**: choosing some columns, some rows, or both.

pandas has several ways to select, and knowing which to use, and why, is what separates code that works from code that works by accident. This lesson covers them in order:

| Tool | Selects by | Example |
|---|---|---|
| `df["col"]`, `df[["a", "b"]]` | column names | `df["age"]` |
| `df.loc[rows, cols]` | **labels**: index labels and column names | `df.loc["P2", "age"]` |
| `df.iloc[rows, cols]` | **positions**: 0, 1, 2 ... | `df.iloc[0, 2]` |
| `df[mask]`, `df.loc[mask, cols]` | conditions | `df[df["age"] > 65]` |
| `df.query("...")` | a condition written as text | `df.query("age > 65")` |
| `sort_values`, `nlargest` | order | `df.nlargest(10, "days")` |

```python
import pandas as pd
df = pd.DataFrame({"ward": ["A1", "B2", "A1", "C3", "B2"],
                   "age": [34, 71, 58, 29, 80],
                   "days": [3, 9, 12, 2, 5]},
                  index=["P1", "P2", "P3", "P4", "P5"])
print(df[["ward", "days"]])
print(df.loc["P2"])
print(df[df["age"] > 50])
print(df.sort_values("days", ascending=False).head(2))
```

?check | Which tool selects rows by their index labels, such as patient ids? | `df.iloc[...]`, which takes positions | `df.loc[...]` | `df.query(...)`, which takes text | `df[...]` with a number | 1 | loc works with labels: the index labels for rows and the names for columns. iloc works with positions.

=== cols | Selecting columns
Square brackets with a **name** give one column, as a Series. Square brackets with a **list of names** give a DataFrame with those columns, in the order you list them. The double brackets are a list inside the selection brackets.

```python
import pandas as pd
df = pd.DataFrame({"patient": ["P1", "P2", "P3"], "ward": ["A1", "B2", "A1"],
                   "age": [34, 71, 58], "days": [3, 9, 12]})
ages = df["age"]                 # a Series
print(type(ages).__name__, ages.tolist())
sub = df[["patient", "days"]]    # a DataFrame
print(type(sub).__name__)
print(sub)
print(df[["age"]].shape, df["age"].shape)    # (3, 1) table vs (3,) column
```

```anim One name gives a Series, a list of names gives a table
df = pd.DataFrame({"patient": ["P1", "P2", "P3"], "ward": ["A1", "B2", "A1"], "age": [34, 71, 58], "days": [3, 9, 12]})
F("A table with four columns.", T("df"), P("df", df))
F("`df['age']` takes one column out as a Series: a single column of values with the same index.", T("df['age']   # Series, shape (3,)"), P("df", df, hl=[(r, 2) for r in range(3)]), O("→"), P("Series", df["age"], mark=np.ones((3, 1), bool)))
F("`df[['patient', 'days']]` uses a list of names. The result is a smaller DataFrame, with the columns in the order listed.", T("df[['patient', 'days']]   # DataFrame, shape (3, 2)"), P("df", df, hl=[(r, c) for r in range(3) for c in (0, 3)]), O("→"), P("DataFrame", df[["patient", "days"]], mark=np.ones((3, 2), bool)))
F("`df[['days', 'patient']]` lists them the other way round, so the columns come out reordered. This is how you reorder columns.", T("df[['days', 'patient']]"), P("reordered", df[["days", "patient"]], mark=np.ones((3, 2), bool)))
```

You will also see **attribute access**, `df.age`. It is shorter, but only works when the name is a valid Python name (no spaces, not a method name like `count` or `size`), and it cannot create a column. Square brackets always work, so prefer them in real code.

?check | What does `df[["age"]]` return? | A Series, the same as `df["age"]` | A DataFrame with one column | A Python list of the ages | A KeyError, because of the double brackets | 1 | A list of names, even a list of one, returns a DataFrame. A single name returns a Series.

---
Asking for a column that does not exist raises a `KeyError` that names the missing column. The usual causes are a typo, wrong capitals, or a stray space in the file's header:

```python
import pandas as pd
df = pd.DataFrame({"Age ": [34, 71], "ward": ["A1", "B2"]})   # note the space after Age
print(df.columns.tolist())
try:
    df["Age"]
except KeyError as e:
    print("KeyError:", e)
df.columns = df.columns.str.strip().str.lower()     # tidy every column name at once
print(df.columns.tolist(), df["age"].tolist())
```

The last line tidies every column name at once: lesson 3 explains the `.str` tools. Other column tools:

```python
import pandas as pd
df = pd.DataFrame({"patient": ["P1", "P2"], "age": [34, 71], "days": [3, 9], "cost": [45000, 120000]})
print(df.drop(columns=["cost"]))                       # all but some
print(df.rename(columns={"days": "stay_days"}).columns.tolist())
print(df.select_dtypes("number").columns.tolist())     # only numeric columns
print(df.filter(like="a").columns.tolist())            # names containing "a"
```

`drop`, `rename` and most other methods return a **new** table and leave the original unchanged, unless you assign the result back (`df = df.drop(...)`).

?check | After `df.drop(columns=["cost"])` on its own line, does `df` still have a cost column? | No: drop removes it from df for good | Yes: drop returns a new table | Only until the next line of code runs | It depends on the type of the cost column | 1 | drop returns a new DataFrame. To keep the change, assign it: df = df.drop(columns=["cost"]).

---
drill | cols

=== locs | loc and iloc
For rows, or rows and columns together, use `loc` or `iloc`. Both take `[rows, columns]`, like a NumPy array.

- `loc` uses **labels**: the index labels for rows, the column names for columns. A label slice **includes** its end.
- `iloc` uses **positions**: 0, 1, 2, ... for both. A position slice **excludes** its end, as in Python.

```python
import pandas as pd
df = pd.DataFrame({"ward": ["A1", "B2", "A1", "C3"], "age": [34, 71, 58, 29], "days": [3, 9, 12, 2]},
                  index=["P1", "P2", "P3", "P4"])
print(df.loc["P2"])                      # one row by label (a Series)
print(df.loc["P2", "age"])               # one value
print(df.loc[["P1", "P4"], ["ward", "days"]])
print(df.loc["P2":"P3"])                 # label slice: P3 is included
print(df.iloc[0])                        # first row by position
print(df.iloc[1:3, 0:2])                 # positions 1-2, columns 0-1: end excluded
print(df.iloc[-1, -1])                   # last row, last column
```

```anim loc uses labels and includes the end; iloc uses positions and excludes it
df = pd.DataFrame({"ward": ["A1", "B2", "A1", "C3"], "age": [34, 71, 58, 29], "days": [3, 9, 12, 2]}, index=["P1", "P2", "P3", "P4"])
F("Four patients, with patient ids as the index. Their positions are 0 to 3.", T("df"), P("df", df))
F("`df.loc['P2', 'age']` finds the row labelled P2 and the column named age: 71.", T("df.loc['P2', 'age']"), P("df", df, hl=[(1, 1)]), O("→"), P("value", 71, mark=True))
F("`df.loc['P2':'P3']` is a label slice. Unlike Python slices, it includes P3.", T("df.loc['P2':'P3']   # 2 rows"), P("df", df, hl=[(r, c) for r in (1, 2) for c in range(3)]))
F("`df.iloc[1:3]` uses positions 1 and 2: the same rows here, because position 3 is excluded.", T("df.iloc[1:3]   # positions 1, 2"), P("df", df, hl=[(r, c) for r in (1, 2) for c in range(3)]))
F("`df.iloc[0, 2]` is position 0 down and position 2 across: P1's days, 3.", T("df.iloc[0, 2]"), P("df", df, hl=[(0, 2)]), O("→"), P("value", 3, mark=True))
```

!def loc and iloc | `df.loc[rows, cols]` selects by label (index labels and column names); label slices include the end. `df.iloc[rows, cols]` selects by integer position; slices exclude the end. Each part can be one item, a list, a slice or (for loc) a boolean mask; `:` means all.

?check | The index is `["P1", "P2", "P3", "P4"]`. How many rows does `df.loc["P1":"P3"]` have? | 2, because the end is excluded | 3 | 4, because loc ignores slices | 1, because it takes P1 only | 1 | Label slices with loc include both ends: P1, P2 and P3.

---
With the default 0, 1, 2 index, labels and positions look the same, which hides the difference until the index changes. After sorting or filtering, the labels stay with their rows while positions start again from 0:

```python
import pandas as pd
df = pd.DataFrame({"name": ["Asha", "Bilal", "Chen", "Dana"], "age": [34, 71, 58, 29]})
old = df.sort_values("age", ascending=False)
print(old)
print(old.loc[0, "name"])     # the row whose LABEL is 0: Asha, now third
print(old.iloc[0]["name"])    # the row at POSITION 0: the oldest, Bilal
print(old.reset_index(drop=True).loc[0, "name"])   # fresh 0, 1, 2 labels
```

This is the most common pandas bug in beginners' code. Rule: use `iloc` when you mean "the first row", `loc` when you mean "the row for P2", and `reset_index(drop=True)` when you want the labels to be 0, 1, 2 again.

For a single value, `df.at["P2", "age"]` and `df.iat[1, 1]` are faster versions of `loc` and `iloc`, worth using inside loops.

?check | After `df.sort_values("age")`, which gives the row that is now first? | `df.loc[0]`, the row labelled 0 | `df.iloc[0]` | `df.at[0]`, the fast version | `df[0]`, the first item | 1 | iloc takes positions, so iloc[0] is whatever row is now at the top. loc[0] finds the row whose label is 0, wherever it moved.

---
drill | locs

=== filter | Filtering rows with conditions
A comparison on a column gives a boolean Series, one True or False per row. Using it inside `df[...]` keeps the rows where it is True. This is the same mask idea as in NumPy lesson 2, and it is the way you will filter tables every day.

```python
import pandas as pd
df = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4", "P5"], "ward": ["A1", "B2", "A1", "C3", "B2"],
                   "age": [34, 71, 58, 29, 80], "temp": [36.8, 38.6, 37.1, 39.2, 37.9]})
old = df["age"] > 65
print(old.tolist())
print(df[old])
print(df[df["temp"] >= 38]["patient"].tolist())
print(df.loc[df["ward"] == "B2", ["patient", "age"]])      # rows by condition, chosen columns
print(len(df[df["age"] > 65]), (df["age"] > 65).sum(), (df["age"] > 65).mean())
```

```anim Filtering a table with a condition
df = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4", "P5"], "ward": ["A1", "B2", "A1", "C3", "B2"], "age": [34, 71, 58, 29, 80]})
m = df["age"] > 65
F("Five patients. We want those over 65.", T("df"), P("df", df))
F("`df['age'] > 65` compares every age with 65 and gives one True or False per row.", T("mask = df['age'] > 65"), P("df", df, hl=[(r, 2) for r in range(5)]), O("> 65"), P("mask", m.to_frame("mask"), mark=m.to_numpy().reshape(-1, 1)))
F("`df[mask]` keeps the rows where the mask is True. The index labels 1 and 4 travel with their rows.", T("df[mask]"), P("df", df, hl=[(r, c) for r in (1, 4) for c in range(3)]), O("→"), P("df[mask]", df[m], mark=np.ones((2, 3), bool)))
F("`df.loc[mask, 'patient']` filters the rows and picks a column in one step.", T("df.loc[mask, 'patient']"), P("result", df.loc[m, "patient"], mark=np.ones((2, 1), bool)))
```

---
Combine conditions with `&` (and), `|` (or) and `~` (not), with **brackets round each condition**, exactly as in NumPy:

```python
import pandas as pd
df = pd.DataFrame({"ward": ["A1", "B2", "A1", "C3", "B2"], "age": [34, 71, 58, 29, 80], "temp": [36.8, 38.6, 37.1, 39.2, 37.9]})
print(df[(df["ward"] == "B2") & (df["age"] > 75)])
print(df[(df["temp"] >= 39) | (df["age"] >= 80)])
print(df[~(df["ward"] == "A1")])
```

Two helpers make common conditions shorter and clearer:

```python
import pandas as pd
df = pd.DataFrame({"ward": ["A1", "B2", "A1", "C3", "B2"], "age": [34, 71, 58, 29, 80], "name": ["Asha Khan", "Bilal Ahmed", "Chen Li", "Dana Khan", "Emeka Obi"]})
print(df[df["ward"].isin(["A1", "C3"])])          # one of several values
print(df[df["age"].between(30, 60)])              # inclusive range
print(df[df["name"].str.contains("Khan")])        # text contains (lesson 3)
print(df[~df["ward"].isin(["A1"])])               # not one of
```

!def Boolean filtering | `df[condition]` keeps the rows where a boolean Series is True. Build conditions with comparisons, `isin`, `between` and `str.contains`; combine them with `&`, `|`, `~`, with brackets round each one. `df.loc[condition, cols]` filters rows and selects columns together.

?check | Which keeps patients in ward A1 or C3? | `df[df["ward"] == "A1" or "C3"]` | `df[df["ward"].isin(["A1", "C3"])]` | `df[df["ward"] == ["A1", "C3"]]` | `df[df["ward"].between("A1", "C3")]` | 1 | isin tests each value against a list. `== "A1" or "C3"` is not valid for a Series, and between would also include B2.

---
`df.query()` writes the condition as text, which reads well for long conditions. Column names are used bare; Python variables are written with `@`:

```python
import pandas as pd
df = pd.DataFrame({"ward": ["A1", "B2", "A1", "C3", "B2"], "age": [34, 71, 58, 29, 80], "days": [3, 9, 12, 2, 5]})
limit = 60
print(df.query("age > @limit and ward == 'B2'"))
print(df.query("days >= 5 or ward in ['C3']"))
```

Inside `query` you can write `and`, `or` and `not`, because pandas parses the text itself. Column names with spaces need backticks: ``df.query("`stay days` > 3")``.

?check | Inside `df.query("...")`, how do you use a Python variable named `limit`? | `{limit}`, as in an f-string | `@limit` | `$limit`, as in a shell | `limit` with no mark | 1 | query looks up names prefixed with @ in your Python variables; bare names are columns.

---
drill | filter

=== sort | Sorting and top values
`sort_values` orders rows by one or more columns. It returns a new table; the index labels move with their rows.

```python
import pandas as pd
df = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4", "P5"], "ward": ["B2", "A1", "B2", "A1", "C3"],
                   "days": [3, 9, 12, 9, 2], "cost": [45000, 120000, 98000, 60000, 18000]})
print(df.sort_values("days"))                                   # shortest first
print(df.sort_values("days", ascending=False))                  # longest first
print(df.sort_values(["ward", "days"], ascending=[True, False]))  # by ward, then longest stay within ward
print(df.sort_index(ascending=False).head(2))                   # by the index
```

```anim Sorting by two columns
df = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4", "P5"], "ward": ["B2", "A1", "B2", "A1", "C3"], "days": [3, 9, 12, 7, 2]})
F("Five patients in three wards.", T("df"), P("df", df))
F("Sorted by ward first: A1 rows, then B2, then C3. Within a ward the order is not decided yet.", T("df.sort_values('ward')"), P("by ward", df.sort_values("ward", kind="stable"), hl=[(0, 1), (1, 1)]))
F("Adding days, descending, sorts within each ward: in A1 the 9-day stay comes before the 7-day stay; in B2, 12 before 3.", T("df.sort_values(['ward', 'days'], ascending=[True, False])"), P("by ward, then days", df.sort_values(["ward", "days"], ascending=[True, False]), mark=[(0, 2), (1, 2), (2, 2), (3, 2)]))
```

`nlargest` and `nsmallest` give the top or bottom rows by a column, without sorting everything. With ties, `keep="all"` keeps every tied row:

```python
import pandas as pd
df = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4", "P5"], "days": [3, 9, 12, 9, 2]})
print(df.nlargest(2, "days"))
print(df.nlargest(2, "days", keep="all"))     # the tie for second place
print(df.nsmallest(1, "days"))
print(df["days"].rank(ascending=False, method="min").tolist())   # 1 = longest
```

`rank` gives each row its place; `method="min"` gives tied rows the same, best place, as in a sports table.

?check | Which gives the 5 most expensive admissions? | `df.sort_values("cost").head(5)`, the first five | `df.nlargest(5, "cost")` | `df["cost"].max(5)` | `df.sort_values("cost")[:5]`, the top five rows | 1 | nlargest picks the largest values. sort_values sorts ascending by default, so head(5) gives the cheapest; you would need ascending=False.

---
drill | sort

=== set | Changing values safely
To change values in a table, select with `loc` on the **left** of `=`. With a condition, this updates only the matching rows:

```python
import pandas as pd
df = pd.DataFrame({"patient": ["P1", "P2", "P3"], "ward": ["A1", "B2", "A1"], "temp": [36.8, 41.9, 37.1]})
df.loc[df["patient"] == "P2", "ward"] = "ICU"     # move a patient
df.loc[df["temp"] > 41, "temp"] = 41.0            # cap impossible readings
df.loc["new"] = ["P4", "C3", 37.5]                # add a row with a new label
print(df)
```

The safe pattern is one `loc` with the row condition and the column together. The **unsafe** pattern is **chained indexing**: selecting in two steps, then assigning.

```python
import pandas as pd
df = pd.DataFrame({"ward": ["A1", "B2"], "temp": [36.8, 41.9]})
import warnings
warnings.simplefilter("ignore")            # hide the warning so you can see the result
df[df["temp"] > 41]["temp"] = 41.0         # chained: first a filtered copy, then a change to the copy
print(df)                                  # unchanged!
```

`df[df["temp"] > 41]` makes a new table, and the assignment changes that new table, which is then thrown away. pandas 2 prints a `SettingWithCopyWarning`; pandas 3 never changes the original this way. Either way the fix is the same: `df.loc[df["temp"] > 41, "temp"] = 41.0`.

```anim Why chained assignment does nothing
df = pd.DataFrame({"ward": ["A1", "B2", "C3"], "temp": [36.8, 41.9, 42.3]})
F("We want to cap temperatures above 41.", T("df"), P("df", df, hl=[(1, 1), (2, 1)]))
F("`df[df['temp'] > 41]` builds a new, filtered table: a copy of two rows.", T("tmp = df[df['temp'] > 41]"), P("df", df), O("copy →"), P("tmp", df[df["temp"] > 41], hl=np.ones((2, 2), bool)))
F("`['temp'] = 41.0` then changes the copy. The copy is thrown away, and `df` is untouched.", T("df[df['temp'] > 41]['temp'] = 41.0"), P("df (unchanged)", df, hl=[(1, 1), (2, 1)]), O("≠"), P("thrown away", pd.DataFrame({"ward": ["B2", "C3"], "temp": [41.0, 41.0]}, index=[1, 2]), mark=[(0, 1), (1, 1)]))
d2 = df.copy(); d2.loc[d2["temp"] > 41, "temp"] = 41.0
F("One `loc` with the condition and the column changes `df` itself.", T("df.loc[df['temp'] > 41, 'temp'] = 41.0"), P("df", d2, mark=[(1, 1), (2, 1)]))
```

!def Chained assignment | Assigning through two selections in a row, as in `df[cond]["col"] = v`. The first selection makes a copy, so the change is lost. Always assign with one `loc`: `df.loc[cond, "col"] = v`. When you want a separate table to change, make it explicit with `.copy()`.

?check | Which line actually changes `df`? | `df[df["age"] > 65]["group"] = "older"` | `df.loc[df["age"] > 65, "group"] = "older"` | `df["group"][df["age"] > 65] = "older"` | `df[df["age"] > 65].loc[:, "group"] = "older"` | 1 | Only a single loc with the condition and the column writes into df. The others change a temporary copy.

---
When you take a part of a table to work on separately, say so with `.copy()`. Then changing it never affects the original, and no warning appears:

```python
import pandas as pd
df = pd.DataFrame({"ward": ["A1", "B2", "A1"], "days": [3, 9, 12]})
a1 = df[df["ward"] == "A1"].copy()
a1["days"] = a1["days"] * 24          # hours, in the copy only
print(a1)
print(df)                             # unchanged, as intended
```

---
drill | set

=== mistakes | Mistakes to watch for
- **One bracket vs two.** `df["a"]` is a Series; `df[["a"]]` is a DataFrame.
- **KeyError on a column.** Check `df.columns` for typos, capitals and spaces.
- **Forgetting to assign.** `drop`, `rename`, `sort_values` and friends return new tables.
- **loc vs iloc after sorting.** Labels move with rows; positions do not. Use `iloc[0]` for "the first row".
- **Label slices include the end** with loc; position slices do not with iloc.
- **`and`/`or` in a mask.** Use `&`, `|`, `~` with brackets (or `query`).
- **`== ["A", "B"]`** does not test membership; use `isin`.
- **Chained assignment.** Use one `loc`; use `.copy()` for a separate table.
- **sort_values is ascending by default.** Pass `ascending=False` for "top" lists, or use `nlargest`.

=== summary | Summary
| Idea | Remember |
|---|---|
| columns | `df["a"]` Series, `df[["a", "b"]]` DataFrame; `drop`, `rename`, `select_dtypes`, `filter` |
| loc | labels; `df.loc[rows, cols]`; label slices include the end |
| iloc | positions; slices exclude the end; `iloc[0]` is the first row now |
| at / iat | fast single values |
| masks | `df[cond]`, `df.loc[cond, cols]`; `&`, `|`, `~`; `isin`, `between`, `str.contains` |
| query | `df.query("age > @limit and ward == 'B2'")` |
| sorting | `sort_values(cols, ascending=...)`, `sort_index`, `nlargest`, `nsmallest`, `rank` |
| changing | `df.loc[cond, col] = value`; never chained; `.copy()` for a separate table |

**Interview questions.** *What is the difference between loc and iloc?* loc selects by labels and includes the end of a slice; iloc selects by integer position and excludes it. *What is a SettingWithCopyWarning?* A warning that you are assigning into what may be a copy, usually from chained indexing; use a single `loc` instead. *How do you get rows where a column is one of several values?* `df[df["col"].isin([...])]`.

=== exam | Selecting and filtering exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the ward manager's questions
`df` has one row per patient with columns `patient`, `ward`, `age`, `days` and `cost`. Write these functions. Only `transfer` may change the table it receives.

1. `columns_for(df, names)`: a DataFrame with just those columns, in that order.
2. `ward_patients(df, ward)`: the list of patient ids in that ward.
3. `older_long(df, age, days)`: the rows with an age above `age` **and** a stay of at least `days`.
4. `top_cost(df, n)`: the `n` most expensive rows, most expensive first.
5. `first_row_after_sort(df)`: the patient id of the longest stay (use sorting and iloc).
6. `transfer(df, patient, ward)`: change that patient's ward in `df` in place, using `loc`.

project | manager
