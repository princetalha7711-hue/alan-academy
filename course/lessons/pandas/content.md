=== why | Why pandas exists
Real data comes as tables: patients and their readings, sales by shop and day, a hospital's admissions. **pandas** gives Python a table type, the **DataFrame**, with named columns and fast tools to load, clean, filter, group and summarise. It is the main tool of everyday data analysis.

```python
import pandas as pd
df = pd.DataFrame({
    "name": ["Ayesha", "Bilal", "Chen", "Dana"],
    "age": [34, 71, 58, 29],
    "ward": ["B2", "A1", "B2", "A1"],
})
print(df)
print(df["age"].mean())
print(df[df["age"] > 40])
```

The first Run loads pandas into your browser, which takes a little while; after that it is quick.

?check | What is a DataFrame? | A kind of chart | A table with named columns | A single list of values | A special file format | 1 | A DataFrame is pandas' table: rows of data under named columns.

=== frame | DataFrames and Series
A DataFrame is a set of columns; each column is a **Series**, a one-dimensional array with labels. You can build one from a dictionary of lists, or read it from a CSV file:

```python
import pandas as pd
import io
csv_text = "name,age,ward,temp\nAyesha,34,B2,37.2\nBilal,71,A1,38.6\nChen,58,B2,36.9\nDana,29,A1,37.8\nEmeka,45,C3,39.1\n"
df = pd.read_csv(io.StringIO(csv_text))      # with a real file: pd.read_csv("patients.csv")
print(df.head(3))
print(df.shape)
print(list(df.columns))
```

!def DataFrame and Series | A **DataFrame** is a table: rows with an **index** (row labels) and named columns. A **Series** is one column: values with the same index. `df["age"]` gives a Series; `df[["name", "age"]]` gives a smaller DataFrame.

---
The first thing to do with any new table is look at it:

```python
import pandas as pd
df = pd.DataFrame({"name": ["Ayesha", "Bilal", "Chen", "Dana", "Emeka"], "age": [34, 71, 58, 29, 45],
                   "ward": ["B2", "A1", "B2", "A1", "C3"], "temp": [37.2, 38.6, 36.9, 37.8, 39.1]})
print(df.describe().round(1))      # count, mean, spread, min, max of number columns
print(df["ward"].value_counts())   # how many of each value
print(df["age"].max(), df["temp"].round().tolist())
```

`describe` and `value_counts` answer most first questions about a dataset in two lines.

?check | What does `df.shape` give for a table of 5 rows and 4 columns? | 20 | (5, 4) | (4, 5) | 5 | 1 | shape is (rows, columns).

---
drill | frame

=== select | Selecting rows and columns
Pick columns by name and rows by a condition. Conditions work like NumPy masks: combine them with `&` and `|`, each in brackets:

```python
import pandas as pd
df = pd.DataFrame({"name": ["Ayesha", "Bilal", "Chen", "Dana", "Emeka"], "age": [34, 71, 58, 29, 45],
                   "ward": ["B2", "A1", "B2", "A1", "C3"], "temp": [37.2, 38.6, 36.9, 37.8, 39.1]})
print(df[["name", "temp"]])
fever = df[df["temp"] >= 38]
print(fever["name"].tolist())
print(df[(df["ward"] == "B2") & (df["age"] > 40)])
print(df[df["ward"].isin(["A1", "C3"])].shape)
```

!def loc and iloc | `df.loc[rows, columns]` selects by **label** (index values and column names, or a condition). `df.iloc[rows, columns]` selects by **position**, counting from 0, like a list.

---
```python
import pandas as pd
df = pd.DataFrame({"name": ["Ayesha", "Bilal", "Chen", "Dana"], "age": [34, 71, 58, 29]})
print(df.loc[df["age"] > 50, "name"].tolist())
print(df.iloc[0])           # first row
print(df.iloc[-2:, 0].tolist())  # last two rows, first column
df.loc[df["name"] == "Dana", "age"] = 30     # change a value safely
print(df)
```

Use `loc` to **change** values that match a condition. Writing `df[df["age"] > 50]["age"] = 0` changes a temporary copy, not your table, and pandas warns you.

?check | Which gives the names of patients over 50? | df["age" > 50] | df.loc[df["age"] > 50, "name"] | df.iloc[df["age"] > 50, "name"] | df["name"].loc[df["age" > 50]] | 1 | loc takes a condition for the rows and a column name, so this keeps the name column of the rows where age is over 50.

---
drill | select

=== clean | Cleaning data
Real tables have gaps, wrong types and messy text. pandas marks missing values as `NaN` and has tools for each problem:

```python
import pandas as pd
import numpy as np
df = pd.DataFrame({"name": [" ayesha", "BILAL ", "Chen", "Dana"], "age": ["34", "71", None, "29"],
                   "temp": [37.2, np.nan, 36.9, 37.8]})
print(df.isna().sum())                       # gaps per column
df["name"] = df["name"].str.strip().str.title()
df["age"] = pd.to_numeric(df["age"])
df["temp"] = df["temp"].fillna(df["temp"].mean())
print(df)
print(df.dropna().shape)
```

!def NaN | "Not a Number": pandas' marker for a missing value. `isna()` finds them, `fillna(value)` fills them, and `dropna()` removes rows that have any. Sums and means skip them by default.

---
Text columns have a `.str` group of methods, the same as string methods but for a whole column. Duplicates and column names need cleaning too:

```python
import pandas as pd
df = pd.DataFrame({"Patient Name": ["Ayesha", "Bilal", "Bilal", "Chen"], "Ward": ["b2", "a1", "a1", "B2"]})
df = df.rename(columns={"Patient Name": "name", "Ward": "ward"})
df["ward"] = df["ward"].str.upper()
df = df.drop_duplicates()
print(df)
print(df["name"].str.startswith("B").sum())
```

Decide **why** a value is missing before you fill it: filling a missing temperature with the average is fine for a chart, but wrong for a medical record.

?check | What does `df["temp"].fillna(0)` do? | Removes every row with a gap | Puts 0 in each gap | Counts the gaps in the column | Changes every temperature to 0 | 1 | fillna replaces only the missing values with the value you give.

---
drill | clean

=== group | Grouping and summarising
`groupby` splits the table by a column's values, applies a summary to each group, and combines the results. It answers "per ward", "per day", "per product" questions:

```python
import pandas as pd
df = pd.DataFrame({"ward": ["B2", "A1", "B2", "A1", "C3", "B2"], "age": [34, 71, 58, 29, 45, 66],
                   "temp": [37.2, 38.6, 36.9, 37.8, 39.1, 38.2]})
print(df.groupby("ward")["age"].mean())
print(df.groupby("ward")["temp"].max())
print(df.groupby("ward").size())
```

!def groupby | `df.groupby("col")` splits rows into groups with the same value in `col`. Follow it with a column and a summary, such as `["age"].mean()`, or with `.agg(...)` for several summaries at once.

---
`agg` gives several summaries in one table, and `sort_values` ranks them:

```python
import pandas as pd
df = pd.DataFrame({"ward": ["B2", "A1", "B2", "A1", "C3", "B2"], "age": [34, 71, 58, 29, 45, 66],
                   "temp": [37.2, 38.6, 36.9, 37.8, 39.1, 38.2]})
summary = df.groupby("ward").agg(patients=("age", "size"), mean_age=("age", "mean"), max_temp=("temp", "max"))
print(summary.round(1))
print(summary.sort_values("mean_age", ascending=False).index[0])
```

?check | What does `df.groupby("ward")["age"].mean()` give? | One average for the whole table | One average age for each ward | The ages sorted by ward | The number of wards | 1 | groupby splits by ward, then mean is worked out separately for each group.

---
drill | group

=== combine | New columns, sorting and joining
New columns are built from old ones with vectorised maths, like NumPy:

```python
import pandas as pd
df = pd.DataFrame({"name": ["Ayesha", "Bilal", "Chen"], "weight": [70, 82, 55], "height": [1.75, 1.80, 1.62]})
df["bmi"] = (df["weight"] / df["height"] ** 2).round(1)
df["group"] = df["bmi"].apply(lambda b: "healthy" if b < 25 else "over")
print(df.sort_values("bmi", ascending=False))
```

!def merge | `pd.merge(left, right, on="key")` joins two tables row by row where the key matches, like a lookup. `how="left"` keeps every row of the left table even without a match.

---
Data often lives in several tables: patients in one, visits in another. `merge` puts them together:

```python
import pandas as pd
patients = pd.DataFrame({"pid": ["P1", "P2", "P3"], "name": ["Ayesha", "Bilal", "Chen"]})
visits = pd.DataFrame({"pid": ["P1", "P3", "P1", "P4"], "cost": [2000, 950, 1800, 500]})
both = pd.merge(visits, patients, on="pid", how="left")
print(both)
print(both.groupby("name")["cost"].sum())
```

Visit P4 has no patient record, so its name is `NaN`: a sign of a data problem worth checking. `how="inner"` (the default) would drop it.

?check | `pd.merge(a, b, on="pid")` with the default `how`: what happens to rows with no match? | They are kept with NaN | They are dropped | They cause an error | They are duplicated | 1 | The default is an inner join, which keeps only keys found in both tables.

---
drill | combine

=== mistakes | Mistakes to watch for
- **`and`/`or` in filters.** Use `&` and `|` with brackets: `df[(df.a > 1) & (df.b < 5)]`.
- **Chained assignment.** `df[df.age > 50]["age"] = 0` changes a copy. Use `df.loc[df.age > 50, "age"] = 0`.
- **Numbers stored as text.** A column read from a file may be text; use `pd.to_numeric`.
- **Filling gaps without thinking.** Decide why values are missing before filling or dropping them.
- **Forgetting the result.** Most methods return a new table: `df = df.dropna()`, not just `df.dropna()`.
- **Looping over rows.** `for i, row in df.iterrows()` is slow; use column maths, `apply` or `groupby`.

=== summary | Summary
| Task | Code |
|---|---|
| make or load | `pd.DataFrame({...})`, `pd.read_csv(path)` |
| look | `head()`, `shape`, `columns`, `describe()`, `value_counts()` |
| columns | `df["a"]`, `df[["a", "b"]]` |
| rows | `df[df["a"] > 5]`, `df.loc[cond, "col"]`, `df.iloc[0]`, `isin([...])` |
| clean | `isna()`, `fillna(v)`, `dropna()`, `to_numeric`, `.str.strip()`, `rename`, `drop_duplicates` |
| summarise | `groupby("g")["a"].mean()`, `.agg(name=("a", "mean"))`, `size()` |
| new column | `df["c"] = df["a"] / df["b"]`, `.apply(f)` |
| order | `sort_values("a", ascending=False)` |
| join | `pd.merge(a, b, on="key", how="left")` |

**Interview questions.** *What is the difference between `loc` and `iloc`?* loc selects by labels and conditions; iloc by integer positions. *How do you handle missing data?* Find it with isna, understand why it is missing, then drop or fill it with a value that makes sense for the analysis. *What does groupby do?* Split the table into groups, apply a summary to each, and combine the results.

=== exam | pandas exam
You have studied every part of pandas. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the hospital admissions report
Put everything together. You get an admissions table with the columns `pid`, `ward`, `age`, `days` (length of stay, as text) and `cost`. Write these functions with pandas; none may change the table it is given.

1. `clean(df)`: return a copy with `days` turned into numbers, rows with a missing `cost` removed, and `ward` in upper case with spaces removed.
2. `ward_report(df)`: from a cleaned table, return a DataFrame indexed by ward with the columns `patients` (count), `avg_days` (mean, rounded to 1) and `total_cost` (sum), sorted by `total_cost` from highest to lowest.
3. `long_stays(df, days=7)`: return the sorted list of `pid`s that stayed **more** than `days` days.
4. `cost_per_day(df)`: return a copy with a new column `per_day` = cost divided by days, rounded to 2.

project | admissions
