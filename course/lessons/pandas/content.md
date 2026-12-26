=== why | Why pandas exists
NumPy is perfect for numbers of one type. Real data is messier: a hospital admissions file has patient ids (text), ages (whole numbers), temperatures (decimals), admission dates, ward names and blank cells, all in one table, and every column has a **name**. You want to say "the average stay in ward B2 last month", not "the mean of column 4 where column 2 equals 1".

**pandas** gives Python a table type, the **DataFrame**: rows and named columns, where each column has its own type. Under the hood each column is a NumPy array, so everything you learned in the NumPy lessons still works, and stays fast. On top, pandas adds labels, reading and writing files (CSV, Excel, SQL, JSON), missing-value handling, text and date tools, grouping, joining and reshaping.

```python
import pandas as pd
df = pd.DataFrame({
    "patient": ["P1", "P2", "P3", "P4"],
    "ward": ["A1", "B2", "A1", "C3"],
    "age": [34, 71, 58, 29],
    "days": [3, 9, 12, 2],
})
print(df)
print(df["days"].mean())
print(df[df["age"] > 50])
print(df.groupby("ward")["days"].mean())
```

The first time you press **Run** in this lesson, the browser downloads pandas and NumPy (several megabytes), so it takes longer. After that it is quick.

This is the first of seven pandas lessons:

| Lesson | What you learn |
|---|---|
| 1. Series, DataFrames and loading data (this one) | the two pandas types, building tables, reading files, first look at a dataset |
| 2. Selecting and filtering | columns, rows, `loc` and `iloc`, conditions, sorting |
| 3. Cleaning data | missing values, wrong types, messy text, duplicates |
| 4. New columns, text and dates | calculations, categories, string and date tools |
| 5. Grouping and summarising | groupby, aggregation, transform, pivot tables |
| 6. Joining, stacking and reshaping | merge, concat, pivot and melt |
| 7. Time series | dates as an index, resampling, rolling averages |

?check | What does pandas add that NumPy does not? | Faster maths than NumPy on numbers | Named columns of mixed types, plus table tools | A replacement for Python lists in every program | Graphics for drawing charts in 3-D | 1 | A DataFrame keeps named columns, each with its own type, and adds tools for real tables. The maths underneath is still NumPy.

=== series | The Series
A **Series** is one column: a NumPy array of values plus an **index**, a label for each value. If you do not give an index, pandas uses 0, 1, 2, ...

```python
import pandas as pd
temps = pd.Series([36.8, 38.1, 37.0, 39.2])
print(temps)
print(temps.values, temps.index)
named = pd.Series([36.8, 38.1, 37.0], index=["P1", "P2", "P3"], name="temp")
print(named)
print(named["P2"])          # look up by label
```

The printout has two columns, but only the right one is data. The left one is the index. The last line shows `Name` and `dtype`, the type of the values.

```anim A Series is values plus labels
s = pd.Series([36.8, 38.1, 37.0, 39.2], index=["P1", "P2", "P3", "P4"], name="temp")
F("A Series holds a column of values. Underneath, they are a NumPy array.", T("s.values"), P("values", s.values))
F("Each value also has a label in the index. Here the labels are patient ids.", T("s.index   # ['P1', 'P2', 'P3', 'P4']"), P("s", s))
F("You can look a value up by its label: `s['P2']` is 38.1.", T("s['P2']"), P("s", s, hl=[(1, 0)]), O("→"), P("value", 38.1, mark=True))
F("Maths works on every value at once, as in NumPy, and the labels stay attached.", T("s - 37"), P("s - 37", (s - 37).round(1), mark=(s - 37 > 0).to_numpy().reshape(-1, 1)))
```

!def Series | A one-dimensional labelled array: values (a NumPy array of one dtype) plus an index of labels. Every column of a DataFrame is a Series. Maths and comparisons work on all values at once, like NumPy, and the index labels travel with the results.

---
A Series behaves like a NumPy array with names. Arithmetic, comparisons, masks and summaries all work:

```python
import pandas as pd
days = pd.Series([3, 9, 12, 2, 5], index=["P1", "P2", "P3", "P4", "P5"])
print(days * 24)                    # hours, for every patient
print(days[days > 4])               # a mask keeps the labels
print(days.sum(), days.mean(), days.max(), days.idxmax())
print(days.sort_values(ascending=False))
```

`idxmax()` gives the **label** of the largest value (here a patient id), where NumPy's `argmax` gives a position.

One important difference from NumPy: when you combine two Series, pandas lines them up **by label**, not by position. Labels found in only one of them give `NaN`:

```python
import pandas as pd
jan = pd.Series({"A1": 120, "B2": 95, "C3": 80})
feb = pd.Series({"B2": 100, "A1": 130, "D4": 60})
print(jan + feb)      # A1 and B2 matched by name; C3 and D4 have no partner
print(jan.add(feb, fill_value=0))   # treat a missing partner as 0
```

This **alignment** is very useful (rows never get mixed up by order), and occasionally surprising: if you expected a sum and got NaN, check whether the labels match.

?check | `a = pd.Series({"x": 1, "y": 2})` and `b = pd.Series({"y": 10, "z": 20})`. What is `(a + b)["y"]`? | 3, from the second positions | 12 | NaN, because the series differ | an error | 1 | pandas lines up values by label: y in a (2) plus y in b (10) is 12. x and z have no partner and become NaN.

---
`value_counts()` counts how often each value appears, most common first. It is the single most used method for exploring a column of categories:

```python
import pandas as pd
ward = pd.Series(["A1", "B2", "A1", "C3", "A1", "B2", "A1"])
print(ward.value_counts())
print(ward.value_counts(normalize=True).round(2))   # shares instead of counts
print(ward.nunique(), "different wards;", ward.unique())
```

?check | Which method shows how many patients are in each ward, most common first? | `ward.count()`, which counts the rows | `ward.value_counts()` | `ward.unique()`, which lists the wards | `ward.sum()`, which adds the names | 1 | value_counts counts each distinct value and sorts by count. count() gives only the number of non-missing values.

---
drill | series

=== frame | The DataFrame
A **DataFrame** is a table: several Series that share one index. Each column has a name and its own dtype. The most common way to build one by hand is from a **dictionary of lists**, one list per column:

```python
import pandas as pd
df = pd.DataFrame({
    "patient": ["P1", "P2", "P3", "P4"],
    "ward": ["A1", "B2", "A1", "C3"],
    "age": [34, 71, 58, 29],
    "temp": [36.8, 38.1, 37.0, 39.2],
})
print(df)
print(df.shape)          # (rows, columns)
print(df.columns.tolist())
print(df.dtypes)
```

```anim A DataFrame is columns that share an index
df = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4"], "ward": ["A1", "B2", "A1", "C3"], "age": [34, 71, 58, 29], "temp": [36.8, 38.1, 37.0, 39.2]})
F("A dictionary gives one list per column. Each list becomes one column of the table.", T("pd.DataFrame({'patient': [...], 'ward': [...], 'age': [...], 'temp': [...]})"), P("df", df))
F("The bold numbers on the left are the index: one label per row. pandas made 0, 1, 2, 3 because we gave none.", T("df.index   # RangeIndex(0..3)"), P("df", df))
F("Each column is a Series with its own type: text, text, whole numbers, decimals.", T("df.dtypes"), P("df", df, hl=[(r, 2) for r in range(4)], mark=[(r, 3) for r in range(4)]))
F("`df['age']` takes one column out as a Series; it keeps the same index.", T("df['age']"), P("df", df, hl=[(r, 2) for r in range(4)]), O("→"), P("df['age']", df["age"], mark=np.ones((4, 1), bool)))
F("The shape counts rows and columns: 4 rows, 4 columns. The index does not count as a column.", T("df.shape   # (4, 4)"), P("df", df, mark=np.ones((4, 4), bool)))
```

!def DataFrame | A two-dimensional labelled table: an index of row labels, named columns, and one dtype per column. Each column is a Series sharing the index. `df.shape` is (rows, columns), `df.columns` the names, `df.dtypes` the type of each column.

?check | `pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})` has which shape? | (2, 3), two columns of three | (3, 2) | (6,), six values in all | (3,), one per row | 1 | Each list becomes a column, so there are 2 columns and 3 rows. Shape is (rows, columns).

---
Other ways to build a table:

```python
import pandas as pd
# a list of dictionaries: one dictionary per row (the shape of JSON data from an API)
rows = [{"patient": "P1", "age": 34}, {"patient": "P2", "age": 71, "ward": "B2"}]
print(pd.DataFrame(rows))              # a key missing from a row becomes NaN
# a list of lists, with column names
print(pd.DataFrame([["P1", 34], ["P2", 71]], columns=["patient", "age"]))
# a NumPy array
import numpy as np
print(pd.DataFrame(np.arange(6).reshape(3, 2), columns=["x", "y"]))
```

The index can be any column with a unique label per row. `set_index` makes a column the index, and `reset_index` turns the index back into a normal column:

```python
import pandas as pd
df = pd.DataFrame({"patient": ["P1", "P2", "P3"], "age": [34, 71, 58]})
by_id = df.set_index("patient")
print(by_id)
print(by_id.loc["P2", "age"])          # look up a row by its label (lesson 2)
print(by_id.reset_index())
```

---
pandas types are mostly NumPy's, with a few additions:

| dtype | Holds | Example column |
|---|---|---|
| `int64` | whole numbers, no gaps | number of visits |
| `float64` | decimals, and NaN for gaps | temperature; also whole numbers with a gap |
| `bool` | True / False | discharged? |
| `object` or `str` | text (pandas 3 shows `str`, pandas 2 shows `object`) | ward, name |
| `datetime64[ns]` | dates and times | admission date (lesson 4) |
| `category` | a small set of repeated labels, stored efficiently | ward, blood group |

Your browser runs pandas 2, which shows text columns as `object`; on a newer computer you may see `str`. Both mean "text".

Notice the second row of the table: if a column of whole numbers has **one** missing value, pandas makes the whole column `float64`, because NaN is a float (the same rule as NumPy). Ages of 34, 71 and a blank become 34.0, 71.0 and NaN.

```python
import pandas as pd
import numpy as np
df = pd.DataFrame({"visits": [1, 4, 2], "age": [34, np.nan, 58], "ward": ["A1", "B2", "A1"]})
print(df.dtypes)
df["ward"] = df["ward"].astype("category")
print(df["ward"].cat.categories.tolist(), df.dtypes["ward"])
```

?check | A column of ages has one blank cell. What dtype does pandas give the column? | int64, with the blank left empty | float64 | object, because blanks are text | bool, because the blank is False | 1 | The blank becomes NaN, which is a float, so every age in the column is stored as a float.

---
drill | frame

=== load | Reading and writing files
Real data arrives as files. `pd.read_csv` reads a CSV (comma-separated values) file into a DataFrame, working out the column names from the first line and a type for each column.

In these lessons the "file" is a piece of text, read through `io.StringIO`, which makes a string behave like an open file. On your own computer you would write `pd.read_csv("admissions.csv")` with a file name or a web address instead.

```python
import pandas as pd
import io
text = """patient,ward,age,admitted,cost
P1,A1,34,2026-03-01,45000
P2,B2,71,2026-03-02,120000
P3,A1,58,2026-03-02,
P4,C3,29,2026-03-04,18000
"""
df = pd.read_csv(io.StringIO(text))
print(df)
print(df.dtypes)
```

The empty cost for P3 became NaN, and the dates were read as text. Telling `read_csv` more about the file fixes these things when the data is loaded, which is better than fixing them later.

---
The options you will use most:

| Option | Does | Example |
|---|---|---|
| `sep` | the separator, if not a comma | `sep=";"` (common in Europe), `sep="\t"` |
| `usecols` | read only some columns | `usecols=["patient", "cost"]` |
| `dtype` | force a column's type | `dtype={"patient": str}` |
| `na_values` | extra values that mean "missing" | `na_values=["n/a", "-", "?"]` |
| `parse_dates` | read columns as dates | `parse_dates=["admitted"]` |
| `index_col` | use a column as the index | `index_col="patient"` |
| `nrows` | read only the first rows | `nrows=1000` for a quick look |
| `skiprows`, `header` | skip lines; say which line has the names | |

```python
import pandas as pd
import io
text = """patient;ward;age;admitted;cost
P1;A1;34;01/03/2026;45000
P2;B2;n/a;02/03/2026;120000
P3;A1;58;02/03/2026;-
"""
df = pd.read_csv(io.StringIO(text), sep=";", na_values=["n/a", "-"],
                 parse_dates=["admitted"], dayfirst=True, index_col="patient")
print(df)
print(df.dtypes)
print(df["admitted"].dt.day_name())
```

`dayfirst=True` says that 01/03/2026 means 1 March, as in Pakistan and Europe, not 3 January as in the United States. Getting this wrong silently swaps days and months.

?check | A CSV uses semicolons between values. What happens with plain `pd.read_csv(f)`? | It works anyway, because pandas guesses the separator | Each line becomes one column holding the whole text | It raises an error and reads nothing | It skips every second value | 1 | The default separator is a comma, so with no commas each line is read as a single value. Pass sep=";".

---
Writing is the mirror image. `to_csv` saves a table; `index=False` leaves out the index, which you usually want unless the index holds real labels:

```python
import pandas as pd
import io
df = pd.DataFrame({"patient": ["P1", "P2"], "cost": [45000, 120000]})
buf = io.StringIO()
df.to_csv(buf, index=False)
print(buf.getvalue())
print(df.to_json(orient="records"))
```

pandas reads and writes many other formats with the same pattern: `read_excel` / `to_excel` (needs the openpyxl package), `read_json` / `to_json`, `read_sql` (with a database connection), `read_parquet` / `to_parquet` (a fast, compressed format for big data), and `read_html` for tables on web pages.

!def read_csv | Reads a CSV file (or text) into a DataFrame. It takes column names from the first line, gives each column a dtype, and turns empty cells into NaN. Key options: `sep`, `usecols`, `dtype`, `na_values`, `parse_dates` (with `dayfirst`), `index_col`, `nrows`.

?check | Why pass `index=False` to `to_csv`? | It makes the file smaller by removing the rows | So the 0, 1, 2 index is not saved as a column | It is required, or to_csv raises an error | It sorts the rows by index before saving | 1 | Without it, the index is saved as an unnamed first column, which then comes back as an extra column when the file is read.

---
drill | load

=== explore | A first look at a dataset
The first minutes with a new dataset follow the same routine. Professional analysts do this every time, before any calculation:

| Step | Method | Tells you |
|---|---|---|
| 1 | `df.shape` | how big it is |
| 2 | `df.head()`, `df.tail()`, `df.sample(5)` | what rows look like |
| 3 | `df.info()` | column types and how many values are not missing |
| 4 | `df.describe()` | count, mean, std, min, quartiles and max of numeric columns |
| 5 | `df.isna().sum()` | missing values per column |
| 6 | `df[col].value_counts()` | the categories and how common each is |
| 7 | `df.nunique()` | distinct values per column: ids should be unique |

```python
import pandas as pd
import numpy as np
rng = np.random.default_rng(3)
n = 200
df = pd.DataFrame({
    "patient": [f"P{i:03d}" for i in range(n)],
    "ward": rng.choice(["A1", "B2", "C3"], n, p=[0.5, 0.3, 0.2]),
    "age": rng.integers(18, 95, n),
    "days": rng.poisson(5, n),
    "cost": np.round(rng.gamma(2, 20000, n), -2),
})
df.loc[rng.choice(n, 8, replace=False), "cost"] = np.nan
print(df.shape)
print(df.head(3))
df.info()
```

`info()` prints straight away rather than returning a table. Its **Non-Null Count** column is the quickest way to spot gaps: here `cost` has 192 values out of 200.

---
`describe()` summarises every numeric column. Read it column by column: is the minimum possible? Is the maximum believable? Is the mean far from the median (50%), which suggests skew or outliers?

```python
import pandas as pd
import numpy as np
rng = np.random.default_rng(3)
n = 200
df = pd.DataFrame({"ward": rng.choice(["A1", "B2", "C3"], n, p=[0.5, 0.3, 0.2]),
                   "age": rng.integers(18, 95, n), "days": rng.poisson(5, n),
                   "cost": np.round(rng.gamma(2, 20000, n), -2)})
print(df.describe().round(1))
print(df.describe(include="object"))    # text columns: count, unique, top, freq
print(df["ward"].value_counts())
print(df.nunique())
```

```anim Reading describe(): what each row means
d = pd.DataFrame({"days": [3, 9, 12, 2, 5, 4, 30]})["days"].describe().round(2).to_frame()
F("`describe()` on a column of hospital stays (in days). Each row is one summary.", T("df['days'].describe()"), P("describe", d))
F("`count` is how many values are not missing. Compare it with the number of rows to spot gaps.", T("count"), P("describe", d, hl=[(0, 0)]))
F("`mean` and `std`: the average and the spread. Here the mean is 9.29.", T("mean, std"), P("describe", d, hl=[(1, 0), (2, 0)]))
F("`min`, the quartiles 25%, 50% (the median) and 75%, and `max`. The median, 5, is far below the mean: one long stay of 30 days pulls the mean up.", T("min, 25%, 50%, 75%, max"), P("describe", d, hl=[(3, 0), (4, 0), (6, 0), (7, 0)], mark=[(5, 0)]))
```

?check | In `describe()`, the mean of `cost` is much larger than its 50% value. What does that suggest? | The data is sorted the wrong way round | A few very large costs pull the mean up | Half the costs are missing from the data | The column has text in it | 1 | The 50% row is the median. A mean far above the median means the distribution has a long right tail: a few very large values.

---
Two more habits that save hours later.

**Check the ids.** If each row should be one patient, the id column should have as many unique values as there are rows. `df["patient"].is_unique` answers in one step, and `df.duplicated().sum()` counts rows that are exact copies of earlier rows.

**Look at memory for big files.** `df.info(memory_usage="deep")` shows how much memory the table uses. Text columns with few distinct values (wards, countries) shrink a lot as `category`.

```python
import pandas as pd
df = pd.DataFrame({"patient": ["P1", "P2", "P2", "P3"], "ward": ["A1", "B2", "B2", "A1"], "days": [3, 9, 9, 4]})
print(df["patient"].is_unique, df["patient"].duplicated().sum())
print(df.duplicated().sum(), "exact duplicate rows")
print(df[df.duplicated(keep=False)])      # show every copy
```

Lesson 3 covers removing duplicates and fixing what this first look finds.

?check | Which line checks that every patient id appears only once? | `df["patient"].count() == 1` | `df["patient"].is_unique` | `df.shape[0] == 1` | `df["patient"].unique() == 1` | 1 | is_unique is True when no value repeats. count() counts the non-missing values.

---
drill | explore

=== mistakes | Mistakes to watch for
- **Reading the index as data.** The left column of a printout is the index, not a column.
- **Alignment surprises.** Combining Series lines up labels; unmatched labels give NaN.
- **Ints turning into floats.** One gap makes a whole-number column float64.
- **The wrong separator.** Everything lands in one column; pass `sep`.
- **Day and month swapped.** Use `dayfirst=True` for dd/mm/yyyy dates, or give a `format`.
- **"n/a" read as text.** Pass `na_values`, or the whole column becomes text.
- **Saving the index.** `to_csv(..., index=False)` unless the index holds real labels.
- **Skipping the first look.** Always run `shape`, `head`, `info`, `describe`, `isna().sum()` and `value_counts()` first.
- **`info()` returns None.** It prints; do not assign it.

=== summary | Summary
| Idea | Remember |
|---|---|
| Series | values + index; NumPy maths; aligns by label |
| `value_counts`, `nunique`, `unique` | count categories; distinct count; distinct values |
| DataFrame | columns (Series) sharing an index; `shape`, `columns`, `dtypes` |
| build | dict of lists, list of dicts, list of lists with `columns=`, NumPy array |
| index | `set_index`, `reset_index`; `idxmax` gives a label |
| dtypes | int64, float64 (and NaN), bool, object/str, datetime64, category |
| `read_csv` | `sep`, `usecols`, `dtype`, `na_values`, `parse_dates`, `dayfirst`, `index_col`, `nrows` |
| `to_csv` | `index=False` |
| first look | `shape`, `head`, `info`, `describe`, `isna().sum()`, `value_counts`, `nunique`, `is_unique` |

**Interview questions.** *What is the difference between a Series and a DataFrame?* A Series is one labelled column; a DataFrame is a table of Series sharing one index. *Why did my integer column become float?* It has missing values, and NaN is a float. *What is the first thing you do with a new dataset?* Check its shape, look at some rows, then info, describe, missing values per column and value counts of the categories.

=== exam | pandas basics exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: loading the admissions file
The hospital sends admissions as semicolon-separated text, with dates written day first and missing values written as `n/a`. Write these functions.

1. `load(text)`: read the text into a DataFrame with `sep=";"`, `na_values=["n/a"]`, the `admitted` column parsed as dates with `dayfirst=True`, and `patient` as the index.
2. `overview(df)`: a dictionary with `"rows"` (number of rows), `"columns"` (list of column names), and `"missing"` (a dictionary from column name to number of missing values, as ints).
3. `ward_counts(df)`: a dictionary from ward to number of patients, as ints.
4. `oldest(df)`: the patient id (the index label) of the oldest patient.
5. `save(df)`: the table as CSV text, keeping the index (it holds the patient ids).

project | load
