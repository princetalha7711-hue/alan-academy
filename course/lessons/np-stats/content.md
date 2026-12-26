=== why | From many numbers to a few
A table of 50,000 readings tells you nothing until you summarise it. What is the average heart rate? Which patient is highest? How spread out are the values? What share are above the alarm limit? Which hour is busiest? Summaries are the bridge between raw data and a decision, and NumPy computes them fast along any direction of a table.

This lesson covers:

| Part | What you learn |
|---|---|
| Summary statistics | sum, mean, median, standard deviation, variance, min and max, and what each tells you |
| Axes | summarising each row or each column, in 2-D and 3-D |
| Sorting and ranking | sort, argsort, top-k, unique values and counts |
| Missing values | how nan spreads, nan-safe functions, counting and filling gaps |
| Distributions | percentiles, quartiles, histograms, counting and correlation |

```python
import numpy as np
hr = np.array([72, 95, 64, 130, 88, 101, 77, 69])
print(hr.mean(), np.median(hr), hr.std())
print(hr.min(), hr.max(), hr.argmax())
print(np.sort(hr))
print(np.percentile(hr, [25, 50, 75]))
```

?check | What does a summary statistic do? | Sorts the data into a new, tidier order | Describes many values with one number | Removes the values that look wrong first | Copies the data into a smaller type | 1 | A summary such as the mean, median or maximum turns many values into one number that answers a question.

=== agg | Summary statistics
Every array has methods for the common summaries. Each also exists as a function: `a.mean()` and `np.mean(a)` are the same.

| Method | Gives | Question it answers |
|---|---|---|
| `a.sum()` | total | how much in all? |
| `a.mean()` | average: total / count | what is typical? |
| `np.median(a)` | the middle value when sorted | what is typical, ignoring extremes? |
| `a.min()`, `a.max()` | smallest, largest | what is the range? |
| `a.argmin()`, `a.argmax()` | position of the smallest, largest | where or who? |
| `a.std()` | standard deviation | how spread out? |
| `a.var()` | variance = std² | spread, in squared units |
| `a.prod()` | product | growth over several periods |
| `np.ptp(a)` | max − min ("peak to peak") | the full range |

```python
import numpy as np
sales = np.array([120, 95, 160, 140, 110, 70, 65])
print("total", sales.sum(), "mean", round(sales.mean(), 1), "median", np.median(sales))
print("range", sales.min(), "to", sales.max(), "=", np.ptp(sales))
print("best day", sales.argmax(), "worst day", sales.argmin())
print("std", round(sales.std(), 1), "var", round(sales.var(), 1))
```

---
**Mean or median?** The mean uses every value, so one extreme value pulls it a long way. The median only cares about the middle, so it is **robust**. When data has outliers (incomes, house prices, hospital stays), report the median, or both.

```anim One outlier moves the mean, not the median
a = np.array([30, 32, 35, 36, 40])
b = np.array([30, 32, 35, 36, 400])
F("Five hospital stays in hours. The mean and the median are close: 34.6 and 35.", T("a.mean()   # 34.6\nnp.median(a)   # 35.0"), P("stays", a), O("mean"), P("", round(a.mean(), 1), hl=True), O("median"), P("", np.median(a), mark=True))
F("Sorted, the median is the middle value, the third of five.", T("np.sort(a)"), P("sorted", np.sort(a), mark=[(0, 2)]))
F("One patient stays 400 hours. The mean jumps to 106.6: it uses every value, so the outlier drags it up.", T("b.mean()   # 106.6"), P("stays", b, hl=[(0, 4)]), O("mean"), P("", round(b.mean(), 1), hl=True))
F("The median is still 35: the middle value has not moved. That is why the median is called robust.", T("np.median(b)   # 35.0"), P("sorted", np.sort(b), mark=[(0, 2)], hl=[(0, 4)]), O("median"), P("", np.median(b), mark=True))
```

```python
import numpy as np
income = np.array([28_000, 31_000, 35_000, 40_000, 42_000, 2_000_000])
print(f"mean {income.mean():,.0f}, median {np.median(income):,.0f}")
```

?check | Six salaries include one very large one. Which summary best describes a typical salary? | The mean, because it uses every value | The median | The maximum, because it shows the top | The sum, divided by two | 1 | The median ignores how extreme the largest value is, so one huge salary does not distort it.

---
**Standard deviation** measures how far values usually are from the mean. Small: values cluster tightly. Large: values are spread out. It is in the same units as the data, so a heart-rate std of 8 means "readings are usually within about 8 beats of the average".

It is computed in steps: subtract the mean, square the differences (so negatives do not cancel positives), average them (that is the **variance**), then take the square root:

```python
import numpy as np
x = np.array([60, 70, 80, 90, 100])
diff = x - x.mean()
var = (diff ** 2).mean()
print(diff, var, np.sqrt(var))
print(x.var(), x.std())                    # the same, built in
print(x.std(ddof=1))                       # the "sample" version
```

`ddof=1` divides by n − 1 instead of n. Use it when your data is a **sample** from a bigger population and you are estimating that population's spread; statistics books, pandas' `.std()` and Excel's STDEV all use n − 1 by default, while NumPy uses n. This is a common source of small mismatches between tools.

!def Standard deviation | The typical distance of values from their mean: the square root of the average squared difference from the mean. NumPy's `std()` divides by n; `std(ddof=1)` divides by n − 1, the sample estimate that pandas uses by default.

?check | pandas says the std of a column is 10.5 but NumPy says 10.0 for the same values. Why? | One of them has a bug in its maths | pandas divides by n − 1 and NumPy by n | NumPy rounds to whole numbers | pandas includes missing values in the count | 1 | pandas defaults to ddof=1 (sample std), NumPy to ddof=0. Pass ddof=1 to NumPy to match.

---
drill | agg

=== axis | Summaries along an axis
On a 2-D table, a summary with no axis uses **every** value. With `axis=0` it runs **down the columns** and gives one result per column; with `axis=1` it runs **across the rows** and gives one result per row.

The way to remember it: **the axis you name is the one that disappears.** A (3, 4) table summed over axis 0 loses its 3 rows and keeps its 4 columns: shape (4,).

```anim axis=0 collapses rows, axis=1 collapses columns
t = np.array([[120, 95, 160, 140], [80, 140, 110, 90], [100, 105, 98, 120]])
F("Sales for 3 shops (rows) over 4 days (columns), shape (3, 4).", T("t.shape   # (3, 4)"), P("t", t))
F("`t.sum()` with no axis adds every value: one grand total.", T("t.sum()"), P("t", t, hl=np.ones((3, 4), bool)), O("→"), P("total", t.sum(), mark=True))
F("`t.sum(axis=0)` runs down each column, collapsing the rows. The result has one total per day, shape (4,).", T("t.sum(axis=0)"), P("t", t, hl=[(r, 0) for r in range(3)]), O("↓ down"), P("per day", t.sum(axis=0), mark=[(0, 0)]))
F("Every column is added the same way. Axis 0 (the rows) has disappeared.", T("t.sum(axis=0)   # shape (4,)"), P("t", t, hl=np.ones((3, 4), bool)), O("↓ down"), P("per day", t.sum(axis=0), mark=np.ones(4, bool)))
F("`t.sum(axis=1)` runs along each row, collapsing the columns: one total per shop, shape (3,).", T("t.sum(axis=1)   # shape (3,)"), P("t", t, hl=[(0, c) for c in range(4)]), O("→ across"), P("per shop", t.sum(axis=1).reshape(-1, 1), mark=[(0, 0)]))
F("All three shops. Axis 1 (the columns) has disappeared.", T("t.sum(axis=1)"), P("t", t, hl=np.ones((3, 4), bool)), O("→ across"), P("per shop", t.sum(axis=1).reshape(-1, 1), mark=np.ones((3, 1), bool)))
```

```python
import numpy as np
t = np.array([[120, 95, 160, 140],
              [80, 140, 110, 90],
              [100, 105, 98, 120]])       # rows: shops, columns: days
print(t.sum(axis=0))       # each day
print(t.sum(axis=1))       # each shop
print(t.mean(axis=1))      # each shop's average day
print(t.max(axis=0))       # the best shop's figure each day
print(t.argmax(axis=0))    # which shop was best each day
print(t.argmax(axis=1))    # each shop's best day
```

!def axis | The direction a summary runs along. The named axis is the one that disappears: on a (rows, columns) table, `axis=0` gives one result per column and `axis=1` one result per row. `axis=None` (the default) uses every value.

?check | `t` has shape (30, 8): 30 patients by 8 tests. What is the shape of `t.mean(axis=1)`? | (8,), one average per test | (30,) | (30, 8), the same shape | a single number | 1 | axis=1 collapses the 8 tests, leaving one average per patient: shape (30,).

---
The same rule works for any number of dimensions. A 3-D array of shape (4, 3, 7) could be 4 weeks × 3 shops × 7 days. Summing over an axis removes that axis:

```python
import numpy as np
rng = np.random.default_rng(0)
sales = rng.integers(50, 200, size=(4, 3, 7))     # weeks, shops, days
print(sales.sum(axis=0).shape)        # (3, 7): each shop's day, over all weeks
print(sales.sum(axis=2).shape)        # (4, 3): each week's shop totals
print(sales.sum(axis=(0, 2)))         # each shop over everything: shape (3,)
print(sales.mean(axis=(1, 2)))        # each week's average
```

A tuple of axes removes several at once. This is how deep-learning code takes the average over a batch of images, or over all pixels of each image.

---
`keepdims=True` keeps the collapsed axis with size 1 instead of removing it. That is exactly what you need to subtract a summary back from the table (lesson 3), because the result broadcasts the right way:

```python
import numpy as np
t = np.array([[120, 95, 160, 140],
              [80, 140, 110, 90]])
print(t.sum(axis=1).shape, t.sum(axis=1, keepdims=True).shape)
share = t / t.sum(axis=1, keepdims=True)       # each day's share of the shop's week
print(np.round(share, 3))
print(share.sum(axis=1))                       # every row adds up to 1
```

?check | Which gives each shop's sales as a share of that shop's own total, for `t` of shape (shops, days)? | `t / t.sum()`, the share of the grand total | `t / t.sum(axis=1, keepdims=True)` | `t / t.sum(axis=0)`, the share of each day | `t.sum(axis=1) / t`, the total over each value | 1 | Row totals kept as a column, shape (shops, 1), divide each row by its own total.

---
drill | axis

=== sort | Sorting, ranking and counting values
`np.sort(a)` returns a sorted **copy**; `a.sort()` sorts the array **in place** and returns nothing. Both sort from smallest to largest; reverse with `[::-1]`.

`np.argsort(a)` is often more useful: it returns the **positions** that would sort the array. With them you can sort one array by another, or find the top values and who they belong to.

```python
import numpy as np
names = np.array(["Asha", "Bilal", "Chen", "Dana", "Emeka"])
scores = np.array([71, 88, 64, 93, 79])
print(np.sort(scores))
order = np.argsort(scores)
print(order)                     # positions from lowest to highest
print(names[order])              # names from lowest to highest score
top3 = np.argsort(scores)[::-1][:3]
print(names[top3], scores[top3]) # the three best
```

```anim argsort gives the order, not the values
s = np.array([71, 88, 64, 93, 79]); o = np.argsort(s)
F("Five scores at positions 0 to 4.", T("scores = np.array([71, 88, 64, 93, 79])"), P("scores", s), P("position", np.arange(5)))
F("The smallest score, 64, is at position 2, so argsort's first value is 2.", T("np.argsort(scores)"), P("scores", s, hl=[(0, 2)]), O("→"), P("argsort", o, mark=[(0, 0)]))
F("The next smallest, 71, is at position 0; then 79 at position 4; and so on.", T("np.argsort(scores)"), P("scores", s, hl=[(0, 0), (0, 4)]), O("→"), P("argsort", o, mark=[(0, 0), (0, 1), (0, 2)]))
F("Indexing with that order gives the scores sorted. The same order can sort a names array, because the positions match.", T("scores[np.argsort(scores)]"), P("argsort", o), O("→"), P("sorted", s[o], mark=np.ones(5, bool)))
```

On a 2-D array, `np.sort(t, axis=1)` sorts each row and `axis=0` sorts each column, independently. To sort whole **rows** by one column, use argsort on that column and index the rows:

```python
import numpy as np
patients = np.array([[3, 72], [1, 130], [2, 95]])   # columns: id, heart rate
by_hr = patients[np.argsort(patients[:, 1])[::-1]]  # highest heart rate first
print(by_hr)
print(np.sort(patients, axis=0))   # careful: sorts each column on its own and breaks the rows!
```

The last line is a classic bug: sorting each column separately mixes up which values belong together.

?check | To list patients by heart rate while keeping each row's values together, use? | `np.sort(t, axis=0)` | `t[np.argsort(t[:, 1])]` | `t.sort()`, which sorts in place | `np.sort(t[:, 1])`, then the ids | 1 | argsort on the heart-rate column gives a row order; indexing t with it moves whole rows. Sorting each column separately breaks the rows.

---
For the top k of a very large array, a full sort is wasteful. `np.partition(a, k)` moves the k smallest values in front (in no particular order) in linear time; `np.argpartition` does the same with positions:

```python
import numpy as np
rng = np.random.default_rng(1)
x = rng.integers(0, 1_000_000, 1_000_000)
top5 = x[np.argpartition(x, -5)[-5:]]
print(np.sort(top5)[::-1])
```

`np.unique` lists the distinct values, sorted, and with `return_counts=True` also how often each appears. It is NumPy's quick "value counts":

```python
import numpy as np
wards = np.array(["A", "C", "B", "A", "A", "C", "B", "A"])
vals, counts = np.unique(wards, return_counts=True)
print(vals, counts)
print(vals[counts.argmax()], "is the busiest ward")
print(dict(zip(vals.tolist(), counts.tolist())))
```

?check | `np.unique(np.array([3, 1, 3, 2, 3]), return_counts=True)` gives? | ([3, 1, 2], [3, 1, 1]), in order of appearance | ([1, 2, 3], [1, 1, 3]) | ([1, 2, 3], [3, 1, 1]), with counts unsorted | ([3], [3]), only the most common | 1 | unique sorts the distinct values (1, 2, 3) and counts each: 1 once, 2 once, 3 three times.

---
drill | sort

=== missing | Missing values
Real data has gaps: a sensor dropped out, a field was left blank. In NumPy a gap is `np.nan`, and `nan` **spreads**: any sum, mean or comparison that touches it gives nan (or False). One missing reading out of a million makes the mean nan.

NumPy has a nan-safe version of every summary, which simply ignores the gaps:

| Normal | Ignores nan |
|---|---|
| `np.sum` | `np.nansum` |
| `np.mean` | `np.nanmean` |
| `np.median` | `np.nanmedian` |
| `np.std` | `np.nanstd` |
| `np.min`, `np.max` | `np.nanmin`, `np.nanmax` |
| `np.argmax` | `np.nanargmax` |
| `np.percentile` | `np.nanpercentile` |

```python
import numpy as np
t = np.array([[72, np.nan, 95],
              [110, 125, np.nan],
              [64, 66, 70]])
print(t.mean())                          # nan: spreads
print(np.nanmean(t))                     # average of the 7 real values
print(np.nanmean(t, axis=1))             # each patient, ignoring gaps
print(np.isnan(t).sum(), "gaps")
print(np.isnan(t).sum(axis=0), "gaps per column")
print(np.isnan(t).any(axis=1))           # which patients have any gap
```

```anim How nan spreads, and how nanmean skips it
a = np.array([72.0, np.nan, 95.0, 88.0])
F("Four readings, one missing.", T("a = np.array([72, np.nan, 95, 88])"), P("a", a, hl=[(0, 1)]))
F("`a.sum()` adds every value. Anything plus nan is nan, so the total is nan, and so is the mean.", T("a.mean()"), P("a", a, hl=[(0, 1)]), O("mean →"), P("", np.nan, hl=True))
F("`np.isnan(a)` marks the gaps: True where a value is missing.", T("np.isnan(a)"), P("isnan", np.isnan(a), hl=np.isnan(a)))
F("`np.nanmean(a)` skips the gap and averages the three real values: (72 + 95 + 88) / 3 = 85.", T("np.nanmean(a)"), P("a", a, mark=~np.isnan(a)), O("nanmean →"), P("", np.nanmean(a), mark=True))
```

---
Ignoring gaps is one choice. The others are to **drop** the rows with gaps, or to **fill** (impute) them with a sensible value. Which is right depends on why the data is missing, which is a question for the data, not for NumPy.

```python
import numpy as np
t = np.array([[72, np.nan, 95],
              [110, 125, np.nan],
              [64, 66, 70]])
complete = t[~np.isnan(t).any(axis=1)]          # drop rows with any gap
print(complete)
col_means = np.nanmean(t, axis=0)
filled = np.where(np.isnan(t), col_means, t)    # fill each gap with its column's mean
print(np.round(filled, 1))
print(np.nan_to_num(t, nan=0.0))                # or fill with a fixed value
```

Filling with the column mean keeps every row but makes the data look less spread out than it really is; dropping rows keeps the data honest but can throw a lot away. In pandas (lessons 19 to 25) you will do the same with `dropna` and `fillna`.

?check | Which line counts the missing values in each column of `t`? | `(t == np.nan).sum(axis=0)` | `np.isnan(t).sum(axis=0)` | `t.isnan().count()` | `np.nansum(t, axis=0)` | 1 | isnan marks the gaps as True, and summing down axis 0 counts them per column. Comparing with == np.nan is always False.

---
drill | missing

=== dist | Percentiles, histograms and correlation
A **percentile** is the value below which a given share of the data falls. The 50th percentile is the median; the 25th and 75th are the **quartiles**, and the gap between them, the **interquartile range (IQR)**, is a robust measure of spread. The 90th percentile of waiting times is the wait that 90% of patients beat, which is often the figure a hospital is judged on.

```python
import numpy as np
rng = np.random.default_rng(42)
wait = rng.gamma(shape=2, scale=15, size=2000)      # waiting times in minutes
q1, med, q3, p90 = np.percentile(wait, [25, 50, 75, 90])
print(f"median {med:.1f}, IQR {q3 - q1:.1f}, 90th percentile {p90:.1f}")
iqr = q3 - q1
outliers = (wait < q1 - 1.5 * iqr) | (wait > q3 + 1.5 * iqr)
print(outliers.sum(), "outliers by the 1.5 × IQR rule")
print(np.quantile(wait, 0.9))                       # the same, with shares from 0 to 1
```

The 1.5 × IQR rule is the one box plots use to draw outlier points.

?check | The 90th percentile of delivery times is 42 minutes. What does that mean? | Exactly 90 of the deliveries took 42 minutes | 90% of deliveries took 42 minutes or less | The average delivery took about 42 minutes | 42% of all the deliveries arrived late | 1 | A percentile is the value below which that share of the data falls.

---
A **histogram** counts how many values fall into each range ("bin"). `np.histogram` returns the counts and the bin edges, and is what `plt.hist` draws:

```python
import numpy as np
age = np.array([23, 35, 41, 47, 52, 58, 61, 66, 70, 72, 79, 84])
counts, edges = np.histogram(age, bins=[0, 40, 60, 80, 120])
for c, lo, hi in zip(counts, edges[:-1], edges[1:]):
    print(f"{lo:>3}-{hi:<3} {'#' * c} {c}")
print(np.digitize(age, [40, 60, 80]))      # which bin each person falls in
print(np.bincount(np.array([0, 2, 2, 1, 2, 0])))   # counts of 0, 1, 2, ... for small whole numbers
```

The **correlation** between two variables measures how closely they move together, from −1 (one goes up exactly as the other goes down) through 0 (no straight-line relation) to +1 (they rise together). `np.corrcoef` returns a table of correlations between every pair:

```python
import numpy as np
age = np.array([25, 35, 45, 55, 65, 75])
bp = np.array([115, 120, 128, 135, 141, 150])
steps = np.array([11000, 9500, 9000, 7000, 6000, 4000])
r = np.corrcoef([age, bp, steps])
print(np.round(r, 3))
print(round(r[0, 1], 3), "age and blood pressure")
```

Correlation is not causation, and it only measures **straight-line** relations: a perfect U shape can have a correlation near 0.

!def Percentile | The value below which a given percentage of the data lies. The 50th is the median, the 25th and 75th are the quartiles, and their difference is the interquartile range (IQR), a spread measure that ignores outliers.

?check | `np.corrcoef(x, y)[0, 1]` is −0.95. What does that say? | y does not depend on x at all | As x goes up, y goes down, almost in a straight line | x causes y to fall | The data has a mistake, because correlation cannot be negative | 1 | A correlation near −1 means a strong straight-line relation where one variable falls as the other rises. It says nothing about cause.

---
drill | dist

=== mistakes | Mistakes to watch for
- **Mixing up axis 0 and 1.** The axis you name disappears: axis=0 gives one result per column.
- **Mean with outliers.** Report the median too.
- **std mismatch with pandas.** NumPy uses n, pandas n − 1; pass `ddof=1` to match.
- **nan spreading.** Use the nan- functions, or count the gaps first with `np.isnan(...).sum()`.
- **`a.sort()` returns None.** Use `np.sort(a)` for a sorted copy.
- **Sorting columns separately.** It breaks rows apart; use argsort on one column.
- **argmax is a position**, not a value.
- **Correlation as cause.** It only measures straight-line association.
- **Percentile in the wrong unit.** `np.percentile` takes 0 to 100; `np.quantile` takes 0 to 1.

=== summary | Summary
| Idea | Remember |
|---|---|
| summaries | `sum mean median min max argmin argmax std var ptp` |
| robust | the median and IQR resist outliers; the mean and std do not |
| ddof | NumPy std divides by n; `ddof=1` divides by n − 1 like pandas |
| axis | the named axis disappears; tuples remove several; `keepdims=True` keeps it as size 1 |
| sorting | `np.sort` copies; `argsort` gives the order to sort other arrays and whole rows |
| top k | `argsort(...)[::-1][:k]`, or `argpartition` for huge arrays |
| counts | `np.unique(..., return_counts=True)`, `np.bincount`, `np.histogram` |
| missing | nan spreads; `isnan`; `nanmean` etc.; drop or fill with `np.where` |
| distribution | `percentile` (0–100), `quantile` (0–1), IQR, `corrcoef` |

**Interview questions.** *When would you use the median instead of the mean?* When the data is skewed or has outliers, because the median is not pulled by extreme values. *What does `axis=0` mean in `X.mean(axis=0)`?* Average down the rows, giving one mean per column (per feature). *How do you get the indices of the 5 largest values?* `np.argsort(a)[-5:][::-1]`, or `np.argpartition(a, -5)[-5:]` for very large arrays.

=== exam | Summaries exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the vital-signs monitor
`hr` is a table of heart rates: one row per patient, one column per hour. Write these functions without loops, and do not change `hr`.

1. `hourly_average(hr)`: the average of each hour (column), rounded to 1 decimal.
2. `patient_peak(hr)`: the highest reading of each patient (row).
3. `alerts(hr, limit=120)`: how many readings in the whole table are above `limit`.
4. `worst_patient(hr)`: the row number of the patient with the highest average.
5. `normalise(hr)`: each patient's readings minus that patient's own average.

project | monitor
