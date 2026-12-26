=== why | Why NumPy exists
Python lists are flexible, but slow for numbers: adding one to a million values means a Python loop of a million steps. **NumPy** stores numbers in compact **arrays** and runs the maths in fast compiled code, a whole array at a time. Almost every data and machine-learning library (pandas, scikit-learn, PyTorch) is built on it.

```python
import numpy as np
hr = np.array([72, 95, 64, 130, 88])
print(hr + 5)          # every value, no loop
print(hr.mean(), hr.max())
print(hr[hr > 90])     # only the high readings
```

The first time you press Run here, the browser also downloads NumPy, so it takes longer; after that it is quick.

?check | What does `hr + 5` do for a NumPy array? | Adds 5 to the end of it | Adds 5 to every value | Raises a TypeError | Joins 5 onto the array | 1 | Arithmetic on an array works on every element at once, with no loop.

=== arrays | Making arrays
`np.array` turns a list into an array. Unlike a list, every element has the same type (the **dtype**), and an array has a **shape**: its size along each direction.

```python
import numpy as np
a = np.array([72, 95, 64])
b = np.array([[1, 2, 3], [4, 5, 6]])
print(a.dtype, a.shape, a.ndim)
print(b.shape, b.size)
print(np.array([1, 2.5, 3]).dtype)    # one decimal makes them all floats
```

!def Array | A grid of numbers of one type. `shape` gives its size in each dimension, `ndim` the number of dimensions, `size` the total count, and `dtype` the type of every element.

---
NumPy can build common arrays directly:

```python
import numpy as np
print(np.zeros(4))
print(np.ones((2, 3)))
print(np.arange(0, 20, 5))         # like range, but an array
print(np.linspace(0, 1, 5))        # 5 evenly spaced values from 0 to 1
print(np.arange(12).reshape(3, 4))
```

`reshape` changes the shape without changing the data; the total size must stay the same: 12 values can be 3 × 4 or 2 × 6, not 5 × 3.

?check | What is `np.arange(12).reshape(3, 4).shape`? | (12,) | (3, 4) | (4, 3) | 12 | 1 | reshape(3, 4) gives 3 rows and 4 columns.

---
drill | arrays

=== vector | Maths on whole arrays
Arithmetic between an array and a number, or between two arrays of the same shape, works element by element. This is called **vectorisation**:

```python
import numpy as np
price = np.array([450, 1200, 980])
qty = np.array([2, 1, 3])
print(price * qty)
print((price * qty).sum())
print(np.round(price * 1.17, 2))
print(np.sqrt(np.array([16, 25, 144])))
```

!def Vectorisation | Writing maths on whole arrays instead of loops. `a * b` multiplies matching elements; `a * 2` multiplies every element. It is shorter and many times faster than a Python loop.

---
**Broadcasting** stretches a smaller array to fit a bigger one, when the shapes line up from the right. A common use: subtract each column's average from a table of readings:

```python
import numpy as np
readings = np.array([[72, 36.8], [95, 38.1], [64, 37.0]])   # rows: patients, columns: hr, temp
print(readings.mean(axis=0))
centred = readings - readings.mean(axis=0)
print(np.round(centred, 2))
weights = np.array([70, 82, 55])
heights = np.array([1.75, 1.80, 1.62])
print(np.round(weights / heights ** 2, 1))    # BMI for everyone at once
```

?check | `np.array([1, 2, 3]) * np.array([4, 5, 6])` gives? | 32 | [4, 10, 18] | [5, 7, 9] | a ValueError | 1 | * multiplies matching elements: 1×4, 2×5, 3×6. 32 would be the dot product.

---
drill | vector

=== mask | Indexing and filtering
Indexing and slicing work like lists, and a 2-D array takes `[row, column]`:

```python
import numpy as np
hr = np.array([72, 95, 64, 130, 88, 101])
print(hr[0], hr[-1], hr[1:4])
grid = np.arange(12).reshape(3, 4)
print(grid[1, 2])     # row 1, column 2
print(grid[:, 0])     # every row, column 0
print(grid[0])        # the first row
```

!def Boolean mask | A comparison on an array gives an array of True and False. Using it as an index, `a[mask]`, keeps only the elements where it is True. Combine masks with `&` (and), `|` (or) and `~` (not), each part in brackets.

---
Masks are how you filter data in NumPy and pandas:

```python
import numpy as np
hr = np.array([72, 95, 64, 130, 88, 101])
high = hr > 100
print(high)
print(hr[high], high.sum(), "high readings")
print(hr[(hr > 70) & (hr < 100)])
print(np.where(hr > 100, "alert", "ok"))
```

`high.sum()` counts the True values, because True counts as 1. `np.where(condition, a, b)` picks `a` where the condition is True and `b` elsewhere.

?check | `a = np.array([3, 8, 1, 9])`. What is `a[a > 2]`? | [True, True, False, True] | [3, 8, 9] | [8, 9] | 3 | 1 | The mask a > 2 is True for 3, 8 and 9, and indexing with it keeps exactly those.

---
drill | mask

=== agg | Totals, averages and axes
Arrays have methods for summaries: `sum`, `mean`, `min`, `max`, `std`, `argmax` (the position of the largest). On a 2-D array, `axis=0` works down the columns and `axis=1` across the rows:

```python
import numpy as np
sales = np.array([[120, 95, 160], [80, 140, 110]])   # rows: shops, columns: days
print(sales.sum())
print(sales.sum(axis=0))    # each day, both shops
print(sales.sum(axis=1))    # each shop, all days
print(sales.argmax(axis=1)) # best day for each shop
print(round(sales.std(), 2))
```

!def axis | The direction a summary runs along. `axis=0` collapses the rows and gives one result per column; `axis=1` collapses the columns and gives one result per row.

---
Two more tools you will use in statistics and machine learning: random numbers you can repeat, and percentiles.

```python
import numpy as np
rng = np.random.default_rng(42)          # the same seed gives the same numbers
sample = rng.normal(loc=120, scale=15, size=1000)    # blood pressures
print(round(sample.mean(), 1), round(sample.std(), 1))
print(np.round(np.percentile(sample, [25, 50, 75]), 1))
print((sample > 140).mean())             # share above 140
```

`(sample > 140).mean()` is the **share** of True values, because the mean of 0s and 1s is the fraction of 1s.

?check | For a 2 × 3 array, what shape does `.sum(axis=0)` give? | (2,) | (3,) | (2, 3) | a single number | 1 | axis=0 collapses the 2 rows, leaving one total for each of the 3 columns.

---
drill | agg

=== mistakes | Mistakes to watch for
- **Using `and`/`or` with arrays.** Use `&` and `|`, with each comparison in brackets: `(a > 1) & (a < 5)`.
- **Mixing up `axis=0` and `axis=1`.** axis=0 gives one result per column; axis=1 one per row.
- **Expecting `*` to be matrix multiplication.** `*` is element by element; use `@` for matrices.
- **A slice is a view.** Changing `b = a[1:3]` changes `a` too; use `a[1:3].copy()` for a separate array.
- **Mixing types.** `np.array([1, "2"])` makes everything text. Clean data first.
- **Looping over arrays.** If you write a `for` loop over an array, there is usually a vectorised way.

=== summary | Summary
| Task | Code |
|---|---|
| make | `np.array(list)`, `np.zeros(n)`, `np.ones((r, c))`, `np.arange(a, b, s)`, `np.linspace(a, b, n)` |
| describe | `a.shape`, `a.ndim`, `a.size`, `a.dtype` |
| reshape | `a.reshape(3, 4)` |
| maths | `a + 1`, `a * b`, `np.sqrt(a)`, `np.round(a, 2)`, `a @ b` |
| select | `a[0]`, `a[1:4]`, `g[r, c]`, `g[:, 0]` |
| filter | `a[a > 5]`, `a[(a > 1) & (a < 5)]`, `np.where(cond, x, y)` |
| summarise | `sum`, `mean`, `std`, `min`, `max`, `argmax`, `axis=0` or `1`, `np.percentile` |
| random | `rng = np.random.default_rng(42)`, `rng.normal(...)`, `rng.integers(...)` |

**Interview questions.** *Why is NumPy faster than lists?* Arrays store one type packed together, and operations run in compiled code over the whole array instead of a Python loop. *What is broadcasting?* NumPy's rule for combining arrays of different shapes by stretching the smaller one when the trailing dimensions match or are 1. *What is the difference between a view and a copy?* A view shares memory with the original array; a copy does not.

=== exam | NumPy exam
You have studied every part of NumPy. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the vital-signs monitor
Put everything together. A ward monitor records each patient's heart rate every hour as a 2-D array: one row per patient, one column per hour. Write these functions with NumPy, without Python loops.

1. `hourly_average(hr)`: the average heart rate for each hour (one value per column), rounded to 1 decimal, as an array.
2. `patient_peak(hr)`: the highest reading of each patient, as an array.
3. `alerts(hr, limit=120)`: how many readings are above `limit` in total, as a whole number.
4. `worst_patient(hr)`: the row number of the patient with the highest average.
5. `normalise(hr)`: subtract each patient's own average from their readings (broadcasting), rounded to 1 decimal.

project | vitals
