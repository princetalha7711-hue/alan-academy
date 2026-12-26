=== why | Why indexing matters
Real analysis is mostly about picking the right part of the data: the readings from the night shift, the patients over 65, the last seven days, the column for blood pressure. In NumPy, all of that is **indexing**: writing square brackets after an array to choose some of its elements.

NumPy has four kinds of indexing, and this lesson covers each in turn:

| Kind | Looks like | Picks |
|---|---|---|
| a position | `a[3]`, `a[-1]`, `t[1, 2]` | one element |
| a slice | `a[2:5]`, `a[::2]`, `t[:, 0]` | a regular block |
| a list of positions ("fancy") | `a[[0, 4, 7]]` | any elements, in any order |
| a mask of True/False | `a[a > 100]` | the elements that pass a test |

There is also one surprise, which causes more real bugs than anything else in NumPy: a slice is a **view**, a window onto the original data. Change the slice and you change the original. Section 4 shows exactly when that happens and how to avoid it.

```python
import numpy as np
hr = np.array([72, 95, 64, 130, 88, 101, 77])
print(hr[0], hr[-1])        # first and last
print(hr[2:5])              # positions 2, 3, 4
print(hr[[0, 3, 5]])        # three chosen positions
print(hr[hr > 90])          # every reading above 90
```

?check | Which kind of indexing would you use to get every reading above 100? | A position, like `a[100]` | A boolean mask, like `a[a > 100]` | A slice, like `a[100:]` | A list of positions, like `a[[100]]` | 1 | A comparison makes a True/False mask, and indexing with it keeps exactly the elements that passed.

=== one | Positions and slices in 1-D
Positions count from 0. Negative positions count back from the end, so `-1` is the last element and `-2` the one before it. Asking for a position that does not exist raises an `IndexError`.

```python
import numpy as np
hr = np.array([72, 95, 64, 130, 88])
print(hr[0], hr[1], hr[4])
print(hr[-1], hr[-2])
try:
    hr[5]
except IndexError as e:
    print("IndexError:", e)
```

A **slice** `start:stop:step` picks a regular run of elements. Like `range`, it starts at `start`, stops **before** `stop`, and moves by `step`. Any part can be left out: a missing start means "from the beginning", a missing stop means "to the end", and a missing step means 1.

```anim Reading a slice: start, stop, step
a = np.array([10, 11, 12, 13, 14, 15, 16, 17])
F("Eight readings, at positions 0 to 7.", T("a = np.array([10, 11, 12, 13, 14, 15, 16, 17])"), P("a", a))
F("`a[2:6]` starts at position 2 and stops before position 6, so it takes positions 2, 3, 4 and 5: four values.", T("a[2:6]"), P("a", a, hl=[(0, 2), (0, 3), (0, 4), (0, 5)]), O("→"), P("a[2:6]", a[2:6], mark=np.ones(4, bool)))
F("`a[:3]` leaves out the start, so it begins at 0: the first three values.", T("a[:3]"), P("a", a, hl=[(0, 0), (0, 1), (0, 2)]), O("→"), P("a[:3]", a[:3], mark=np.ones(3, bool)))
F("`a[-3:]` starts three from the end and runs to the end: the last three values.", T("a[-3:]"), P("a", a, hl=[(0, 5), (0, 6), (0, 7)]), O("→"), P("a[-3:]", a[-3:], mark=np.ones(3, bool)))
F("`a[::2]` uses a step of 2: every second value, starting at 0.", T("a[::2]"), P("a", a, hl=[(0, 0), (0, 2), (0, 4), (0, 6)]), O("→"), P("a[::2]", a[::2], mark=np.ones(4, bool)))
F("`a[::-1]` uses a step of −1: it walks backwards, which reverses the array.", T("a[::-1]"), P("a", a), O("→"), P("a[::-1]", a[::-1], mark=np.ones(8, bool)))
```

```python
import numpy as np
week = np.array([120, 95, 160, 140, 110, 70, 65])    # Monday to Sunday
print(week[:5])       # weekdays
print(week[5:])       # the weekend
print(week[::2])      # Monday, Wednesday, Friday, Sunday
print(week[::-1])     # Sunday back to Monday
print(week[1:-1])     # everything except the first and last day
```

Unlike a single position, a slice never raises an error for going too far: `week[5:100]` simply stops at the end. That is convenient, but it also means a wrong slice fails silently, so check the length of what you get.

?check | `a = np.arange(10)`. What is `a[3:8:2]`? | [3 4 5 6 7] | [3 5 7] | [3 5 7 9] | [4 6 8] | 1 | Start at 3, stop before 8, step 2: positions 3, 5 and 7.

---
drill | one

=== two | Rows, columns and higher dimensions
A 2-D array takes one index per dimension, separated by a comma: `t[row, column]`. Each index can be a position or a slice, and a lone `:` means "all of this dimension".

```python
import numpy as np
t = np.array([[72, 80, 95, 88],
              [110, 125, 131, 118],
              [64, 66, 70, 61]])    # rows: 3 patients, columns: 4 hours
print(t[1, 2])        # patient 1, hour 2
print(t[0])           # patient 0, every hour (a whole row)
print(t[:, 0])        # every patient, hour 0 (a whole column)
print(t[:2, 1:3])     # patients 0-1, hours 1-2 (a block)
print(t[-1, -1])      # the last patient's last reading
```

```anim Picking rows, columns and blocks from a table
t = np.array([[72, 80, 95, 88], [110, 125, 131, 118], [64, 66, 70, 61]])
F("A table of 3 patients (rows) by 4 hours (columns). The first index always chooses rows, the second columns.", T("t.shape   # (3, 4)"), P("t", t))
F("`t[1, 2]` is row 1, column 2: a single value, 131.", T("t[1, 2]"), P("t", t, hl=[(1, 2)]), O("→"), P("value", t[1, 2], mark=True))
F("`t[0]` gives only a row index, so it takes the whole of row 0. It is the same as `t[0, :]`.", T("t[0]   # same as t[0, :]"), P("t", t, hl=[(0, c) for c in range(4)]), O("→"), P("t[0]", t[0], mark=np.ones(4, bool)))
F("`t[:, 0]` takes every row (the `:`) but only column 0: the first hour for each patient. The result is a 1-D array.", T("t[:, 0]"), P("t", t, hl=[(r, 0) for r in range(3)]), O("→"), P("t[:, 0]", t[:, 0], mark=np.ones(3, bool)))
F("`t[:2, 1:3]` combines two slices: rows 0 and 1, columns 1 and 2. The result is a smaller table of shape (2, 2).", T("t[:2, 1:3]"), P("t", t, hl=[(0, 1), (0, 2), (1, 1), (1, 2)]), O("→"), P("t[:2, 1:3]", t[:2, 1:3], mark=np.ones((2, 2), bool)))
```

?check | `t` has shape (3, 4). What is the shape of `t[:, 1]`? | (3, 1) | (3,) | (1, 4) | (4,) | 1 | A single column position removes that dimension: you get one value per row, as a 1-D array of shape (3,).

---
Notice what happens to the shape. A **position** removes its dimension; a **slice** keeps it, even if the slice has length 1. This matters when a library expects a particular shape:

```python
import numpy as np
t = np.arange(12).reshape(3, 4)
print(t[:, 1].shape)       # (3,)   a position: the column dimension is gone
print(t[:, 1:2].shape)     # (3, 1) a slice of length 1: still a column
print(t[1].shape, t[1:2].shape)
```

You may also see the older style `t[1][2]`. It gives the same value as `t[1, 2]`, but it works in two steps (first a row, then a position in it) and is slower; with slices it can give a different answer, so prefer the comma form.

---
The same rules extend to any number of dimensions: one index per dimension, outermost first. A colour image is a good example. It has shape (height, width, 3), where the last dimension holds the red, green and blue values of each pixel:

```python
import numpy as np
img = np.zeros((4, 6, 3), dtype=np.uint8)   # a tiny 4 × 6 image, all black
img[:, :, 0] = 255                          # red channel full everywhere
img[1:3, 2:4] = [0, 0, 255]                 # a blue square in the middle
print(img.shape)
print(img[0, 0])          # top-left pixel: [255 0 0], red
print(img[1, 2])          # inside the square: [0 0 255], blue
print(img[:, :, 2])       # the blue channel as a 4 × 6 table
```

The `...` (ellipsis) means "all the dimensions in between", so `img[..., 0]` is the same as `img[:, :, 0]`. It is handy when you do not know how many dimensions an array has.

?check | `img` has shape (480, 640, 3). What is `img[100, 200]`? | One number: the brightness of that pixel | The 3 colour values of one pixel | A whole row of 640 pixels from row 100 | An IndexError, because 200 is too large | 1 | Two indices fix the row and column, leaving the last dimension: the red, green and blue values of that pixel.

---
drill | two

=== views | Views and copies
This is the part of NumPy that surprises almost everyone. A **slice does not copy the data.** It is a **view**: a new array object that looks at the same memory as the original. If you change a value through the view, the original changes too.

```python
import numpy as np
hr = np.array([72, 95, 64, 130, 88])
night = hr[2:4]          # a view of positions 2 and 3
night[0] = 0             # change the view...
print(night)
print(hr)                # ...and the original has changed!
```

```anim A slice is a window onto the same data
hr = np.array([72, 95, 64, 130, 88])
F("`hr` holds five readings in one block of memory.", T("hr = np.array([72, 95, 64, 130, 88])"), P("hr", hr))
F("`night = hr[2:4]` does not copy anything. `night` is a window onto positions 2 and 3 of the same memory.", T("night = hr[2:4]"), P("hr", hr, hl=[(0, 2), (0, 3)]), O("⇄"), P("night", hr[2:4], hl=np.ones(2, bool)))
h2 = hr.copy(); h2[2] = 0
F("`night[0] = 0` writes into the shared memory. The value at position 2 of `hr` is now 0 as well.", T("night[0] = 0"), P("hr", h2, mark=[(0, 2)]), O("⇄"), P("night", h2[2:4], mark=[(0, 0)]))
F("`safe = hr[2:4].copy()` makes a real copy with its own memory. Changing `safe` leaves `hr` alone.", T("safe = hr[2:4].copy()\nsafe[0] = 999"), P("hr", h2), O("≠"), P("safe", np.array([999, 130]), mark=[(0, 0)]))
```

Why does NumPy do this? Speed and memory. Slicing a million-row array is instant because nothing is copied. The price is that you must ask for a copy when you need one, with `.copy()`.

!def View | An array that shares memory with another array. Slices and `reshape` usually give views. Changing a view changes the original. `.copy()` gives an independent array. `a.base is not None` tells you that `a` is a view of something.

---
Here is the bug in a realistic form. A function "cleans" the first readings of a patient record, and silently damages the caller's data:

```python
import numpy as np
def clean_start(readings):
    start = readings[:3]
    start[start > 150] = 150     # cap the first readings at 150
    return start

record = np.array([180, 95, 200, 88, 76])
print(clean_start(record))
print(record)        # the caller's record was changed too!

def clean_start_safe(readings):
    start = readings[:3].copy()
    start[start > 150] = 150
    return start

record = np.array([180, 95, 200, 88, 76])
print(clean_start_safe(record), record)
```

The rule for functions: if a function changes an array it was given and the caller did not ask for that, it should `.copy()` first.

?check | `a = np.arange(5)`, then `b = a[1:3]` and `b[:] = -1`. What is `a`? | [0 1 2 3 4], because b is a copy | [0 -1 -1 3 4] | [-1 -1], because a became b | an error: views are read-only | 1 | b is a view of positions 1 and 2 of a, so writing into b writes into a.

---
Which operations give views and which give copies? The rule of thumb: anything that can be described as "the same memory, looked at differently" is a view.

| Operation | Gives | Note |
|---|---|---|
| slice `a[1:4]`, `t[:, 0]` | view | |
| `a.reshape(...)` | usually a view | |
| `a.T` (transpose) | view | |
| fancy index `a[[0, 2]]` | copy | |
| boolean mask `a[a > 0]` | copy | |
| `a.copy()`, `np.array(a)` | copy | |
| arithmetic `a + 1` | new array | |

```python
import numpy as np
a = np.arange(6)
print(np.shares_memory(a, a[1:4]))       # True: a view
print(np.shares_memory(a, a[[1, 2, 3]])) # False: fancy indexing copies
print(np.shares_memory(a, a[a > 2]))     # False: a mask copies
print(a[1:4].base is a)                  # a view remembers where it came from
```

?check | Which of these gives a copy, not a view? | `a[2:5]` | `a[[2, 3, 4]]` | `a.reshape(2, -1)` | `a.T` | 1 | Indexing with a list of positions (fancy indexing) always copies. Slices, reshape and transpose give views.

---
drill | views

=== fancy | Lists of positions and boolean masks
**Fancy indexing** passes a list (or array) of positions. You get exactly those elements, in the order you list them, and you can repeat positions. It is how you pick, reorder or sample rows.

```python
import numpy as np
names = np.array(["Asha", "Bilal", "Chen", "Dana", "Emeka"])
scores = np.array([71, 88, 64, 93, 79])
print(scores[[3, 1]])          # Dana's and Bilal's scores
order = np.argsort(scores)[::-1]   # positions from highest to lowest
print(names[order])            # names ranked by score
print(scores[[0, 0, 4]])       # positions can repeat
```

On a 2-D array, a list in the first position picks whole rows. Lists in both positions pick **pairs**: `t[[0, 2], [1, 3]]` means the elements at (0, 1) and (2, 3), not a block.

```python
import numpy as np
t = np.arange(12).reshape(3, 4)
print(t[[0, 2]])               # rows 0 and 2
print(t[:, [3, 0]])            # columns 3 and 0, in that order
print(t[[0, 2], [1, 3]])       # two single elements: (0,1) and (2,3)
print(t[np.ix_([0, 2], [1, 3])])  # the block of rows 0,2 × columns 1,3
```

?check | `t = np.arange(12).reshape(3, 4)`. What is `t[[0, 1], [0, 1]]`? | the 2 × 2 block [[0 1] [4 5]] | [0 5] | [0 1] | [[0 1]] | 1 | Two lists are paired up: positions (0, 0) and (1, 1), so 0 and 5. Use np.ix_ for a block.

---
A **boolean mask** is an array of True and False of the same shape. Comparisons make masks, and indexing with a mask keeps the elements where it is True. This is the most used tool in data analysis, and pandas filters work exactly the same way.

```anim Filtering with a boolean mask
hr = np.array([72, 130, 64, 115, 88, 101])
F("Six heart rates. We want the ones above 100.", T("hr = np.array([72, 130, 64, 115, 88, 101])"), P("hr", hr))
F("`hr > 100` compares every value with 100 and gives a mask of the same shape: True where the test passes.", T("mask = hr > 100"), P("hr", hr), O("> 100"), P("mask", hr > 100, hl=hr > 100))
F("`hr[mask]` keeps the values where the mask is True, in their original order.", T("hr[mask]"), P("hr", hr, hl=hr > 100), O("→"), P("hr[mask]", hr[hr > 100], mark=np.ones(3, bool)))
F("Because True counts as 1 and False as 0, `mask.sum()` counts the readings above 100, and `mask.mean()` gives their share.", T("mask.sum()    # 3\nmask.mean()   # 0.5"), P("mask", hr > 100, hl=hr > 100), O("sum →"), P("count", (hr > 100).sum(), mark=True))
```

```python
import numpy as np
hr = np.array([72, 130, 64, 115, 88, 101])
age = np.array([34, 71, 25, 80, 66, 45])
high = hr > 100
print(high)
print(hr[high])
print(high.sum(), "high readings,", high.mean(), "of all")
print(age[high])                 # a mask from one array can filter another of the same length
```

The last line is the pattern behind every table filter: build a mask from one column, apply it to another.

---
To combine tests, use `&` (and), `|` (or) and `~` (not), and put **brackets round each comparison**. Python's `and` and `or` do not work on arrays, and without brackets `&` is applied before `>` and you get a confusing error.

```python
import numpy as np
hr = np.array([72, 130, 64, 115, 88, 101])
age = np.array([34, 71, 25, 80, 66, 45])
print(hr[(hr > 100) & (age > 65)])     # high and older
print(hr[(hr < 65) | (hr > 120)])      # either very low or very high
print(hr[~(hr > 100)])                 # not high
try:
    hr[hr > 100 and age > 65]
except ValueError as e:
    print("ValueError:", str(e)[:70])
```

The error *"The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()"* always means you used `and`, `or`, `not` or an `if` on a whole array. `a.any()` asks "is any element True?" and `a.all()` asks "are they all True?".

!def Boolean mask | An array of True and False, usually made by a comparison such as `a > 100`. Indexing with it, `a[mask]`, returns a copy of the elements where it is True. Combine masks with `&`, `|` and `~`, with brackets round each comparison; `mask.sum()` counts the Trues.

?check | Which line keeps readings between 60 and 100? | `a[a > 60 and a < 100]` | `a[(a > 60) & (a < 100)]` | `a[a > 60 & a < 100]` | `a[(60 < a) and (a < 100)]` | 1 | Arrays need & with brackets round each test. `and` and the chained form raise "truth value ... is ambiguous".

---
drill | fancy

=== where | Changing values and finding positions
Indexing also works on the **left** of `=`, to change the chosen elements in place. With a mask, this is how you cap, replace or clean values:

```python
import numpy as np
temps = np.array([36.8, 41.9, 37.2, -1.0, 38.5])   # -1 means "sensor failed"
temps[temps < 0] = np.nan          # mark failures as missing
temps[temps > 41] = 41             # cap impossible readings
print(temps)
scores = np.array([45, 88, 102, 67])
scores[scores > 100] = 100
print(scores)
```

`np.where(condition, x, y)` builds a **new** array: `x` where the condition is True, `y` where it is False. It is NumPy's version of "if ... else" for a whole array, and leaves the original unchanged.

```python
import numpy as np
hr = np.array([72, 130, 64, 115, 88])
print(np.where(hr > 100, "alert", "ok"))
print(np.where(hr > 100, 100, hr))          # cap at 100, as a new array
bonus = np.where(hr > 100, hr * 0.1, 0)
print(bonus)
```

```anim np.where picks from two choices, element by element
hr = np.array([72, 130, 64, 115, 88])
F("We want a label for each reading: 'alert' above 100, otherwise 'ok'.", T("np.where(hr > 100, 'alert', 'ok')"), P("hr", hr))
F("First the condition is worked out for every element.", T("hr > 100"), P("condition", hr > 100, hl=hr > 100))
F("Where the condition is True, np.where takes the first choice; where it is False, the second.", T("np.where(hr > 100, 'alert', 'ok')"), P("condition", hr > 100, hl=hr > 100), O("→"), P("result", np.where(hr > 100, "alert", "ok"), hl=hr > 100, mark=hr <= 100))
F("The choices can be arrays too. Here readings above 100 are replaced by 100 and the rest kept: a cap, as a new array.", T("np.where(hr > 100, 100, hr)"), P("hr", hr, hl=hr > 100), O("→"), P("capped", np.where(hr > 100, 100, hr), mark=hr > 100))
```

---
Sometimes you need the **positions** where something is true, not the values. `np.where(condition)` with one argument, or `np.nonzero`, returns them. `np.argmax` and `np.argmin` give the position of the largest and smallest value, and `np.isin` tests membership in a list:

```python
import numpy as np
hr = np.array([72, 130, 64, 115, 88])
print(np.where(hr > 100)[0])       # positions of the high readings
print(np.nonzero(hr > 100)[0])     # the same
print(hr.argmax(), hr.argmin())    # where the highest and lowest are
wards = np.array(["A", "C", "B", "A", "D"])
print(np.isin(wards, ["A", "B"]))  # in ward A or B?
print(hr[np.isin(wards, ["A", "B"])])
```

`np.where(cond)` returns a tuple with one array per dimension, which is why the examples take `[0]`. For a 2-D array you get row positions and column positions:

```python
import numpy as np
t = np.array([[72, 130], [115, 64]])
rows, cols = np.where(t > 100)
print(rows, cols)
for r, c in zip(rows, cols):
    print(f"patient {r}, hour {c}: {t[r, c]}")
```

?check | `a = np.array([5, 12, 7, 20])`. What is `np.where(a > 10, 0, a)`? | [12 20] | [5 0 7 0] | [1 3] | [0 12 0 20] | 1 | Where the test is True (12 and 20) the result takes 0; elsewhere it keeps a's value.

---
drill | where

=== mistakes | Mistakes to watch for
- **Off-by-one slices.** `a[2:5]` has 3 elements; the stop is never included.
- **IndexError** comes from a single position past the end; a slice past the end silently stops.
- **A slice is a view.** Changing it changes the original. Use `.copy()`, especially inside functions.
- **Position or slice?** `t[:, 1]` has shape (3,); `t[:, 1:2]` has shape (3, 1). Libraries can care.
- **Two lists pair up.** `t[[0, 2], [1, 3]]` gives two elements, not a block; use `np.ix_` for a block.
- **`and` / `or` on arrays.** Use `&`, `|`, `~` with brackets round each comparison.
- **`== np.nan`** never matches; use `np.isnan`.
- **Forgetting `[0]`.** `np.where(cond)` returns a tuple of arrays.
- **Masks of a different length.** A mask must have the same shape as the array it filters.

=== summary | Summary
| Idea | Remember |
|---|---|
| positions | from 0; negative from the end; past the end is IndexError |
| slices | `start:stop:step`, stop excluded; `::-1` reverses |
| 2-D | `t[row, col]`; `:` means all; a position removes a dimension, a slice keeps it |
| views | slices, reshape and `.T` share memory; `.copy()` to be safe |
| fancy indexing | a list of positions; any order, repeats allowed; always a copy |
| masks | comparisons give True/False; `a[mask]`; `&`, `|`, `~` with brackets |
| assignment | `a[mask] = value` changes in place |
| `np.where` | 3 arguments: choose element by element; 1 argument: positions |
| positions | `argmax`, `argmin`, `nonzero`, `isin` |

**Interview questions.** *What is the difference between a view and a copy in NumPy?* A view shares memory with the original, so changes show in both; slicing gives views, fancy and boolean indexing give copies. *How do you select rows of a 2-D array where column 0 is above 100?* `t[t[:, 0] > 100]`. *Why does `a[a > 1 and a < 5]` fail?* `and` asks for one True/False for the whole array; use `(a > 1) & (a < 5)`.

=== exam | Indexing exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the night-shift report
A ward stores heart rates in a table `t` with one row per patient and one column per hour (24 columns, hour 0 is midnight). Ages are in a separate array. Write these functions without loops, and **without changing the arrays you are given**.

1. `night(t)`: the readings from hours 0 to 5 (6 columns) for every patient.
2. `last_hours(t, n)`: the last `n` hours for every patient.
3. `alerts(t, limit)`: a list of `(patient, hour)` pairs, as Python ints, where the reading is above `limit`, in row order.
4. `older_high(t, ages, limit)`: the rows (whole patients) whose age is over 65 **and** whose highest reading is above `limit`.
5. `capped(t, limit)`: a copy of `t` with every reading above `limit` replaced by `limit`.

project | night
