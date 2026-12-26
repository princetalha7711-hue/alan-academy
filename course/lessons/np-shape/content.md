=== why | Why shapes keep changing
Data rarely arrives in the shape you need. A sensor sends one long stream of numbers that you want as a table of days × hours. scikit-learn wants features as a 2-D table, even when there is only one feature. Two months of records arrive as two tables to be stacked. An image library wants channels first when your array has them last. A neural network wants a batch of images as one 4-D array.

This lesson covers every tool for changing the shape of data without changing the values:

| Task | Tools |
|---|---|
| same values, new shape | `reshape`, `-1`, `ravel`, `flatten` |
| swap or add dimensions | `.T`, `transpose`, `swapaxes`, `np.newaxis`, `expand_dims`, `squeeze` |
| join arrays | `concatenate`, `vstack`, `hstack`, `stack`, `column_stack` |
| split and repeat | `split`, `array_split`, `repeat`, `tile` |

The key question each time is **"which axis?"**. Every function here takes an `axis` argument, and getting it right is most of the skill.

```python
import numpy as np
stream = np.arange(1, 25)              # 24 hourly readings in a row
day = stream.reshape(4, 6)             # 4 blocks of 6 hours
print(day)
print(day.T.shape)                     # swapped: 6 × 4
print(np.vstack([day, day]).shape)     # two days stacked: 8 × 6
```

?check | Do reshape, transpose and stacking change any of the values? | Yes: they round the values to fit the new shape | No: only the arrangement changes | Yes: reshape sorts the values first | Only transpose changes them, by flipping the sign | 1 | Every tool in this lesson rearranges the same values; none of them computes anything new.

=== reshape | reshape, ravel and flatten
`reshape` reads the values in order, **row by row** (the last index changes fastest), and pours them into the new shape. The size must stay the same.

```anim How reshape pours values row by row
a = np.arange(1, 13)
F("Twelve values in one row, shape (12,).", T("a = np.arange(1, 13)"), P("a", a))
F("`a.reshape(3, 4)` fills the first row with the first four values...", T("a.reshape(3, 4)"), P("a", a, hl=[(0, i) for i in range(4)]), O("→"), P("(3, 4)", a.reshape(3, 4), hl=[(0, i) for i in range(4)]))
F("...then the second row with the next four, and so on. The order of the values never changes.", T("a.reshape(3, 4)"), P("a", a, hl=[(0, i) for i in range(4, 12)]), O("→"), P("(3, 4)", a.reshape(3, 4), mark=np.ones((3, 4), bool)))
F("The same 12 values as (4, 3): the rows are now three values long.", T("a.reshape(4, 3)"), P("(4, 3)", a.reshape(4, 3), mark=np.ones((4, 3), bool)))
F("And as (2, 6). Any shape works as long as rows × columns = 12. (5, 3) = 15 would fail.", T("a.reshape(2, 6)"), P("(2, 6)", a.reshape(2, 6), mark=np.ones((2, 6), bool)))
```

```python
import numpy as np
a = np.arange(1, 13)
print(a.reshape(3, 4))
print(a.reshape(2, 2, 3))     # 2 blocks of 2 rows of 3
print(a.reshape(-1, 4))       # -1: "work out the rows"
print(a.reshape(3, -1))       # -1: "work out the columns"
print(a.reshape(-1))          # back to one row, whatever the shape was
try:
    a.reshape(-1, -1)
except ValueError as e:
    print("ValueError:", e)
```

Only one dimension can be `-1`, because NumPy can work out one missing number but not two.

!def reshape | Returns the same values in a new shape, read and written row by row. The total size must not change; one dimension may be `-1`, meaning "whatever fits". It usually returns a **view**, so changing the result changes the original.

?check | `a` has 30 values. What is `a.reshape(-1, 5, 2).shape`? | (5, 5, 2), because -1 copies the 5 | (3, 5, 2) | (30, 5, 2), because -1 means keep all 30 | a ValueError: only 2-D shapes can use -1 | 1 | 5 × 2 = 10 values per block, and 30 / 10 = 3 blocks.

---
The order matters when you build data. Suppose 2 patients each have 3 readings, sent as one stream: patient 0's three, then patient 1's three. `reshape(2, 3)` gives one row per patient. But if the stream was sent **hour by hour** (both patients for hour 0, then both for hour 1...), you must reshape to (3, 2) and then transpose:

```python
import numpy as np
by_patient = np.array([72, 75, 71, 98, 102, 99])       # p0 h0-2, then p1 h0-2
print(by_patient.reshape(2, 3))                        # rows are patients
by_hour = np.array([72, 98, 75, 102, 71, 99])          # h0: p0 p1, h1: p0 p1 ...
print(by_hour.reshape(3, 2))                           # rows are hours
print(by_hour.reshape(3, 2).T)                         # rows are patients again
```

Reshaping data the wrong way gives no error: the numbers just end up in the wrong places. Always check one or two values by hand after a reshape.

---
To turn any array back into one row there are two methods:

| | `a.ravel()` | `a.flatten()` |
|---|---|---|
| returns | a view when it can | always a copy |
| changing the result | can change `a` | never changes `a` |
| speed | faster (no copy) | copies the data |

```python
import numpy as np
t = np.arange(6).reshape(2, 3)
r = t.ravel(); f = t.flatten()
r[0] = 100; f[1] = 200
print(t)            # the ravel change shows; the flatten change does not
```

The most common reshape in machine learning is the single-feature column. scikit-learn needs `X` to be 2-D (rows = samples, columns = features), so one feature must be shape (n, 1), not (n,):

```python
import numpy as np
age = np.array([34, 71, 25, 80, 66])
X = age.reshape(-1, 1)
print(age.shape, X.shape)
print(X)
```

?check | scikit-learn says "Expected 2D array, got 1D array instead" for `x` of shape (200,). What is the usual fix? | `x.reshape(200)` | `x.reshape(-1, 1)` | `x.T`, to turn the row into a column | `x.flatten()`, to make it 2-D | 1 | One feature for 200 samples must be a column of shape (200, 1). Transposing a 1-D array does nothing.

---
drill | reshape

=== axes | Transposing, adding and removing dimensions
`a.T` **transposes**: rows become columns. For a 2-D table it flips across the diagonal, so shape (r, c) becomes (c, r). It is a view, and costs nothing.

```python
import numpy as np
t = np.array([[72, 80, 95],
              [110, 125, 131]])     # 2 patients × 3 hours
print(t.T)                          # 3 hours × 2 patients
print(t.shape, t.T.shape)
v = np.array([1, 2, 3])
print(v.T.shape)                    # a 1-D array has nothing to swap
```

```anim Transpose: rows become columns
t = np.array([[72, 80, 95], [110, 125, 131]])
F("Two patients (rows) by three hours (columns): shape (2, 3).", T("t.shape   # (2, 3)"), P("t", t, hl=[(0, 0), (0, 1), (0, 2)]))
F("Transposing turns row 0 into column 0. The value at [i, j] moves to [j, i].", T("t.T"), P("t", t, hl=[(0, 0), (0, 1), (0, 2)]), O("→"), P("t.T", t.T, hl=[(0, 0), (1, 0), (2, 0)]))
F("Row 1 becomes column 1. The result has shape (3, 2): one row per hour.", T("t.T.shape   # (3, 2)"), P("t", t, hl=[(1, 0), (1, 1), (1, 2)]), O("→"), P("t.T", t.T, mark=[(0, 1), (1, 1), (2, 1)]))
```

For arrays with more dimensions, `np.transpose(a, axes)` puts the axes in any order you list, and `np.swapaxes(a, i, j)` swaps two of them. A common use: image libraries store pixels as (height, width, channels), while PyTorch wants (channels, height, width):

```python
import numpy as np
img = np.zeros((480, 640, 3))               # height, width, channels
chw = np.transpose(img, (2, 0, 1))          # channels, height, width
print(chw.shape)
print(np.swapaxes(img, 0, 1).shape)         # width and height swapped
print(np.moveaxis(img, -1, 0).shape)        # move the last axis to the front
```

?check | `x` has shape (32, 28, 28, 1). What is `np.transpose(x, (0, 3, 1, 2)).shape`? | (32, 28, 28, 1), because transpose keeps shapes | (32, 1, 28, 28) | (1, 28, 28, 32), because the order is reversed | (28, 28, 32, 1), because the first two swap | 1 | The new axes are, in order, old axes 0, 3, 1, 2: sizes 32, 1, 28, 28.

---
Sometimes a dimension of size 1 must be **added**, for broadcasting (lesson 3) or because a function wants a batch. Sometimes size-1 dimensions must be **removed**, because a model returned shape (n, 1) and you want (n,).

| Tool | Does | (5,) becomes |
|---|---|---|
| `a[:, np.newaxis]` or `a[:, None]` | adds an axis at that place | (5, 1) |
| `a[np.newaxis, :]` | adds an axis at the front | (1, 5) |
| `np.expand_dims(a, axis=0)` | the same, by axis number | (1, 5) |
| `np.squeeze(a)` | removes every axis of size 1 | from (1, 5, 1) to (5,) |

```python
import numpy as np
a = np.arange(5)
print(a[:, None].shape, a[None, :].shape, np.expand_dims(a, 0).shape)
one_image = np.zeros((28, 28))
batch = one_image[np.newaxis]          # a batch of 1 image for a model
print(batch.shape)
pred = np.array([[0.2], [0.9], [0.4]]) # a model's output, shape (3, 1)
print(np.squeeze(pred), pred.ravel())
```

?check | A model returns `p` of shape (100, 1). Which gives shape (100,)? | `p.T`, which turns the column into a row | `np.squeeze(p)` | `p[:, None]` | `np.expand_dims(p, 1)` | 1 | squeeze removes the size-1 axis. p.T has shape (1, 100), still 2-D.

---
drill | axes

=== join | Joining arrays
`np.concatenate(list_of_arrays, axis=...)` joins arrays **along an existing axis**. With `axis=0` it adds rows (the arrays go one under another); with `axis=1` it adds columns (side by side). Every other dimension must match.

```anim Concatenating along axis 0 and axis 1
a = np.array([[1, 2, 3], [4, 5, 6]]); b = np.array([[7, 8, 9], [10, 11, 12]])
F("Two tables of shape (2, 3): January's and February's numbers.", P("a", a), P("b", b))
F("`axis=0` joins along the rows: b goes under a. The columns must match (3 and 3). Result: (4, 3).", T("np.concatenate([a, b], axis=0)"), P("result (4, 3)", np.concatenate([a, b]), hl=[(r, c) for r in range(2) for c in range(3)], mark=[(r, c) for r in range(2, 4) for c in range(3)]))
F("`axis=1` joins along the columns: b goes to the right of a. The rows must match (2 and 2). Result: (2, 6).", T("np.concatenate([a, b], axis=1)"), P("result (2, 6)", np.concatenate([a, b], axis=1), hl=[(r, c) for r in range(2) for c in range(3)], mark=[(r, c) for r in range(2) for c in range(3, 6)]))
```

```python
import numpy as np
jan = np.array([[120, 95], [80, 140]])      # 2 shops × 2 products
feb = np.array([[130, 90], [85, 150]])
print(np.concatenate([jan, feb], axis=0))   # more rows
print(np.concatenate([jan, feb], axis=1))   # more columns
print(np.vstack([jan, feb]).shape, np.hstack([jan, feb]).shape)
try:
    np.concatenate([jan, np.array([[1, 2, 3]])], axis=0)
except ValueError as e:
    print("ValueError:", str(e)[:80])
```

`np.vstack` ("vertical") is concatenate along axis 0, and `np.hstack` ("horizontal") along axis 1 for tables. They also accept 1-D arrays, treating them as rows, which is handy: `np.vstack([row1, row2])` builds a table from rows.

---
`np.stack` is different: it joins arrays along a **new** axis. Three arrays of shape (4,) stacked give shape (3, 4) with `axis=0` (each becomes a row) or (4, 3) with `axis=1` (each becomes a column). The arrays must all have exactly the same shape.

```python
import numpy as np
hr = np.array([72, 95, 64, 88])
temp = np.array([36.8, 38.1, 37.0, 37.4])
bp = np.array([120, 135, 118, 128])
print(np.stack([hr, temp, bp]).shape)           # (3, 4): one row per measurement
X = np.stack([hr, temp, bp], axis=1)            # (4, 3): one row per patient
print(X)
print(np.column_stack([hr, temp, bp]).shape)    # the same as stack(axis=1) for 1-D arrays
```

| Function | Axis | Inputs | Shape from three (4,) arrays |
|---|---|---|---|
| `concatenate` | existing | dims except the axis must match | (12,) |
| `vstack` | 0 | 1-D become rows | (3, 4) |
| `hstack` | 1 (0 for 1-D) | | (12,) |
| `stack(axis=0)` | new, at the front | identical shapes | (3, 4) |
| `stack(axis=1)` / `column_stack` | new, at position 1 | identical shapes | (4, 3) |

The feature table pattern, `np.column_stack([feature1, feature2, ...])`, is how you build `X` for a model from separate columns.

?check | You have 5 arrays, each of shape (28, 28) (one image each). Which gives a batch of shape (5, 28, 28)? | `np.concatenate(images)`, which gives (140, 28) | `np.stack(images)` | `np.hstack(images)` | `np.vstack(images)`, which gives (5, 28, 28) | 1 | stack adds a new first axis. concatenate and vstack join along the existing rows, giving (140, 28).

---
Building a big array by concatenating inside a loop has the same problem as `np.append` (lesson 1): every step copies everything. Collect the pieces in a list and join them **once**:

```python
import numpy as np
pieces = []
for day in range(5):
    pieces.append(np.full((2, 3), day))      # this day's 2 × 3 readings
week = np.concatenate(pieces, axis=0)        # one join at the end
print(week.shape)
```

---
drill | join

=== split | Splitting and repeating
`np.split(a, n, axis=...)` cuts an array into `n` equal parts, or at the positions you list. If the parts cannot be equal, it raises an error; `np.array_split` allows unequal parts instead.

```python
import numpy as np
a = np.arange(12)
print(np.split(a, 3))                 # three parts of 4
print(np.split(a, [2, 5]))            # cut before positions 2 and 5
print(np.array_split(a, 5))           # five parts, as equal as possible
t = np.arange(12).reshape(3, 4)
left, right = np.split(t, 2, axis=1)  # split the columns
print(left, right, sep="\n")
```

The most famous split is the **train/test split**. You shuffle the row order once, then cut: the first 80% of rows to train a model, the rest to test it. Lesson 6 shows how to shuffle; here is the cutting:

```python
import numpy as np
X = np.arange(20).reshape(10, 2)      # 10 samples, 2 features
cut = int(len(X) * 0.8)
X_train, X_test = X[:cut], X[cut:]
print(X_train.shape, X_test.shape)
```

?check | `np.split(np.arange(10), 3)` gives? | Three parts of 3, 3 and 4 values, filling the last one up | A ValueError: 10 cannot make 3 equal parts | Three parts of 3, dropping the last value | Ten parts with one value in each part | 1 | split needs equal parts. np.array_split(np.arange(10), 3) would give parts of 4, 3 and 3.

---
`np.repeat` repeats **each element**; `np.tile` repeats the **whole array**. Both are used to build test data and labels:

```anim repeat repeats elements, tile repeats the whole array
a = np.array([1, 2, 3])
F("A short array of three values.", P("a", a))
F("`np.repeat(a, 2)` repeats each element in place: 1 1 2 2 3 3.", T("np.repeat(a, 2)"), P("a", a), O("→"), P("repeat", np.repeat(a, 2), hl=[(0, 0), (0, 1)]))
F("`np.tile(a, 2)` repeats the whole array end to end: 1 2 3 1 2 3.", T("np.tile(a, 2)"), P("a", a), O("→"), P("tile", np.tile(a, 2), hl=[(0, 0), (0, 1), (0, 2)]))
F("`np.tile(a, (2, 2))` repeats it in two directions, building a table.", T("np.tile(a, (2, 2))"), P("tile (2, 2)", np.tile(a, (2, 2)), mark=np.ones((2, 6), bool)))
```

```python
import numpy as np
wards = np.array(["A", "B", "C"])
print(np.repeat(wards, 4))                # 4 beds per ward: A A A A B B ...
print(np.tile(np.arange(1, 5), 3))        # bed numbers 1-4 for each ward
print(np.repeat(np.array([[1, 2], [3, 4]]), 2, axis=0))   # each row twice
```

Before you reach for `tile`, remember broadcasting: you rarely need to copy an array to match a shape, because NumPy stretches size-1 dimensions for free. Use `tile` and `repeat` when you need the bigger array itself, for example to save it or to label every row.

---
drill | split

=== mistakes | Mistakes to watch for
- **Reshape in the wrong order.** No error, just wrong data: check a few values by hand.
- **Two -1s.** Only one dimension can be worked out.
- **`.T` on a 1-D array.** It does nothing; use `reshape(-1, 1)` or `[:, None]`.
- **ravel changing the original.** Use `flatten()` for a safe copy.
- **concatenate vs stack.** concatenate joins along an existing axis; stack makes a new one.
- **Mismatched sizes.** concatenate needs every other dimension to match; stack needs identical shapes.
- **Joining in a loop.** Collect in a list, join once.
- **split with unequal parts.** Use `array_split`.
- **Tiling to broadcast.** Usually unnecessary: broadcasting stretches size-1 dimensions without copying.

=== summary | Summary
| Idea | Remember |
|---|---|
| reshape | same values, row by row, size unchanged; one -1 allowed; usually a view |
| ravel / flatten | to 1-D; ravel may be a view, flatten always copies |
| one feature | `x.reshape(-1, 1)` for scikit-learn |
| `.T`, `transpose`, `swapaxes`, `moveaxis` | reorder axes; views |
| `newaxis`, `expand_dims`, `squeeze` | add or remove size-1 axes |
| concatenate / vstack / hstack | join along an existing axis |
| stack / column_stack | join along a new axis |
| split / array_split | cut into parts; train/test split by slicing |
| repeat / tile | repeat elements / repeat the whole array |

**Interview questions.** *What is the difference between `np.stack` and `np.concatenate`?* stack adds a new axis and needs identical shapes; concatenate joins along an existing axis. *What does `reshape(-1, 1)` do and why is it used?* It makes a single column of n rows, the 2-D shape scikit-learn needs for one feature. *Is `a.T` a copy?* No, it is a view of the same data with the axes swapped.

=== exam | Reshaping exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the sensor pipeline
A ward's sensors send all readings as one stream. Write these functions, with no loops.

1. `to_days(stream, hours)`: reshape the stream into one row per day with `hours` columns.
2. `features(hr, temp, bp)`: three 1-D arrays of the same length become a table with one row per patient and one column per measurement.
3. `add_month(a, b)`: put table `b` under table `a`.
4. `train_test(X, share)`: return `(train, test)`, the first `int(len(X) * share)` rows and the rest.
5. `as_batch(img)`: turn one image of shape (h, w) into a batch of shape (1, h, w).
6. `flat_labels(pred)`: a model output of shape (n, 1) as shape (n,).

project | pipeline
