=== why | Maths on whole arrays
In lesson 1 you saw that `hr + 5` adds 5 to every reading. This lesson shows how far that idea goes. Almost any calculation you would write as a loop can be written as maths on whole arrays: adding columns, converting units, scoring patients, normalising features, computing distances between every pair of points. Writing code this way is called **vectorisation**, and it is how every data and machine-learning library is written.

It has three rewards. The code is **shorter** and reads like the formula. It is **faster**, because the loop runs in compiled code. And it is **safer**, because there is no loop counter to get wrong.

```python
import numpy as np
# the loop way
weights = [70, 82, 55, 91]
heights = [1.75, 1.80, 1.62, 1.88]
bmi_loop = []
for i in range(len(weights)):
    bmi_loop.append(round(weights[i] / heights[i] ** 2, 1))
print(bmi_loop)
# the NumPy way: the formula, once
w = np.array(weights); h = np.array(heights)
print(np.round(w / h ** 2, 1))
```

The lesson has four parts: arithmetic between arrays, NumPy's maths functions, **broadcasting** (maths between arrays of different shapes, which is the idea that takes most practice), and the common patterns you will use in real projects.

?check | What is the main idea of vectorisation? | Turning arrays into lists so Python can loop over them | One formula for a whole array, no loop | Sorting arrays before doing maths on them | Using vectors with exactly two numbers | 1 | You write the calculation once on whole arrays and NumPy runs the loop internally, in compiled code.

=== ops | Arithmetic, element by element
Between two arrays of the **same shape**, every operator works element by element: the first with the first, the second with the second, and so on.

| Operator | Means | Function form |
|---|---|---|
| `a + b` | add | `np.add(a, b)` |
| `a - b` | subtract | `np.subtract(a, b)` |
| `a * b` | multiply (not the matrix product!) | `np.multiply(a, b)` |
| `a / b` | divide, always gives floats | `np.divide(a, b)` |
| `a // b` | whole-number division | `np.floor_divide(a, b)` |
| `a % b` | remainder | `np.mod(a, b)` |
| `a ** b` | power | `np.power(a, b)` |
| `-a` | negate | `np.negative(a)` |

```anim Element-by-element arithmetic
price = np.array([450, 1200, 980, 300]); qty = np.array([2, 1, 3, 5])
F("Two arrays of the same shape: the price of four items and how many of each were sold.", P("price", price), P("qty", qty))
F("`price * qty` pairs up the first elements: 450 × 2 = 900.", T("price * qty"), P("price", price, hl=[(0, 0)]), O("×"), P("qty", qty, hl=[(0, 0)]), O("="), P("line", price * qty, mark=[(0, 0)]))
F("Then the second pair, 1200 × 1, and so on along the arrays. Nothing is mixed across positions.", T("price * qty"), P("price", price, hl=[(0, 1)]), O("×"), P("qty", qty, hl=[(0, 1)]), O("="), P("line", price * qty, mark=[(0, 0), (0, 1)]))
F("All four results at once. NumPy did the four multiplications in one call, with no Python loop.", T("line = price * qty"), P("price", price), O("×"), P("qty", qty), O("="), P("line", price * qty, mark=np.ones(4, bool)))
F("Summing the line totals gives the bill.", T("line.sum()"), P("line", price * qty), O("sum →"), P("total", (price * qty).sum(), mark=True))
```

```python
import numpy as np
price = np.array([450, 1200, 980, 300])
qty = np.array([2, 1, 3, 5])
line = price * qty
print(line, line.sum())
print(price / 100)          # always floats
print(np.array([7, 8, 9]) // 2, np.array([7, 8, 9]) % 2)
print(np.array([2, 3, 4]) ** 2)
```

An operation between an array and a **single number** applies the number to every element: `price * 1.17` adds 17% tax to every price. That is the simplest case of broadcasting, covered in section 3.

?check | `np.array([1, 2, 3]) * np.array([4, 5, 6])` gives? | 32, the dot product of the two arrays | [4 10 18] | [5 7 9], the element-by-element sums | a ValueError: arrays cannot be multiplied | 1 | `*` multiplies matching elements: 1×4, 2×5, 3×6. The dot product, 32, is `a @ b`, covered in lesson 6.

---
If the shapes do not match and cannot be broadcast, NumPy stops with a clear error. Read the shapes it prints: they tell you exactly what went wrong.

```python
import numpy as np
a = np.array([1, 2, 3])
b = np.array([10, 20])
try:
    a + b
except ValueError as e:
    print("ValueError:", e)
```

*"operands could not be broadcast together with shapes (3,) (2,)"* means: one array has 3 elements, the other 2, and there is no sensible way to pair them up. Usually a value is missing, or you took the wrong column.

Comparisons also work element by element and give boolean arrays, as you saw in lesson 2: `a > b`, `a == b`, `a != b`. To ask a question about the whole result, use `.any()`, `.all()` or `.sum()`:

```python
import numpy as np
before = np.array([140, 152, 138, 160])
after = np.array([132, 150, 141, 149])
better = after < before
print(better)
print(better.all(), better.any(), better.sum())
print(np.array_equal(before, before.copy()))   # same shape and same values?
```

?check | `before` and `after` hold blood pressures. Which expression says whether every patient improved? | `after < before` | `(after < before).all()` | `after.all() < before.all()` | `all(after) < all(before)` | 1 | The comparison gives one True/False per patient; .all() asks whether every one of them is True.

---
**Integer traps.** Two things catch people with whole numbers. First, `/` always gives floats, but `//` and `%` keep integers. Second, very large integers can overflow in fixed-size types, as you saw with uint8 in lesson 1; with the default int64 this only happens past about 9 × 10¹⁸, but with int32 (which some browsers use) it happens past about 2.1 billion:

```python
import numpy as np
steps = np.array([2_000_000_000, 1_500_000_000], dtype=np.int32)
print(steps + steps)                      # wraps round: wrong, with no error
print(steps.astype(np.int64) + steps)    # convert first
print(np.iinfo(np.int32).max)
```

When you work with money in the smallest unit (paisa, cents) or with counts that can grow, use int64 or float64.

---
drill | ops

=== funcs | Maths functions (ufuncs)
NumPy has a large set of maths functions that work element by element, called **universal functions** or **ufuncs**. The most useful:

| Function | Does | Example |
|---|---|---|
| `np.abs` | size without sign | `np.abs([-3, 4])` → `[3 4]` |
| `np.sqrt` | square root | `np.sqrt([16, 25])` → `[4. 5.]` |
| `np.exp`, `np.log` | e to the power, natural log | used in growth, probabilities, softmax |
| `np.log10`, `np.log2` | log base 10, base 2 | orders of magnitude, bits |
| `np.round(a, d)` | round to d decimals (halves go to even) | `np.round(2.675, 2)` |
| `np.floor`, `np.ceil` | round down, round up | `np.ceil(2.1)` → `3.` |
| `np.clip(a, lo, hi)` | limit every value to lo..hi | caps outliers |
| `np.maximum(a, b)`, `np.minimum` | larger / smaller of two, element by element | `np.maximum(a, 0)` |
| `np.sin`, `np.cos` | trigonometry (radians) | signals, angles |

```python
import numpy as np
change = np.array([-3.2, 1.5, -0.4, 2.8])
print(np.abs(change))
print(np.sqrt(np.array([16, 25, 144])))
print(np.round(np.exp(np.array([0, 1, 2])), 3))
print(np.log(np.array([1, np.e, 100])))
print(np.floor(change), np.ceil(change))
print(np.clip(np.array([5, 120, 60, 300]), 0, 200))
print(np.maximum(np.array([-2, 3, -1]), 0))    # this is ReLU, the most used activation in deep learning
```

---
Do not mix up `np.max` and `np.maximum`. `np.max(a)` is a **summary**: one largest value from a whole array. `np.maximum(a, b)` compares **two** arrays element by element and keeps the larger at each position.

```anim max summarises, maximum compares pairs
a = np.array([3, 9, 2, 7]); b = np.array([5, 1, 8, 6])
F("Two arrays with four values each.", P("a", a), P("b", b))
F("`np.max(a)` looks at the whole of `a` and returns the single largest value, 9.", T("np.max(a)"), P("a", a, hl=[(0, 1)]), O("→"), P("np.max(a)", np.max(a), mark=True))
F("`np.maximum(a, b)` pairs the arrays up and keeps the larger value at each position.", T("np.maximum(a, b)"), P("a", a, hl=a >= b), P("b", b, hl=b > a), O("→"), P("maximum", np.maximum(a, b), mark=np.ones(4, bool)))
F("With a number, `np.maximum(a - 5, 0)` replaces every negative result with 0: this is the ReLU function used in neural networks.", T("np.maximum(a - 5, 0)"), P("a - 5", a - 5, hl=(a - 5) < 0), O("→"), P("ReLU", np.maximum(a - 5, 0), mark=(a - 5) < 0))
```

?check | Which call limits every value of `a` to the range 0 to 100 in one step? | `np.max(a, 0, 100)` | `np.clip(a, 0, 100)` | `np.round(a, 100)` | `np.maximum(a, 100)` | 1 | np.clip sets values below 0 to 0 and values above 100 to 100. np.maximum(a, 100) would raise every value to at least 100.

---
**Infinity and NaN.** Maths that has no answer does not crash NumPy. It gives `inf` (infinity) or `nan` (not a number), with a warning:

| Calculation | Result |
|---|---|
| `1 / 0` | `inf` |
| `-1 / 0` | `-inf` |
| `0 / 0` | `nan` |
| `np.log(0)` | `-inf` |
| `np.sqrt(-1)` | `nan` |
| `np.inf - np.inf` | `nan` |

```python
import numpy as np
cases = np.array([10, 0, 5])
deaths = np.array([1, 0, 0])
rate = deaths / cases              # 0/0 gives nan, with a RuntimeWarning
print(rate)
print(np.isnan(rate), np.isinf(np.array([1.0, np.inf])))
safe = np.divide(deaths, cases, out=np.zeros(3), where=cases > 0)
print(safe)                        # 0 where there were no cases
with np.errstate(divide="ignore", invalid="ignore"):
    print(np.log(np.array([1.0, 0.0])))    # silence the warning on purpose
```

Python's own `1 / 0` raises `ZeroDivisionError`; NumPy instead returns `inf` so that one bad value does not stop a calculation over millions. That is useful, but it means you must check for `nan` and `inf` yourself, with `np.isnan`, `np.isinf` or `np.isfinite`.

?check | What does `np.array([0.0]) / np.array([0.0])` give? | ZeroDivisionError, as in plain Python | [nan], with a warning | [0.], since 0 divided by anything is 0 | [inf], since dividing by 0 is infinite | 1 | 0/0 has no answer, so NumPy returns nan and warns instead of stopping.

---
**Rounding to even.** `np.round` (and Python's `round`) send exact halves to the nearest **even** number: 0.5 → 0, 1.5 → 2, 2.5 → 2. This "banker's rounding" avoids pushing totals upwards. If a rule says halves always go up, as with some school grades, add a tiny step: `np.floor(x + 0.5)`.

```python
import numpy as np
x = np.array([0.5, 1.5, 2.5, 3.5])
print(np.round(x))            # [0. 2. 2. 4.]
print(np.floor(x + 0.5))      # [1. 2. 3. 4.]
```

---
drill | funcs

=== bcast | Broadcasting
**Broadcasting** is how NumPy does maths between arrays of **different** shapes. You have already used the simplest case: `a * 2` treats the single number 2 as if it were repeated to the shape of `a`. Broadcasting generalises this to rows and columns.

Here is the most common real example. A table has one row per patient and one column per measurement. To convert units you multiply each **column** by its own factor. The factors form a 1-D array with one value per column, and NumPy stretches it down every row:

```python
import numpy as np
v = np.array([[70, 175, 36.8],
              [82, 180, 38.1],
              [55, 162, 37.0]])       # kg, cm, °C
factor = np.array([2.2046, 0.3937, 1.0])  # to lb, inches, unchanged
print(np.round(v * factor, 1))
```

```anim Broadcasting a row down a table
v = np.array([[70, 175, 36.8], [82, 180, 38.1], [55, 162, 37.0]]); f = np.array([2.2046, 0.3937, 1.0])
F("`v` has shape (3, 3): three patients, three measurements. `factor` has shape (3,): one number per column.", T("v.shape    # (3, 3)\nfactor.shape   # (3,)"), P("v", v), O("×"), P("factor", f))
F("NumPy lines the shapes up from the right. The last dimensions are 3 and 3, so they match. `factor` has no row dimension, so NumPy treats it as one row.", T("(3, 3)\n   (3,)  → treated as (1, 3)"), P("v", v), O("×"), P("factor (1, 3)", f.reshape(1, 3), hl=np.ones((1, 3), bool)))
F("A dimension of size 1 is stretched to match. The row of factors is repeated down all three rows, without copying anything in memory (the faded rows are not stored).", T("factor stretched to (3, 3)"), P("v", v), O("×"), P("factor stretched", np.tile(f, (3, 1)), ghost=[(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]))
F("Now the shapes match, and the multiplication works element by element.", T("v * factor"), P("v", v), O("×"), P("factor", np.tile(f, (3, 1)), ghost=[(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]), O("="), P("result", np.round(v * f, 1), mark=np.ones((3, 3), bool)))
```

!def Broadcasting | NumPy's rule for maths between arrays of different shapes. Line the shapes up from the **right**. Two sizes are compatible if they are **equal**, or if one of them is **1** (or missing). Sizes of 1 are stretched to match, without copying data. If any pair is incompatible, NumPy raises *"operands could not be broadcast together"*.

---
Follow the rule mechanically and broadcasting stops being magic. Write the shapes one under the other, aligned on the right, and check each column:

| a.shape | b.shape | Check, from the right | Result shape |
|---|---|---|---|
| (3, 4) | (4,) | 4 = 4; 3 against missing → ok | (3, 4) |
| (3, 4) | (3,) | 4 against 3 → **error** | |
| (3, 4) | (3, 1) | 4 against 1 → stretch; 3 = 3 | (3, 4) |
| (3, 1) | (1, 4) | 1 against 4 → stretch; 3 against 1 → stretch | (3, 4) |
| (5,) | () a number | missing → stretch | (5,) |
| (2, 3, 4) | (3, 4) | 4 = 4; 3 = 3; 2 against missing | (2, 3, 4) |

The second row is the classic mistake. To subtract each **row's** average from a (3, 4) table, the averages have shape (3,), which lines up with the **columns** (4) and fails. You need shape (3, 1), a column, which lines up correctly:

```python
import numpy as np
t = np.array([[72, 80, 95, 88],
              [110, 125, 131, 118],
              [64, 66, 70, 61]])
row_mean = t.mean(axis=1)
print(row_mean.shape)
try:
    t - row_mean
except ValueError as e:
    print("ValueError:", e)
print(t - row_mean.reshape(-1, 1))          # a column: works
print(t - t.mean(axis=1, keepdims=True))    # keepdims keeps the shape (3, 1)
```

```anim Why row averages need to be a column
t = np.array([[72, 80, 95, 88], [110, 125, 131, 118], [64, 66, 70, 61]]); m = t.mean(axis=1)
F("We want each patient's readings minus that patient's own average. `t` has shape (3, 4).", T("t.shape   # (3, 4)"), P("t", t))
F("`t.mean(axis=1)` gives one average per row, shape (3,).", T("m = t.mean(axis=1)   # shape (3,)"), P("t", t), O("→"), P("m (3,)", np.round(m, 2), hl=np.ones(3, bool)))
F("Lined up from the right, (3, 4) and (3,) put 4 against 3. They do not match, so `t - m` raises an error.", T("(3, 4)\n   (3,)   → 4 vs 3: error"), P("t", t, hl=[(0, 3), (1, 3), (2, 3)]), O("−"), P("m as a row", np.round(m, 2).reshape(1, 3), hl=[(0, 2)]))
F("Reshaped to a column, shape (3, 1), the last sizes are 4 and 1: the 1 stretches across. Each row gets its own average.", T("m.reshape(-1, 1)   # shape (3, 1)"), P("t", t), O("−"), P("m column, stretched", np.round(np.repeat(m.reshape(-1, 1), 4, axis=1), 2), ghost=[(r, c) for r in range(3) for c in range(1, 4)]))
F("The result: every reading relative to its patient's average. Positive means above that patient's own normal.", T("t - m.reshape(-1, 1)"), P("t − m", np.round(t - m.reshape(-1, 1), 2), mark=t - m.reshape(-1, 1) > 0))
```

?check | `t` has shape (5, 3) and `w` has shape (5,). Does `t * w` work? | Yes: the 5 rows match the 5 values in w | No: from the right it is 3 against 5 | Yes: NumPy works out which way round to go | No: arrays must always have exactly equal shapes | 1 | Shapes are matched from the right, so the 3 columns meet the 5 values. Reshape w to (5, 1) to multiply each row.

---
`np.newaxis` (also written `None`) inserts a dimension of size 1 at that position. It is a quick way to turn a row into a column inside an expression:

```python
import numpy as np
a = np.array([1, 2, 3])
print(a.shape, a[:, np.newaxis].shape, a[np.newaxis, :].shape)
print(a[:, None] * np.array([10, 20, 30, 40]))   # (3, 1) × (4,) → a (3, 4) table
```

That last line is an **outer product**: every element of one array combined with every element of the other. Broadcasting a column against a row always builds a full table this way. It is how you make a times table, a price table for every product and every discount, or a table of distances between every pair of points.

```anim A column times a row builds a whole table
a = np.array([1, 2, 3]); b = np.array([10, 20, 30, 40])
F("A column of shape (3, 1) and a row of shape (4,).", T("a[:, None]   # (3, 1)\nb            # (4,)"), P("a[:, None]", a[:, None]), O("×"), P("b", b))
F("Lined up from the right: 1 against 4 stretches the column across; missing against 3 stretches the row down.", T("(3, 1)\n   (4,)  → (3, 4)"), P("a stretched", np.repeat(a[:, None], 4, axis=1), ghost=[(r, c) for r in range(3) for c in range(1, 4)]), O("×"), P("b stretched", np.tile(b, (3, 1)), ghost=[(r, c) for r in range(1, 3) for c in range(4)]))
F("Every pair is multiplied: row i, column j holds a[i] × b[j]. Three values and four values gave a 3 × 4 table.", T("a[:, None] * b"), P("result", a[:, None] * b, mark=np.ones((3, 4), bool)))
```

?check | What is the shape of `np.arange(4)[:, None] + np.arange(6)`? | (4,), because the result keeps the shape of the left side | (4, 6) | (6, 4), because the row comes first | a ValueError, because 4 and 6 differ | 1 | (4, 1) against (6,): the 1 stretches to 6 and the missing dimension stretches to 4, giving (4, 6).

---
drill | bcast

=== patterns | Patterns you will use again and again
Most real vectorised code is built from a handful of patterns. Learn them as recipes.

**1. Normalise each column (z-scores).** Machine-learning models work best when features are on similar scales. Subtract each column's mean and divide by its standard deviation; both are shape (columns,), so they broadcast down the rows:

```python
import numpy as np
X = np.array([[72, 36.8, 120],
              [95, 38.1, 135],
              [64, 37.0, 118],
              [88, 37.5, 128]])
z = (X - X.mean(axis=0)) / X.std(axis=0)
print(np.round(z, 2))
print(np.round(z.mean(axis=0), 10), np.round(z.std(axis=0), 10))   # 0 and 1 for every column
```

**2. Scale to 0..1 (min-max scaling).**

```python
import numpy as np
X = np.array([[72, 36.8], [95, 38.1], [64, 37.0]])
lo, hi = X.min(axis=0), X.max(axis=0)
print(np.round((X - lo) / (hi - lo), 3))
```

---
**3. Weighted scores.** Multiply each column by a weight and add across the row. This is exactly what a linear model does to make a prediction:

```python
import numpy as np
risk_factors = np.array([[1, 0, 1],     # smoker, diabetic, over 65
                         [0, 1, 1],
                         [0, 0, 0],
                         [1, 1, 0]])
weights = np.array([2.0, 1.5, 1.0])
score = (risk_factors * weights).sum(axis=1)
print(score)
print(risk_factors @ weights)     # the same, as a matrix product (lesson 6)
```

**4. Conditional maths without a loop.** Combine a mask with arithmetic, or use `np.where`:

```python
import numpy as np
salary = np.array([30_000, 55_000, 120_000, 80_000])
tax = np.where(salary > 60_000, (salary - 60_000) * 0.3 + 6_000, salary * 0.1)
print(tax)
bonus = salary * 0.05 * (salary < 60_000)   # True/False become 1/0
print(bonus)
```

---
**5. Every pair at once: distances.** With broadcasting you can compare every point with every other point. Here are four clinics on a map (x, y in km); the distance table is built from a (4, 1, 2) array minus a (1, 4, 2) array:

```python
import numpy as np
clinics = np.array([[0, 0], [3, 4], [6, 0], [3, -4]])
diff = clinics[:, None, :] - clinics[None, :, :]   # shape (4, 4, 2)
dist = np.sqrt((diff ** 2).sum(axis=2))           # shape (4, 4)
print(np.round(dist, 1))
nearest = np.where(dist == 0, np.inf, dist).argmin(axis=1)
print("nearest other clinic:", nearest)
```

This is the heart of the k-nearest-neighbours algorithm and of clustering. It uses memory for the full table, so for very large data libraries use smarter methods, but the idea is the same.

---
**6. Running and cumulative maths.** `np.cumsum` gives running totals and `np.diff` the change from one value to the next; together they turn daily values into totals and back:

```python
import numpy as np
daily = np.array([120, 95, 160, 140, 110])
total = np.cumsum(daily)
print(total)
print(np.diff(total))                  # back to the daily values (without the first)
price = np.array([100, 104, 101, 110])
print(np.round(np.diff(price) / price[:-1] * 100, 2))   # percentage change
```

Finally, a word on speed. Vectorised code is fast, but writing `np.vectorize(f)` around a Python function does **not** make it fast: it is still a Python loop inside. Real speed comes from using NumPy's own operations, as in every pattern above.

?check | `X` has shape (100, 5). What is the shape of `X.mean(axis=0)`, and why does `X - X.mean(axis=0)` work? | (100,), and it lines up with the 100 rows | (5,), and it lines up with the 5 columns | (5,), but it only works after a reshape | (1,), because a mean is one number | 1 | axis=0 averages down the rows, giving one mean per column, shape (5,). Lined up from the right, 5 meets 5.

---
drill | patterns

=== mistakes | Mistakes to watch for
- **`*` is not the matrix product.** `a * b` multiplies element by element; use `a @ b` for the matrix product.
- **Row means as a row.** `t - t.mean(axis=1)` fails or gives nonsense; use `keepdims=True` or `.reshape(-1, 1)`.
- **Trusting a silent broadcast.** (3, 1) + (3,) gives a (3, 3) table, not 3 values. Check the result's shape.
- **Ignoring warnings.** A RuntimeWarning about division means there is `nan` or `inf` in the result.
- **`np.max` versus `np.maximum`.** The first summarises one array; the second compares two.
- **`and`/`or` instead of `&`/`|`.**
- **Integer overflow** in int32 or uint8; convert before maths that can grow.
- **Rounding halves.** `np.round` sends halves to even.
- **`np.vectorize` for speed.** It is a loop in disguise.

=== summary | Summary
| Idea | Remember |
|---|---|
| element by element | `+ - * / // % **` pair up matching positions |
| ufuncs | `abs sqrt exp log round floor ceil clip maximum minimum` |
| inf and nan | 1/0 is inf, 0/0 is nan; check with `isnan`, `isinf`, `isfinite` |
| broadcasting | line shapes up from the right; equal or 1 is fine; 1 stretches |
| column vs row | `keepdims=True`, `.reshape(-1, 1)` or `[:, None]` make a column |
| outer table | a (n, 1) column with a (m,) row gives an (n, m) table |
| recipes | z-scores, min-max, weighted score, np.where maths, distances, cumsum and diff |

**Interview questions.** *State NumPy's broadcasting rule.* Align shapes from the right; each pair of sizes must be equal or one of them 1; size-1 dimensions stretch. *How do you standardise every column of X?* `(X - X.mean(axis=0)) / X.std(axis=0)`. *How would you compute all pairwise distances between n points without a loop?* Broadcast `X[:, None, :] - X[None, :, :]`, square, sum over the last axis and take the square root.

=== exam | Vectorised maths exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: preparing features for a model
A clinic wants to train a model on patient measurements. `X` has one row per patient and one column per measurement. Write these functions with no loops, and do not change `X`.

1. `to_imperial(X)`: multiply column 0 (kg) by 2.2046 and column 1 (cm) by 0.3937; leave the other columns as they are.
2. `zscore(X)`: each column minus its mean, divided by its standard deviation.
3. `minmax(X)`: each column scaled to 0..1 using its own minimum and maximum.
4. `centre_rows(X)`: each row minus its own mean (use a column of row means).
5. `risk(X, weights)`: the weighted sum of each row, `weights` having one value per column.
6. `safe_ratio(a, b)`: `a / b` element by element, with 0 wherever `b` is 0 (and no warning).

project | features
