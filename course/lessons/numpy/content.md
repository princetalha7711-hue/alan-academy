=== why | Why NumPy exists
Imagine a hospital ward with 40 beds. A monitor beside each bed records the heart rate every minute, so one day gives 40 × 1,440 = 57,600 readings. A week gives about 400,000. To find every reading above 120, or the average for each bed, you could keep the numbers in Python lists and loop over them. It works, but it is slow, and the code is long.

**NumPy** (Numerical Python) is the library that solves this. It gives Python a new kind of object, the **array**: a block of numbers, all of the same type, stored side by side in memory. NumPy then does maths on the whole block at once, in fast compiled code written in C, instead of one Python step per number.

```python
import numpy as np
hr = np.array([72, 95, 64, 130, 88])
print(hr + 5)          # adds 5 to every value, no loop
print(hr.mean())       # the average
print(hr[hr > 90])     # only the readings above 90
```

The first time you press **Run** in this lesson, the browser also downloads NumPy, which takes a few seconds. After that it is quick.

!def NumPy | The standard Python library for numerical data. It provides the `ndarray` (n-dimensional array) and hundreds of fast functions that work on whole arrays. pandas, scikit-learn, Matplotlib, SciPy, PyTorch and TensorFlow are all built on NumPy arrays or work directly with them.

---
Why learn it so carefully? Because almost everything in data science sits on top of it. A pandas table is a set of NumPy arrays with names. An image is a NumPy array of shape height × width × 3 (red, green, blue). A trained model's weights are arrays. When a scikit-learn model says "expected a 2-D array, got a 1-D array", you can only fix it if you understand arrays and shapes.

This lesson is the first of six on NumPy:

| Lesson | What you learn |
|---|---|
| 1. Arrays, shapes and dtypes (this one) | making arrays, reading their shape, choosing types, why arrays beat lists |
| 2. Indexing, slicing and views | picking parts of an array, and when changing a part changes the original |
| 3. Vectorised maths and broadcasting | maths on whole arrays and arrays of different shapes |
| 4. Reshaping and combining | changing the shape, stacking and splitting arrays |
| 5. Summaries, sorting and missing values | totals and averages along an axis, ranking, NaN |
| 6. Random numbers and linear algebra | simulations, samples, matrices and distances |

?check | What makes a NumPy array fast for maths? | It is written in plain Python, so it runs anywhere | One type, one memory block, compiled maths | It quietly stores far fewer numbers than a list | It keeps its values sorted, so lookups are quick | 1 | One type and a single block of memory let NumPy hand the whole job to compiled C code, instead of running one Python step per number.

---
Here is the difference you will feel. Both versions below compute the same thing: every value squared, then the total. The list version needs a loop; the NumPy version is one line.

```python
import numpy as np
import time
values = list(range(1_000_000))

t = time.time()
total = 0
for v in values:
    total += v * v
list_time = time.time() - t

arr = np.arange(1_000_000, dtype=np.int64)
t = time.time()
total2 = (arr * arr).sum()
np_time = time.time() - t

print(total == total2)
print(f"loop: {list_time:.3f} s, numpy: {np_time:.4f} s")
print(f"numpy was about {list_time / max(np_time, 1e-6):.0f} times faster")
```

On most machines NumPy is 20 to 100 times faster here. The exact numbers depend on your computer and on the browser, so run it twice and compare. The point is the size of the gap, and that the gap grows with the data.

?check | You must add 10 to each of 5 million readings. What is the NumPy way? | A for loop that appends each new value | `readings + 10` on an array | `readings.append(10)` on the array | `sum(readings) + 10` | 1 | Arithmetic between an array and a number applies to every element at once, with no Python loop.

=== create | Creating arrays
The most common way to make an array is from a Python list, with `np.array`. By convention NumPy is always imported as `np`; you will see `np.` in every notebook and tutorial.

```python
import numpy as np
temps = np.array([36.8, 38.1, 37.0, 36.5])
print(temps)
print(type(temps))
```

Notice the printout: an array prints without commas, which is how you can tell an array from a list at a glance. Its type is `numpy.ndarray`, short for n-dimensional array.

A list of lists becomes a **2-D array**, a table with rows and columns. Each inner list is one row, and every row must have the same length:

```python
import numpy as np
vitals = np.array([[72, 36.8, 120],
                   [95, 38.1, 135],
                   [64, 37.0, 118]])
print(vitals)
print(vitals.shape)    # (rows, columns)
```

```anim How a list of lists becomes a 2-D array
rows = [[72, 36.8, 120], [95, 38.1, 135], [64, 37.0, 118]]
a = np.array(rows)
F("We start with a Python list of three inner lists. Each inner list is one patient: heart rate, temperature, blood pressure.", T("rows = [[72, 36.8, 120], [95, 38.1, 135], [64, 37.0, 118]]"), P("rows[0]", rows[0]), P("rows[1]", rows[1]), P("rows[2]", rows[2]))
F("`np.array(rows)` places each inner list as one row of a table. The first inner list becomes row 0.", T("a = np.array(rows)"), P("a", a, hl=[(0, 0), (0, 1), (0, 2)]))
F("The second inner list becomes row 1, the third becomes row 2.", T("a = np.array(rows)"), P("a", a, hl=[(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]))
F("Every element must share one type. One value, 36.8, has a decimal point, so NumPy stores every value as a float: 72 is now 72.0.", T("a.dtype   # float64"), P("a", a, mark=np.ones(a.shape, bool)))
F("The shape is (3, 3): 3 rows, then 3 columns. Shape always lists rows first.", T("a.shape   # (3, 3)"), P("a", a, hl=[(0, 0), (1, 0), (2, 0)]), O("3 rows × 3 columns"))
```

?check | `np.array([[1, 2], [3, 4], [5, 6]])` has which shape? | (2, 3) | (3, 2) | (6,) | (3,) | 1 | Three inner lists give 3 rows, and each has 2 values, so 2 columns. Shape is always (rows, columns).

---
If the rows have different lengths, NumPy cannot make a table. Since NumPy 1.24 it refuses with an error instead of quietly making an array of lists:

```python
import numpy as np
try:
    bad = np.array([[72, 80], [95]])
except ValueError as e:
    print("ValueError:", e)
```

The message, *"setting an array element with a sequence ... inhomogeneous shape"*, always means the same thing: the lists you gave are not all the same length. Check your data for a missing value.

!def ndarray | NumPy's array type. It has a fixed **shape** (the size along each dimension), one **dtype** (the type of every element), and its elements are stored in one continuous block of memory. Its size is fixed when it is made: you cannot append to it in place.

---
Very often you need an array before you have the data: a table of zeros to fill in, a row of ones, or a sequence of numbers. NumPy has a function for each:

| Function | Makes | Example | Result |
|---|---|---|---|
| `np.zeros(shape)` | all zeros | `np.zeros(3)` | `[0. 0. 0.]` |
| `np.ones(shape)` | all ones | `np.ones((2, 2))` | a 2 × 2 table of 1.0 |
| `np.full(shape, value)` | every element the same value | `np.full(3, 7)` | `[7 7 7]` |
| `np.empty(shape)` | whatever was in memory: fast, but not cleaned | `np.empty(3)` | unpredictable values |
| `np.eye(n)` | the identity matrix: 1 on the diagonal | `np.eye(3)` | 3 × 3 |
| `np.zeros_like(a)` | zeros with the same shape and type as `a` | | |

Note the brackets: for more than one dimension you pass the shape as a **tuple**, `np.zeros((2, 3))`. Writing `np.zeros(2, 3)` is a common mistake; the 3 is then read as the type and gives an error.

```python
import numpy as np
print(np.zeros(4))
print(np.ones((2, 3)))
print(np.full((2, 2), 99))
print(np.eye(3))
beds = np.array([[72, 80], [95, 88]])
print(np.zeros_like(beds))
```

?check | Which line makes a table of zeros with 2 rows and 5 columns? | `np.zeros(2, 5)` | `np.zeros((2, 5))` | `np.zeros([5, 2])` | `np.zero(2, 5)` | 1 | The shape goes in as one tuple: (rows, columns). With two separate numbers, the second is read as the dtype.

---
To make a sequence, NumPy has two functions that are easy to confuse:

- `np.arange(start, stop, step)` works like Python's `range`: it starts at `start`, adds `step` each time, and stops **before** `stop`. You choose the step.
- `np.linspace(start, stop, num)` gives exactly `num` evenly spaced values, and **includes** `stop`. You choose how many.

```python
import numpy as np
print(np.arange(5))             # 0 to 4
print(np.arange(10, 30, 5))     # 10, 15, 20, 25: 30 is not included
print(np.arange(0, 1, 0.25))    # steps can be decimals
print(np.linspace(0, 1, 5))     # 5 values from 0 to 1, both ends included
print(np.linspace(0, 100, 3))
```

```anim arange chooses the step, linspace chooses the count
F("`np.arange(0, 10, 2.5)` starts at 0 and keeps adding 2.5 while the value is below 10.", T("np.arange(0, 10, 2.5)"), P("result", np.arange(0, 10, 2.5)))
F("10 itself is never included, just like `range(0, 10)` never gives 10. The last value is 7.5.", T("np.arange(0, 10, 2.5)"), P("result", np.arange(0, 10, 2.5), hl=[(0, 3)]), O("stops before 10"))
F("`np.linspace(0, 10, 5)` asks for 5 values. NumPy works out the step itself: (10 − 0) / (5 − 1) = 2.5.", T("np.linspace(0, 10, 5)"), P("result", np.linspace(0, 10, 5)))
F("linspace includes the end point, so 10 appears. Use it when you know how many points you need, for example 100 points to draw a smooth curve.", T("np.linspace(0, 10, 5)"), P("result", np.linspace(0, 10, 5), mark=[(0, 4)]))
```

Use `linspace` with decimals. Because computers store decimals approximately, `np.arange(0, 1, 0.1)` can sometimes give one value more or fewer than you expect. `np.linspace(0, 1, 11)` always gives exactly 11.

?check | How many values does `np.linspace(0, 50, 6)` give? | 5 | 6 | 50 | 51 | 1 | linspace always returns exactly the number you ask for, here 6: 0, 10, 20, 30, 40 and 50.

---
drill | create

=== attrs | Shape, size and dimensions
Every array carries information about itself in **attributes**. You read them without brackets, because they are values, not functions:

| Attribute | Means | For a 3 × 4 table |
|---|---|---|
| `a.shape` | the size along each dimension, as a tuple | `(3, 4)` |
| `a.ndim` | the number of dimensions | `2` |
| `a.size` | the total number of elements | `12` |
| `a.dtype` | the type of every element | `int64` or `float64` ... |
| `len(a)` | the size of the first dimension only | `3` |

```python
import numpy as np
week = np.array([[120, 95, 160, 140, 110],
                 [ 80, 140, 110, 90, 130],
                 [100, 105, 98, 120, 115]])    # 3 shops, 5 days
print("shape:", week.shape)
print("ndim:", week.ndim)
print("size:", week.size)
print("len:", len(week))
rows, cols = week.shape        # unpack the shape into two names
print(rows, "shops,", cols, "days")
```

A common slip is writing `week.shape()`. Because `shape` is not a function, Python says *"'tuple' object is not callable"*.

---
Dimensions are easiest to picture as nested boxes:

| ndim | Picture | Shape example | Real data |
|---|---|---|---|
| 0 | a single number | `()` | one temperature |
| 1 | a row of numbers | `(5,)` | five readings |
| 2 | a table | `(3, 5)` | 3 shops × 5 days |
| 3 | a stack of tables | `(4, 3, 5)` | 4 weeks × 3 shops × 5 days |
| 3 | an image | `(480, 640, 3)` | height × width × colour channels |

The shape of a 1-D array is written `(5,)`, with a comma. That comma is how Python writes a tuple with one item; it does not mean anything is missing.

```python
import numpy as np
one = np.array(37.2)
row = np.array([1, 2, 3, 4, 5])
table = np.zeros((3, 5))
stack = np.zeros((4, 3, 5))
for name, a in [("one", one), ("row", row), ("table", table), ("stack", stack)]:
    print(f"{name:6} ndim={a.ndim} shape={a.shape} size={a.size}")
```

```anim Reading a shape from the outside in
F("A 1-D array is one row of values. Its shape has one number: how many values there are.", T("np.array([4, 8, 15, 16, 23])   # shape (5,)"), P("shape (5,)", [4, 8, 15, 16, 23]))
F("A 2-D array is a table. The first number in the shape counts rows, the second counts columns.", T("np.arange(12).reshape(3, 4)   # shape (3, 4)"), P("shape (3, 4)", np.arange(12).reshape(3, 4), hl=[(0, 0), (1, 0), (2, 0)]), O("3 rows"))
F("Read the second number of the shape along a row: 4 columns.", T("np.arange(12).reshape(3, 4)   # shape (3, 4)"), P("shape (3, 4)", np.arange(12).reshape(3, 4), hl=[(0, 0), (0, 1), (0, 2), (0, 3)]), O("4 columns"))
F("A 3-D array of shape (2, 3, 4) is 2 tables, each 3 × 4. The first number now counts the tables.", T("np.arange(24).reshape(2, 3, 4)"), P("[0]: table 0", np.arange(24).reshape(2, 3, 4)[0]), P("[1]: table 1", np.arange(24).reshape(2, 3, 4)[1]))
F("size is the product of the shape: 2 × 3 × 4 = 24 values in total.", T("a.size   # 24"), P("[0]", np.arange(24).reshape(2, 3, 4)[0], mark=np.ones((3, 4), bool)), P("[1]", np.arange(24).reshape(2, 3, 4)[1], mark=np.ones((3, 4), bool)))
```

?check | An array has shape `(4, 3, 5)`. What is its `size`? | 12 | 60 | 3 | 4 | 1 | size is the product of the shape: 4 × 3 × 5 = 60.

---
`reshape` gives the same values a new shape. It reads the values in order, row by row, and pours them into the new shape. The total size must stay the same: 12 values can be 3 × 4, 2 × 6, 4 × 3 or 12 × 1, but not 5 × 3.

```python
import numpy as np
a = np.arange(12)
print(a.reshape(3, 4))
print(a.reshape(2, 6))
print(a.reshape(4, -1))     # -1 means: work this one out for me
try:
    a.reshape(5, 3)
except ValueError as e:
    print("ValueError:", e)
```

The `-1` trick is used all the time in machine learning: `x.reshape(-1, 1)` turns a row of values into a single column, which is the shape scikit-learn expects for one feature. Lesson 4 covers reshaping in depth.

?check | `a` has 20 values. What is `a.reshape(4, -1).shape`? | (4, 20) | (4, 5) | (5, 4) | an error | 1 | -1 asks NumPy to work out the missing number: 20 / 4 = 5 columns.

---
drill | attrs

=== dtype | Data types (dtypes)
Every element of an array has the same type, and the array remembers it in `dtype`. The common ones:

| dtype | Holds | Example values |
|---|---|---|
| `int64` (or `int32`) | whole numbers | `-3, 0, 72` |
| `float64` | decimals, plus `nan` and `inf` | `36.8, 0.5, nan` |
| `bool` | True or False | from comparisons such as `hr > 100` |
| `<U5` | text up to 5 characters | `'ward'` |

The number in the name is how many **bits** each value uses: `int64` uses 64 bits (8 bytes) per value, `int8` uses 8 bits (1 byte). On most computers the default whole-number type is `int64`; in a browser like this one it can be `int32`, so do not worry if your printout says 32.

```python
import numpy as np
print(np.array([1, 2, 3]).dtype)
print(np.array([1.5, 2.0]).dtype)
print(np.array([True, False]).dtype)
print(np.array(["ward A", "ward B"]).dtype)
print((np.array([72, 130]) > 100).dtype)    # comparisons give booleans
```

---
When you mix types, NumPy picks the one type that can hold all of them. This is called **upcasting**: bool → int → float → text.

```python
import numpy as np
print(np.array([1, 2, 3.5]))          # one float: all become floats
print(np.array([1, 2, True]))         # True becomes 1
print(np.array([1, 2.5, "3"]))        # one string: all become text!
```

```anim Upcasting: one value decides the type of all
F("Three whole numbers: the array is an integer array.", T("np.array([72, 95, 64])   # int"), P("int", np.array([72, 95, 64])))
F("Change one value to a decimal. Integers cannot hold 37.5, but floats can hold 72, so every value becomes a float.", T("np.array([72, 95, 37.5])   # float64"), P("float64", np.array([72, 95, 37.5]), hl=[(0, 2)], mark=[(0, 0), (0, 1)]))
F("Now one value is text. Text is the only type that can hold everything, so all become text. 72 is now the string '72', and maths on it fails.", T("np.array([72, 95, '64'])   # <U21: text"), P("text", np.array([72, 95, "64"]), hl=[(0, 2)], mark=[(0, 0), (0, 1)]))
```

The last case is a real trap. A CSV file with one stray word in a number column, such as `"n/a"`, turns the whole column into text, and then `.mean()` fails. When numbers behave strangely, check `dtype` first.

?check | What is the dtype of `np.array([3, 0, 1.0])`? | int, because most values are whole | float | bool, because 0 and 1 appear | text | 1 | One decimal value (1.0) means every element is stored as a float.

---
You can change the type with `astype`. It returns a **new** array; the original stays as it was.

```python
import numpy as np
readings = np.array(["72", "95", "64"])     # numbers that arrived as text
nums = readings.astype(int)
print(nums, nums.dtype, nums.mean())
temps = np.array([36.84, 38.15, 37.02])
print(temps.astype(int))          # cuts off the decimals: it does not round!
print(np.round(temps).astype(int))  # round first if you want rounding
print(np.array([0, 1, 2]).astype(bool))   # 0 is False, anything else True
```

Note that `astype(int)` on 38.15 gives 38, and on 38.9 also gives 38. It **truncates** towards zero. Round first with `np.round` when you need the nearest whole number.

?check | What is `np.array([2.9, -2.9]).astype(int)`? | [3, -3] | [2, -2] | [2, -3] | [3, -2] | 1 | astype(int) cuts off the decimal part towards zero: 2.9 becomes 2 and -2.9 becomes -2. It never rounds.

---
Small types save memory, but they have limits. An `int8` holds only -128 to 127; `uint8` (unsigned, used for image pixels) holds 0 to 255. Go past the limit and the value **wraps round** silently, with no error:

```python
import numpy as np
pixels = np.array([250, 100, 5], dtype=np.uint8)
print(pixels + 10)               # 250 + 10 wraps round to 4
print(pixels.astype(int) + 10)   # convert first to get 260
print(np.iinfo(np.int8))         # the limits of a type
```

This is why image code often converts pixels to `float` before doing maths, and back to `uint8` at the end.

Floats have a different limit: they store decimals approximately, in binary. `0.1 + 0.2` is not exactly `0.3`. Compare floats with `np.isclose`, never with `==`:

```python
import numpy as np
a = np.array([0.1 + 0.2, 1.0])
print(a == np.array([0.3, 1.0]))
print(np.isclose(a, [0.3, 1.0]))
print(f"{0.1 + 0.2:.20f}")
```

!def dtype | The data type shared by every element of an array, such as `int64`, `float64`, `bool` or text (`<U10`). It fixes how much memory each value uses, which values fit, and which maths is allowed. Change it with `astype`, which returns a new array.

?check | `np.array([200], dtype=np.uint8) + 100` gives? | [300] | [44] | an OverflowError | [255] | 1 | uint8 holds 0 to 255 and wraps round silently: 300 − 256 = 44. Convert to a bigger type first to get 300.

---
Floats have two special values you will meet in real data. `np.nan` ("not a number") marks a missing value, and `np.inf` is infinity, for example the result of dividing by zero. Only float arrays can hold `nan`, which is why a whole-number column with one missing value becomes a float column in pandas.

```python
import numpy as np
hr = np.array([72, np.nan, 64, 130])
print(hr, hr.dtype)
print(hr.mean())             # nan spreads into every sum and mean
print(np.nanmean(hr))        # ignores the missing value
print(np.isnan(hr))          # where the gaps are
print(np.nan == np.nan)      # nan is not equal to anything, even itself
```

Lesson 5 covers missing values in full. For now remember: test for `nan` with `np.isnan`, never with `== np.nan`, because that is always False.

?check | Why does `np.array([72, np.nan]).mean()` give nan? | mean() does not work on decimal arrays | Any sum that includes nan is nan | nan counts as zero, which lowers it | The array was stored as text | 1 | nan spreads through arithmetic: 72 + nan is nan, so the mean is nan. Use np.nanmean to skip missing values.

---
drill | dtype

=== lists | Arrays compared with lists
Arrays and lists look alike but behave differently, and mixing them up causes bugs. The biggest difference is what `+` and `*` mean:

```python
import numpy as np
a_list = [1, 2, 3]
an_arr = np.array([1, 2, 3])
print(a_list + a_list)    # joins the lists
print(an_arr + an_arr)    # adds element by element
print(a_list * 2)         # repeats the list
print(an_arr * 2)         # doubles every element
```

| | Python list | NumPy array |
|---|---|---|
| types inside | any mix | one dtype for all |
| `+` | joins | adds element by element |
| `* 2` | repeats | multiplies every element |
| size | grows with `append` | fixed; "appending" makes a new copy |
| speed for maths | slow (Python loop) | fast (compiled code) |
| memory | each item is a full Python object | compact block of raw numbers |
| good for | mixed records, growing collections | numbers you will compute on |

---
Because an array has a fixed size, `np.append` does not add to the array: it builds a whole new one and copies everything across. In a loop that is very slow. The fix is to collect values in a list, then convert once:

```python
import numpy as np
import time
t = time.time(); a = np.array([])
for i in range(20_000):
    a = np.append(a, i)           # copies the whole array every time
slow = time.time() - t

t = time.time(); items = []
for i in range(20_000):
    items.append(i)               # lists grow cheaply
b = np.array(items)
fast = time.time() - t
print(len(a) == len(b), f"np.append: {slow:.3f} s, list then array: {fast:.4f} s")
```

The rule: **build with a list, compute with an array.** Better still, make the array in one go with `np.zeros`, `np.arange` or a calculation, and fill it.

---
Arrays are also smaller. A Python list stores a full object for each number, about 28 bytes, plus an 8-byte pointer to it. A float64 array stores just the 8 bytes of the number:

```python
import numpy as np
import sys
n = 100_000
lst = [float(i) for i in range(n)]
arr = np.arange(n, dtype=np.float64)
list_bytes = sys.getsizeof(lst) + sum(sys.getsizeof(x) for x in lst)
print(f"list:  {list_bytes / 1e6:.1f} MB")
print(f"array: {arr.nbytes / 1e6:.1f} MB")
print(arr.itemsize, "bytes per value")
```

`nbytes` is the memory the values use; `itemsize` is the bytes per value. With `float32` the array would be half the size again, which is why deep-learning code often uses 32-bit floats.

!def Vectorisation | Writing an operation on a whole array, such as `a * 2` or `np.sqrt(a)`, instead of a loop over its elements. NumPy runs the loop inside compiled code. It makes code shorter and usually 10 to 100 times faster.

?check | You read 10,000 sensor values one at a time and need an array at the end. What is the best way? | `np.append` each value to an array as it arrives | Append to a list, then call `np.array` once | Join them into a string and convert it | Make `np.empty(10_000)` and leave it unfilled | 1 | Lists grow cheaply; np.append copies the whole array every time. Build with a list, then convert once.

---
drill | lists

=== mistakes | Mistakes to watch for
- **Rows of different lengths.** `np.array([[1, 2], [3]])` gives *"inhomogeneous shape"*. Check for a missing value in your data.
- **Shape as two numbers.** `np.zeros(2, 3)` fails; write `np.zeros((2, 3))`.
- **Calling an attribute.** `a.shape()` fails with *"'tuple' object is not callable"*; write `a.shape`.
- **A stray string.** One text value makes the whole array text, and maths then fails. Check `a.dtype`.
- **astype(int) to round.** It cuts off decimals. Use `np.round(a).astype(int)`.
- **Overflow in small types.** `uint8` and `int8` wrap round silently. Convert to a bigger type before maths.
- **Comparing floats with ==.** Use `np.isclose`.
- **Testing for nan with ==.** Use `np.isnan`.
- **np.append in a loop.** Build a list, then convert once.
- **Expecting list behaviour.** For arrays, `+` adds and `*` multiplies; they do not join or repeat.

=== summary | Summary
| Idea | Remember |
|---|---|
| array | one dtype, fixed shape, one block of memory, fast maths |
| `np.array(list)` | a list of equal-length lists makes a 2-D array |
| `zeros`, `ones`, `full`, `eye` | ready-made arrays; pass the shape as a tuple |
| `arange` / `linspace` | you choose the step / you choose the count (and the end is included) |
| `shape`, `ndim`, `size` | sizes per dimension, number of dimensions, total count |
| `reshape` | same values, new shape; the size must match; -1 is worked out |
| dtype | upcasting: bool → int → float → text |
| `astype` | new array of another type; int truncates |
| limits | small ints wrap round; floats are approximate; nan only in floats |
| arrays and lists | `+` adds, `*` multiplies; build with a list, compute with an array |

**Interview questions.** *Why is NumPy faster than a Python list?* Its values share one type and sit in one block of memory, so loops run in compiled C code rather than as Python steps, with no per-element type checks. *What is the difference between `np.arange` and `np.linspace`?* arange takes a step and excludes the stop; linspace takes a count and includes the stop. *What happens when you mix ints and strings in `np.array`?* Everything is upcast to text, so numeric operations fail.

=== exam | NumPy arrays exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: setting up a ward's data
A ward has a number of beds, and each bed records readings through the day. Write functions that prepare the arrays the monitoring system needs. Use NumPy functions, not loops.

1. `empty_log(beds, hours)`: a float array of zeros with one row per bed and one column per hour.
2. `hour_marks(start, end, count)`: `count` evenly spaced times from `start` to `end`, both included.
3. `from_text(values)`: `values` is a list of numbers as strings, such as `["72", "95"]`; return them as an int array.
4. `fix_pixels(img)`: `img` is a `uint8` array; return `img + 40` as an int array without wrapping round, with every value capped at 255 using `np.minimum`.
5. `describe(a)`: return a dictionary `{"shape": ..., "ndim": ..., "size": ..., "kind": ...}` where kind is `a.dtype.kind` (`'i'`, `'f'`, `'b'` or `'U'`).

project | ward
