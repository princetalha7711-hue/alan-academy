=== why | Why lists exist
Say a clinic sees eight patients this morning and you want to work with their ages. With what you know so far, you would need eight variables:

```python norun
age1 = 34
age2 = 71
age3 = 19
# ... and five more
```

This breaks down fast. Tomorrow there might be 13 patients, so the code would have to change. Working out the average means typing every name. And there is no way to say "do this for every patient".

A **list** solves this. It is one variable that holds many values, in order:

```python
ages = [34, 71, 19, 45, 62, 28, 55, 40]
print(ages)
print(len(ages), "patients")
```

---
One name, `ages`, now stands for all eight values. You can ask how many there are, pick out any one of them, add more, remove some, sort them or run the same calculation on each. Almost every program you write as a data scientist starts by putting things in a list or in something built on the same idea: a NumPy array, or a pandas column.

!def List | An ordered, changeable collection of values, written in square brackets: `[34, 71, 19]`. *Ordered* means every item has a position and keeps it until you move it. *Changeable* (the technical word is *mutable*) means you can change, add and remove items after the list is made.

?check | Why is a list better than eight separate variables for eight ages? | One name holds any number of values, so the code works for 8 or 800 | Each age takes up much less memory than it would in a variable | It stops anyone from changing the ages after they have been stored | It sorts all of the ages automatically every time you add a new one | 0 | One name for many values means the code does not change when the number of patients does. Lists do not sort themselves, and they can be changed.

=== create | Making a list
!def List literal | A list written out in full in your code: square brackets with the items inside, separated by commas. `[]` is an empty list.

Write the items between square brackets, separated by commas:

```python
cities = ["Lahore", "Karachi", "Islamabad"]   # strings
prices = [12.5, 4.0, 1.25]                      # floats
flags = [True, False, True]                     # booleans
empty = []                                      # a list with nothing in it yet
print(cities, prices, flags, empty)
```

---
A few facts worth knowing from the start:

- **A list can hold any type**, even a mix: `["Ayesha", 34, True]` is allowed. In data work, keep one type per list. A list of ages that has one age stored as the text "34" will break your average later.
- **`len(list)`** tells you how many items there are. `len([])` is 0.
- **`list(...)`** turns other collections into a list. For example, `list("abc")` gives `['a', 'b', 'c']` and `list(range(5))` gives `[0, 1, 2, 3, 4]`.
- **Lists can repeat values.** `[3, 3, 3]` is a fine list of three items.

```python
patient = ["Ayesha", 34, True]   # name, age, insured?
print(len(patient))
print(list(range(1, 6)))
print(list("data"))
```

?check | What does `len(["a", "b", "b", "c"])` give? | 4 | 3 | 2 | It gives an error, because the list has a repeated value | 0 | len counts items, repeats included.

=== index | Reading one item: indexing
!def Index | The position of an item in a list, counted from 0. `x[0]` is the first item; negative indexes count from the end, so `x[-1]` is the last.

Each item has a position called its **index**. Python counts from **0**, so the first item is at index 0, the second at index 1, and so on. Put the index in square brackets after the list's name:

```python
queue = ["Ayesha", "Bilal", "Chen", "Dana", "Emeka"]
print(queue[0])   # first
print(queue[2])   # third
```

---
**Negative indexes count from the end.** `-1` is the last item, `-2` the one before it. This saves you working out the length first:

```python
queue = ["Ayesha", "Bilal", "Chen", "Dana", "Emeka"]
print(queue[-1])               # last
print(queue[-2])               # second to last
print(queue[len(queue) - 1])   # also the last, the long way
```

Picture the positions under the items:

```text
 item:   "Ayesha"  "Bilal"  "Chen"  "Dana"  "Emeka"
 index:     0         1        2       3       4
 from end: -5        -4       -3      -2      -1
```

---
**The most common error:** asking for a position that does not exist. A list of 5 items has indexes 0 to 4, so `queue[5]` fails with `IndexError: list index out of range`. When you see that error, print `len()` of the list and the index you asked for.

```python
queue = ["Ayesha", "Bilal", "Chen", "Dana", "Emeka"]
try:
    print(queue[5])
except IndexError as e:
    print("Error:", e)
```

?check | `x = [10, 20, 30, 40]`. What is `x[-1] + x[1]`? | 60 | 50 | 70 | It is an error, because negative positions do not exist | 0 | x[-1] is 40, the last item, and x[1] is 20, the second item. 40 + 20 = 60.

---
```anim Positive and negative positions in a list
q = ["Asha", "Bilal", "Chen", "Dana", "Emeka"]
F("A queue of five patients. Positions count from 0 at the front.", T("queue = ['Asha', 'Bilal', 'Chen', 'Dana', 'Emeka']"), P("queue", q), P("position", list(range(5))))
F("`queue[0]` is the first patient and `queue[2]` the third: Chen.", T("queue[0], queue[2]"), P("queue", q, hl=[(0, 0), (0, 2)]), P("position", list(range(5))))
F("Negative positions count from the back: `queue[-1]` is the last patient, Emeka, whatever the length of the list.", T("queue[-1]"), P("queue", q, hl=[(0, 4)]), P("negative", list(range(-5, 0))))
F("`queue[5]` does not exist: the last position of a 5-item list is 4. Python raises IndexError.", T("queue[5]   # IndexError: list index out of range"), P("queue", q), P("position", list(range(5)) + [5], ghost=[(0, 5)]))
```

**Why positions start at 0.** A position is really an **offset**: how many steps from the start. The first item is 0 steps away. That is also why `len(items) - 1` is the last position, and why `items[len(items)]` is always an IndexError.

```python
beds = ["b1", "b2", "b3", "b4"]
print(len(beds), beds[len(beds) - 1], beds[-1])
middle = beds[len(beds) // 2]          # the middle item (the later one for even lengths)
print(middle)
i = beds.index("b3")                   # the position of a value
print(i, beds[i])
```

?check | `beds` has 8 items. Which position holds the last one? | 8 | 7 | -8 | 0 | 1 | Positions run from 0 to len − 1, so the last of 8 items is at position 7 (or -1).

---
drill | pick_item

=== slice | Taking a part: slicing
!def Slice | A part of a list taken with `x[start:stop:step]`. It starts at `start`, stops just before `stop`, and always gives a new list.

A **slice** gives you several items at once, as a new list. The form is `list[start:stop]`: it starts at `start` and stops **just before** `stop`.

```python
hr = [72, 75, 80, 95, 110, 98, 85, 78]   # heart rate each hour
print(hr[2:5])    # positions 2, 3, 4
print(hr[:3])     # from the start, up to position 3
print(hr[5:])     # from position 5 to the end
print(hr[-3:])    # the last three
```

---
Why does `stop` not count? Because then `hr[:3]` and `hr[3:]` split the list cleanly into two parts with nothing missing and nothing repeated, and `hr[2:5]` has `5 - 2 = 3` items. It feels odd for a day, then it becomes useful.

---
A third number, the **step**, skips items: `list[start:stop:step]`.

```python
hr = [72, 75, 80, 95, 110, 98, 85, 78]
print(hr[::2])     # every second reading
print(hr[1::2])    # every second, starting at position 1
print(hr[::-1])    # the whole list, reversed
```

Two things slices never do: they never raise an error for going past the end (`hr[5:100]` just stops at the end), and they never change the original list. A slice is always a new list.

?check | `hr = [72, 75, 80, 95, 110]`. What is `hr[1:3]`? | [75, 80] | [75, 80, 95] | [72, 75, 80] | [80, 95] | 0 | Start at position 1 (75) and stop before position 3, so you get positions 1 and 2.

---
```anim Slicing: start, stop and step
d = [120, 95, 160, 140, 110, 70, 65]
F("A week of sales, Monday (position 0) to Sunday (6).", T("week = [120, 95, 160, 140, 110, 70, 65]"), P("week", d), P("position", list(range(7))))
F("`week[1:4]` starts at 1 and stops before 4: Tuesday to Thursday.", T("week[1:4]"), P("week", d, hl=[(0, 1), (0, 2), (0, 3)]), O("→"), P("result", d[1:4], mark=np.ones(3, bool)))
F("`week[:5]` leaves out the start, so it begins at 0: the weekdays.", T("week[:5]"), P("week", d, hl=[(0, i) for i in range(5)]), O("→"), P("result", d[:5], mark=np.ones(5, bool)))
F("`week[::2]` takes every second day, and `week[::-1]` walks backwards from Sunday.", T("week[::2]   week[::-1]"), P("::2", d[::2], mark=np.ones(4, bool)), P("::-1", d[::-1], hl=np.ones(7, bool)))
```

**A slice is a new list.** Unlike NumPy arrays (lesson 14), slicing a Python list **copies** the items you pick into a new list. Changing the slice does not change the original. That is why `items[:]` is a common way to copy a whole list:

```python
week = [120, 95, 160, 140, 110, 70, 65]
weekend = week[5:]
weekend[0] = 0
print(week, weekend)                 # the original is unchanged
backup = week[:]                     # a full copy
backup.append(999)
print(len(week), len(backup))
week[1:3] = [100, 150]               # but assigning TO a slice replaces part of the list
print(week)
```

?check | `a = [1, 2, 3, 4]`, `b = a[1:3]`, then `b[0] = 99`. What is `a`? | [1, 99, 3, 4] | [1, 2, 3, 4] | [99, 3] | [1, 99, 99, 4] | 1 | A list slice is a new list holding copies of the references, so changing b does not change a.

---
drill | slice_part

=== change | Changing items
!def Item assignment | `x[i] = value` replaces the item at position `i` with a new value. The list keeps its length and every other item stays where it is.

Because lists are changeable, you can put a new value at any position with `=`:

```python
prices = [12.5, 4.0, 1.25, 8.0]
prices[1] = 4.5          # the second item now costs 4.5
prices[-1] = prices[-1] * 2
print(prices)
```

---
You can also replace a whole slice at once. The new part does not even need to be the same length:

```python
week = ["mon", "tue", "wed", "thu", "fri"]
week[1:3] = ["TUE", "WED"]
print(week)
```

---
To change **every** item, for example to apply a discount, the clearest way is to build a new list with a *list comprehension* (covered properly later in this lesson):

```python
prices = [12.5, 4.0, 1.25, 8.0]
sale = [round(p * 0.8, 2) for p in prices]   # 20% off
print(prices)
print(sale)
```

Keeping the original and making a new list is usually safer than changing the original. If something goes wrong, you still have the data you started with.

---
drill | change_items

=== add | Adding items
!def Method | A function that belongs to an object and is called with a dot: `route.append("Multan")`. List methods such as `append`, `insert`, `extend`, `remove`, `pop` and `sort` change the list itself.

There are three ways to add to a list, and choosing the right one matters:

| Method | What it does | Example |
|---|---|---|
| `append(x)` | adds **one** item at the end | `route.append("Multan")` |
| `insert(i, x)` | adds one item **at position i**, pushing the rest along | `route.insert(0, "Depot")` |
| `extend(other)` | adds **every item** of another list at the end | `route.extend(["Quetta", "Sialkot"])` |

```python
route = ["Lahore", "Karachi"]
route.append("Multan")
route.insert(0, "Depot")
route.extend(["Quetta", "Sialkot"])
print(route)
```

---
A trap that catches almost everyone: `append` with a list adds the whole list as **one** item, so you get a list inside your list.

```python
a = [1, 2]
a.append([3, 4])
print(a, len(a))    # [1, 2, [3, 4]], 3 items

b = [1, 2]
b.extend([3, 4])
print(b, len(b))    # [1, 2, 3, 4], 4 items
```

---
You can also join lists with `+` and repeat one with `*`. Both make a new list and leave the originals alone:

```python
print([1, 2] + [3])
print([0] * 5)
```

Note that `append`, `insert` and `extend` change the list and return nothing. Writing `route = route.append("Multan")` leaves `route` holding `None`, and the next line that uses it fails.

?check | `a = [1, 2]`, then `a.append([3, 4])`. What is `len(a)`? | 3 | 4 | 2 | It is an error, because you cannot append a list | 0 | append adds its argument as one item, so the list [3, 4] becomes the third item. Use extend to add 3 and 4 separately.

---
drill | add_items

=== remove | Removing items, and deleting a list
!def pop | `x.pop(i)` removes the item at position `i` and gives it back to you. With no position, it removes and returns the last item.

Again there are several tools, each for a different job:

| You know... | Use | It returns |
|---|---|---|
| the **value** | `list.remove(value)`: deletes the first match | nothing |
| the **position**, and want the item back | `list.pop(i)`: `pop()` with no position takes the last | the removed item |
| the position, and don't need the item | `del list[i]` (also works with slices: `del list[1:3]`) | nothing |
| you want it empty | `list.clear()` | nothing |

```python
ward = ["Ayesha", "Bilal", "Chen", "Dana", "Emeka"]
ward.remove("Chen")      # by value
moved = ward.pop()       # last one, and we keep the name
del ward[0]              # by position
print(ward, moved)
```

---
Errors to expect: `remove` raises `ValueError` if the value is not in the list, and `pop` or `del` raise `IndexError` for a position that does not exist. Check first with `in` (next section) when you are not sure.

---
**Deleting the whole list.** `ward.clear()` empties the list but keeps the name, so `ward` is now `[]`. `del ward` removes the name itself: using `ward` afterwards raises `NameError`.

```python
ward = ["Ayesha", "Bilal"]
ward.clear()
print(ward)
del ward
try:
    print(ward)
except NameError as e:
    print("Error:", e)
```

**Never remove items from a list while looping over it.** The loop skips the item after each one you remove. Build a new list with only the items you want to keep instead (you will do this with a comprehension below).

?check | Which removes the last item and gives it back to you? | `ward.pop()` | `ward.remove(-1)` | `del ward[-1]` | `ward.clear()` | 0 | pop() removes and returns the last item. remove(-1) looks for the value -1, and del removes without returning.

---
drill | remove_items

=== search | Searching and counting
!def Membership test | `value in x` is True when the value appears in the list and False when it does not. It never raises an error.

Three questions come up constantly. Is it there? Where is it? How many?

```python
symptoms = ["fever", "cough", "fever", "rash", "fever"]
print("rash" in symptoms)        # True or False
print("nausea" not in symptoms)
print(symptoms.index("fever"))   # the first position: 0
print(symptoms.count("fever"))   # how many: 3
```

---
`in` never fails: it just answers True or False. `index` raises `ValueError` if the value is missing, so ask with `in` first when it might not be there:

```python
symptoms = ["fever", "cough"]
if "rash" in symptoms:
    print("first rash at", symptoms.index("rash"))
else:
    print("no rash today")
```

---
For numbers, `min`, `max` and `sum` work on the whole list. With `len` they give you an average in one line:

```python
ages = [34, 71, 19, 45, 62]
print(min(ages), max(ages), sum(ages) / len(ages))
```

---
drill | search_count

=== sort | Sorting
!def In place | An operation that changes the existing object instead of making a new one. `x.sort()` sorts in place and returns `None`; `sorted(x)` returns a new list.

There are two ways to sort, and the difference is the source of many bugs:

- **`list.sort()`** sorts the list itself and returns nothing. The original order is gone.
- **`sorted(list)`** returns a new sorted list and leaves the original alone.

```python
scores = [67, 91, 54, 88]
ranked = sorted(scores, reverse=True)   # new list, highest first
print(ranked, scores)                   # scores unchanged

scores.sort()                           # changes scores itself
print(scores)
```

---
Both take `reverse=True` for highest-first, and `key=` to sort by something you calculate. For example, sort names by length, or a list of (name, score) pairs by score:

```python
names = ["Ayesha", "Bo", "Chen"]
print(sorted(names, key=len))
pairs = [("Ayesha", 67), ("Bilal", 91), ("Chen", 54)]
print(sorted(pairs, key=lambda p: p[1], reverse=True))
```

Text sorts in alphabetical order, but capital letters come before lower case ("Zed" before "ant"). Use `key=str.lower` to ignore case.

?check | After `x = [3, 1, 2]` and `y = x.sort()`, what is `y`? | None | [1, 2, 3] | [3, 1, 2] | It is an error | 0 | sort() changes x in place and returns None. If you want a new sorted list, use y = sorted(x).

---
drill | sort_top

=== copy | Names, copies and a classic bug
!def Alias | A second name for the same object. After `b = a`, `a` and `b` are aliases: changing the list through one name changes what the other name sees.

This surprises every beginner, so it gets its own section. In Python a variable is a **name that points at an object**. `b = a` does not copy the list. It gives the same list a second name:

```python
a = [1, 2, 3]
b = a          # b points at the same list
b.append(4)
print(a)       # [1, 2, 3, 4]: a changed too!
print(a is b)  # True: one list, two names
```

---
To get an independent list, make a copy. These three are equivalent:

```python
a = [1, 2, 3]
b = a.copy()     # or a[:] or list(a)
b.append(4)
print(a, b, a is b)
```

Why does this matter in data science? Say you keep `raw = readings` before cleaning `readings`, so you can compare later. The "raw" data is cleaned too, without any warning. In pandas the same idea shows up as the advice to use `.copy()`.

---
One more level: `a.copy()` is a **shallow** copy. If the list holds other lists, the inner lists are still shared. For a list of lists, use `copy.deepcopy(a)` from the `copy` module.

---
**Two names, one list.** `b = a` does not copy a list: it makes a second **name** for the **same** list, so a change through either name shows in both. This catches out almost everyone once:

```anim b = a shares a list; a.copy() makes a new one
F("`a = ['P1', 'P2']` makes a list and the label a.", T("a = ['P1', 'P2']"), P("a", ["P1", "P2"], hl=np.ones(2, bool)))
F("`b = a` ties a second label to the same list. Nothing is copied.", T("b = a"), P("a and b", ["P1", "P2"], hl=np.ones(2, bool)))
F("`b.append('P3')` changes that one list, so a shows P3 as well.", T("b.append('P3')   # a is now ['P1', 'P2', 'P3']"), P("a and b", ["P1", "P2", "P3"], mark=[(0, 2)]))
F("`c = a.copy()` makes a new list with the same items. Changing c leaves a alone.", T("c = a.copy(); c.append('P4')"), P("a", ["P1", "P2", "P3"]), P("c", ["P1", "P2", "P3", "P4"], mark=[(0, 3)]))
```

```python
a = ["P1", "P2"]
b = a
b.append("P3")
print(a, a is b)
c = a.copy()
c.append("P4")
print(a, c, a is c)
```

**Copies of lists of lists.** `copy()` and `[:]` are **shallow**: they make a new outer list, but the inner lists are still shared. For a table (a list of rows), use `copy.deepcopy` or build new rows:

```python
import copy
table = [[72, 80], [95, 99]]
shallow = table.copy()
deep = copy.deepcopy(table)
shallow[0][0] = 0                 # changes an inner list that table also uses
print(table)
deep[1][1] = -1
print(table, deep)
rows = [row[:] for row in table]  # another way: copy each row
```

?check | `x = [1, 2]`, `y = x`, `y.append(3)`. What is `x`? | [1, 2], because y is a copy | [1, 2, 3] | [3], only the new item | an error: x was not changed | 1 | y = x makes a second name for the same list, so the append is seen through x too.

---
drill | copy_alias

=== loop | Looping, and list comprehensions
A `for` loop visits every item in order:

```python
temps = [36.8, 38.4, 37.1, 39.0]
for t in temps:
    if t >= 38.0:
        print(t, "fever")
```

---
When you also need the position, use `enumerate`:

```python
queue = ["Ayesha", "Bilal", "Chen"]
for i, name in enumerate(queue):
    print(i, name)
```

---
!def List comprehension | A short way to build a new list from an old one: `[expression for item in list if condition]`. The `if` part is optional.

Building a new list from an old one is so common that Python has a short form for it, the **list comprehension**. These two blocks do the same thing:

```python
temps = [36.8, 38.4, 37.1, 39.0]

fever = []
for t in temps:
    if t >= 38.0:
        fever.append(t)
print(fever)

fever = [t for t in temps if t >= 38.0]   # the same, in one line
print(fever)
```

---
Read it from left to right: "give me `t`, for every `t` in `temps`, if `t >= 38.0`". The part before `for` can be any calculation, for example converting to Fahrenheit:

```python
temps = [36.8, 38.4, 37.1]
print([round(t * 9 / 5 + 32, 1) for t in temps])
```

Use a comprehension when you are building a list. Use a normal loop when you are doing something else for each item, such as printing or saving to a file, or when the logic is long enough that one line would be hard to read.

---
drill | comp_filter

=== nested | Lists of lists
!def Nested list | A list whose items are lists. `grid[r]` is one inner list (a row) and `grid[r][c]` one value inside it.

A list can hold other lists. This is how a table looks in plain Python: a list of rows, where each row is a list.

```python
grid = [
    [7, 2, 9],    # row 0
    [4, 5, 1],    # row 1
    [8, 3, 6],    # row 2
]
print(grid[1])        # the whole of row 1
print(grid[1][2])     # row 1, column 2: 1
print([row[0] for row in grid])   # column 0
```

---
The first index picks the row and the second picks the item in that row. Getting a column takes one item from every row, which is why the column needs a comprehension. Tables like this are exactly what NumPy arrays and pandas DataFrames make faster and easier, and you will meet them soon. A plain list of lists is still how such data often arrives from a file or an API.

---
**A list of lists is a table.** Each inner list is a row; `table[r][c]` is row r, column c. Looping over rows and then over values in each row is the plain-Python way to work with tables (NumPy and pandas make it faster, lessons 13 to 25):

```anim Reading a list of lists as a table
t = [[72, 80, 95], [110, 125, 131], [64, 66, 70]]
F("Three patients, three readings each: a list of three lists.", T("t = [[72, 80, 95], [110, 125, 131], [64, 66, 70]]"), P("t", t))
F("`t[1]` is the second inner list: patient 1's readings.", T("t[1]"), P("t", t, hl=[(1, 0), (1, 1), (1, 2)]), O("→"), P("t[1]", t[1], mark=np.ones(3, bool)))
F("`t[1][2]` then takes position 2 of that row: 131.", T("t[1][2]"), P("t", t, hl=[(1, 2)]), O("→"), P("value", [131], mark=True))
F("A column needs a loop or comprehension: `[row[0] for row in t]` takes the first reading of every patient.", T("[row[0] for row in t]"), P("t", t, hl=[(0, 0), (1, 0), (2, 0)]), O("→"), P("column 0", [72, 110, 64], mark=np.ones(3, bool)))
```

```python
t = [[72, 80, 95], [110, 125, 131], [64, 66, 70]]
print(t[1][2], len(t), len(t[0]))
first_hour = [row[0] for row in t]
peaks = [max(row) for row in t]
columns = [list(col) for col in zip(*t)]       # zip(*t) turns rows into columns
print(first_hour, peaks, columns[0])
alerts = [(r, c) for r, row in enumerate(t) for c, v in enumerate(row) if v > 120]
print(alerts)
```

**The `[[0] * n] * m` trap.** Multiplying a list of lists repeats the **same** inner list, so changing one cell changes a whole column. Build each row separately:

```python
bad = [[0] * 3] * 2
bad[0][0] = 9
print(bad)                        # both rows changed: they are the same list
good = [[0] * 3 for _ in range(2)]
good[0][0] = 9
print(good)
```

?check | `grid = [[0] * 2] * 3`, then `grid[0][0] = 5`. What is `grid`? | [[5, 0], [0, 0], [0, 0]] | [[5, 0], [5, 0], [5, 0]] | [[5, 5], [5, 5], [5, 5]] | an error | 1 | Multiplying the outer list repeats the same inner list three times, so one change shows in every row.

---
drill | nested

=== mistakes | Mistakes to watch for
- **Counting from 1.** The first item is `x[0]`, and the last is `x[-1]` or `x[len(x) - 1]`, never `x[len(x)]`.
- **Expecting `stop` to be included.** `x[1:3]` has two items, at positions 1 and 2.
- **`x = x.append(...)` or `y = x.sort()`.** These methods change the list and return `None`.
- **`append` when you meant `extend`.** It puts a list inside your list.
- **`b = a` as a "backup".** It is the same list. Use `a.copy()`.
- **Removing items inside a `for` loop over the same list.** Items get skipped. Build a new list with a comprehension instead.
- **Mixing types in one list of data.** `[34, "71", 19]` sorts and sums wrongly or fails. Clean it as soon as the data comes in.

=== summary | Summary
| Task | Code |
|---|---|
| make | `x = [1, 2, 3]`, `x = []`, `list(range(5))` |
| how many | `len(x)` |
| one item | `x[0]`, `x[-1]` |
| a part | `x[1:3]`, `x[:2]`, `x[-2:]`, `x[::2]`, `x[::-1]` |
| change | `x[0] = 9`, `x[1:3] = [7, 8]` |
| add | `append(v)`, `insert(i, v)`, `extend(other)`, `x + y` |
| remove | `remove(v)`, `pop()`, `pop(i)`, `del x[i]`, `clear()`, `del x` |
| find | `v in x`, `x.index(v)`, `x.count(v)` |
| sort | `x.sort()` (in place), `sorted(x)` (new), `reverse=True`, `key=` |
| copy | `x.copy()`, `x[:]`, `copy.deepcopy(x)` |
| build | `[f(v) for v in x if condition]` |

**Interview questions.** *What is the difference between a list and a tuple?* A tuple, written `(1, 2)`, cannot be changed after it is made, which makes it safe to use as a dictionary key; that is the next lesson. *What is the time cost of `x.append(v)` compared with `x.insert(0, v)`?* Appending is fast whatever the size, but inserting at the front moves every other item along, so it gets slower as the list grows. *Why does `b = a` not copy a list?* Because assignment only binds a name to an object.

=== exam | Lists exam
You have studied every part of lists. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the clinic waiting list
Put everything together. A small clinic keeps its waiting list as a Python list of names, in arrival order. Write the functions below in the editor. Each one takes the list as `queue` and returns a result. **None of them may change the list they are given**: always return a new list or value.

1. `arrive(queue, name)`: return a new list with `name` added at the end.
2. `urgent(queue, name)`: return a new list with `name` at the front.
3. `call_next(queue)`: return a pair `(called, rest)`: the first name, and the list without it. If the queue is empty, return `(None, [])`.
4. `leave(queue, name)`: return a new list without that name. If the name is not there, return a copy of the queue unchanged.
5. `position(queue, name)`: return the name's place in the queue counting from **1**, or `None` if it is not there.
6. `busiest_hour(arrivals)`: `arrivals` is a list of arrival hours such as `[9, 9, 10, 11, 9, 10]`. Return the hour with the most arrivals. If there is a tie, return the earliest of those hours.

project | waiting
<!-- deepened -->
