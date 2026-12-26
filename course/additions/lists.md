@@ pick_item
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

@@ slice_part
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

@@ copy_alias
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

?check | `x = [1, 2]`, `y = x`, `y.append(3)`. What is `x`? | [1, 2] | [1, 2, 3] | [3] | an error | 1 | y = x makes a second name for the same list, so the append is seen through x too.

@@ nested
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

**The [[0] * n] * m trap.** Multiplying a list of lists repeats the **same** inner list, so changing one cell changes a whole column. Build each row separately:

```python
bad = [[0] * 3] * 2
bad[0][0] = 9
print(bad)                        # both rows changed: they are the same list
good = [[0] * 3 for _ in range(2)]
good[0][0] = 9
print(good)
```

?check | `grid = [[0] * 2] * 3`, then `grid[0][0] = 5`. What is `grid`? | [[5, 0], [0, 0], [0, 0]] | [[5, 0], [5, 0], [5, 0]] | [[5, 5], [5, 5], [5, 5]] | an error | 1 | Multiplying the outer list repeats the same inner list three times, so one change shows in every row.
