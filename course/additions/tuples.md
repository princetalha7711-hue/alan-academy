@@ unpack
```anim Unpacking matches names to positions
F("A tuple holding one patient's record.", T("rec = ('P0042', 'Asha', 34)"), P("rec", ["P0042", "Asha", 34]))
F("`pid, name, age = rec` gives each name the item in the same position.", T("pid, name, age = rec"), P("names", ["pid", "name", "age"], hl=np.ones(3, bool)), O("←"), P("rec", ["P0042", "Asha", 34], mark=np.ones(3, bool)))
F("A star name collects the rest into a list: `first, *rest = (72, 95, 64, 88)` gives first = 72 and rest = [95, 64, 88].", T("first, *rest = (72, 95, 64, 88)"), P("first", [72], hl=True), P("rest", [95, 64, 88], mark=np.ones(3, bool)))
F("The counts must match: three names for four items, without a star, is a ValueError.", T("a, b, c = (1, 2, 3, 4)   # ValueError: too many values to unpack"), P("names", ["a", "b", "c", "?"], ghost=[(0, 3)]))
```

**Unpacking everywhere.** Unpacking works in assignments, in `for` loops over pairs, and when a function returns several values. The underscore `_` is the usual name for a value you do not need:

```python
records = [("P1", "Asha", 34), ("P2", "Bilal", 71)]
for pid, name, age in records:
    print(pid, name, age + 1)
pid, _, age = records[0]                 # ignore the name
first, *middle, last = [5, 3, 8, 1, 9]
print(first, middle, last)
(lat, lon), city = (31.52, 74.36), "Lahore"   # nested unpacking
print(lat, lon, city)
```

?check | `head, *tail = [10, 20, 30]`. What is `tail`? | 30 | [20, 30] | (20, 30) | [10, 20, 30] | 1 | The starred name collects every remaining item into a list.

@@ setops
```anim Union, intersection and difference
a = {"Asha", "Bilal", "Chen"}; b = {"Chen", "Dana"}
F("Patients vaccinated in March (a) and in April (b). Chen came both times.", T("a = {'Asha', 'Bilal', 'Chen'}\nb = {'Chen', 'Dana'}"), P("a", sorted(a)), P("b", sorted(b)))
F("`a | b` (union): everyone who came at least once.", T("a | b"), P("a | b", sorted(a | b), mark=np.ones(4, bool)))
F("`a & b` (intersection): only those who came both times.", T("a & b"), P("a & b", sorted(a & b), hl=True))
F("`a - b` (difference): March patients who did not come back in April. `a ^ b`: those who came exactly once.", T("a - b    a ^ b"), P("a - b", sorted(a - b), mark=np.ones(2, bool)), P("a ^ b", sorted(a ^ b), hl=np.ones(3, bool)))
```

**Sets for fast membership.** Checking `x in a_list` looks at every item, one by one; checking `x in a_set` jumps straight to the answer, however big the set. For large lookups (is this patient id on the allergy list?), turn the list into a set once:

```python
import time
ids = [f"P{i:06d}" for i in range(200_000)]
as_set = set(ids)
look = [f"P{i:06d}" for i in range(0, 400_000, 2000)]
t = time.time(); hits = sum(x in ids for x in look); t_list = time.time() - t
t = time.time(); hits2 = sum(x in as_set for x in look); t_set = time.time() - t
print(hits == hits2, f"list {t_list:.3f} s, set {t_set:.5f} s")
```

Sets also remove duplicates and compare collections in one step, which is common in data checks:

```python
in_file = ["P1", "P2", "P2", "P3"]
in_db = ["P1", "P3", "P4"]
print(len(in_file), len(set(in_file)), "-> duplicates in the file")
print("in the file but not the database:", set(in_file) - set(in_db))
print("in the database but not the file:", set(in_db) - set(in_file))
```

?check | `a = {1, 2, 3}` and `b = {3, 4}`. What is `a - b`? | {4} | {1, 2} | {3} | {1, 2, 3, 4} | 1 | Difference keeps what is in a but not in b: 1 and 2.
