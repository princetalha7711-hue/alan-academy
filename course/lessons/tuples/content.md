=== why | Why tuples and sets exist
You already know lists: ordered, and you can change them. Python has two more collections, each built for a different job.

A **tuple** is like a list that can never change. Use it for a small, fixed group of values that belong together: a map location `(31.55, 74.34)`, a date `(2026, 12, 26)`, a blood pressure reading `(120, 80)`. Because it cannot change, nobody can break it by accident, and it can be a dictionary key.

A **set** holds each value only once and has no order. Use it when the question is "is this in the group?" or "which values do these groups share?": the unique patients seen this week, the medicines two prescriptions have in common.

```python
reading = (120, 80)                          # tuple: fixed pair
seen = {"Ayesha", "Bilal", "Ayesha", "Chen"}  # set: duplicates vanish
print(reading[0], "over", reading[1])
print(len(seen), "different patients")
```

?check | Which collection drops repeated values by itself? | A list | A tuple | A set | A string | 2 | A set keeps each value only once, so the repeated "Ayesha" was stored once.

=== tuple | Making and reading tuples
Write a tuple with round brackets and commas. Reading works exactly like a list: positions from 0, negative positions from the end, slices.

```python
flight = ("PK301", "Lahore", "Dubai", 3.5)
print(flight[0])
print(flight[-1], "hours")
print(flight[1:3])
print(len(flight))
```

!def Tuple | An ordered collection that cannot be changed after it is made. Written `(a, b, c)`. It supports reading, slicing, `len`, `in`, `count` and `index`, but no method that changes it.

---
It is the **comma** that makes a tuple, not the brackets. That matters for a tuple with one item, which needs a trailing comma:

```python
a = (5)      # just the number 5 in brackets
b = (5,)     # a tuple with one item
c = 5, 6     # brackets are optional
print(type(a), type(b), type(c))
```

`tuple(...)` turns any collection into a tuple, for example `tuple([3, 1, 2])`. An empty tuple is `()`.

?check | What is `type((7))`? | tuple | int | list | It is an error | 1 | The brackets alone do nothing; without a comma (7) is just the number 7. (7,) would be a tuple.

---
Trying to change a tuple fails. This is the whole point: data that must not change is safe in a tuple.

```python
bp = (120, 80)
bp[0] = 130
```

To "change" a tuple, you build a new one: `bp = (130, bp[1])`. The old tuple is untouched; the name now points to the new one.

---
drill | tuple

=== unpack | Unpacking
**Unpacking** puts the items of a tuple into separate names in one line. The number of names must match the number of items:

```python
location = (31.55, 74.34)
lat, lon = location
print("latitude", lat, "longitude", lon)
```

!def Unpacking | `a, b = pair` assigns the first item to `a` and the second to `b`. It works with any collection of the right length, and with `*rest` to collect the leftover items into a list.

---
Unpacking is behind many everyday Python lines. Swapping two values, looping over pairs, and functions that return more than one value all use it:

```python
x, y = 1, 2
x, y = y, x                 # swap, no temporary variable
print(x, y)

for name, ward in [("Ayesha", "B2"), ("Bilal", "A1")]:
    print(name, "is in", ward)

def min_max(values):
    return min(values), max(values)    # returns a tuple
low, high = min_max([72, 95, 64, 88])
print(low, high)
```

---
A star collects "the rest" into a list. It is handy when you care about the first or last items only:

```python
first, *middle, last = [9, 12, 15, 18, 21]
print(first, middle, last)
head, *others = ("PK301", "Lahore", "Dubai", 3.5)
print(head, others)
```

If the count is wrong without a star, Python stops with `ValueError: too many values to unpack`.

?check | After `a, *b = (1, 2, 3)`, what is `b`? | (2, 3) | [2, 3] | 2 | ValueError | 1 | The starred name collects the leftover items, always as a list.

---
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

---
drill | unpack

=== tkey | Tuples as keys and records
Because a tuple cannot change, it can be a **dictionary key** or go **inside a set**. A list cannot. This is how you key data by two things at once, such as a seat by row and column, or a reading by patient and day:

```python
seats = {(1, "A"): "Ayesha", (1, "B"): "Bilal", (2, "A"): "Chen"}
print(seats[(1, "B")])
print((2, "A") in seats)

beds = {("B2", 4): "free", ("B2", 5): "taken"}
print(beds[("B2", 5)])
```

!def Hashable | A value Python can turn into a fixed number (a hash) so it can be found instantly. Numbers, strings and tuples of them are hashable; lists, dictionaries and sets are not, because they can change.

---
A list of tuples is the usual way to hold simple rows of data, one tuple per record. You can sort them, and you can sort by any field with `key=`:

```python
visits = [("Chen", 71, "cardio"), ("Ayesha", 34, "ortho"), ("Bilal", 58, "cardio")]
print(sorted(visits))                          # by the first field, then the next
print(sorted(visits, key=lambda v: v[1]))      # by age
oldest = max(visits, key=lambda v: v[1])
print(oldest[0])
```

Tuples compare item by item from the left, so `sorted` on tuples sorts by the first field, and breaks ties with the second.

?check | Which of these can be a dictionary key? | [1, "A"] | {1, "A"} | (1, "A") | {1: "A"} | 2 | Only the tuple cannot change, so only it is hashable. The list, set and dictionary would raise TypeError.

---
drill | tkey

=== set | Making sets
Write a set with curly brackets and commas, or build one from any collection with `set(...)`. Duplicates disappear, and the order is not kept:

```python
depts = {"cardio", "ortho", "cardio", "ENT"}
print(len(depts))
visits = ["Ayesha", "Bilal", "Ayesha", "Chen", "Bilal"]
unique = set(visits)
print(len(unique), "different patients")
print(sorted(unique))
```

!def Set | An unordered collection of unique, hashable values. Written `{a, b, c}`. Checking `x in s` is fast, however big the set is.

---
Two details trip people up. `{}` is an **empty dictionary**, not an empty set: write `set()`. And a set has no positions, so `s[0]` is an error. If you need order, sort it into a list:

```python
empty = set()
print(type({}), type(empty))
codes = {"LHE", "KHI", "ISB"}
print(sorted(codes)[0])
```

A common task is removing duplicates while **keeping the original order**. A set alone loses the order, so use `dict.fromkeys`, which keeps the first time each value appears:

```python
calls = ["Bilal", "Ayesha", "Bilal", "Chen", "Ayesha"]
print(list(dict.fromkeys(calls)))
```

?check | What is `type({})`? | set | dict | tuple | It is an error | 1 | Empty curly brackets make an empty dictionary. An empty set is written set().

---
drill | set

=== setedit | Adding, removing and checking
Sets can change: `add` puts one value in (nothing happens if it is already there), `update` adds many, and there are two ways to remove:

```python
allergies = {"penicillin"}
allergies.add("latex")
allergies.add("latex")              # already there: no change
allergies.update(["peanuts", "aspirin"])
allergies.remove("aspirin")         # KeyError if missing
allergies.discard("shellfish")      # no error if missing
print(sorted(allergies))
print("latex" in allergies)
```

!def remove and discard | `s.remove(x)` deletes `x` and raises `KeyError` if it is not there. `s.discard(x)` deletes it if present and does nothing otherwise.

---
Why use a set for checking? `x in some_list` looks at every item until it finds a match, so it gets slower as the list grows. `x in some_set` jumps straight to the answer. For a list of 10 items the difference does not matter; for a million banned card numbers checked on every payment, it is the difference between instant and slow.

```python
banned = set(range(0, 1_000_000, 7))
print(700 in banned)
print(701 in banned)
```

?check | `s = {"a", "b"}`. What does `s.discard("z")` do? | KeyError | Nothing, and no error | Adds "z" to the set | Empties the whole set | 1 | discard quietly does nothing when the value is missing; remove would raise KeyError.

---
drill | setedit

=== setops | Union, intersection and difference
Set operations answer questions about two groups at once. They are the same ideas as a Venn diagram:

```python
monday = {"Ayesha", "Bilal", "Chen", "Dana"}
tuesday = {"Chen", "Dana", "Emeka"}
print(sorted(monday | tuesday))   # union: came on either day
print(sorted(monday & tuesday))   # intersection: came on both days
print(sorted(monday - tuesday))   # difference: Monday only
print(sorted(monday ^ tuesday))   # symmetric difference: exactly one day
```

!def Set operations | `a | b` (union) is everything in either; `a & b` (intersection) is what both share; `a - b` (difference) is what is in `a` but not `b`; `a ^ b` is what is in exactly one of them.

---
Each operator has a method with a readable name: `a.union(b)`, `a.intersection(b)`, `a.difference(b)`, `a.symmetric_difference(b)`. The methods also accept a list, which the operators do not. There are also yes-or-no questions about groups:

```python
needed = {"gloves", "mask"}
packed = {"gloves", "mask", "gown"}
print(needed <= packed)             # subset: is everything needed packed?
print(needed.isdisjoint({"gown"}))  # no shared items?
print(needed.intersection(["mask", "cap"]))
```

---
A real example. A doctor prescribes new medicines, and the pharmacy must check them against what the patient already takes and against the patient's allergies:

```python
current = {"warfarin", "amlodipine"}
new = {"aspirin", "amlodipine", "omeprazole"}
allergic = {"aspirin", "penicillin"}
print("already taking:", sorted(new & current))
print("allergy alert:", sorted(new & allergic))
print("safe to add:", sorted(new - current - allergic))
```

?check | `a = {1, 2, 3}`, `b = {2, 3, 4}`. What is `a - b`? | {4} | {1} | {2, 3} | {1, 4} | 1 | Difference keeps what is in a but not in b: only 1.

---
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

---
drill | setops

=== choose | Which collection should I use?
| You need | Use | Why |
|---|---|---|
| values in order that will change | list | append, insert, sort, change by position |
| a small fixed record, or a key made of several parts | tuple | cannot change, so safe and hashable |
| unique values, fast "is it in?" checks, comparing groups | set | no duplicates, instant membership, union and intersection |
| values found by a name | dictionary | key: value lookups |

A quick test: if you would ever write `x[2]` to mean "the third one", you want order (list or tuple). If you only ever ask "is it there?", you want a set. If you look things up by a label, you want a dictionary.

?check | A hospital wants to check quickly whether a card number is on a list of a million blocked cards. Which collection? | list | tuple | set | a string | 2 | Membership checks in a set are instant whatever its size; a list or tuple would be checked item by item.

=== mistakes | Mistakes to watch for
- **`(5)` for a one-item tuple.** That is just 5. Write `(5,)`.
- **Trying to change a tuple.** `t[0] = 1` raises `TypeError`. Build a new tuple instead.
- **Unpacking the wrong number of items.** `a, b = (1, 2, 3)` raises `ValueError`. Match the count or use `*rest`.
- **`{}` for an empty set.** It is an empty dictionary. Use `set()`.
- **Indexing a set or expecting its order.** Sets have no positions. Use `sorted(s)` when you need an order.
- **`set(...)` to remove duplicates when order matters.** Use `list(dict.fromkeys(items))`.
- **`remove` on something that may be missing.** It raises `KeyError`. Use `discard`.
- **A list inside a set or as a key.** It raises `TypeError: unhashable type`. Use a tuple.

=== summary | Summary
| Task | Code |
|---|---|
| make a tuple | `t = (1, 2)`, `(5,)`, `tuple(items)` |
| read | `t[0]`, `t[-1]`, `t[1:3]`, `len(t)` |
| unpack | `a, b = t`, `x, y = y, x`, `first, *rest = t` |
| tuple key | `d[(row, col)] = value` |
| make a set | `s = {1, 2}`, `set()`, `set(items)` |
| keep order, drop repeats | `list(dict.fromkeys(items))` |
| change a set | `add(x)`, `update(items)`, `remove(x)`, `discard(x)` |
| check | `x in s`, `a <= b`, `a.isdisjoint(b)` |
| combine | `a.union(b)`, `a & b`, `a - b`, `a ^ b` |

**Interview questions.** *Why is a tuple faster or safer than a list?* It cannot change, so Python can store it more simply, it is safe to share, and it can be a dictionary key. *What is the time cost of `x in s` for a set and for a list?* About constant for a set, because it uses a hash; it grows with the size for a list. *How do you remove duplicates from a list but keep the order?* `list(dict.fromkeys(items))`, since dictionaries keep insertion order and keys are unique.

=== exam | Tuples and sets exam
You have studied every part of tuples and sets. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the vaccination clinic
Put everything together. A vaccination clinic logs each visit as a tuple `(name, vaccine, day)`, for example `("Ayesha", "flu", 3)`. Write the functions below in the editor. **None of them may change what they are given.**

1. `patients(visits)`: return the set of everyone who visited.
2. `first_visits(visits)`: return the list of names in the order they **first** appeared, without repeats.
3. `got_both(visits, a, b)`: return the set of people who got both vaccine `a` and vaccine `b`.
4. `missing(visits, register)`: `register` is a list of names who booked. Return the names who booked but never came, sorted A to Z.
5. `by_day(visits)`: return a dictionary from `(day, vaccine)` to the number of doses given.
6. `busiest(visits)`: return `(day, doses)` for the day with the most doses; a tie goes to the earlier day.

project | vaccines
<!-- deepened -->
