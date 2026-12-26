=== why | Why dictionaries exist
A list keeps values in order and you find them by **position**. That is fine when position means something, like the third patient in the queue. But often you want to find a value by a **name**.

Say a pharmacy tracks how many boxes of each medicine it has. With two lists you have to keep them lined up yourself:

```python norun
meds  = ["insulin", "paracetamol", "warfarin"]
boxes = [12, 40, 3]
# how many warfarin boxes? find its position in meds, then look in boxes
```

If someone adds a medicine to one list and forgets the other, every number is now wrong, and nothing warns you.

---
A **dictionary** stores each value next to the name you look it up by. You ask for "warfarin" and get 3 directly:

```python
stock = {"insulin": 12, "paracetamol": 40, "warfarin": 3}
print(stock["warfarin"])
print(len(stock), "medicines")
```

!def Dictionary | A collection of **key: value** pairs. You find a value by its key instead of by a position. Keys are unique: one key holds one value.

Dictionaries are everywhere in real work: a patient record (`{"name": ..., "age": ...}`), the settings of a program, word counts in a text, the JSON data that web services send, and each row of a table in pandas.

?check | What does a dictionary use to find a value? | Its position, from 0 | Its key | The order it was added | Its value | 1 | A dictionary finds a value by its key, such as stock["warfarin"]. Positions are how lists work.

=== create | Making a dictionary
Write a dictionary with curly brackets. Each item is a key, a colon, then the value. Items are separated by commas:

```python
patient = {"name": "Ayesha", "age": 34, "ward": "B2", "allergic": False}
print(patient)
empty = {}
print(len(empty))
```

!def Key and value | The **key** is the label you look up by; the **value** is what is stored under it. Keys are usually strings or numbers. Values can be anything: numbers, text, lists, even other dictionaries.

---
There are other ways to build one. `dict()` with names, a list of pairs, or `zip` joining two lists that are already lined up:

```python
a = dict(name="Bilal", age=58)
b = dict([("PK301", "Lahore"), ("EK623", "Dubai")])
meds = ["insulin", "warfarin"]
boxes = [12, 3]
c = dict(zip(meds, boxes))
print(a)
print(b)
print(c)
```

`zip` is the usual way to fix the two-lists problem from the first step.

---
Keys must be **unique** and **unchangeable**. If you write the same key twice, the last value wins. A list cannot be a key, because a list can change; a string, a number or a tuple can.

```python
d = {"bed": 4, "bed": 7}
print(d)
```

?check | What is `len({"a": 1, "b": 2, "a": 3})`? | 3 | 2 | 1 | It is an error | 1 | The key "a" appears twice, so the second value replaces the first. Two keys remain: "a" and "b".

---
drill | create

=== read | Reading a value
Put the key in square brackets to read its value:

```python
patient = {"name": "Ayesha", "age": 34, "ward": "B2"}
print(patient["name"])
print(patient["age"] + 1)
```

If the key is not there, Python stops with a `KeyError`. Keys are matched exactly, so `"Name"` and `"name"` are different keys.

```python
patient = {"name": "Ayesha", "age": 34}
print(patient["blood_type"])
```

---
!def get | `d.get(key, default)` returns the value for `key`, or `default` if the key is missing, instead of stopping with an error. Without a default it returns `None`.

```python
patient = {"name": "Ayesha", "age": 34}
print(patient.get("age"))
print(patient.get("blood_type"))
print(patient.get("blood_type", "unknown"))
```

Use `d[key]` when the key must be there and a missing key is a real bug you want to see. Use `d.get(key, default)` when missing data is normal, such as an optional field in a form.

?check | `prices = {"tea": 2.5, "coffee": 3.0}`. What does `prices.get("juice", 0)` give? | KeyError | None | 0 | 2.5 | 2 | "juice" is not a key, so get returns the default you gave, 0.

---
```anim Looking up by key, safely
d = [["Asha", 34], ["Bilal", 71], ["Chen", 58]]
F("A dictionary from patient name to age. Each key appears once.", T("age = {'Asha': 34, 'Bilal': 71, 'Chen': 58}"), P("age", d))
F("`age['Bilal']` jumps straight to the key and returns its value, 71. There is no searching through the items.", T("age['Bilal']"), P("age", d, hl=[(1, 0), (1, 1)]), O("→"), P("value", [71], mark=True))
F("`age['Zoe']` has no such key: Python raises KeyError.", T("age['Zoe']   # KeyError: 'Zoe'"), P("age", d), O("→"), P("value", ["KeyError"], hl=True))
F("`age.get('Zoe', 0)` returns the default instead of an error. Use get when a missing key is normal.", T("age.get('Zoe', 0)"), P("value", [0], mark=True))
```

**Why lookups are instant.** A dictionary turns each key into a number (its **hash**) that says where the value is stored, so finding a key takes the same tiny time whether the dictionary has ten items or ten million. That is why keys must be **hashable**: strings, numbers and tuples, but not lists. This is the same machinery that makes sets fast.

```python
ages = {f"P{i}": i % 90 for i in range(1_000_000)}
print(len(ages), ages["P765432"])
try:
    bad = {["A1", 3]: "bed"}
except TypeError as e:
    print("TypeError:", e)
ok = {("A1", 3): "bed 3 in A1"}            # a tuple works as a key
print(ok[("A1", 3)])
```

?check | Which value can be a dictionary key? | ["A1", 3], a list | ("A1", 3) | {"A1": 3}, a dict | [3], a one-item list | 1 | Keys must be hashable. Tuples of strings and numbers are; lists and dictionaries can change, so they are not.

---
drill | read

=== change | Changing and adding
Assigning to a key does one of two things. If the key exists, its value is **replaced**. If it does not, the pair is **added**. The same line does both:

```python
stock = {"insulin": 12, "warfarin": 3}
stock["warfarin"] = 10        # replace
stock["ibuprofen"] = 25       # add
stock["insulin"] -= 2         # two boxes sold
print(stock)
```

New keys go at the end. Since Python 3.7 a dictionary remembers the order keys were added in.

---
!def update | `d.update(other)` copies every pair from `other` into `d`: keys already there get the new value, new keys are added.

```python
patient = {"name": "Bilal", "age": 58, "ward": "A1"}
patient.update({"ward": "C3", "allergic": True})
print(patient)
```

You can also merge two dictionaries into a **new** one with `|`, leaving both unchanged. When a key is in both, the right side wins:

```python
defaults = {"font": "Inter", "size": 14, "dark": False}
mine = {"size": 18, "dark": True}
settings = defaults | mine
print(settings)
print(defaults)
```

---
`setdefault(key, value)` adds the key only if it is missing, and returns the value either way. It is handy when building a dictionary step by step:

```python
visits = {}
visits.setdefault("Ayesha", 0)
visits["Ayesha"] += 1
visits.setdefault("Ayesha", 0)   # already there: nothing changes
print(visits)
```

?check | `d = {"a": 1}` then `d["a"] = 5` and `d["b"] = 2`. What is `d`? | {"a": 1, "b": 2} | {"a": 5} | {"a": 5, "b": 2} | KeyError on "b" | 2 | Assigning to "a" replaces 1 with 5, and assigning to the new key "b" adds it.

---
drill | change

=== remove | Removing items
There are several ways to remove, depending on whether you need the removed value:

```python
stock = {"insulin": 12, "warfarin": 3, "ibuprofen": 25, "salbutamol": 8}
del stock["warfarin"]              # remove, no value back
n = stock.pop("ibuprofen")         # remove and get the value
print(n)
print(stock)
```

!def pop | `d.pop(key)` removes the key and returns its value. `d.pop(key, default)` returns `default` instead of raising `KeyError` when the key is missing.

---
`del d[key]` and `d.pop(key)` both fail with `KeyError` on a missing key. When the key may not be there, use `pop` with a default:

```python
stock = {"insulin": 12}
gone = stock.pop("warfarin", None)
print(gone)
print(stock)
```

`popitem()` removes and returns the **last added** pair, and `clear()` empties the dictionary but keeps it. `del d` removes the name itself.

```python
recent = {"09:00": "Ayesha", "09:10": "Bilal", "09:25": "Chen"}
print(recent.popitem())
recent.clear()
print(recent)
```

?check | `d = {"x": 1, "y": 2}`. What does `d.pop("z", 0)` return? | KeyError | None | 0 | 2 | 2 | "z" is missing, so pop returns the default 0 and the dictionary does not change.

---
To remove **many** items by a rule, do not delete inside a loop over the same dictionary: Python stops with `RuntimeError: dictionary changed size during iteration`. Build a new dictionary with only the pairs you keep (you will learn this comprehension form soon):

```python
stock = {"insulin": 12, "warfarin": 0, "ibuprofen": 25, "salbutamol": 0}
in_stock = {m: n for m, n in stock.items() if n > 0}
print(in_stock)
```

---
drill | remove

=== search | Checking keys and values
`key in d` asks whether a **key** is there. It is fast, even for a dictionary with millions of keys, because a dictionary does not search one item at a time; it jumps straight to where the key belongs.

```python
stock = {"insulin": 12, "warfarin": 3}
print("insulin" in stock)
print("aspirin" in stock)
print(12 in stock)          # 12 is a value, not a key
```

!def keys, values, items | `d.keys()` gives the keys, `d.values()` gives the values, and `d.items()` gives `(key, value)` pairs. They are live views: they show later changes to the dictionary.

---
To ask about values, use `.values()`. To find the key that has the biggest value, give `max` the dictionary and `key=d.get`:

```python
sales = {"Mon": 120, "Tue": 95, "Wed": 160, "Thu": 140}
print(160 in sales.values())
print(max(sales.values()))
print(max(sales, key=sales.get))
print(sum(sales.values()) / len(sales))
```

`max(sales)` alone would compare the **keys** as text and give "Wed" only by luck of the alphabet. Always say what you compare.

?check | `sales = {"Mon": 120, "Tue": 95}`. What is `max(sales, key=sales.get)`? | 120 | "Tue" | "Mon" | ("Mon", 120) | 2 | key=sales.get compares the values 120 and 95, and max returns the key whose value is biggest: "Mon".

---
drill | search

=== loop | Looping over a dictionary
A `for` loop over a dictionary gives its **keys**. Most of the time you want both key and value, so loop over `.items()` and unpack each pair into two names:

```python
stock = {"insulin": 12, "warfarin": 3, "ibuprofen": 25}
for med, boxes in stock.items():
    flag = "  LOW" if boxes < 5 else ""
    print(f"{med}: {boxes}{flag}")
```

---
!def Dictionary comprehension | `{k: v for k, v in d.items() if condition}` builds a new dictionary in one line, the same way a list comprehension builds a list.

```python
prices = {"tea": 2.5, "coffee": 3.0, "cake": 4.25}
with_tax = {item: round(p * 1.17, 2) for item, p in prices.items()}
cheap = {item: p for item, p in prices.items() if p < 3}
print(with_tax)
print(cheap)
```

---
You can also turn a dictionary around, so values become keys. This only works well when the values are unique:

```python
codes = {"LHE": "Lahore", "KHI": "Karachi", "ISB": "Islamabad"}
by_city = {city: code for code, city in codes.items()}
print(by_city["Karachi"])
```

?check | `d = {"a": 1, "b": 2}`. What does `[k for k in d]` give? | [1, 2] | [("a", 1), ("b", 2)] | ["a", "b"] | {"a", "b"} | 2 | Looping over a dictionary gives its keys, in the order they were added.

---
drill | loop

=== count | Counting and grouping
Counting how often things happen is one of the most common jobs in data work, and a dictionary does it in a few lines. The trick is `get(key, 0)`: start every new key at 0, then add one.

```python
visits = ["cardio", "ortho", "cardio", "ENT", "cardio", "ortho"]
counts = {}
for dept in visits:
    counts[dept] = counts.get(dept, 0) + 1
print(counts)
```

!def Counter | `collections.Counter` is a dictionary made for counting. `Counter(items)` counts everything at once, and `.most_common(n)` gives the `n` most frequent.

```python
from collections import Counter
visits = ["cardio", "ortho", "cardio", "ENT", "cardio", "ortho"]
c = Counter(visits)
print(c["cardio"])
print(c.most_common(2))
print(c["neuro"])      # a missing key counts as 0
```

---
**Grouping** puts items into lists by a key. Here each patient goes into the list for their ward:

```python
patients = [("Ayesha", "B2"), ("Bilal", "A1"), ("Chen", "B2"), ("Dana", "A1"), ("Emeka", "C3")]
by_ward = {}
for name, ward in patients:
    by_ward.setdefault(ward, []).append(name)
print(by_ward)
print(len(by_ward["B2"]), "patients in B2")
```

`setdefault(ward, [])` gives back the ward's list, creating an empty one the first time, so `.append` always has a list to add to. `collections.defaultdict(list)` does the same job.

?check | After `c = {}` and `for x in "abca": c[x] = c.get(x, 0) + 1`, what is `c["a"]`? | 1 | 2 | 3 | KeyError | 1 | "a" appears twice in "abca", so its count goes 0 to 1 to 2.

---
```anim Counting with a dictionary
w = ["A1", "B2", "A1", "C3", "A1"]
F("Five admissions. We want the number per ward.", T("counts = {}"), P("wards", w), P("counts", [["(empty)", ""]]))
F("A1: not in counts yet, so counts.get('A1', 0) is 0; store 1.", T("counts[w] = counts.get(w, 0) + 1"), P("wards", w, hl=[(0, 0)]), P("counts", [["A1", 1]], mark=[(0, 1)]))
F("B2 is new (1); then A1 again: get finds 1, so it becomes 2.", T("counts[w] = counts.get(w, 0) + 1"), P("wards", w, hl=[(0, 1), (0, 2)]), P("counts", [["A1", 2], ["B2", 1]], mark=[(0, 1)]))
F("After all five: A1 3, B2 1, C3 1. collections.Counter does the same in one call.", T("Counter(wards)"), P("wards", w), P("counts", [["A1", 3], ["B2", 1], ["C3", 1]], mark=np.ones((3, 2), bool)))
```

**Grouping, not just counting.** The same pattern collects **lists** per key: all the stays per ward, all the visits per patient. `setdefault` or `collections.defaultdict` saves the "is the key there yet?" step:

```python
from collections import defaultdict
visits = [("A1", 3), ("B2", 9), ("A1", 12), ("C3", 2), ("A1", 4)]
by_ward = {}
for ward, days in visits:
    by_ward.setdefault(ward, []).append(days)
print(by_ward)
groups = defaultdict(list)
for ward, days in visits:
    groups[ward].append(days)
print({w: round(sum(d) / len(d), 1) for w, d in groups.items()})   # average per ward
```

This is exactly what pandas' `groupby` does for you on whole tables (lesson 23).

?check | What does `d.setdefault("A1", []).append(5)` do when "A1" is not in `d`? | It raises a KeyError for the missing key | It adds "A1": [5] to d | It does nothing, because the key is missing | It adds "A1": 5 to d, without a list | 1 | setdefault inserts the default [] for a missing key and returns it, so append puts 5 into the new list.

---
drill | count

=== sort | Sorting by key or by value
A dictionary is not sorted, but `sorted` gives you a sorted **list** of its keys, or of its pairs:

```python
scores = {"Chen": 78, "Ayesha": 91, "Bilal": 64}
print(sorted(scores))
print(sorted(scores.items()))
```

---
To sort by **value**, tell `sorted` what to compare with `key=`. Each pair is `(name, score)`, so `pair[1]` is the score:

```python
scores = {"Chen": 78, "Ayesha": 91, "Bilal": 64, "Dana": 85}
ranking = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
print(ranking)
print("Top two:", [name for name, s in ranking[:2]])
top = dict(ranking)
print(top)
```

!def lambda | `lambda pair: pair[1]` is a small function with no name: it takes `pair` and returns `pair[1]`. It is the usual way to tell `sorted`, `max` or `min` what to compare.

?check | `d = {"x": 3, "y": 1, "z": 2}`. What is `sorted(d, key=d.get)`? | ["x", "y", "z"] | [1, 2, 3] | ["y", "z", "x"] | ["z", "y", "x"] | 2 | The keys are ordered by their values 1, 2, 3, which gives "y", "z", "x".

---
drill | sort

=== nested | Dictionaries inside dictionaries
Real records are nested: a dictionary of patients, where each patient is itself a dictionary, holding a list of medicines. This is exactly the shape of JSON from a web service.

```python
ward = {
    "P01": {"name": "Ayesha", "age": 34, "meds": ["insulin"]},
    "P02": {"name": "Bilal", "age": 58, "meds": ["warfarin", "amlodipine"]},
}
print(ward["P02"]["name"])
print(ward["P02"]["meds"][0])
ward["P01"]["meds"].append("metformin")
print(ward["P01"])
```

Read from the outside in: `ward["P02"]` is Bilal's record, `["meds"]` is his list, `[0]` is its first item.

---
Loop over the outer dictionary to work with every record:

```python
ward = {
    "P01": {"name": "Ayesha", "age": 34, "meds": ["insulin"]},
    "P02": {"name": "Bilal", "age": 58, "meds": ["warfarin", "amlodipine"]},
    "P03": {"name": "Chen", "age": 71, "meds": []},
}
over_50 = [p["name"] for p in ward.values() if p["age"] > 50]
total_meds = sum(len(p["meds"]) for p in ward.values())
print(over_50)
print(total_meds)
```

A **list of dictionaries** is just as common, one dictionary per row. It is how you often receive data before you load it into a pandas table.

?check | `w = {"P1": {"meds": ["a", "b"]}}`. What is `w["P1"]["meds"][-1]`? | "a" | ["a", "b"] | "b" | KeyError | 2 | w["P1"] is the record, ["meds"] its list, and [-1] the last item, "b".

---
```anim Reaching into a nested dictionary
F("A hospital record: wards, each with beds and a list of patients.", T("h = {'A1': {'beds': 20, 'patients': ['P1', 'P2']}, 'B2': {...}}"), P("h", [["A1", "{beds: 20, patients: [...]}"], ["B2", "{beds: 12, patients: [...]}"]]))
F("`h['A1']` is itself a dictionary.", T("h['A1']"), P("h['A1']", [["beds", 20], ["patients", "['P1', 'P2']"]], hl=np.ones((2, 2), bool)))
F("`h['A1']['patients']` is a list; `[-1]` takes its last item, 'P2'.", T("h['A1']['patients'][-1]"), P("patients", ["P1", "P2"], hl=[(0, 1)]))
F("Each key or position goes one level deeper. `.get(..., {})` at each level avoids a KeyError when a level may be missing.", T("h.get('C3', {}).get('beds', 0)   # 0"), P("value", [0], mark=True))
```

**Looping over nested data.** Use `.items()` at each level, and unpack as you go:

```python
h = {"A1": {"beds": 20, "patients": ["P1", "P2"]},
     "B2": {"beds": 12, "patients": ["P3"]}}
for ward, info in h.items():
    free = info["beds"] - len(info["patients"])
    print(f"{ward}: {len(info['patients'])} patients, {free} free beds")
total_free = sum(i["beds"] - len(i["patients"]) for i in h.values())
print(total_free)
h["B2"]["patients"].append("P4")         # change deep inside
print(h["B2"])
```

?check | `h = {"A1": {"beds": 20}}`. Which gives 0 instead of an error for a missing ward "C3"? | `h["C3"]["beds"]` | `h.get("C3", {}).get("beds", 0)` | `h.get("C3")["beds"]` | `h["C3"].get("beds", 0) if h else 0` | 1 | Each get returns a safe default for the missing level. The others raise KeyError or TypeError on None.

---
drill | nested

=== copy | Copies and a classic bug
As with lists, `b = a` does not copy a dictionary. Both names point to the same one, so a change through one name shows through the other:

```python
original = {"insulin": 12, "warfarin": 3}
backup = original
backup["insulin"] = 0
print(original)
```

!def Shallow and deep copy | `d.copy()` makes a new outer dictionary, but values that are lists or dictionaries are still shared. `copy.deepcopy(d)` copies everything, all the way down.

---
```python
import copy
ward = {"P01": {"meds": ["insulin"]}}
shallow = ward.copy()
deep = copy.deepcopy(ward)
shallow["P01"]["meds"].append("metformin")
print(ward["P01"]["meds"])
print(deep["P01"]["meds"])
```

The shallow copy shares Ayesha's record, so adding a medicine through it changed `ward` too. Only the deep copy stayed independent. For flat dictionaries of numbers or text, `copy()` is enough; for nested data, use `deepcopy`.

?check | `a = {"x": [1]}`, `b = a.copy()`, then `b["x"].append(2)`. What is `a["x"]`? | [1] | [1, 2] | [2] | KeyError | 1 | copy() is shallow: a and b share the same inner list, so the append shows in both.

---
drill | copy

=== mistakes | Mistakes to watch for
- **`d[key]` on a key that may be missing.** It stops with `KeyError`. Check with `in` first, or use `get(key, default)`.
- **Looking for a value with `in`.** `5 in d` checks the keys. Use `5 in d.values()`.
- **Deleting while looping over the same dictionary.** It raises `RuntimeError`. Build a new dictionary with a comprehension.
- **A list as a key.** `{[1, 2]: "x"}` fails with `TypeError: unhashable type`. Use a tuple `(1, 2)`.
- **`max(d)` when you meant the biggest value.** It compares keys. Use `max(d, key=d.get)` or `max(d.values())`.
- **`b = a` as a backup, or `copy()` on nested data.** Use `copy.deepcopy` when values are lists or dictionaries.
- **Same text, different keys.** `"Lahore"`, `"lahore"` and `"Lahore "` are three keys. Clean text (`strip().lower()`) before using it as a key.

=== summary | Summary
| Task | Code |
|---|---|
| make | `d = {"a": 1}`, `{}`, `dict(zip(keys, values))` |
| how many | `len(d)` |
| read | `d["a"]`, `d.get("a", default)` |
| change or add | `d["a"] = 2`, `d.update(other)`, `{**a, **b}`, `d.setdefault(k, v)` |
| remove | `del d["a"]`, `d.pop("a", default)`, `d.popitem()`, `d.clear()` |
| check | `"a" in d`, `v in d.values()` |
| loop | `for k, v in d.items():` |
| build | `{k: v for k, v in d.items() if condition}` |
| count | `d[x] = d.get(x, 0) + 1`, `Counter(items)` |
| group | `d.setdefault(key, []).append(item)` |
| sort | `sorted(d)`, `sorted(d.items(), key=lambda p: p[1])`, `max(d, key=d.get)` |
| copy | `d.copy()`, `copy.deepcopy(d)` |

**Interview questions.** *Why is `key in d` fast but `value in some_list` slow?* A dictionary uses a hash of the key to jump straight to where it is stored, so the time barely grows with size; a list is checked item by item. *Why can't a list be a dictionary key?* Keys must not change, because the dictionary stores them by their hash; a list can change, so its hash would be wrong. *Does a dictionary keep order?* Yes, since Python 3.7 it keeps the order keys were first added.

=== exam | Dictionaries exam
You have studied every part of dictionaries. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the pharmacy stock system
Put everything together. A pharmacy keeps its stock as a dictionary from medicine name to the number of boxes, for example `{"insulin": 12, "warfarin": 3}`. Write the functions below in the editor. **None of them may change the dictionary they are given**: always return a new dictionary or value.

1. `receive(stock, med, boxes)`: return new stock with `boxes` added to `med` (a new medicine starts from 0).
2. `dispense(stock, med, boxes)`: if there are enough boxes, return `(True, new_stock)` with them taken away; otherwise return `(False, stock_copy)` unchanged. A medicine that reaches 0 stays in the stock with 0.
3. `low(stock, limit)`: return the names with fewer than `limit` boxes, sorted A to Z.
4. `total(stock)`: return the total number of boxes.
5. `combine(a, b)`: two branches' stock; return one dictionary with the boxes of each medicine added together.
6. `top_sellers(sales, n)`: `sales` is a list of medicine names, one per box sold, such as `["insulin", "warfarin", "insulin"]`. Return the `n` best sellers as a list, most sold first; a tie goes to the name that comes first A to Z.

project | pharmacy
<!-- deepened -->
