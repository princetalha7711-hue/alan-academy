@@ read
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

@@ count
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

?check | What does `d.setdefault("A1", []).append(5)` do when "A1" is not in `d`? | It raises a KeyError | It adds "A1": [5] to d | It does nothing | It adds "A1": 5 to d | 1 | setdefault inserts the default [] for a missing key and returns it, so append puts 5 into the new list.

@@ nested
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

?check | `h = {"A1": {"beds": 20}}`. Which gives 0 instead of an error for a missing ward "C3"? | `h["C3"]["beds"]` | `h.get("C3", {}).get("beds", 0)` | `h.get("C3")["beds"]` | `h["C3"].get("beds", 0)` | 1 | Each get returns a safe default for the missing level. The others raise KeyError or TypeError on None.
