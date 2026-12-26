@@ classdef
**A class is a blueprint; objects are the things built from it.** One `Patient` class can make thousands of patient objects. Each object has its **own** attribute values (its own name and age), but they all share the class's methods. `__init__` runs automatically each time you create an object, and fills in its attributes through `self`, the object being built.

```anim One class, many objects
F("The class describes what every patient has: an id, a name and an age.", T("class Patient:\n    def __init__(self, pid, name, age): ..."), P("class Patient", ["pid", "name", "age"]))
F("`a = Patient('P1', 'Asha', 34)` builds one object. `__init__` stores the values on it through self.", T("a = Patient('P1', 'Asha', 34)"), P("a", [["pid", "P1"], ["name", "Asha"], ["age", 34]], mark=np.ones((3, 2), bool)))
F("A second call builds a separate object with its own values.", T("b = Patient('P2', 'Bilal', 71)"), P("a", [["pid", "P1"], ["name", "Asha"], ["age", 34]]), P("b", [["pid", "P2"], ["name", "Bilal"], ["age", 71]], mark=np.ones((3, 2), bool)))
F("Changing b.age changes only b. Each object keeps its own attributes.", T("b.age = 72"), P("a", [["pid", "P1"], ["name", "Asha"], ["age", 34]]), P("b", [["pid", "P2"], ["name", "Bilal"], ["age", 72]], hl=[(2, 1)]))
```

```python
class Patient:
    def __init__(self, pid, name, age):
        self.pid = pid
        self.name = name
        self.age = age

a = Patient("P1", "Asha", 34)
b = Patient("P2", "Bilal", 71)
b.age = 72
print(a.name, a.age, "|", b.name, b.age)
print(type(a).__name__, isinstance(a, Patient))
print(vars(a))                       # every attribute of a, as a dictionary
```

---
**Class attributes and instance attributes.** An attribute set on `self` belongs to **one** object. An attribute written directly in the class body belongs to the **class** and is shared by every object: use it for values that are the same for all, such as a limit or a counter of how many objects exist.

```python
class Ward:
    max_beds = 20                    # class attribute: shared
    count = 0
    def __init__(self, code):
        self.code = code             # instance attribute: one per ward
        self.patients = []           # a new list for each ward
        Ward.count += 1

a1, b2 = Ward("A1"), Ward("B2")
a1.patients.append("P1")
print(a1.patients, b2.patients)      # separate lists
print(a1.max_beds, b2.max_beds, Ward.count)
```

Notice `self.patients = []` inside `__init__`: every ward gets its own list. Writing `patients = []` in the class body instead would make **one** list shared by every ward, the same trap as the mutable default in lesson 9.

**When to write a class.** Use a dictionary for a simple record of data. Write a class when the data comes with **rules and behaviour** that belong to it: a bank account that must never go below zero, a ward that must not exceed its beds, a model with `fit` and `predict`. scikit-learn's models, pandas' DataFrame and every NumPy array are objects of classes.

?check | Two Ward objects are made from a class whose body says `patients = []` (not in `__init__`). What happens when one ward adds a patient? | Only that ward's list changes | Both wards see the patient | Python raises an error | The patient is added twice | 1 | A list in the class body is a single class attribute shared by every object. Create it in __init__ with self.patients = [] to give each ward its own.

@@ methods
**self is the object the method was called on.** `a1.admit("P7")` is really `Ward.admit(a1, "P7")`: Python passes the object in front of the dot as the first argument, which by convention is called `self`. That is how one method works on whichever object called it.

```python
class Ward:
    def __init__(self, code, beds):
        self.code, self.beds, self.patients = code, beds, []
    def free(self):
        return self.beds - len(self.patients)
    def admit(self, pid):
        if self.free() == 0:
            raise ValueError(f"ward {self.code} is full")
        self.patients.append(pid)
    def discharge(self, pid):
        self.patients.remove(pid)

w = Ward("B2", 2)
w.admit("P1"); w.admit("P2")
print(w.free(), Ward.free(w))          # the same call, written two ways
try:
    w.admit("P3")
except ValueError as e:
    print("ValueError:", e)
w.discharge("P1")
print(w.patients, w.free())
```

```anim A method call passes the object as self
F("Two wards, each with its own patients.", T("a1 = Ward('A1', 3); b2 = Ward('B2', 2)"), P("a1", [["beds", 3], ["patients", "[]"]]), P("b2", [["beds", 2], ["patients", "[]"]]))
F("`b2.admit('P7')` calls admit with self = b2. Inside, self.patients means b2's list.", T("b2.admit('P7')   # self is b2"), P("a1", [["beds", 3], ["patients", "[]"]]), P("b2", [["beds", 2], ["patients", "['P7']"]], hl=[(1, 1)]))
F("`a1.free()` calls free with self = a1, so it uses a1's beds and patients: 3 − 0 = 3.", T("a1.free()   # self is a1 → 3"), P("a1", [["beds", 3], ["patients", "[]"]], hl=np.ones((2, 2), bool)), O("free →"), P("", [3], mark=True))
```

---
**Methods protect the object's rules.** Because every change goes through methods, the rules are checked in **one** place. Python does not forbid changing attributes directly, but a leading underscore (`self._balance`) tells other programmers "internal: use the methods". A `@property` lets a method be read like an attribute, which is ideal for values computed from others:

```python
class Account:
    def __init__(self, owner):
        self.owner = owner
        self._balance = 0            # internal: change it through the methods
    def deposit(self, amount):
        if amount <= 0:
            raise ValueError("deposit must be positive")
        self._balance += amount
    def withdraw(self, amount):
        if amount > self._balance:
            raise ValueError("not enough money")
        self._balance -= amount
    @property
    def balance(self):
        return self._balance

acc = Account("Asha")
acc.deposit(5000); acc.withdraw(1200)
print(acc.balance)                    # read like an attribute, no brackets
for bad in [-50, 99999]:
    try:
        acc.withdraw(bad) if bad > 0 else acc.deposit(bad)
    except ValueError as e:
        print("rejected:", e)
```

Methods that change the object often **return nothing** (like `list.append`), while methods that compute something **return** it (like `free`). Keeping that split makes code predictable.

?check | In `b2.admit("P7")`, what is `self` inside `admit`? | The class Ward itself | The object b2 | The text "P7" | A new, empty Ward | 1 | The object before the dot is passed as the first argument, self.

@@ dunder
**Special methods connect your class to Python's syntax.** Python calls methods with double underscores ("dunder" methods) when you use built-in operations on your objects:

| You write | Python calls | Typical use |
|---|---|---|
| `Patient(...)` | `__init__` | set up attributes |
| `print(p)`, `str(p)` | `__str__` | friendly text for users |
| `p` in the console, in lists | `__repr__` | precise text for programmers |
| `a == b` | `__eq__` | equal by value |
| `a < b`, `sorted(items)` | `__lt__` | ordering |
| `len(w)` | `__len__` | size |
| `x in w` | `__contains__` | membership |
| `w[i]` | `__getitem__` | indexing |
| `for x in w` | `__iter__` | looping |

```python
class Ward:
    def __init__(self, code, patients=None):
        self.code = code
        self.patients = list(patients or [])
    def __repr__(self):
        return f"Ward({self.code!r}, {self.patients!r})"
    def __str__(self):
        return f"Ward {self.code}: {len(self)} patients"
    def __len__(self):
        return len(self.patients)
    def __contains__(self, pid):
        return pid in self.patients
    def __iter__(self):
        return iter(self.patients)
    def __lt__(self, other):
        return len(self) < len(other)

a, b = Ward("A1", ["P1", "P2", "P3"]), Ward("B2", ["P4"])
print(a); print([a, b])
print(len(a), "P2" in a, sorted([a, b]))
for pid in b:
    print("in B2:", pid)
```

---
**Equality by value.** Without `__eq__`, two objects are equal only if they are the **same** object, even when every attribute matches. Define `__eq__` to compare the values that matter:

```python
class Reading:
    def __init__(self, pid, hr):
        self.pid, self.hr = pid, hr
    def __eq__(self, other):
        return isinstance(other, Reading) and (self.pid, self.hr) == (other.pid, other.hr)
    def __repr__(self):
        return f"Reading({self.pid!r}, {self.hr})"
print(Reading("P1", 72) == Reading("P1", 72), Reading("P1", 72) == Reading("P1", 80))
```

For classes that are mainly data, the `dataclasses` module writes `__init__`, `__repr__` and `__eq__` for you from a list of fields:

```python
from dataclasses import dataclass, field
@dataclass(order=True)
class Visit:
    date: str
    pid: str
    cost: float = 0.0
    notes: list = field(default_factory=list)   # a new list for each visit
v1 = Visit("2026-03-02", "P1", 4500)
v2 = Visit("2026-03-01", "P2")
print(v1, v1 == Visit("2026-03-02", "P1", 4500))
print(sorted([v1, v2])[0].pid)                  # ordered by date first
```

```anim What print uses: __repr__ versus __str__
F("A Ward object with no special methods prints as its class and a memory address: not useful.", T("print(w)"), P("output", ["<__main__.Ward object at 0x7f3a...>"], hl=True))
F("With `__repr__`, Python shows a precise description, ideally code that would rebuild the object.", T("def __repr__(self): return f'Ward({self.code!r})'"), P("output", ["Ward('A1')"], mark=True))
F("With `__str__` as well, `print(w)` uses the friendly version, while lists and the console still use __repr__.", T("print(w)   vs   print([w])"), P("print(w)", ["Ward A1: 3 patients"], mark=True), P("print([w])", ["[Ward('A1')]"]))
```

?check | Two objects of a class without `__eq__` have identical attributes. What is `a == b`? | True, because the values match | False | It raises a TypeError | None | 1 | Without __eq__, == checks whether they are the very same object. Define __eq__ (or use a dataclass) to compare values.

@@ inherit
**Inheritance shares code between related classes.** A subclass gets every method of its parent, and can **add** new ones or **override** existing ones. `super()` calls the parent's version, so the subclass extends it instead of copying it:

```python
class Staff:
    def __init__(self, name, salary):
        self.name, self.salary = name, salary
    def monthly(self):
        return round(self.salary / 12)
    def describe(self):
        return f"{self.name}, {self.monthly():,} a month"

class Doctor(Staff):
    def __init__(self, name, salary, specialty):
        super().__init__(name, salary)          # the parent sets name and salary
        self.specialty = specialty
    def describe(self):                          # override, reusing the parent's text
        return super().describe() + f" ({self.specialty})"

class Nurse(Staff):
    def monthly(self):                           # night allowance
        return super().monthly() + 15_000

team = [Staff("Ali", 600_000), Doctor("Sara", 2_400_000, "cardiology"), Nurse("Hina", 900_000)]
for person in team:
    print(person.describe())                    # each class's own version is used
print(isinstance(team[1], Staff), issubclass(Nurse, Staff))
```

The loop calls `describe()` on three different kinds of object, and each uses its own version. This is **polymorphism**: code that works with the parent class works with every subclass.

```anim Which version of a method runs
F("Staff defines monthly() and describe(). Doctor overrides describe(); Nurse overrides monthly().", T("class Doctor(Staff)   class Nurse(Staff)"), P("method", [["", "monthly", "describe"], ["Staff", "own", "own"], ["Doctor", "from Staff", "own"], ["Nurse", "own", "from Staff"]]))
F("For a Doctor, describe() is found in Doctor itself, so Doctor's version runs (it calls Staff's through super()).", T("sara.describe()"), P("method", [["", "monthly", "describe"], ["Staff", "own", "own"], ["Doctor", "from Staff", "own"], ["Nurse", "own", "from Staff"]], hl=[(2, 2)]))
F("For a Nurse, monthly() is found in Nurse, but describe() is not, so Python looks in the parent and uses Staff's describe().", T("hina.describe()"), P("method", [["", "monthly", "describe"], ["Staff", "own", "own"], ["Doctor", "from Staff", "own"], ["Nurse", "own", "from Staff"]], hl=[(3, 2), (1, 2)], mark=[(3, 1)]))
```

---
**Composition is often better.** Inheritance means "is a kind of": a Doctor **is** a Staff member. When the relationship is "has a" (a Hospital **has** wards, a Ward **has** patients), store objects as attributes instead. Deep inheritance trees are hard to change; most good designs use a little inheritance and a lot of composition.

```python
class Hospital:
    def __init__(self, name):
        self.name = name
        self.wards = {}                       # has wards: composition
    def add_ward(self, code, beds):
        self.wards[code] = {"beds": beds, "patients": []}
    def free_beds(self):
        return sum(w["beds"] - len(w["patients"]) for w in self.wards.values())
h = Hospital("North")
h.add_ward("A1", 20); h.add_ward("B2", 12)
h.wards["A1"]["patients"] += ["P1", "P2"]
print(h.free_beds())
```

A useful kind of inheritance is the **abstract base**: a parent that defines which methods every subclass must have, without implementing them. scikit-learn works this way: every model has `fit` and `predict`, so any model can be swapped into the same code.

?check | A Ward holds a list of Patient objects. What relationship is that? | Inheritance: Ward is a kind of Patient | Composition: a Ward has Patients | Polymorphism: Ward overrides Patient | None, because classes cannot hold objects | 1 | "Has a" relationships are modelled by storing objects as attributes (composition), not by inheritance.

@@ mistakes
- **Forgetting `self`.** Every method's first parameter is `self`, and attributes are `self.name`, not `name`.
- **A list in the class body.** It is shared by every object; create it in `__init__`.
- **Calling `ClassName.method()` without an object.** Call it on an instance.
- **No `__repr__`.** Objects print as unhelpful addresses; add one, or use a dataclass.
- **`==` without `__eq__`.** It compares identity, not values.
- **Inheritance for "has a".** Use composition.

@@ summary
| class vs object | the class is the blueprint; each object has its own attributes; `vars(obj)` |
| class attributes | shared by all objects; per-object lists go in `__init__` |
| methods | `obj.method()` passes obj as `self`; rules in one place; `_internal`; `@property` |
| special methods | `__repr__`, `__str__`, `__eq__`, `__lt__`, `__len__`, `__contains__`, `__iter__` |
| dataclasses | `@dataclass` writes `__init__`, `__repr__`, `__eq__`; `field(default_factory=list)` |
| inheritance | `super().__init__(...)`, overriding, polymorphism; composition for "has a" |
