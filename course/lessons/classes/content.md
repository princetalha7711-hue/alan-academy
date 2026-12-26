=== why | Why classes exist
You can already store a patient as a dictionary and write functions that work on it. As a program grows, the data and the functions that belong to it drift apart: which functions expect which dictionaries? A **class** keeps them together. It describes a kind of thing, its data and what it can do, and you make as many **objects** of that kind as you need.

```python
class Patient:
    def __init__(self, name, age):
        self.name = name
        self.age = age

    def is_senior(self):
        return self.age >= 65

p = Patient("Bilal", 71)
q = Patient("Ayesha", 34)
print(p.name, p.is_senior())
print(q.name, q.is_senior())
```

You have used objects all along: every string, list and dictionary is an object of a class, which is why you write `name.upper()` and `items.append(x)`.

?check | In the example, what is `p`? | The Patient class | A Patient object | A function | A dictionary | 1 | Patient("Bilal", 71) calls the class and gives back a new object made from it.

=== classdef | Classes, objects and attributes
`class Name:` starts a class; class names use CapitalisedWords. The special method `__init__` runs when you make an object and sets its starting data. Inside the class, `self` is the object being made or used:

```python
class Medicine:
    def __init__(self, name, boxes, price):
        self.name = name
        self.boxes = boxes
        self.price = price

m = Medicine("insulin", 12, 2450)
print(m.name, m.boxes)
m.boxes -= 2
print(m.boxes)
print(m.boxes * m.price)
```

!def Class and object | A **class** is a description of a kind of thing. An **object** (or instance) is one thing made from it. **Attributes** such as `m.boxes` are the object's own data, read and changed with a dot.

---
Each object has its own attributes, so changing one does not change another. Parameters can have defaults, just as in functions:

```python
class Bed:
    def __init__(self, ward, number, free=True):
        self.ward = ward
        self.number = number
        self.free = free

a = Bed("B2", 4)
b = Bed("B2", 5, free=False)
a.free = False
print(a.free, b.free)
beds = [Bed("A1", n) for n in range(1, 4)]
print(len(beds), beds[2].number)
```

?check | `class Box:` with `def __init__(self, n): self.n = n`. After `a = Box(3)` and `b = Box(5)`, what is `a.n`? | 5 | 3 | 8 | None | 1 | Each object keeps its own attributes: a was made with 3.

---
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

---
drill | classdef

=== methods | Methods
A **method** is a function defined inside a class. Its first parameter is always `self`, and Python fills it in: `m.sell(2)` runs `sell` with `self` set to `m`.

```python
class Medicine:
    def __init__(self, name, boxes):
        self.name = name
        self.boxes = boxes

    def sell(self, n):
        if n > self.boxes:
            raise ValueError(f"only {self.boxes} boxes of {self.name}")
        self.boxes -= n

    def low(self, limit=5):
        return self.boxes < limit

m = Medicine("warfarin", 6)
m.sell(2)
print(m.boxes, m.low())
```

!def Method | A function that belongs to a class and works on one object through `self`. Methods let an object protect its own rules: here, nobody can sell more boxes than there are.

---
Methods can return values, change attributes, or both, and can call each other through `self`:

```python
class Account:
    def __init__(self, owner, balance=0):
        self.owner = owner
        self.balance = balance
        self.history = []

    def deposit(self, amount):
        self.balance += amount
        self.history.append(("in", amount))

    def withdraw(self, amount):
        if amount > self.balance:
            return False
        self.balance -= amount
        self.history.append(("out", amount))
        return True

acc = Account("Ayesha", 5000)
acc.deposit(1500)
print(acc.withdraw(10000), acc.withdraw(2000))
print(acc.balance, acc.history)
```

Note that `self.history = []` is inside `__init__`, so every account gets its **own** list.

?check | Inside a method, what is `self`? | The class the method belongs to | The object it was called on | The first argument that you pass | A keyword you can always leave out | 1 | m.sell(2) sets self to m; you pass only the 2.

---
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

---
drill | methods

=== dunder | Printing and comparing objects
Printing an object shows something like `<__main__.Patient object at 0x7f…>`, which is useless. Add `__repr__` to say how it should look, and `__eq__` to say when two objects count as equal:

```python
class Patient:
    def __init__(self, pid, name):
        self.pid = pid
        self.name = name

    def __repr__(self):
        return f"Patient({self.pid!r}, {self.name!r})"

    def __eq__(self, other):
        return isinstance(other, Patient) and self.pid == other.pid

a = Patient("P01", "Ayesha")
b = Patient("P01", "Ayesha Khan")
print(a)
print(a == b, a is b)
print([a, Patient("P02", "Bilal")])
```

!def Special methods | Methods with double underscores, such as `__init__`, `__repr__`, `__eq__`, `__len__` and `__lt__`. Python calls them for you: `print(x)` uses `__repr__` (or `__str__`), `x == y` uses `__eq__`, `len(x)` uses `__len__`.

---
The `dataclasses` module writes `__init__`, `__repr__` and `__eq__` for you, which is ideal for classes that mainly hold data:

```python
from dataclasses import dataclass

@dataclass
class Reading:
    patient: str
    hr: int
    temp: float = 37.0

r = Reading("P01", 88)
print(r)
print(r == Reading("P01", 88))
readings = [Reading("P02", 130, 38.4), r]
print(max(readings, key=lambda x: x.hr))
```

?check | Which method does Python use for `print(obj)` when you have defined only `__repr__`? | __init__ | __repr__ | __eq__ | __print__ | 1 | print uses __str__ if there is one and otherwise falls back to __repr__.

---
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

---
drill | dunder

=== inherit | Inheritance
A class can be built on another. The new **subclass** gets every attribute and method of its **parent**, and can add or change some. Use it when one thing truly is a kind of another:

```python
class Staff:
    def __init__(self, name, rate):
        self.name = name
        self.rate = rate          # pay per hour

    def pay(self, hours):
        return hours * self.rate

class Doctor(Staff):
    def __init__(self, name, rate, on_call_fee):
        super().__init__(name, rate)
        self.on_call_fee = on_call_fee

    def pay(self, hours):
        return super().pay(hours) + self.on_call_fee

team = [Staff("Dana", 900), Doctor("Chen", 2500, 5000)]
for s in team:
    print(s.name, s.pay(10))
```

!def Inheritance | `class Doctor(Staff):` makes Doctor a subclass of Staff. A method defined in the subclass **overrides** the parent's; `super()` calls the parent's version.

---
The loop calls `pay` on each object without asking which class it is; each object runs its own version. That is called **polymorphism**, and it lets you add new kinds of staff without touching the loop.

`isinstance(x, Staff)` is True for a Staff and for every subclass of it. Keep inheritance shallow: one or two levels. When one thing simply **has** another (a ward has beds), store it as an attribute instead.

```python
class Staff:
    def __init__(self, name, rate):
        self.name, self.rate = name, rate
    def pay(self, hours):
        return hours * self.rate

class Doctor(Staff):
    def __init__(self, name, rate, on_call_fee):
        super().__init__(name, rate)
        self.on_call_fee = on_call_fee
    def pay(self, hours):
        return super().pay(hours) + self.on_call_fee

team = [Staff("Dana", 900), Doctor("Chen", 2500, 5000)]
print([isinstance(s, Staff) for s in team])
print([isinstance(s, Doctor) for s in team])
print(sum(s.pay(8) for s in team))
```

?check | `class B(A)` overrides `hello`. For `b = B()`, which `hello` runs with `b.hello()`? | A's | B's | Both | Neither | 1 | The subclass's own method is used; it can still call the parent's with super().

---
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

---
drill | inherit

=== mistakes | Mistakes to watch for
- **Forgetting `self`.** Every method needs `self` first, and attributes are always `self.name`, never just `name`.
- **Calling the class without brackets.** `p = Patient` is the class; `p = Patient("Ayesha", 34)` makes an object.
- **A list default shared by all objects.** Create lists inside `__init__`: `self.history = []`.
- **Comparing objects with `==` without `__eq__`.** By default it checks whether they are the same object.
- **Deep inheritance trees.** Prefer an attribute when one thing just has another.
- **A class for everything.** A function or a dictionary is often enough; use a class when data and behaviour belong together.
- **Forgetting `self`.** Every method's first parameter is `self`, and attributes are `self.name`, not `name`.
- **A list in the class body.** It is shared by every object; create it in `__init__`.
- **Calling `ClassName.method()` without an object.** Call it on an instance.
- **No `__repr__`.** Objects print as unhelpful addresses; add one, or use a dataclass.
- **`==` without `__eq__`.** It compares identity, not values.
- **Inheritance for "has a".** Use composition.

=== summary | Summary
| Task | Code |
|---|---|
| define | `class Patient:` |
| set up | `def __init__(self, name): self.name = name` |
| make objects | `p = Patient("Ayesha")` |
| attributes | `p.name`, `p.age += 1` |
| method | `def is_senior(self): return self.age >= 65` |
| print nicely | `def __repr__(self): return f"Patient({self.name!r})"` |
| equal | `def __eq__(self, other): ...` |
| data class | `@dataclass` with typed fields |
| subclass | `class Doctor(Staff):`, `super().__init__(...)` |

**Interview questions.** *What is `self`?* The object a method was called on, passed in automatically. *What is the difference between a class attribute and an instance attribute?* A class attribute is shared by all objects; an instance attribute set on `self` belongs to one object. *When would you use inheritance instead of composition?* When the new thing is truly a kind of the old one; otherwise store the other object as an attribute.
| class vs object | the class is the blueprint; each object has its own attributes; `vars(obj)` |
| class attributes | shared by all objects; per-object lists go in `__init__` |
| methods | `obj.method()` passes obj as `self`; rules in one place; `_internal`; `@property` |
| special methods | `__repr__`, `__str__`, `__eq__`, `__lt__`, `__len__`, `__contains__`, `__iter__` |
| dataclasses | `@dataclass` writes `__init__`, `__repr__`, `__eq__`; `field(default_factory=list)` |
| inheritance | `super().__init__(...)`, overriding, polymorphism; composition for "has a" |

=== exam | Classes exam
You have studied every part of classes. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the ward manager
Put everything together. Write two classes for a hospital ward.

1. `Patient(pid, name, age)`: store the three values. `__repr__` returns `"Patient('P01', 'Ayesha')"` (the ID and name), and two patients are equal when their `pid` is the same.
2. `Ward(name, beds)`: a ward with a number of beds. It starts with no patients.
3. `Ward.admit(patient)`: add the patient and return `True`; return `False` if the ward is full **or** that patient is already in it.
4. `Ward.discharge(pid)`: remove the patient with that ID and return them, or return `None` if they are not there.
5. `Ward.free_beds()`: return how many beds are free.
6. `Ward.oldest()`: return the oldest patient, or `None` if the ward is empty.
7. `len(ward)` gives the number of patients (define `__len__`).

project | ward
<!-- deepened -->
