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
drill | inherit

=== mistakes | Mistakes to watch for
- **Forgetting `self`.** Every method needs `self` first, and attributes are always `self.name`, never just `name`.
- **Calling the class without brackets.** `p = Patient` is the class; `p = Patient("Ayesha", 34)` makes an object.
- **A list default shared by all objects.** Create lists inside `__init__`: `self.history = []`.
- **Comparing objects with `==` without `__eq__`.** By default it checks whether they are the same object.
- **Deep inheritance trees.** Prefer an attribute when one thing just has another.
- **A class for everything.** A function or a dictionary is often enough; use a class when data and behaviour belong together.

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
