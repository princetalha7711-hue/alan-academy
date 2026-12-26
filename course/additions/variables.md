@@ assign
**What `=` really does.** In maths, `=` says two things are equal. In Python, `=` is an **instruction**: work out the value on the right, then attach the name on the left to it. That is why `x = x + 1` makes sense in Python (it is nonsense in maths): take the current value of x, add 1, and attach the name x to the result.

A useful picture: values live in the computer's memory, and a variable is a **label** tied to one of them. Assigning moves the label; it does not change the old value.

```anim A variable is a label attached to a value
F("`beds = 12` creates the value 12 and ties the label `beds` to it.", T("beds = 12"), P("name", ["beds"], hl=True), O("→"), P("value", [12], mark=True))
F("`free = beds` does not copy anything: it ties a second label to the same value.", T("free = beds"), P("names", ["beds", "free"], hl=True), O("→"), P("value", [12], mark=True))
F("`beds = beds - 3` works out 12 − 3 = 9 and moves the `beds` label to the new value. `free` still points at 12.", T("beds = beds - 3"), P("beds", ["beds"], hl=True), O("→"), P("value", [9], mark=True), P("free", ["free"]), O("→"), P("value", [12]))
F("Printing shows each label's current value: beds is 9, free is still 12.", T("print(beds, free)   # 9 12"), P("output", [9, 12], mark=np.ones(2, bool)))
```

```python
beds = 12
free = beds
beds = beds - 3
print(beds, free)
```

---
**Several names at once.** Python can assign several names in one line, which is handy for related values and for **swapping**:

```python
ward, beds, nurses = "B2", 12, 3       # one value for each name, in order
print(ward, beds, nurses)
low = high = 0                          # two names for the same starting value
print(low, high)
a, b = 5, 9
a, b = b, a                             # swap without a temporary variable
print(a, b)
```

The number of names and values must match: `x, y = 1, 2, 3` raises `ValueError: too many values to unpack`. Lesson 5 explains unpacking in detail.

**Naming rules and habits.** A name may contain letters, digits and `_`, must not start with a digit, and must not be a Python keyword (`if`, `for`, `class`, `True`...). Names are case-sensitive: `Age` and `age` are different variables.

| Good | Allowed but poor | Not allowed |
|---|---|---|
| `patient_age` | `a`, `x2` (meaningless) | `2nd_dose` (starts with a digit) |
| `total_cost` | `TotalCost` (style for classes) | `total-cost` (a minus sign) |
| `is_discharged` | `l`, `O` (look like 1 and 0) | `class` (a keyword) |
| `MAX_BEDS` (a constant) | `list`, `sum` (hide built-in functions) | `my name` (a space) |

Python's style guide (PEP 8) uses **snake_case** for variables: lower case words joined by underscores. Names in ALL_CAPS signal a **constant**, a value that should not change while the program runs, such as a tax rate.

```python
MAX_BEDS = 40
TAX_RATE = 0.17
occupied = 31
print("free:", MAX_BEDS - occupied)
sum = 10              # allowed, but now the built-in sum() is hidden
try:
    print(sum([1, 2, 3]))
except TypeError as e:
    print("TypeError:", e)
del sum               # remove our name, and the built-in comes back
print(sum([1, 2, 3]))
```

?check | Which is a valid and well-chosen variable name? | `2nd_dose` | `second_dose` | `second-dose` | `Second Dose` | 1 | Names cannot start with a digit or contain spaces or minus signs; snake_case like second_dose is the Python style.

@@ types
**Checking a type.** `type(x)` tells you what kind of value a name refers to, and `isinstance(x, int)` asks whether it is of a given type. You will use these most when data arrives from a file or a form and you are not sure what you got.

```python
age, temp, name, discharged = 34, 37.2, "Asha", False
for value in [age, temp, name, discharged, None]:
    print(repr(value), type(value).__name__)
print(isinstance(age, int), isinstance(temp, (int, float)))
```

| Type | Holds | Examples | Typical use |
|---|---|---|---|
| `int` | whole numbers, any size | `0`, `-3`, `1_000_000` | counts, ids, years |
| `float` | decimals (approximate) | `37.2`, `1.5e6`, `float("nan")` | measurements, money in models |
| `str` | text | `"B2"`, `''` (empty) | names, codes, notes |
| `bool` | `True` or `False` | `age > 65` | yes/no facts, filters |
| `NoneType` | only `None` | `None` | "no value yet", "not known" |

---
**None means "nothing here".** `None` is Python's value for "no value": a result that has not been computed, a field that was not filled in, a function that returns nothing. It is not 0 and not an empty string: a patient with no recorded weight is different from a patient who weighs 0.

```python
discharge_date = None          # still in hospital
print(discharge_date is None)  # the right way to test for None
weight = None
try:
    print(weight * 2)
except TypeError as e:
    print("TypeError:", e)
```

Test for None with `is None` (not `== None`): `is` asks whether two names point at the very same object, and there is only one `None`.

**Booleans are numbers in disguise.** `True` and `False` behave as 1 and 0 in arithmetic. That is why adding up a list of True/False values counts the Trues, a trick you will use constantly with NumPy and pandas:

```python
print(True + True, True * 10, False + 5)
fever = [True, False, True, True, False]
print(sum(fever), "patients with fever")
print(sum(fever) / len(fever), "share with fever")
```

```anim Python decides the type from the value
F("Python looks at the value on the right to decide the type. A whole number gives an int.", T("visits = 3"), P("visits", [3], hl=True), O("type"), P("", ["int"], mark=True))
F("A decimal point makes it a float, even for 3.0.", T("visits = 3.0"), P("visits", [3.0], hl=True), O("type"), P("", ["float"], mark=True))
F("Quotes make it text, even if the text looks like a number.", T("visits = '3'"), P("visits", ["'3'"], hl=True), O("type"), P("", ["str"], mark=True))
F("The same name can point to a value of any type over time. Python checks types only when an operation needs them.", T("visits = None"), P("visits", ["None"], hl=True), O("type"), P("", ["NoneType"], mark=True))
```

Python is **dynamically typed**: a name has no fixed type; the *value* has the type. The same name can hold an int now and a string later. That is flexible, but it means type mistakes appear only when the line runs, so check `type()` when data behaves strangely.

?check | What is `True + True + False`? | True | 2 | an error: you cannot add booleans | "TrueTrueFalse" | 1 | True counts as 1 and False as 0 in arithmetic, so the sum is 2.

@@ convert
**Data usually arrives as text.** Everything read from a file, typed into a form or received from a web page starts as a string, even when it looks like a number. Before you can calculate, you convert:

```python
weight_text = "82.5"
height_text = "1.80"
weight = float(weight_text)
height = float(height_text)
print(round(weight / height ** 2, 1))
visits = int("4")
print(visits + 1)
```

The conversion functions are strict about what they accept:

| Call | Gives | Why |
|---|---|---|
| `int("42")` | `42` | whole-number text |
| `int(" 42 ")` | `42` | surrounding spaces are allowed |
| `int("42.0")` | ValueError | `int` will not read a decimal point from text |
| `int(float("42.7"))` | `42` | read as a float first, then cut off the decimals |
| `float("3,5")` | ValueError | a comma is not a decimal point |
| `int("forty")` | ValueError | not a number at all |
| `str(42)` | `"42"` | any value can become text |

```python
for text in ["42", " 42 ", "42.0", "3,5", "forty"]:
    try:
        print(repr(text), "->", int(text))
    except ValueError as e:
        print(repr(text), "-> ValueError:", e)
```

---
**Rounding versus cutting off.** `int()` on a float simply drops the decimal part, towards zero: `int(7.9)` is 7 and `int(-7.9)` is −7. If you mean "nearest whole number", use `round()`; if you mean "always down" or "always up", use `math.floor` or `math.ceil`.

```anim int cuts off, round rounds, floor and ceil choose a direction
F("Four ways to turn 7.6 into a whole number.", T("x = 7.6"), P("x", [7.6]))
F("`int(7.6)` drops the decimal part: 7.", T("int(x)"), P("int", [7], hl=True))
F("`round(7.6)` goes to the nearest whole number: 8.", T("round(x)"), P("int", [7]), P("round", [8], hl=True))
F("`math.floor(7.6)` always goes down (7) and `math.ceil(7.6)` always up (8). For −7.6, int gives −7 but floor gives −8.", T("math.floor(x), math.ceil(x)"), P("int", [7]), P("round", [8]), P("floor", [7], mark=True), P("ceil", [8], mark=True))
```

```python
import math
for x in [7.6, 7.4, -7.6]:
    print(x, int(x), round(x), math.floor(x), math.ceil(x))
```

**Converting to bool.** `bool(x)` is False for "empty" values (`0`, `0.0`, `""`, `None`, an empty list) and True for everything else. Careful: `bool("False")` is **True**, because it is a non-empty string. To read yes/no text, compare it instead: `text.lower() == "yes"`.

```python
print(bool(0), bool(3), bool(""), bool("no"), bool(None))
answer = "False"
print(bool(answer), answer == "True")
```

?check | A form sends the text "42.0". Which gives the whole number 42? | `int("42.0")` | `int(float("42.0"))` | `round("42.0")` | `str(42.0)` | 1 | int will not read a decimal point from text, so read it as a float first, then convert to int.

@@ update
**Counters and totals.** Two patterns appear in almost every program: a **counter** that goes up by one each time something happens, and a **running total** that adds each new amount. Both start at 0 and are updated with `+=`:

```python
patients_seen = 0
takings = 0
patients_seen += 1; takings += 1500     # first patient
patients_seen += 1; takings += 2200     # second patient
patients_seen += 1; takings += 900      # third patient
print(patients_seen, "patients,", takings, "rupees, average", takings / patients_seen)
```

In lesson 8 these updates go inside a loop, which is where they really pay off.

```anim A running total, step by step
F("Start the total at 0 before anything is added.", T("total = 0"), P("total", [0], hl=True))
F("The first bill: total += 1500 works out 0 + 1500 and stores 1500.", T("total += 1500"), P("total", [1500], hl=True))
F("The second bill: 1500 + 2200 = 3700.", T("total += 2200"), P("total", [3700], hl=True))
F("The third: 3700 + 900 = 4600. `+=` always means: take the current value, combine it, store the result.", T("total += 900"), P("total", [4600], mark=True))
```

---
**Numbers and strings never change; names do.** When you write `x += 1`, the old number is not modified: a **new** number is made and the name moves to it. The same is true of strings. That is why `name.upper()` on its own line seems to do nothing: it builds a new, upper-case string and throws it away unless you assign it.

```python
name = "asha"
name.upper()             # makes "ASHA" and throws it away
print(name)
name = name.upper()      # keep the new string
print(name)
greeting = "Hello"
greeting += ", " + name  # += works for joining text too
print(greeting)
```

Values that cannot change are called **immutable**: int, float, str, bool, None and tuples. Lists and dictionaries are **mutable**: they can change in place, which brings new surprises covered in lessons 4 and 6.

**Swapping, rotating and scaling.** The augmented operators work with every arithmetic operator:

```python
dose = 100
dose *= 1.5      # 150.0
dose -= 25       # 125.0
dose //= 10      # 12.0
dose **= 2       # 144.0
print(dose)
stock = 47
stock %= 12      # what is left after filling boxes of 12
print(stock)
```

?check | `name = "ali"`, then `name.title()` on its own line, then `print(name)`. What is printed? | Ali | ali | ALI | an error | 1 | Strings never change. title() returns a new string, which is lost because it was not assigned back to name.

@@ mistakes
- **`=` versus `==`.** `=` assigns; `==` compares (lesson 7).
- **Hiding built-ins.** Naming a variable `sum`, `list`, `max` or `str` breaks those functions.
- **`bool("False")` is True.** Compare yes/no text instead of converting it.
- **`int("42.0")` fails.** Go through `float` first.
- **`== None`.** Write `is None`.
- **Calling a method without keeping its result.** `s.upper()` alone changes nothing; write `s = s.upper()`.

@@ summary
| labels | `=` ties a name to a value; `a, b = b, a` swaps; names in snake_case, constants in CAPS |
| checking | `type(x)`, `isinstance(x, int)`, `x is None` |
| strict conversion | `int("4.0")` fails, `int(float("4.0"))` works; `bool("False")` is True |
| immutable values | numbers and strings never change; methods return new values |
