@@ define
**What happens when you call a function.** Defining a function with `def` only **stores** it: nothing inside runs yet. Calling it makes Python jump into the function, give each parameter the value passed in, run the body, and jump back to the line that called it with the result. Every call starts fresh: names made inside are created again and thrown away at the end.

```anim A call jumps into the function and back
code = ["def bmi(w, h):", "    return round(w / h ** 2, 1)", "", "a = bmi(70, 1.75)", "print(a)"]
F("Python reads the def and stores the function. Its body does not run yet.", T("\n".join(code)), P("line", code, hl=[(0, 0)], ghost=[(0, 1)]))
F("Line 4 calls bmi(70, 1.75). Python jumps into the function with w = 70 and h = 1.75.", T("w = 70, h = 1.75"), P("line", code, hl=[(0, 3)]), P("inside bmi", ["w = 70", "h = 1.75"], mark=np.ones(2, bool)))
F("The body runs: 70 / 1.75 ** 2 = 22.857..., rounded to 22.9. return sends that value back.", T("return 22.9"), P("line", code, hl=[(0, 1)]), P("inside bmi", ["w = 70", "h = 1.75", "result 22.9"], hl=[(0, 2)]))
F("Back at line 4, the call is replaced by its result: a = 22.9. w and h no longer exist.", T("a = 22.9"), P("line", code, hl=[(0, 3), (0, 4)]), P("a", [22.9], mark=True))
```

```python
def bmi(weight, height):
    print("  inside bmi with", weight, height)
    return round(weight / height ** 2, 1)

print("before the call")
a = bmi(70, 1.75)
print("after the call, a =", a)
b = bmi(55, 1.62)                # a second, separate call
print(a, b)
```

---
**Why write functions.** Three reasons, in order of importance:

1. **Name an idea.** `bmi(w, h)` says what is being computed; the formula alone does not.
2. **Write it once.** If the formula is used in five places and has a mistake, a function means one fix, not five. Programmers call this *DRY*: don't repeat yourself.
3. **Test it alone.** A small function can be checked with a few known answers before you build on it.

```python
def celsius_to_f(c):
    """Convert a temperature from °C to °F."""
    return c * 9 / 5 + 32

# quick checks with known answers
assert celsius_to_f(0) == 32
assert celsius_to_f(100) == 212
assert round(celsius_to_f(37), 1) == 98.6
print("all checks passed")
help(celsius_to_f)               # shows the docstring
```

The text in triple quotes right under the `def` is a **docstring**. It explains what the function does, and `help()` and code editors show it. Write one for every function that someone else might call.

**Name functions with verbs** that say what they do or return: `convert_units`, `count_fever`, `is_overdue` (a yes/no function usually starts with `is_` or `has_`).

?check | A program defines `def report(): print("hi")` but never calls `report()`. What is printed? | hi | Nothing | report | an error | 1 | def only stores the function. Its body runs when the function is called, which never happens here.

@@ params
**Positional and keyword arguments.** Arguments can be matched to parameters by **position** (first to first) or by **name** (`rate=0.2`). Names make calls readable and let you skip defaults; positional arguments must come before keyword ones.

```python
def bill(amount, tax=0.17, discount=0):
    return round(amount * (1 + tax) - discount, 2)

print(bill(1000))                      # tax and discount use their defaults
print(bill(1000, 0.05))                # by position: tax = 0.05
print(bill(1000, discount=100))        # skip tax, set discount by name
print(bill(discount=50, amount=500))   # names can come in any order
try:
    compile("bill(amount=1000, 0.05)", "<test>", "exec")    # check the line without running it
except SyntaxError as e:
    print("SyntaxError:", e.msg)
```

Writing `bill(amount=1000, 0.05)` directly in a file would stop the whole program before it ran, because a positional argument after a keyword one is not valid Python (the example checks it with `compile` so the rest can run). Keep the rule simple: **positional first, then keyword**.

---
**Any number of arguments.** `*args` collects extra positional arguments into a tuple; `**kwargs` collects extra keyword arguments into a dictionary. You will see them in library code and when one function passes options on to another:

```python
def average(*values):
    return sum(values) / len(values)
print(average(72, 95), average(72, 95, 64, 88))

def label(pid, **details):
    extra = ", ".join(f"{k}={v}" for k, v in details.items())
    return f"{pid} ({extra})"
print(label("P0042", ward="B2", bed=7))
readings = [72, 95, 64]
print(average(*readings))           # * spreads a list into separate arguments
```

---
**The mutable default trap.** A default value is created **once**, when the function is defined, not on each call. With a list or dictionary as the default, every call shares the same object, and changes pile up:

```python
def add_reading(value, readings=[]):      # the trap
    readings.append(value)
    return readings
print(add_reading(72))
print(add_reading(95))          # [72, 95]: the first call's list is back!

def add_reading_safe(value, readings=None):
    if readings is None:
        readings = []           # a new list on each call
    readings.append(value)
    return readings
print(add_reading_safe(72), add_reading_safe(95))
```

```anim A list default is shared between calls
F("`def add(v, items=[])`: the empty list is made once, when Python reads the def.", T("def add(v, items=[]):"), P("default list", ["(empty)"], hl=True))
F("The first call appends 72 to that one shared list.", T("add(72)   # [72]"), P("default list", [72], hl=True))
F("The second call uses the same list, which still holds 72, and appends 95. The caller expected [95].", T("add(95)   # [72, 95]"), P("default list", [72, 95], hl=[(0, 0)], mark=[(0, 1)]))
F("The fix: default to None and make a new list inside the function, so each call starts empty.", T("def add(v, items=None):\n    if items is None: items = []"), P("call 1", [72], mark=True), P("call 2", [95], mark=True))
```

?check | Why use `readings=None` instead of `readings=[]` as a default? | None takes less memory than an empty list | A list default is shared by every call | Lists cannot be used as parameters at all | Python requires None for every default value | 1 | Defaults are created once, so a list default keeps items from earlier calls. Using None and making the list inside gives each call its own.

@@ returns
**print shows, return gives.** `print` puts text on the screen for a person; `return` hands a value back to the code that called the function, which can store it, calculate with it, or pass it on. A function that only prints returns `None`, so its result cannot be used:

```python
def total_print(prices):
    print(sum(prices))         # shows it, returns None

def total_return(prices):
    return sum(prices)         # gives it back

a = total_print([100, 250])
b = total_return([100, 250])
print("a is", a, "| b is", b)
print(total_return([100, 250]) * 1.17)
try:
    print(total_print([100, 250]) * 1.17)
except TypeError as e:
    print("TypeError:", e)
```

The rule: functions that **compute** should **return**; only the top of your program, or functions whose job is to display, should print.

```anim print versus return
F("Two functions that both seem to give the total of [100, 250].", T("total_print(prices)   vs   total_return(prices)"), P("prices", [100, 250]))
F("total_print shows 350 on the screen, but the call itself evaluates to None.", T("a = total_print([100, 250])"), P("screen", ["350"], hl=True), P("a", ["None"]))
F("total_return shows nothing, but the call evaluates to 350, which is stored in b.", T("b = total_return([100, 250])"), P("screen", ["(nothing)"]), P("b", [350], mark=True))
F("Only b can be used in more maths: b * 1.17 works, a * 1.17 is a TypeError.", T("b * 1.17   # 409.5"), P("b * 1.17", [409.5], mark=True), P("a * 1.17", ["TypeError"], hl=True))
```

---
**Returning several values.** `return a, b` returns a **tuple**, which the caller can unpack into separate names. This is the clean way to give back related results together:

```python
def stats(values):
    n = len(values)
    mean = sum(values) / n
    return min(values), max(values), round(mean, 1)

low, high, avg = stats([72, 95, 64, 88])
print(low, high, avg)
result = stats([1, 2, 3])
print(result, type(result).__name__)
```

**Early returns.** `return` ends the function immediately, wherever it is. Returning early for special cases keeps the main logic simple:

```python
def safe_ratio(a, b):
    if b == 0:
        return None          # special case first
    return a / b
print(safe_ratio(10, 4), safe_ratio(1, 0))
```

Every path through a function should return the same **kind** of value (or None on purpose). A function that returns a number on one path and forgets to return on another gives `None` there, which causes confusing errors far away.

?check | `def f(x): print(x * 2)`. What is `f(5) + 1`? | 11 | TypeError | 6 | 10 | 1 | f prints 10 but returns None, and None + 1 raises a TypeError.

@@ scope
**Where Python looks for a name.** When code uses a name, Python searches in order: the **L**ocal names of the current function, then any **E**nclosing function, then the **G**lobal names of the file, then the **B**uilt-in names such as `print` and `len`. This is the **LEGB rule**. The first match wins.

```python
rate = 0.17                       # global
def with_tax(amount):
    total = amount * (1 + rate)   # reads the global rate
    return round(total, 2)
print(with_tax(1000))
try:
    print(total)                  # total was local to the function
except NameError as e:
    print("NameError:", e)
```

```anim Local names exist only during the call
F("Before the call there is one name, rate, at the top level of the file (global).", T("rate = 0.17"), P("global", ["rate = 0.17"]))
F("During with_tax(1000), the function has its own local names: amount and total. It can read rate from outside.", T("with_tax(1000)"), P("global", ["rate = 0.17"], hl=True), P("local (during the call)", ["amount = 1000", "total = 1170.0"], mark=np.ones(2, bool)))
F("When the call returns, its local names disappear. Using total outside the function is a NameError.", T("print(total)   # NameError"), P("global", ["rate = 0.17"]), P("local", ["amount", "total"], ghost=np.ones(2, bool)))
```

---
**Assigning inside a function makes a new local name.** If a function assigns to a name, that name is local for the **whole** function, even if a global has the same name. Reading it before the assignment then fails with `UnboundLocalError`:

```python
count = 0
def visit():
    try:
        count = count + 1      # count is local here, and has no value yet
    except UnboundLocalError as e:
        print("UnboundLocalError:", e)
visit()

def visit_ok(count):
    return count + 1           # pass the value in, return the new one
count = visit_ok(count)
print(count)
```

The keyword `global count` would make the assignment change the global, but programs full of globals are hard to follow and test. Prefer the pattern above: **pass values in, return results out**.

**Lists passed to functions can be changed.** A parameter is a new name for the *same* object. Assigning to the parameter does not affect the caller, but **changing** a list or dictionary through it does:

```python
def add_bed(beds):
    beds.append("new")          # changes the caller's list
def replace(beds):
    beds = ["only this"]        # just moves the local name
ward = ["b1", "b2"]
add_bed(ward); replace(ward)
print(ward)
```

?check | `def f(items): items.append(4)`. After `nums = [1, 2, 3]` and `f(nums)`, what is `nums`? | [1, 2, 3], because functions get a copy | [1, 2, 3, 4] | [4] | an error | 1 | items is a second name for the same list, so append changes the caller's list too.

@@ hofs
**Functions are values.** A function can be stored in a variable, kept in a list or dictionary, passed to another function, and returned from one. Functions that take or return functions are called **higher-order functions**. You have already used one: `sorted(..., key=...)`.

```python
def by_age(p): return p[1]
patients = [("Asha", 34), ("Bilal", 71), ("Chen", 58)]
print(sorted(patients, key=by_age))
print(sorted(patients, key=lambda p: p[1], reverse=True))
print(max(patients, key=lambda p: p[1]))
convert = {"kg_to_lb": lambda x: x * 2.2046, "cm_to_in": lambda x: x / 2.54}
print(round(convert["kg_to_lb"](70), 1), round(convert["cm_to_in"](180), 1))
```

`key=` receives a function and calls it on each item to get the value to sort or compare by. `lambda p: p[1]` is a function with no name that returns its argument's second item.

---
**map and filter** apply a function to every item, or keep the items where it returns True. Comprehensions usually read better, but you will meet both forms:

```python
temps = [36.8, 38.4, 37.1, 39.2]
print(list(map(lambda t: round(t * 9 / 5 + 32, 1), temps)))
print([round(t * 9 / 5 + 32, 1) for t in temps])          # the same
print(list(filter(lambda t: t >= 38, temps)))
print([t for t in temps if t >= 38])                       # the same
names = [" asha ", "BILAL", "chen"]
print(list(map(str.strip, names)))                         # any function works, not just lambdas
```

**Functions that make functions.** A function defined inside another can use the outer function's values even after the outer one has finished. This is called a **closure**, and it is a clean way to make a family of similar functions:

```python
def make_threshold(limit):
    def is_high(value):
        return value > limit       # remembers limit
    return is_high
fever = make_threshold(38)
tachy = make_threshold(100)
print(fever(38.4), fever(37.2), tachy(120))
```

```anim sorted calls the key function on each item
p = [["Asha", 34], ["Bilal", 71], ["Chen", 58]]
F("Patients as (name, age) pairs. We want them sorted by age.", T("sorted(patients, key=lambda p: p[1])"), P("patients", p))
F("sorted calls the key function on every item: the key of each pair is its age.", T("key(p) = p[1]"), P("patients", p, hl=[(0, 1), (1, 1), (2, 1)]), O("keys"), P("key", [[34], [71], [58]]))
F("It sorts the items by those keys, smallest first: 34, 58, 71. The items themselves are not changed.", T("sorted by key"), P("sorted", [["Asha", 34], ["Chen", 58], ["Bilal", 71]], mark=[(0, 1), (1, 1), (2, 1)]))
```

?check | Which call returns the patient with the highest age from `patients`, a list of (name, age) pairs? | `max(patients)` | `max(patients, key=lambda p: p[1])` | `sorted(patients)[0]` | `max(p[1] for p in patients)` | 1 | key tells max to compare the ages. max(patients) compares names first, and the last option returns only the age, not the pair.

@@ mistakes
- **Defining but not calling.** `def` stores the function; write `f()` to run it.
- **Printing instead of returning.** A function that only prints returns None.
- **A mutable default.** Use `None` and create the list inside.
- **Positional after keyword arguments.** Positional first, then keyword.
- **Relying on globals.** Pass values in and return results.
- **Unexpected changes to a list argument.** Copy it first if the caller's list must not change.

@@ summary
| calls | `def` stores; a call runs the body with fresh local names and returns a value |
| docs and tests | a docstring under `def`; `assert f(known) == answer` |
| arguments | positional, keyword, defaults; `*args`, `**kwargs`; `f(*a_list)` |
| defaults | never `[]` or `{}`; use `None` |
| return | return computes, print displays; `return a, b` gives a tuple |
| scope | LEGB; assigning inside makes a local; lists passed in can be changed |
| function values | `key=`, `lambda`, `map`, `filter`, closures |
