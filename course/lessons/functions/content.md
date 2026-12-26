=== why | Why functions exist
By now you can write programs that make decisions and repeat work. As they grow, the same steps appear in many places: working out a BMI, cleaning a name, pricing an order. Copying those lines is risky: when a rule changes, you must find and fix every copy.

A **function** gives a block of code a name. You write it once and **call** it wherever you need it. When the rule changes, you change one place.

```python
def bmi(weight, height):
    return weight / height ** 2

print(round(bmi(70, 1.75), 1))
print(round(bmi(92, 1.80), 1))
```

You have used functions all along: `print`, `len`, `sorted`, `round` are functions someone else wrote. Now you write your own.

?check | What is the main benefit of putting repeated steps in a function? | The code always runs much faster | A change to the rule is made once | Python requires it in every program | It hides errors from the user | 1 | A function gives the steps one name and one home, so fixing or changing them happens in a single place.

=== define | Defining and calling
A function starts with `def`, its name, brackets with its **parameters**, and a colon. The indented block is the **body**. It does nothing until you **call** it with real values, the **arguments**:

```python
def greet(name):
    print("Welcome to the clinic,", name)

greet("Ayesha")
greet("Bilal")
```

!def Parameter and argument | A **parameter** is the name in the definition (`name`). An **argument** is the value you pass when calling (`"Ayesha"`). On each call, the parameter is set to the argument and the body runs.

---
Python reads a file from top to bottom, so a function must be **defined before it is called**. Defining it only stores it; nothing in the body runs yet. Name functions with a verb that says what they do, in lower case with underscores: `clean_name`, `price_order`, `is_adult`.

A **docstring**, the string right under the `def` line, says what the function does. Tools and `help()` show it:

```python
def is_adult(age):
    """Return True if age is 18 or more."""
    return age >= 18

print(is_adult(17), is_adult(30))
print(is_adult.__doc__)
```

?check | When does the body of a function run? | When Python reads the def line | Each time it is called | Only the first time it is called | When the program reaches its end | 1 | def only stores the function. The body runs each time you call it, with that call's arguments.

---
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

---
drill | define

=== params | Parameters, defaults and keywords
A function can take several parameters. Arguments are matched **by position**, or **by name** when you write `name=value`:

```python
def dose(weight, mg_per_kg, times_a_day):
    return weight * mg_per_kg * times_a_day

print(dose(20, 10, 3))
print(dose(times_a_day=2, weight=30, mg_per_kg=5))
```

Naming arguments makes calls easier to read and protects you from mixing up the order.

---
!def Default value | `def f(x, rate=0.17):` gives `rate` a value to use when the caller leaves it out. Parameters with defaults must come after those without.

```python
def price(amount, tax=0.17, discount=0):
    return round(amount * (1 - discount) * (1 + tax), 2)

print(price(1000))
print(price(1000, discount=0.1))
print(price(1000, tax=0))
```

---
Never use a list or dictionary as a default value. The default is made **once**, when the function is defined, and every call shares it:

```python
def add_note(note, notes=[]):     # bug: shared list
    notes.append(note)
    return notes

print(add_note("fever"))
print(add_note("cough"))          # still holds "fever"
```

Use `None` as the default and make a new list inside: `if notes is None: notes = []`.

`*args` collects any number of extra positional arguments into a tuple, and `**kwargs` collects extra named ones into a dictionary. `print` itself works this way.

```python
def total(*amounts):
    return sum(amounts)
print(total(120, 95, 160))
```

?check | `def f(a, b=2): return a * b`. What is `f(5)`? | 5 | 7 | 10 | TypeError | 2 | b is left out, so it uses its default 2: 5 * 2 = 10.

---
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

---
drill | params

=== returns | Return values
`return` sends a value back to the caller and ends the function at once. A function without `return` gives back `None`:

```python
def fee(age):
    if age < 12:
        return 200
    if age >= 65:
        return 200
    return 500

def show(age):
    print("fee is", fee(age))

print(fee(8), fee(40))
result = show(70)
print(result)
```

!def return | `return value` stops the function and makes the call evaluate to `value`. Code after a `return` that runs is never reached. With no `return`, the call gives `None`.

---
`print` shows something on the screen; `return` hands a value to the rest of your program. A function that only prints cannot be used in a calculation. Prefer functions that **return** and leave printing to the caller.

To give back several values, return a tuple and unpack it:

```python
def summary(values):
    return min(values), max(values), sum(values) / len(values)

lo, hi, avg = summary([72, 95, 64, 130, 88])
print(lo, hi, round(avg, 1))
```

?check | `def f(x): print(x * 2)`. What is `y` after `y = f(3)`? | 6 | 3 | None | It is an error | 2 | f prints 6 but has no return, so the call gives back None.

---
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

?check | `def f(x): print(x * 2)`. What is `f(5) + 1`? | 11, which is 5 * 2 + 1 | TypeError | 6, which is 5 + 1 | 10, what f prints | 1 | f prints 10 but returns None, and None + 1 raises a TypeError.

---
drill | returns

=== scope | Scope: where names live
Names created inside a function are **local**: they exist only while that call runs, and they do not clash with names outside:

```python
total = 100

def add_tax(amount):
    total = amount * 1.17     # a new local name, not the outer total
    return round(total, 2)

print(add_tax(50))
print(total)                  # unchanged
```

!def Scope | The part of a program where a name can be used. Names made inside a function are local to it. A function can **read** names from outside, but assigning to a name inside makes a new local one.

---
A function that depends on outside names is harder to test and reuse. Pass what it needs in as parameters and return the result. That way the function is a closed box: same inputs, same output.

```python
rate = 0.17
def with_tax_bad(amount):
    return amount * (1 + rate)       # depends on an outside name

def with_tax(amount, rate=0.17):     # everything it needs comes in
    return amount * (1 + rate)

print(round(with_tax(100), 2), round(with_tax(100, rate=0.05), 2))
```

There is a `global` keyword that lets a function change an outer name, but you rarely need it, and it makes bugs hard to find. Return the new value instead.

Remember that lists and dictionaries passed in are **not** copied. A function that changes them changes the caller's object too, which is why the mini projects ask you to return new values.

?check | `x = 5`, `def f(): x = 10`, then `f()`. What is `x`? | 10 | 5 | None | It is an error | 1 | The x inside f is a new local name. The outer x stays 5.

---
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

---
drill | scope

=== hofs | Functions as values
In Python a function is a value like any other: you can store it in a variable, put it in a list, or pass it to another function. You have done this already with `key=` in `sorted`:

```python
patients = [("Chen", 71), ("Ayesha", 34), ("Bilal", 58)]
def age_of(p):
    return p[1]
print(sorted(patients, key=age_of))
print(max(patients, key=age_of))
```

!def lambda | `lambda x: expression` makes a small function without a name. `lambda p: p[1]` does the same as `age_of` above. Use it for short, one-off functions passed to another function.

---
```python
patients = [("Chen", 71), ("Ayesha", 34), ("Bilal", 58)]
print(sorted(patients, key=lambda p: p[1], reverse=True))
prices = [1200, 450, 7800]
print(list(map(lambda p: p * 2, prices)))
print(list(filter(lambda p: p > 1000, prices)))
```

`map` applies a function to every item and `filter` keeps the items for which it returns True. A list comprehension does both jobs and is usually clearer, so prefer `[p * 2 for p in prices]`.

---
A function can also take a function as a parameter. Here one function applies any rule to a list of readings:

```python
def flag(readings, rule):
    return [r for r in readings if rule(r)]

def too_fast(hr):
    return hr > 120

hr = [72, 130, 95, 141, 60]
print(flag(hr, too_fast))
print(flag(hr, lambda r: r < 65))
```

?check | What is `sorted(["bb", "a", "ccc"], key=len)`? | ["a", "bb", "ccc"] | ["ccc", "bb", "a"] | ["a", "ccc", "bb"] | [1, 2, 3] | 0 | key=len sorts the words by length: 1, 2, 3 letters.

---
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

?check | Which call returns the patient with the highest age from `patients`, a list of (name, age) pairs? | `max(patients)`, comparing whole pairs | `max(patients, key=lambda p: p[1])` | `sorted(patients)[0]`, the first after sorting | `max(p[1] for p in patients)` | 1 | key tells max to compare the ages. max(patients) compares names first, and max over only the ages returns the age, not the pair.

---
drill | hofs

=== mistakes | Mistakes to watch for
- **Forgetting to call.** `f` is the function; `f()` runs it. `print(f)` shows `<function f …>`.
- **Printing instead of returning.** Then the call gives `None` and you cannot use the result.
- **Code after `return`.** It never runs. Put checks before the return.
- **Calling before defining.** Define functions near the top, call them below.
- **A list or dictionary as a default.** It is shared between calls. Use `None`.
- **Relying on outside names.** Pass values in as parameters and return the result.
- **Changing an argument that is a list.** The caller sees the change. Return a new list unless changing it is the point.
- **Defining but not calling.** `def` stores the function; write `f()` to run it.
- **Printing instead of returning.** A function that only prints returns None.
- **A mutable default.** Use `None` and create the list inside.
- **Positional after keyword arguments.** Positional first, then keyword.
- **Relying on globals.** Pass values in and return results.
- **Unexpected changes to a list argument.** Copy it first if the caller's list must not change.

=== summary | Summary
| Task | Code |
|---|---|
| define | `def name(a, b):` then an indented body |
| describe | `"""docstring"""` as the first line |
| call | `name(1, 2)`, `name(b=2, a=1)` |
| default | `def f(x, rate=0.17):`, never a list default |
| any number | `def f(*args, **kwargs):` |
| give back | `return value`, `return a, b` |
| small function | `lambda x: x * 2` |
| pass a rule | `sorted(xs, key=f)`, `max(xs, key=f)`, `flag(xs, rule)` |

**Interview questions.** *What is the difference between a parameter and an argument?* The parameter is the name in the definition; the argument is the value passed in a call. *Why is a mutable default a bug?* It is created once and shared by every call. *What does a function return without a return statement?* `None`.
| calls | `def` stores; a call runs the body with fresh local names and returns a value |
| docs and tests | a docstring under `def`; `assert f(known) == answer` |
| arguments | positional, keyword, defaults; `*args`, `**kwargs`; `f(*a_list)` |
| defaults | never `[]` or `{}`; use `None` |
| return | return computes, print displays; `return a, b` gives a tuple |
| scope | LEGB; assigning inside makes a local; lists passed in can be changed |
| function values | `key=`, `lambda`, `map`, `filter`, closures |

=== exam | Functions exam
You have studied every part of functions. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the clinic billing helper
Put everything together. Write these functions for a clinic's billing desk. None of them may print, and none may change a list or dictionary it is given.

1. `clean_name(name)`: remove spaces at the ends and make every word start with a capital: `"  ayesha khan "` gives `"Ayesha Khan"`.
2. `line_total(price, qty=1)`: return price times quantity.
3. `bill(items, prices, discount=0)`: `items` is a list of `(service, qty)` pairs and `prices` a dictionary of service prices. Return the total after the discount (a fraction such as `0.1`), rounded to 2 decimals. Use `line_total`.
4. `receipt(name, items, prices)`: return a tuple `(clean name, number of lines, total)`.
5. `apply_all(amounts, rule)`: return a new list with `rule` applied to every amount.
6. `most_expensive(prices, n=1)`: return the names of the `n` most expensive services, most expensive first.

project | billing
<!-- deepened -->
