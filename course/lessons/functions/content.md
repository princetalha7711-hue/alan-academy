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
drill | hofs

=== mistakes | Mistakes to watch for
- **Forgetting to call.** `f` is the function; `f()` runs it. `print(f)` shows `<function f …>`.
- **Printing instead of returning.** Then the call gives `None` and you cannot use the result.
- **Code after `return`.** It never runs. Put checks before the return.
- **Calling before defining.** Define functions near the top, call them below.
- **A list or dictionary as a default.** It is shared between calls. Use `None`.
- **Relying on outside names.** Pass values in as parameters and return the result.
- **Changing an argument that is a list.** The caller sees the change. Return a new list unless changing it is the point.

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
