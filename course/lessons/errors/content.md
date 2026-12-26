=== why | Why errors are your friend
Every programmer's code fails, many times a day. The difference between beginners and professionals is not fewer errors; it is knowing how to **read** them, **fix** them, and **plan** for the ones real data will cause: a blank form field, a file that is missing, a sensor that sends text instead of a number.

```python
ages = ["34", "71", "", "45"]
total = 0
for a in ages:
    total += int(a)
print(total)
```

Run it. Python stops at the empty string and tells you exactly what went wrong and where. In this lesson you will learn to read that message and to write code that handles bad data calmly instead of crashing.

?check | What does a professional do differently with errors? | Never makes any at all | Reads them and plans for bad data | Hides them from the people using it | Restarts the program until it works | 1 | Everyone makes errors. The skill is reading them well and handling the ones you can expect.

=== types | Reading an error message
When Python stops, it prints a **traceback**. Read it from the **bottom**: the last line names the error type and gives a message; the lines above show where it happened, ending with your line.

```python
prices = {"tea": 2.5, "coffee": 3.0}
print(prices["juice"])
```

!def Exception | An object Python creates when something goes wrong while running. Its **type** (such as `KeyError`) says what kind of problem it is; its **message** gives the detail. If nothing handles it, the program stops and prints a traceback.

---
A small set of error types covers most of what you will meet. Learn what each one usually means:

| Error | Usually means | Example |
|---|---|---|
| `SyntaxError` | the code is not valid Python | a missing `:` or bracket |
| `NameError` | a name that does not exist | a typo, or used before it was set |
| `TypeError` | wrong kind of value for the operation | `"5" + 3` |
| `ValueError` | right kind, wrong value | `int("abc")` |
| `IndexError` | position past the end of a list | `[1, 2][5]` |
| `KeyError` | key not in a dictionary | `d["missing"]` |
| `ZeroDivisionError` | dividing by zero | `total / 0` |
| `AttributeError` | the value has no such method | `[1].lower()` |
| `FileNotFoundError` | no file at that path | `open("nope.csv")` |

---
```python
age = "34"
print(age + 1)
```

Here the last line says `TypeError: can only concatenate str (not "int") to str`. Read it as: "you tried to add a number to text". The fix is to convert first: `int(age) + 1`. Most fixes come straight from reading the message slowly.

?check | Which error does `int("twelve")` raise? | TypeError | ValueError | NameError | SyntaxError | 1 | int accepts a string (right type) but this string's value cannot be read as a number, so it is a ValueError.

---
drill | types

=== tryexcept | try and except
Wrap code that may fail in `try`, and say what to do in `except`. If the `try` block raises that error, Python jumps to `except` instead of stopping:

```python
ages = ["34", "71", "", "45", "unknown"]
good, bad = [], 0
for a in ages:
    try:
        good.append(int(a))
    except ValueError:
        bad += 1
print(good, "skipped", bad)
```

!def try / except | `try:` runs a block; `except SomeError:` runs only if that error happened inside it. The program then carries on after the whole statement.

---
Always name the error you expect. A bare `except:` catches **everything**, including your own typos, and hides real bugs. You can catch several types, and keep the error object with `as` to read its message:

```python
def safe_ratio(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        return None
    except TypeError as e:
        return f"bad input: {e}"

print(safe_ratio(10, 4))
print(safe_ratio(10, 0))
print(safe_ratio(10, "x"))
```

Keep the `try` block small: only the line that may fail. Then you know exactly what you are protecting.

---
Sometimes checking first is clearer than catching: `if key in d:` before `d[key]`, or `d.get(key)`. Use `try` when checking first is awkward or the failure is rare, such as turning text into a number.

?check | Why is a bare `except:` a bad idea? | It makes the program much slower | It also hides your own bugs | It is a syntax error in Python 3 | It only catches a KeyError | 1 | Catching everything means typos and real bugs also disappear silently. Name the error you expect.

---
drill | tryexcept

=== raise | Raising your own errors
Your functions should refuse bad input loudly instead of returning a wrong answer quietly. `raise` creates an error on purpose:

```python
def bmi(weight, height):
    if height <= 0:
        raise ValueError("height must be above 0")
    if weight <= 0:
        raise ValueError("weight must be above 0")
    return round(weight / height ** 2, 1)

print(bmi(70, 1.75))
try:
    bmi(70, 0)
except ValueError as e:
    print("Rejected:", e)
```

!def raise | `raise ValueError("message")` stops the function and sends that error to whoever called it. The caller can catch it with `except`, or let the program stop with a clear message.

---
Choose the type that fits: `ValueError` for a bad value, `TypeError` for the wrong kind of value, `KeyError` for a missing key. A clear message saves the next person hours.

An error that is not caught travels **up** through the functions that called each other until something catches it. That is why a low-level function can raise and a high-level one can decide what to show the user:

```python
def parse_temp(text):
    t = float(text)
    if not 30 <= t <= 45:
        raise ValueError(f"temperature {t} is not possible")
    return t

for reading in ["37.2", "98.6", "abc"]:
    try:
        print("ok", parse_temp(reading))
    except ValueError as e:
        print("skip:", e)
```

?check | `def f(x): if x < 0: raise ValueError("neg")` and then `return x`. What does `f(-1)` do? | Returns -1 | Returns None to the caller | Raises ValueError | Returns the text "neg" | 2 | The raise runs before the return, so the call ends with a ValueError.

---
drill | raise

=== cleanup | else, finally and with
A `try` statement can have two more parts. `else` runs only when **no** error happened; `finally` runs **always**, error or not:

```python
def read_count(text):
    try:
        n = int(text)
    except ValueError:
        print("not a number:", text)
        return None
    else:
        print("read", n)
        return n
    finally:
        print("done with", repr(text))

read_count("12")
read_count("x")
```

!def finally | The `finally:` block runs whether the `try` succeeded, failed, or returned. It is for clean-up that must always happen, such as closing a file or a connection.

---
Files and connections must be closed even if something fails halfway. The `with` statement does that for you, and is how you should always open files:

```python
with open("notes.txt", "w") as f:
    f.write("first line\n")
with open("notes.txt") as f:
    print(f.read())
print(f.closed)
```

When the `with` block ends, for any reason, the file is closed. You will use this all the time in the next lesson.

?check | When does a `finally` block run? | Only when there was an error | Only when there was no error | Always | Never, unless called | 2 | finally runs in every case: success, error or return. That is what it is for.

---
drill | cleanup

=== debug | Finding bugs
The hardest bugs give no error at all: the program runs and gives the wrong answer. A calm method beats guessing:

1. **Reproduce** it with the smallest input that shows the problem.
2. **Look** at the values: print them, or check them with `assert`.
3. **Compare** what you expected with what you got, line by line, until they differ.
4. **Fix** the cause, then run the check again.

```python
def average(xs):
    total = 0
    for x in xs:
        total += x
        print("  x =", x, "total =", total)   # temporary print
    return total / len(xs)

print(average([10, 20, 30]))
```

!def assert | `assert condition, "message"` does nothing if the condition is True, and raises `AssertionError` with the message if it is False. It turns what you expect into a check that runs.

---
Small checks with `assert` catch mistakes the moment they happen, and they stay in your code as a record of what must be true:

```python
def discount(price, pct):
    new = price * (1 - pct / 100)
    assert 0 <= new <= price, f"bad discount result {new}"
    return round(new, 2)

assert discount(100, 10) == 90
assert discount(80, 0) == 80
print("all checks passed")
```

This is exactly how the tests in this course check your code. Writing a few `assert` lines for each function you write is the habit that separates code that works from code that seems to work.

?check | What does `assert 2 + 2 == 5, "maths"` do? | Nothing at all | Prints "maths" on the screen | Raises AssertionError | Returns False to the caller | 2 | The condition is False, so assert raises AssertionError, with "maths" as its message.

---
drill | debug

=== mistakes | Mistakes to watch for
- **Reading the traceback from the top.** Start at the last line: the type and message.
- **A bare `except:`.** It hides your own bugs. Name the error.
- **A huge `try` block.** Protect only the line that can fail.
- **Swallowing errors silently.** `except ValueError: pass` loses information; at least count or log what was skipped.
- **Returning a wrong value instead of raising.** A function that returns 0 for impossible input lies to its caller.
- **Opening files without `with`.** The file may stay open if something fails.
- **Leaving debug prints in.** Remove them, or turn them into `assert` checks.

=== summary | Summary
| Task | Code |
|---|---|
| read an error | last line: type and message; lines above: where |
| handle | `try:` … `except ValueError:` … |
| keep the message | `except ValueError as e: print(e)` |
| refuse bad input | `raise ValueError("why")` |
| only on success | `else:` |
| always | `finally:` |
| close files safely | `with open(path) as f:` |
| check a belief | `assert condition, "message"` |

**Interview questions.** *What is the difference between `TypeError` and `ValueError`?* TypeError is the wrong kind of value for an operation; ValueError is the right kind with a value that does not make sense. *When would you use `finally`?* For clean-up that must happen whatever goes wrong, such as releasing a connection. *Should you catch every exception?* No: catch the ones you expect and can handle; let the others show up so bugs are found.

=== exam | Errors and debugging exam
You have studied every part of errors and debugging. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: cleaning patient intake forms
Put everything together. A clinic's online form sends every answer as text, and people type all sorts of things. Write these functions.

1. `to_age(text)`: return the age as a whole number. Raise `ValueError` if the text is not a whole number, or the age is below 0 or above 120. Spaces at the ends are fine.
2. `to_temp(text)`: return the temperature as a float, rounded to 1 decimal. Raise `ValueError` if it is not a number or is outside 30 to 45.
3. `safe(fn, text)`: call `fn(text)` and return its result, or `None` if it raised `ValueError`.
4. `clean_forms(forms)`: `forms` is a list of dictionaries with the keys `"name"`, `"age"` and `"temp"`, all text. Return `(good, rejected)`: `good` is a list of `(name, age, temp)` tuples for forms where both numbers are valid, and `rejected` is the number of the other forms. A form with a missing key counts as rejected.

project | intake
