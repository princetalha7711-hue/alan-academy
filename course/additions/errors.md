@@ types
**The errors you will meet most.** Learn to recognise them by name; each points to a different kind of mistake:

| Error | Usually means | Example |
|---|---|---|
| `SyntaxError` | the code is not valid Python (found before running) | missing `:` or bracket |
| `IndentationError` | the indentation does not match | a block indented by 3 spaces |
| `NameError` | a name is not defined (often a typo) | `pirnt("hi")` |
| `TypeError` | an operation on the wrong type, or wrong number of arguments | `"5" + 5`, `len(5)` |
| `ValueError` | the right type but an unusable value | `int("abc")` |
| `IndexError` | a position past the end of a list or string | `[1, 2][5]` |
| `KeyError` | a key not in a dictionary | `ages["Zoe"]` |
| `AttributeError` | the value has no such method or attribute | `"text".push("x")`, `None.strip()` |
| `ZeroDivisionError` | division by zero | `x / 0` |
| `FileNotFoundError` | the file path is wrong | `open("missing.csv")` |

```python
tests = ["'5' + 5", "int('abc')", "[1, 2][5]", "{'a': 1}['b']", "None.strip()", "len(5)", "10 / 0"]
for code in tests:
    try:
        eval(code)
    except Exception as e:
        print(f"{code:<16} -> {type(e).__name__}: {e}")
```

`AttributeError: 'NoneType' object has no attribute ...` is especially common, and almost never about the method itself: it means a variable you expected to hold a value holds `None`, usually because a function forgot to `return`, or a search found nothing.

---
**Tracebacks with several levels.** When the failing line is inside a function called by another function, the traceback lists every level, **oldest call at the top, the failing line at the bottom**. The bottom line says *what* went wrong; the lines above say *how you got there*. The useful level is usually the lowest one in **your** code (not inside a library).

```python
def parse_age(text):
    return int(text)            # the failing line

def load_patient(row):
    name, age = row.split(",")
    return name, parse_age(age)

try:
    load_patient("Asha,thirty")
except ValueError:
    import traceback
    traceback.print_exc()
```

```anim Reading a traceback from the bottom up
lines = ["File ..., line 9, in <module>", "    load_patient('Asha,thirty')", "File ..., line 6, in load_patient", "    return name, parse_age(age)", "File ..., line 2, in parse_age", "    return int(text)", "ValueError: invalid literal for int() with base 10: 'thirty'"]
F("A traceback from three levels of calls.", T("Traceback (most recent call last):"), P("traceback", [[l] for l in lines]))
F("Start at the last line: the error type and message. The text 'thirty' could not be read as a whole number.", T("read the bottom first"), P("traceback", [[l] for l in lines], hl=[(6, 0)]))
F("Just above it: where it happened, line 2 in parse_age, the call int(text).", T("the failing line"), P("traceback", [[l] for l in lines], hl=[(4, 0), (5, 0)]))
F("Higher lines show how the program got there: the main code called load_patient, which called parse_age. The real cause is the bad data passed in at the top.", T("follow the calls upwards"), P("traceback", [[l] for l in lines], mark=[(0, 0), (1, 0), (2, 0), (3, 0)]))
```

?check | A traceback ends with `AttributeError: 'NoneType' object has no attribute 'upper'`. What is the most likely cause? | The upper method does not exist in Python | A variable holds None instead of a string | upper needs an argument in brackets | The string was too long to convert | 1 | The value you called .upper() on is None: often a function that forgot to return, or a lookup that found nothing.

@@ tryexcept
**How try/except changes the flow.** Inside `try`, Python runs line by line as usual. The moment an error happens, it **stops** the rest of the try block and jumps to the first matching `except`. If no error happens, the except blocks are skipped. Either way the program then carries on after the whole statement.

```anim What runs with and without an error
code = ["try:", "    n = int(text)", "    print('read', n)", "except ValueError:", "    n = None", "print('carry on')"]
F("A try block that reads a number from text.", T("\n".join(code)), P("line", code))
F("With text = '72': both lines of the try block run, the except block is skipped, and the program carries on.", T("text = '72'"), P("line", code, hl=[(0, 1), (0, 2), (0, 5)], ghost=[(0, 4)]))
F("With text = 'abc': int fails on line 2. The rest of the try block (the print) is skipped and Python jumps to except.", T("text = 'abc'"), P("line", code, hl=[(0, 1), (0, 4), (0, 5)], ghost=[(0, 2)]))
F("Either way the line after the try statement runs. The error was handled, so the program did not stop.", T("print('carry on')"), P("line", code, mark=[(0, 5)]))
```

```python
for text in ["72", "abc", "95"]:
    try:
        n = int(text)
        print("read", n)
    except ValueError:
        n = None
        print("could not read", repr(text))
    print("carry on with", n)
```

---
**Several excepts, and the error object.** One `try` can have several `except` blocks for different errors; the **first** one that matches is used, so put specific errors before general ones. `except SomeError as e` gives you the error object, whose text explains what happened:

```python
def lookup(ages, name):
    try:
        return 2026 - ages[name]
    except KeyError:
        return f"no record for {name}"
    except TypeError as e:
        return f"bad data: {e}"

ages = {"Asha": 1992, "Bilal": "1955"}
for n in ["Asha", "Zoe", "Bilal"]:
    print(n, lookup(ages, n))
try:
    int("x")
except (ValueError, TypeError) as e:          # one block for several errors
    print(type(e).__name__, "-", e)
```

**Do not catch everything.** A bare `except:` (or `except Exception:` with nothing done) hides every mistake, including typos in your own code, and turns a clear crash into silently wrong results:

```python
def risky_total(items):
    try:
        return sum(itme for itme in itmes)      # a typo: itmes
    except Exception:
        return 0                                 # the typo is hidden!
print(risky_total([1, 2, 3]))                    # 0, and no hint why
```

Catch only the errors you **expect** and know how to handle, keep the `try` block as small as possible, and let everything else crash loudly.

?check | Why should you avoid `except Exception: pass` around large blocks? | It makes the program run more slowly | It hides real bugs, such as typos | Python does not allow it in functions | It catches nothing at all | 1 | Catching every error silences mistakes in your own code, so wrong results appear with no clue why.

@@ raise
**Fail early with a clear message.** When a function receives a value it cannot work with, raising an error at once is far better than returning a wrong answer that causes trouble later. The message should say what was wrong and what was expected:

```python
def dose_ml(weight_kg, mg_per_kg, mg_per_ml):
    if weight_kg <= 0 or weight_kg > 300:
        raise ValueError(f"weight must be 0 to 300 kg, got {weight_kg}")
    if mg_per_ml <= 0:
        raise ValueError("concentration must be positive")
    return round(weight_kg * mg_per_kg / mg_per_ml, 1)

print(dose_ml(22, 15, 50))
for w in [22, -3, 450]:
    try:
        print(w, "->", dose_ml(w, 15, 50))
    except ValueError as e:
        print(w, "-> rejected:", e)
```

Choose the error type that fits: `ValueError` for a bad value of the right type, `TypeError` for the wrong type, `KeyError` for a missing key. Callers can then catch exactly what they expect.

---
**Your own error types.** For a larger program, define an error class for your own problems (lesson 12 explains classes; here one line is enough). Callers can then catch your errors separately from Python's:

```python
class InvalidRecord(ValueError):
    """A patient record that fails validation."""

def check(record):
    if not record.get("pid", "").startswith("P"):
        raise InvalidRecord(f"bad id: {record.get('pid')!r}")
    return record

for r in [{"pid": "P0042"}, {"pid": "X17"}, {}]:
    try:
        check(r); print("ok", r)
    except InvalidRecord as e:
        print("invalid:", e)
```

**Re-raising.** Sometimes you catch an error only to add information or log it, then pass it on with `raise` (on its own) or wrap it with `raise NewError(...) from e`, which keeps the original in the traceback:

```python
def read_age(text, row):
    try:
        return int(text)
    except ValueError as e:
        raise ValueError(f"row {row}: age {text!r} is not a number") from e
try:
    read_age("thirty", 17)
except ValueError as e:
    print(e)
    print("caused by:", e.__cause__)
```

?check | A function gets a weight of -5 kg. What is the best response? | Return 0 so the program carries on | Raise a ValueError explaining the problem | Print a warning and return the dose anyway | Change it to 5 and carry on | 1 | An impossible input should stop with a clear error. Returning a made-up value hides the problem until it causes harm later.

@@ cleanup
**try, except, else, finally together.** The full statement has four parts, each with one job:

| Part | Runs | Use it for |
|---|---|---|
| `try` | first | the risky line(s), as few as possible |
| `except` | only if an error happened | handling the error |
| `else` | only if **no** error happened | what should follow success |
| `finally` | always, even after return or an unhandled error | clean-up: closing files, releasing things |

```python
def read_count(text):
    try:
        n = int(text)
    except ValueError:
        print("  bad value", repr(text))
        return None
    else:
        print("  read", n)          # only after success
        return n
    finally:
        print("  (finished with", repr(text) + ")")   # always
for t in ["42", "x"]:
    print(read_count(t))
```

`else` keeps the `try` block small: only the line that can fail goes in `try`, and what follows success goes in `else`, so an error in the follow-up code is not mistaken for the one you meant to catch.

---
**with: clean-up done for you.** Files, network connections and locks must be closed or released even when something fails. `with` does this automatically: when the block ends, normally or by an error, the resource is closed. It is the reason you will almost never write `finally` yourself for files:

```python
with open("intake.txt", "w") as f:          # opened here
    f.write("P0042,Asha,34\nP0043,Bilal,71\n")
print(f.closed)                              # closed automatically
try:
    with open("intake.txt") as f:
        for line in f:
            pid, name, age = line.strip().split(",")
            print(pid, int(age) + 1)
        raise RuntimeError("something failed half way")
except RuntimeError as e:
    print("error:", e, "| file closed:", f.closed)
```

?check | When does a `finally` block run? | Only when there was no error | Always, error or not | Only when an error was caught | Only when the try block returns | 1 | finally runs in every case, which is what makes it right for clean-up.

@@ debug
**A method for finding bugs.** Guessing and changing code at random wastes hours. Work through these steps:

1. **Reproduce** the bug with the smallest input that shows it.
2. **Read** the error message and traceback, bottom first.
3. **Check your assumptions**: print the values and types just before the failing line.
4. **Halve the search**: put a check in the middle of the process; is the data already wrong there? Repeat in the half that is wrong.
5. **Fix the cause**, not the symptom, then add a test (an `assert`) so the bug cannot come back.

```python
def average_stay(stays):
    total = 0
    for s in stays:
        total += s
    return total / len(stays)

stays = ["3", 9, 12]                # one value came from a file as text
try:
    print(average_stay(stays))
except TypeError as e:
    print("TypeError:", e)
    print([(s, type(s).__name__) for s in stays])   # step 3: look at the values and types
fixed = [int(s) for s in stays]
assert average_stay(fixed) == 8
print(average_stay(fixed))
```

---
**Print debugging, done well.** `f"{name=}"` prints a variable's name and value together, which is perfect for quick checks. Put the checks around the suspect lines, look, then remove them. For programs you keep, the `logging` module prints messages with levels (DEBUG, INFO, WARNING, ERROR) that you can switch on and off without deleting lines:

```python
import logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", force=True)
def bill(items, tax):
    subtotal = sum(items)
    logging.debug(f"{subtotal=}")          # hidden at INFO level
    total = subtotal * (1 + tax)
    if tax > 0.5:
        logging.warning(f"unusual tax rate {tax}")
    logging.info(f"{total=}")
    return total
bill([100, 250], 0.17)
bill([100, 250], 0.9)
```

```anim Halving the search for a bug
F("Data passes through four steps and comes out wrong. Where does it go wrong?", T("load → clean → convert → total"), P("step", ["load", "clean", "convert", "total"]), P("data ok?", ["?", "?", "?", "wrong"]))
F("Check in the middle, after clean: the data is still right. The bug is in convert or total.", T("print after clean"), P("step", ["load", "clean", "convert", "total"], ghost=[(0, 0), (0, 1)]), P("data ok?", ["ok", "ok", "?", "wrong"], mark=[(0, 0), (0, 1)]))
F("Check after convert: the data is already wrong there. The bug is in convert.", T("print after convert"), P("step", ["load", "clean", "convert", "total"], hl=[(0, 2)], ghost=[(0, 0), (0, 1), (0, 3)]), P("data ok?", ["ok", "ok", "wrong", "wrong"], hl=[(0, 2)]))
F("Two checks found the faulty step among four. With a long pipeline, halving finds the bug in a few checks instead of many.", T("fix convert, then add an assert"), P("step", ["load", "clean", "convert", "total"], mark=[(0, 2)]))
```

**Rubber duck debugging.** Explain the code, line by line, out loud to someone (or something, such as a rubber duck, or Alan). Saying what each line *should* do often reveals the line where it does something else. Asking Alan works well when you include the error message, the few lines around it, and what you expected.

?check | A pipeline of ten steps gives a wrong answer. What is the quickest way to find the faulty step? | Rewrite all ten steps from the start | Check the data in the middle, then in the half that is wrong | Add try/except around every step | Change one step at a time and rerun | 1 | Halving the search narrows ten steps down to one in about four checks. The other approaches are slow or hide the error.

@@ mistakes
- **Reading the traceback from the top.** The last line names the error; the lowest line in your code is usually the place to look.
- **'NoneType' has no attribute...** Find which variable is None and why.
- **Catching everything.** Catch only expected errors, in the smallest possible try block.
- **Returning a made-up value for bad input.** Raise a clear error instead.
- **Opening files without `with`.** They may be left open after an error.
- **Changing code at random.** Reproduce, read, check assumptions, halve, fix the cause, add a test.

@@ summary
| common errors | SyntaxError, NameError, TypeError, ValueError, IndexError, KeyError, AttributeError, ZeroDivisionError, FileNotFoundError |
| flow | try runs until an error, then jumps to the first matching except; else after success; finally always |
| raising | `raise ValueError("what was wrong")`; your own `class MyError(ValueError)`; `raise ... from e` |
| clean-up | `with open(...) as f:` closes the file even after an error |
| debugging | reproduce, read the bottom of the traceback, `f"{x=}"`, halve the search, fix and `assert`; `logging` |
