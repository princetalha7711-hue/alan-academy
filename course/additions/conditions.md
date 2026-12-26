@@ compare
**Six comparison operators.** Each one asks a yes/no question and answers with `True` or `False`:

| Operator | Asks | `7 ? 5` | `5 ? 5` |
|---|---|---|---|
| `==` | equal? | False | True |
| `!=` | not equal? | True | False |
| `<` | less than? | False | False |
| `<=` | less than or equal? | False | True |
| `>` | greater than? | True | False |
| `>=` | greater than or equal? | True | True |

Python lets you **chain** comparisons the way maths writes them: `18 <= age < 65` means `18 <= age and age < 65`. This is the clearest way to test a range:

```python
age = 42
print(18 <= age < 65)          # working age
temp = 37.9
print(36.1 <= temp <= 37.2)    # normal temperature range
print(1 < 2 < 3, 3 > 2 > 1, 1 < 3 > 2)
```

---
**Comparing different types.** Numbers compare by value, whatever their type: `1 == 1.0` is True. But a number never equals text: `42 == "42"` is **False**, which is a common bug when one value came from a file. Ordering a number against text (`3 < "4"`) raises a TypeError.

```python
print(1 == 1.0, 42 == "42", 42 == int("42"))
try:
    print(3 < "4")
except TypeError as e:
    print("TypeError:", e)
import math
print(0.1 + 0.2 == 0.3, math.isclose(0.1 + 0.2, 0.3))
```

`==` asks "same value?"; `is` asks "the very same object?". Use `is` only for `None` (and `True`/`False` in special cases); for numbers and text always use `==`.

```anim Comparisons give True or False
F("A patient's temperature: 38.4.", T("temp = 38.4"), P("temp", [38.4]))
F("`temp >= 38` asks a question. 38.4 is at least 38, so the answer is True.", T("temp >= 38"), P("temp", [38.4], hl=True), O(">= 38"), P("answer", [True], mark=True))
F("`temp == 38` is False: 38.4 is not exactly 38.", T("temp == 38"), P("temp", [38.4], hl=True), O("== 38"), P("answer", [False]))
F("`36.1 <= temp <= 37.2` is a chained comparison: both parts must hold. 38.4 is above 37.2, so it is False.", T("36.1 <= temp <= 37.2"), P("range", [36.1, 38.4, 37.2], hl=[(0, 1)]), O("→"), P("answer", [False]))
```

?check | A value read from a file is the text "42". What is `value == 42`? | True, because both mean forty-two | False | It raises a TypeError | It depends on the file type | 1 | Text and numbers are never equal. Convert first: int(value) == 42 is True.

@@ logic
**Truth tables.** `and`, `or` and `not` combine True/False values. Every combination fits in a small table:

| a | b | `a and b` | `a or b` | `not a` |
|---|---|---|---|---|
| True | True | True | True | False |
| True | False | False | True | False |
| False | True | False | True | True |
| False | False | False | False | True |

Read `and` as "both", `or` as "at least one". **Precedence**: `not` first, then `and`, then `or`, just as `*` comes before `+`. When you mix `and` and `or`, add brackets so readers (and you) see the meaning at a glance.

```python
age, smoker, diabetic = 70, False, True
high_risk = age >= 65 and (smoker or diabetic)
print(high_risk)
print(age >= 65 and smoker or diabetic)      # means (age >= 65 and smoker) or diabetic
print(not smoker and not diabetic)
print(not (smoker or diabetic))              # De Morgan: the same as the line above
```

The last two lines show **De Morgan's law**: "not (A or B)" equals "not A and not B". It is useful when rewriting a condition the other way round.

---
**Short-circuiting.** Python stops as soon as the answer is known. In `a and b`, if `a` is False the whole thing is False, so `b` is never evaluated; in `a or b`, if `a` is True, `b` is skipped. This lets you guard a risky test with a safe one first:

```python
visits = 0
total = 0
print(visits > 0 and total / visits > 1000)      # safe: the division never happens
try:
    print(total / visits > 1000 and visits > 0)  # wrong order: divides by zero
except ZeroDivisionError as e:
    print("ZeroDivisionError:", e)
name = ""
print(name or "unknown")      # or returns the first truthy value
```

```anim Short-circuit: and stops at the first False
F("Checking `visits > 0 and total / visits > 1000` with visits = 0.", T("visits = 0\nvisits > 0 and total / visits > 1000"), P("part", ["visits > 0", "total / visits > 1000"]))
F("Python works out the left part first: 0 > 0 is False.", T("visits > 0   # False"), P("part", ["visits > 0", "total / visits > 1000"], hl=[(0, 0)]), P("value", [False, "?"]))
F("With False on the left, `and` can only give False, so Python skips the right part. The division by zero never happens.", T("False and ...   # False"), P("part", ["visits > 0", "total / visits > 1000"], ghost=[(0, 1)]), P("value", [False, "skipped"], ghost=[(0, 1)]), O("→"), P("result", [False], mark=True))
```

?check | `x = 0`. Which line runs without an error? | `10 / x > 1 and x != 0` | `x != 0 and 10 / x > 1` | `(10 / x > 1) or x == 0` | `10 / x > 1 or x == 0` | 1 | With x != 0 first, and stops at False before dividing. The other lines divide by zero first.

@@ ifelse
**Indentation is the syntax.** Python knows which lines belong to an `if` only from their indentation: four spaces is the standard. A line indented less ends the block. Forgetting the colon or mixing indentation gives a `SyntaxError` or `IndentationError` before anything runs.

```python
temp = 38.6
if temp >= 38:
    print("fever")
    print("tell the nurse")      # still inside the if
print("record saved")            # back at the left margin: always runs
```

```anim Which lines run for each branch
lines = ["if temp >= 38:", "    print('fever')", "else:", "    print('normal')", "print('saved')"]
F("A program with one if, one else and a line after both.", T("\n".join(lines)), P("line", lines))
F("With temp = 38.6 the condition is True: the if block runs, the else block is skipped, and the last line runs.", T("temp = 38.6"), P("line", lines, hl=[(0, 0), (0, 1), (0, 4)], ghost=[(0, 2), (0, 3)]))
F("With temp = 36.9 the condition is False: Python skips the if block and runs the else block instead. The last line runs either way.", T("temp = 36.9"), P("line", lines, hl=[(0, 0), (0, 2), (0, 3), (0, 4)], ghost=[(0, 1)]))
```

---
**Nested ifs versus combined conditions.** An `if` inside another `if` is allowed, but deep nesting is hard to read. Often a combined condition, or an early exit, is clearer:

```python
age, temp = 72, 38.4
# nested
if age >= 65:
    if temp >= 38:
        print("priority: older patient with fever")
# the same, combined
if age >= 65 and temp >= 38:
    print("priority: older patient with fever")
```

**Guard clauses.** Inside a function (lesson 9), check the unusual cases first and return early; the main logic then runs without extra indentation:

```python
def dose_mg(weight_kg):
    if weight_kg is None:
        return None              # nothing to calculate
    if weight_kg <= 0:
        return 0                 # impossible weight
    return round(weight_kg * 15) # the normal case
print(dose_mg(None), dose_mg(-3), dose_mg(22.5))
```

?check | Which line always runs, whatever the condition? | A line indented under the if | A line at the left margin after the if/else | A line indented under the else | No line can always run | 1 | Unindented lines after the if/else are outside both blocks, so they run every time.

@@ elif
**Order matters in an elif chain.** Python tests the conditions from the top and runs only the **first** branch whose condition is True; the rest are skipped. So put the **most specific** (or most severe) tests first. Here the same thresholds in the wrong order give the wrong answer:

```python
temp = 39.5
if temp >= 37.5:
    level = "mild"
elif temp >= 39:              # never reached for 39.5: the first test already matched
    level = "high"
else:
    level = "normal"
print("wrong order:", level)
if temp >= 39:
    level = "high"
elif temp >= 37.5:
    level = "mild"
else:
    level = "normal"
print("right order:", level)
```

```anim elif stops at the first True condition
F("temp = 39.5 and a chain of three conditions, highest first.", T("temp = 39.5"), P("test", ["temp >= 39", "temp >= 37.5", "else"]))
F("The first condition is True, so its branch runs: level = 'high'.", T("if temp >= 39:  level = 'high'"), P("test", ["temp >= 39", "temp >= 37.5", "else"], hl=[(0, 0)]), O("→"), P("level", ["high"], mark=True))
F("The other branches are skipped, even though temp >= 37.5 is also True. Only one branch of a chain ever runs.", T("elif ... skipped"), P("test", ["temp >= 39", "temp >= 37.5", "else"], hl=[(0, 0)], ghost=[(0, 1), (0, 2)]))
F("In the wrong order, 37.5 would be tested first, match, and label a high fever as 'mild'.", T("wrong order: temp >= 37.5 first"), P("test", ["temp >= 37.5", "temp >= 39", "else"], hl=[(0, 0)], ghost=[(0, 1), (0, 2)]), O("→"), P("level", ["mild"], hl=True))
```

---
**Chains versus separate ifs.** An elif chain picks **one** branch. Separate `if` statements are all checked, so several can run. Use separate ifs when the checks are independent (a patient can be both older *and* diabetic); use elif when the cases exclude each other (a temperature is in exactly one band).

```python
age, diabetic = 70, True
flags = []
if age >= 65:
    flags.append("older")
if diabetic:
    flags.append("diabetic")      # checked as well: both can apply
print(flags)
```

**Bands from a table.** When there are many bands, a list of thresholds and a loop can replace a long chain, which keeps the rule in one place:

```python
bands = [(39, "high"), (37.5, "mild"), (35, "normal")]
def band(t):
    for limit, name in bands:
        if t >= limit:
            return name
    return "low"
print([band(t) for t in [40.1, 38.0, 36.6, 34.2]])
```

?check | A patient is 70 and diabetic. With `if age >= 65: ... elif diabetic: ...`, how many branches run? | Both, because both are True | One: only the first True branch | None, because elif needs else | It depends on the order of the lines | 1 | An elif chain runs only the first branch whose condition is True. Use two separate ifs when both should apply.

@@ truthy
**Why truthiness exists.** Many checks are really "is there anything here?": is the name filled in, does the list have items, did the search find something. Python lets you write these as `if name:` instead of `if name != "":`, because empty and zero values are **falsy**.

```python
for value in [0, 1, -3, 0.0, "", " ", "0", [], [0], {}, None, False]:
    print(repr(value).ljust(6), "is", "truthy" if value else "falsy")
```

Two surprises in that list: `" "` (a space) and `"0"` (the text zero) are **truthy**, because they are non-empty strings. So `if text:` does not catch a field that contains only spaces: use `if text.strip():`.

---
**When not to rely on truthiness.** `if value:` treats 0 the same as "missing". That is wrong whenever 0 is a real, valid value: a temperature change of 0, a bill of 0, a count of 0 patients. In those cases test for missing explicitly with `is None`:

```python
readings = [12, 0, None, 7]
for r in readings:
    print(r, "| if r:", bool(r), "| if r is not None:", r is not None)
missing = [r for r in readings if r is None]
print(len(missing), "missing value(s)")
```

```anim Zero is falsy, but it is not missing
F("Four readings: 12, 0, a missing value (None) and 7.", T("readings = [12, 0, None, 7]"), P("readings", ["12", "0", "None", "7"]))
F("`if r:` treats 0 and None the same: both are falsy. The real reading 0 would be thrown away.", T("[r for r in readings if r]"), P("readings", ["12", "0", "None", "7"], hl=[(0, 1), (0, 2)]), O("keeps"), P("kept", [12, 7]))
F("`if r is not None:` drops only the missing value and keeps the 0.", T("[r for r in readings if r is not None]"), P("readings", ["12", "0", "None", "7"], hl=[(0, 2)]), O("keeps"), P("kept", [12, 0, 7], mark=np.ones(3, bool)))
```

?check | A bill can legitimately be 0. Which test finds bills that were never entered (None)? | `if not bill:` | `if bill is None:` | `if bill == 0:` | `if bill == "":` | 1 | not bill would also catch real bills of 0. is None is True only for the missing ones.

@@ inline
**When to use the one-line form.** `a if condition else b` is an **expression**: it produces a value, so it can sit inside other code: an f-string, a list, a function call. Use it for a short choice between two values. For anything with more than two outcomes or with side effects (printing, changing things), a normal if statement is clearer.

```python
temp, visits = 38.2, 1
print(f"Status: {'fever' if temp >= 38 else 'normal'}")
print(f"{visits} visit{'' if visits == 1 else 's'}")
labels = ["fever" if t >= 38 else "ok" for t in [37.1, 38.4, 39.0]]
print(labels)
fee = 0 if visits > 10 else 500
print(fee)
```

Nesting the one-line form (`a if x else b if y else c`) is legal but hard to read. Prefer elif, or `max`/`min` for clamping:

```python
x = 140
print(min(max(x, 0), 100))        # clamp to 0..100: clearer than a nested if-expression
```

---
**match for fixed cases.** `match` (Python 3.10 and later) compares one value against several fixed patterns, which reads better than a long `elif value == ...` chain. `case _` catches everything else, like `else`, and `|` means "or":

```python
def ward_name(code):
    match code.upper():
        case "A1":
            return "Cardiology"
        case "B2" | "B3":
            return "Surgery"
        case "C3":
            return "Maternity"
        case _:
            return "Unknown ward"
print([ward_name(c) for c in ["a1", "B3", "c3", "Z9"]])
```

`match` can also take apart structured data (lists, tuples, dictionaries). For a simple lookup, though, a **dictionary** is often simplest of all: `{"A1": "Cardiology", "C3": "Maternity"}.get(code, "Unknown ward")` (lesson 6).

?check | Which is the best use of `a if cond else b`? | Choosing between three or more labels | Picking one of two short values inside an f-string | Running different print statements | Replacing every if statement | 1 | The one-line form is an expression for a short choice between two values. More outcomes or actions read better as if/elif.

@@ mistakes
- **Mixing `and` and `or` without brackets.** `and` binds first; add brackets to show the meaning.
- **Risky test before a guard.** Put `x != 0` before `y / x` so short-circuiting protects you.
- **Wrong elif order.** Test the most specific or most severe case first.
- **elif when both can apply.** Use separate ifs for independent checks.
- **`if value:` when 0 is valid.** Use `is None` for missing data.
- **`if text:` for blank input.** A string of spaces is truthy; use `text.strip()`.

@@ summary
| chained comparisons | `18 <= age < 65`; never `42 == "42"` |
| precedence | `not`, then `and`, then `or`; short-circuit from the left |
| blocks | four-space indentation; guard clauses return early |
| choosing | elif picks one branch; separate ifs can all run; `match`/`case` for fixed values |
| missing vs zero | `is None` when 0 is a real value; `text.strip()` for blank text |
