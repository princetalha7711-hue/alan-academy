=== why | Why programs make decisions
So far every line of your programs ran, top to bottom. Real programs must **choose**: a triage system sends a patient with a temperature over 39 °C to a doctor first; a shop gives free delivery above 5,000 rupees; a bank blocks a payment from a stolen card. Each of these is a condition: a question with a yes-or-no answer, and code that runs only for one of the answers.

```python
temp = 39.4
if temp >= 39:
    print("High fever: see a doctor first")
print("Checked in")
```

Change `temp` to 37 and run it again: the first message disappears, the second still prints. That is the whole idea of this lesson.

?check | In the example, when does "Checked in" print? | Only when temp >= 39 | Only when temp < 39 | Always | Never | 2 | It is not indented under the if, so it runs every time, after the if has finished.

=== compare | Comparisons
A comparison asks a question about two values and gives back `True` or `False`:

```python
age = 17
print(age >= 18)
print(age == 17)
print(age != 17)
print(3 < 5 <= 5)          # comparisons can be chained
print("Lahore" == "lahore")
```

!def Boolean | A value that is either `True` or `False`. Its type is `bool`. Every comparison gives a boolean.

| Operator | Means |
|---|---|
| `==` | equal to |
| `!=` | not equal to |
| `<`, `>` | less than, greater than |
| `<=`, `>=` | less than or equal, greater than or equal |
| `in` | is inside (a list, string, set, dictionary keys) |

---
Two warnings. `=` stores a value and `==` compares; writing `if x = 5:` is a syntax error. And text comparisons are exact and case-sensitive, so clean text before comparing:

```python
answer = "  Yes "
print(answer == "yes")
print(answer.strip().lower() == "yes")
```

Floating-point numbers can also surprise you: `0.1 + 0.2 == 0.3` is `False` because of tiny rounding errors. Compare decimals with a tolerance, or round first:

```python
print(0.1 + 0.2 == 0.3)
print(abs((0.1 + 0.2) - 0.3) < 1e-9)
print(round(0.1 + 0.2, 2) == 0.3)
```

?check | What is `"Karachi" == "karachi"`? | True | False | It is an error | None | 1 | Comparisons of text are case-sensitive: "K" and "k" are different characters.

---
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

---
drill | compare

=== logic | and, or, not
Combine conditions with `and`, `or` and `not`:

```python
temp = 38.6
cough = True
age = 72
print(temp > 38 and cough)        # both must be True
print(age > 65 or temp > 39.5)    # at least one must be True
print(not cough)                  # flips True and False
```

!def and, or, not | `a and b` is True only when both are True. `a or b` is True when at least one is True. `not a` is the opposite of `a`. Python checks them left to right and stops as soon as the answer is known.

---
When you mix them, `not` is done first, then `and`, then `or`. Use brackets to make your meaning clear rather than relying on that order:

```python
age, pregnant, diabetic = 40, False, True
high_risk = age > 65 or (pregnant and age > 35) or diabetic
print(high_risk)
```

Stopping early ("short-circuit") is useful: `count > 0 and total / count > 50` never divides by zero, because when `count` is 0 the `and` already knows the answer is False.

```python
count, total = 0, 0
print(count > 0 and total / count > 50)
```

?check | What is `True or False and False`? | True | False | None | It is an error | 0 | and is done first: False and False is False; then True or False is True.

---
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

---
drill | logic

=== ifelse | if and else
An `if` statement runs its indented block only when the condition is True. Add `else` for what happens otherwise. The colon and the indentation (4 spaces) are required: they show which lines belong to which branch.

```python
total = 4200
if total >= 5000:
    delivery = 0
    print("Free delivery")
else:
    delivery = 250
    print("Delivery costs", delivery)
print("To pay:", total + delivery)
```

!def Block | The lines indented under `if`, `elif` or `else`. They run together, only when their branch is chosen. The first line that is not indented ends the block.

---
Exactly one branch of an `if`/`else` runs, never both and never neither. A very common pattern is to set a variable in both branches so it always exists afterwards:

```python
score = 67
if score >= 50:
    result = "pass"
else:
    result = "fail"
print(result)
```

?check | `x = 10`, then `if x > 5: x = x - 5` `else: x = x + 5`. What is `x` afterwards? | 15 | 5 | 10 | 0 | 1 | 10 > 5 is True, so only the first branch runs: x becomes 5. The else branch is skipped.

---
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

?check | Which line always runs, whatever the condition? | A line indented under the if keyword | An unindented line after the if/else | A line indented under the else keyword | No line can run whatever happens | 1 | Unindented lines after the if/else are outside both blocks, so they run every time.

---
drill | ifelse

=== elif | Many choices with elif
For more than two outcomes, add `elif` ("else if") branches. Python checks them **from the top**, runs the **first** one that is True, and skips all the rest:

```python
bmi = 27.4
if bmi < 18.5:
    group = "underweight"
elif bmi < 25:
    group = "healthy"
elif bmi < 30:
    group = "overweight"
else:
    group = "obese"
print(group)
```

Because the first match wins, the order matters. With `bmi = 27.4` the test `bmi < 25` is False, then `bmi < 30` is True, so we never need to write `25 <= bmi < 30`: being past the earlier branches already says that.

---
Putting the conditions in the wrong order is a classic bug. Here every score of 50 or more gets "C", because that branch comes first and catches the 90s too:

```python
score = 93
if score >= 50:
    grade = "C"
elif score >= 70:
    grade = "B"
elif score >= 90:
    grade = "A"
print(grade)
```

Order the tests from the most specific (highest) to the least, or make each one a full range.

?check | `t = 38.0`. `if t >= 39: s = "high"` `elif t >= 37.5: s = "mild"` `else: s = "normal"`. What is `s`? | "high" | "mild" | "normal" | Nothing is set | 1 | 38.0 >= 39 is False; 38.0 >= 37.5 is True, so "mild" is set and the else is skipped.

---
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

---
drill | elif

=== truthy | Truthy, falsy and checking for missing data
An `if` does not need a comparison: you can test a value directly. Empty or zero values count as False ("falsy"); everything else counts as True ("truthy"):

```python
for v in [0, 7, "", "Ayesha", [], [1], None, {}]:
    print(repr(v), "->", bool(v))
```

!def Falsy | A value that an `if` treats as False: `False`, `None`, `0`, `0.0`, `""`, and empty collections `[]`, `()`, `{}`, `set()`. Every other value is truthy.

---
This gives short, readable checks:

```python
allergies = []
if not allergies:
    print("No allergies recorded")
name = ""
display = name or "Unknown patient"
print(display)
```

Be careful with numbers: a reading of `0` is falsy too. When 0 is a real value, check for missing data with `is None`, not with `not`:

```python
reading = 0
if reading is None:
    print("no reading")
else:
    print("reading is", reading)
```

?check | What is `bool([0])`? | True | False | None | It is an error | 0 | The list is not empty: it holds one item (the item happens to be 0), so it is truthy.

---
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

?check | A bill can legitimately be 0. Which test finds bills that were never entered (None)? | `if not bill:` | `if bill is None:` | `if bill == 0:` | `if bill == "none":` | 1 | not bill would also catch real bills of 0. is None is True only for the missing ones.

---
drill | truthy

=== inline | One-line choices and match
For a simple choice between two values, the **conditional expression** fits on one line:

```python
age = 15
ticket = "child" if age < 16 else "adult"
print(ticket)
prices = [1200, 450, 7800]
labels = ["big" if p > 1000 else "small" for p in prices]
print(labels)
```

!def Conditional expression | `a if condition else b` gives `a` when the condition is True and `b` otherwise. It is an expression, so it can go inside a list comprehension, an f-string or a function call.

---
When one value is compared with many fixed options, `match` (Python 3.10+) reads more clearly than a long `elif` chain. `case _` catches everything else:

```python
code = 404
match code:
    case 200:
        msg = "OK"
    case 404:
        msg = "Not found"
    case 500 | 503:
        msg = "Server problem"
    case _:
        msg = "Something else"
print(msg)
```

For ranges such as BMI groups, keep `if`/`elif`; `match` is for exact values.

?check | What is `"even" if 7 % 2 == 0 else "odd"`? | "even" | "odd" | True | It is an error | 1 | 7 % 2 is 1, so the condition is False and the expression gives "odd".

---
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

?check | Which is the best use of `a if cond else b`? | Choosing between three or more labels | A short two-way choice inside an f-string | Running different print statements in each case | Replacing every if statement in a program | 1 | The one-line form is an expression for a short choice between two values. More outcomes or actions read better as if/elif.

---
drill | inline

=== mistakes | Mistakes to watch for
- **`=` instead of `==`.** `if x = 5:` is a syntax error. One sign stores, two signs compare.
- **Missing colon or wrong indentation.** Every `if`, `elif` and `else` line ends with `:`, and its block is indented by 4 spaces.
- **`elif` conditions in the wrong order.** The first True branch wins, so put the most specific test first.
- **`if x == 1 or 2:`.** This is always True, because `2` alone is truthy. Write `if x == 1 or x == 2:` or `if x in (1, 2):`.
- **Comparing text without cleaning it.** `" Yes"` is not `"yes"`. Use `.strip().lower()` first.
- **`==` on decimals.** Compare with a tolerance or after rounding.
- **`if not reading:` when 0 is a valid reading.** Use `if reading is None:`.
- **Mixing `and` and `or` without brackets.** `and` binds first; add brackets to show the meaning.
- **Risky test before a guard.** Put `x != 0` before `y / x` so short-circuiting protects you.
- **Wrong elif order.** Test the most specific or most severe case first.
- **elif when both can apply.** Use separate ifs for independent checks.
- **`if value:` when 0 is valid.** Use `is None` for missing data.
- **`if text:` for blank input.** A string of spaces is truthy; use `text.strip()`.

=== summary | Summary
| Task | Code |
|---|---|
| compare | `==`, `!=`, `<`, `<=`, `>`, `>=`, `in`, `a < x <= b` |
| combine | `and`, `or`, `not`, brackets for clarity |
| two ways | `if cond:` … `else:` … |
| many ways | `if` … `elif` … `elif` … `else` (first True wins) |
| empty or missing | `if not items:`, `if x is None:`, `name or "default"` |
| one line | `a if cond else b` |
| exact options | `match value:` `case 1:` … `case _:` |

**Interview questions.** *What is short-circuit evaluation?* `and` stops at the first False and `or` at the first True, so later parts may never run; it is used to avoid errors such as dividing by zero. *What is the difference between `==` and `is`?* `==` compares values, `is` checks whether two names are the same object; use `is` only for `None`. *Which values are falsy?* False, None, zero numbers, empty strings and empty collections.
| chained comparisons | `18 <= age < 65`; never `42 == "42"` |
| precedence | `not`, then `and`, then `or`; short-circuit from the left |
| blocks | four-space indentation; guard clauses return early |
| choosing | elif picks one branch; separate ifs can all run; `match`/`case` for fixed values |
| missing vs zero | `is None` when 0 is a real value; `text.strip()` for blank text |

=== exam | Conditions exam
You have studied every part of conditions. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: emergency triage
Put everything together. An emergency room sorts arriving patients by how urgent they are. Write the functions below in the editor.

1. `fever(temp)`: return `"high"` for 39.0 °C or more, `"mild"` for 37.5 up to 39, `"none"` below 37.5.
2. `priority(temp, hr, conscious)`: `hr` is heart rate. Return `1` (see now) if the patient is not conscious, or the heart rate is above 130 or below 40. Return `2` if the fever is `"high"` or the heart rate is above 110. Otherwise return `3`.
3. `label(p)`: return `"red"` for priority 1, `"yellow"` for 2, `"green"` for 3, and `"unknown"` for anything else.
4. `fee(age, priority)`: priority 1 is always free (`0`). Otherwise children under 12 and adults 65 or older pay `200`, everyone else pays `500`.
5. `check_in(name, temp)`: `name` may be an empty string or have extra spaces. Return `"Unknown patient"` when it is empty after removing spaces, otherwise the name with spaces removed. If `temp` is `None`, add `" (no temperature)"` to the end.

project | triage
<!-- deepened -->
