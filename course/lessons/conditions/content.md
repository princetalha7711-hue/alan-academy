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
drill | inline

=== mistakes | Mistakes to watch for
- **`=` instead of `==`.** `if x = 5:` is a syntax error. One sign stores, two signs compare.
- **Missing colon or wrong indentation.** Every `if`, `elif` and `else` line ends with `:`, and its block is indented by 4 spaces.
- **`elif` conditions in the wrong order.** The first True branch wins, so put the most specific test first.
- **`if x == 1 or 2:`.** This is always True, because `2` alone is truthy. Write `if x == 1 or x == 2:` or `if x in (1, 2):`.
- **Comparing text without cleaning it.** `" Yes"` is not `"yes"`. Use `.strip().lower()` first.
- **`==` on decimals.** Compare with a tolerance or after rounding.
- **`if not reading:` when 0 is a valid reading.** Use `if reading is None:`.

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
