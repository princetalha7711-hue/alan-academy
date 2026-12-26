@@ print
**How Python reads your code.** When you press Run, a program called the **interpreter** reads your code from the top. For each line it first checks that the line is valid Python (the *syntax*), then carries it out. Two kinds of problem stop it:

| Problem | When it is found | Example |
|---|---|---|
| **SyntaxError** | before anything runs: the code is not valid Python | a missing quote or bracket |
| **runtime error** | while running, at the line that fails | `print(10 / 0)`, a name that does not exist |

Lines before a runtime error have already run, which is why you can see some output and then an error. Try it: the first line prints, the second fails, and the third never runs.

```python
print("Ward A1 opened")
print(10 / 0)
print("this line is never reached")
```

The message at the bottom is a **traceback**. Read it from the **last line up**: the last line names the error (`ZeroDivisionError: division by zero`), and the line above it shows where it happened. Lesson 10 is all about errors; for now, the habit to build is: *read the last line first*.

```anim How the interpreter runs a program line by line
lines = ["print('Ward A1 opened')", "print(10 / 0)", "print('never reached')"]
F("Python starts at the top of the program.", T("\n".join(lines)), P("line", ["1", "2", "3"], hl=[(0, 0)]), P("output", ["Ward A1 opened"], mark=True))
F("Line 1 ran and printed. Python moves to line 2.", T("\n".join(lines)), P("line", ["1", "2", "3"], hl=[(0, 1)]), P("output", ["Ward A1 opened"]))
F("Line 2 divides by zero, which has no answer. Python stops with a ZeroDivisionError and shows a traceback.", T("ZeroDivisionError: division by zero"), P("line", ["1", "2", "3"], hl=[(0, 1)]), P("output", ["Ward A1 opened", "ZeroDivisionError"], hl=[(0, 1)]))
F("Line 3 never runs. Everything before the error has already happened; nothing after it does.", T("\n".join(lines)), P("line", ["1", "2", "3"], ghost=[(0, 2)]), P("output", ["Ward A1 opened", "ZeroDivisionError"]))
```

?check | A program prints two lines and then shows a NameError. What does that tell you? | Nothing ran, because of the error | The first lines ran, then a later line failed | The error is in the first line | The program has a SyntaxError | 1 | Python runs line by line, so lines before a runtime error have already run. A SyntaxError would stop it before anything printed.

---
**Text in quotes.** Text in Python is called a **string**. Single quotes `'...'` and double quotes `"..."` mean the same; use the other kind when the text contains a quote. Three quotes `"""..."""` let text run over several lines.

```python
print('Ward A1')
print("Patient's room")             # an apostrophe inside double quotes
print('She said "rest" today')      # double quotes inside single quotes
print("""Clinic hours:
Mon-Fri 9 to 5
Sat 9 to 1""")
print("Tab\tseparated", "back\\slash")   # \t is a tab, \\ is one backslash
```

The backslash starts an **escape**: `\n` new line, `\t` tab, `\\` a real backslash, `\"` a quote inside double quotes. That is why Windows file paths are often written with `r"..."` (a *raw* string) in data code: `r"C:\data\new.csv"` would otherwise read `\n` as a new line.

Python also separates **values** from **text that looks like values**: `"42"` (in quotes) is text, `42` is a number. `print` shows both the same way, but they behave very differently, which lesson 2 explores.

```python
print(42 + 8)
print("42" + "8")      # joining text, not adding
print("42" * 3)        # repeating text
```

?check | What does `print("5" + "5")` show? | 10 | 55 | "5" "5" | an error | 1 | Both values are text, and + joins text, so the result is the text 55.

@@ math
**Two kinds of number.** Python has whole numbers, called **int** (integer), and numbers with a decimal point, called **float** (floating point). Any `/` division gives a float, and a float anywhere in a calculation makes the result a float:

```python
print(7 + 2, type(7 + 2))
print(7 / 2, type(7 / 2))
print(6 / 3)           # 2.0, still a float
print(3 + 0.5)         # an int plus a float is a float
print(10 * 1.0)
```

Python's ints have **no size limit**: they grow as large as you need, which is not true in most languages (or in NumPy, as you will see in lesson 13). Floats are limited to about 15 to 17 significant digits; very large and very small floats print in **scientific notation**, where `e` means "times ten to the power":

```python
print(2 ** 100)                 # an exact whole number
print(2.0 ** 100)               # a float: approximate, in scientific notation
print(1.5e6, 2.5e-3)            # 1,500,000 and 0.0025
print(1_000_000 + 1)            # underscores make long numbers readable
```

---
**Why 0.1 + 0.2 is not 0.3.** Computers store floats in **binary** (base 2). Just as 1/3 cannot be written exactly in decimal (0.3333...), 0.1 cannot be written exactly in binary. The stored value is a tiny bit off, and the small errors can show up after a calculation:

```python
print(0.1 + 0.2)
print(0.1 + 0.2 == 0.3)
print(round(0.1 + 0.2, 10) == 0.3)
print(f"{0.1:.20f}")            # what is really stored for 0.1
import math
print(math.isclose(0.1 + 0.2, 0.3))
```

This is not a Python bug; every language that uses standard floats behaves the same way. Two rules follow. **Round when you display** a result. **Never compare floats with `==`**; use `math.isclose` or compare the rounded values. For money, many systems store whole numbers of the smallest unit (paisa, cents) instead of decimals.

```anim The same division in whole numbers and in floats
F("17 patients are shared between 5 nurses. `/` gives the exact share as a decimal.", T("17 / 5"), P("17 / 5", 3.4, mark=True))
F("`//` gives the whole number of patients each nurse gets: 3.", T("17 // 5"), P("17 // 5", 3, hl=True))
F("`%` gives the patients left over after that: 17 − 3 × 5 = 2.", T("17 % 5"), P("17 // 5", 3), O("×5 +"), P("17 % 5", 2, hl=True), O("= 17"))
F("Together they always rebuild the original: 5 × (17 // 5) + 17 % 5 == 17.", T("5 * (17 // 5) + 17 % 5   # 17"), P("check", 5 * (17 // 5) + 17 % 5, mark=True))
```

?check | Why does `0.1 + 0.2 == 0.3` give False? | Python adds decimals incorrectly | 0.1 and 0.2 are stored as binary approximations | == does not work on numbers | 0.3 is too small to store | 1 | Most decimal fractions cannot be stored exactly in binary, so the sum is very slightly off. Use math.isclose or round before comparing.

---
**The math module.** Python's built-in `math` module adds square roots, rounding up and down, logarithms and constants. You **import** it once at the top of a program (lesson 11 explains modules):

```python
import math
print(math.sqrt(144))
print(math.ceil(4.1), math.floor(4.9))     # always up, always down
print(math.pi, round(math.pi, 4))
print(math.log10(1000), math.log(math.e))
print(math.ceil(50 / 12), "boxes needed")   # a part-full box still counts
```

`math.ceil` answers questions like "how many boxes do I need for 50 masks, 12 per box?": 50 / 12 is 4.17, and you need 5 boxes, not 4. Compare it with `50 // 12`, which gives 4 *full* boxes.

**Rounding to even.** `round` sends exact halves to the nearest **even** number: `round(2.5)` is 2 and `round(3.5)` is 4. This "banker's rounding" stops totals drifting upwards when many halves are rounded. It surprises people who learned "halves go up" at school.

```python
print(round(0.5), round(1.5), round(2.5), round(3.5))
print(round(2.675, 2))       # 2.67: the stored value is just below 2.675
```

?check | A nurse needs 50 bandages and they come in packs of 12. Which gives the number of packs to order? | `50 // 12` | `math.ceil(50 / 12)` | `round(50 / 12)` | `50 % 12` | 1 | 50 / 12 is about 4.17; you need 5 packs. ceil always rounds up. // gives only the 4 full packs, and round would also give 4.

@@ order
**Watching Python work out an expression.** Python evaluates an expression step by step, always doing the highest-priority operation first. Following the steps by hand is the surest way to read a formula correctly:

```anim Step by step: 2 + 3 * 4 ** 2 - 6 / 3
F("The expression. Python looks for the highest-priority operation: the power.", T("2 + 3 * 4 ** 2 - 6 / 3"), P("expression", ["2", "+", "3", "*", "4 ** 2", "-", "6 / 3"], hl=[(0, 4)]))
F("4 ** 2 is 16. Next come * and /, worked from left to right: first 3 * 16.", T("2 + 3 * 16 - 6 / 3"), P("expression", ["2", "+", "3 * 16", "-", "6 / 3"], hl=[(0, 2)]))
F("3 * 16 is 48. Then 6 / 3 is 2.0 (a float, because / always gives a float).", T("2 + 48 - 6 / 3"), P("expression", ["2", "+", "48", "-", "6 / 3"], hl=[(0, 4)]))
F("Only + and − are left, worked left to right: 2 + 48 is 50.", T("2 + 48 - 2.0"), P("expression", ["2 + 48", "-", "2.0"], hl=[(0, 0)]))
F("50 − 2.0 is 48.0. The result is a float because one step produced a float.", T("50 - 2.0   # 48.0"), P("result", 48.0, mark=True))
```

```python
print(2 + 3 * 4 ** 2 - 6 / 3)
print(-3 ** 2)          # the power happens before the minus: -(3 ** 2)
print((-3) ** 2)
print(10 - 2 - 3, 10 - (2 - 3))   # left to right unless brackets say otherwise
print(2 * 3 % 4)        # * and % have the same level: left to right
```

The second line is a common surprise: `-3 ** 2` is −9, because the power binds tighter than the minus sign. Put brackets round negative numbers you want to raise to a power.

---
**Writing real formulas.** Turn a written formula into Python one piece at a time, and add brackets around every numerator and denominator. Three examples from health data:

```python
# Mean arterial pressure: (systolic + 2 × diastolic) / 3
sys_bp, dia_bp = 120, 80
print(round((sys_bp + 2 * dia_bp) / 3, 1))
# Percentage change from last month
last, now = 480, 552
print(round((now - last) / last * 100, 1), "%")
# Celsius to Fahrenheit: F = C × 9/5 + 32
c = 37.5
print(c * 9 / 5 + 32)
```

Long formulas are easier to check when split into named steps (lesson 2 covers names properly):

```python
weight, height_cm = 82, 180
height_m = height_cm / 100
bmi = weight / height_m ** 2
print(round(bmi, 1))
```

?check | Which line computes the mean arterial pressure (sys + 2 × dia) / 3? | `sys + 2 * dia / 3` | `(sys + 2 * dia) / 3` | `(sys + 2) * dia / 3` | `sys + (2 * dia / 3)` | 1 | The whole sum must be divided by 3, so it needs brackets. Inside them, * comes before + as wanted.

@@ mistakes
- **Mixing text and numbers.** `"42" + 8` raises a TypeError; `"42" + "8"` gives "428".
- **Reading a traceback from the top.** The last line names the error; start there.
- **`-3 ** 2`** is −9; write `(-3) ** 2` for 9.
- **`//` when you need to round up.** Use `math.ceil(a / b)` for "how many boxes".
- **Comparing floats with `==`.** Use `math.isclose` or round first.

@@ summary
| more number tools | `type(x)`, `import math`, `math.sqrt`, `math.ceil`, `math.floor`, `math.isclose`; `1.5e6`; `1_000_000` |
| errors | SyntaxError stops before running; runtime errors stop at their line; read tracebacks from the bottom |
