=== why | What a program is
A **program** is a list of instructions that a computer follows exactly, one after another. Python is a language for writing those instructions so that people can read them too. Data scientists use it to clean data, run statistics, train models and make charts; it is the most used language in data work.

Here is a complete Python program. Press **Run**: your browser runs it and shows what it prints underneath.

```python
print("Hello, I am learning Python")
print(2 + 3)
```

Every code box in this course is like that: you can change the code, run it again, and see what happens. Breaking things on purpose is one of the fastest ways to learn, and **Undo my changes** brings the original back.

?check | In what order does Python run the lines of a program? | All of the lines at the same time | Top to bottom, one at a time | From the bottom line up to the top | In a random order each time | 1 | Python runs one line, then the next, from the top of the file to the bottom.

=== print | Showing output with print
`print` shows a value on the screen. Text goes in quotes; numbers do not:

```python
print("Clinic opens at 9")
print(42)
print("Patients today:", 18)
print("Ward", "B2", "has", 4, "free beds")
```

!def Function call | `print(...)` is a **call**: the name of a function followed by brackets with the values it should work on, separated by commas. `print` shows each value with a space between them, then moves to a new line.

---
`print` has two useful options. `sep` changes what goes between the values, and `end` changes what goes at the end instead of a new line:

```python
print("2026", "12", "26", sep="-")
print("Loading", end="...")
print("done")
print()                      # an empty line
print("Line one\nLine two")  # \n inside text starts a new line
```

---
A **comment** starts with `#`. Python ignores everything after it on that line. Use comments to explain *why* the code does something, for the next person who reads it, which is often you in three months:

```python
# Price per box from the 2026 supplier list
price = 450
print(price * 3)   # three boxes
```

?check | What does `print("a", "b", sep="")` show? | a b | ab | a,b | "a" "b" | 1 | sep="" puts nothing between the values, so they are shown joined: ab.

---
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

?check | A program prints two lines and then shows a NameError. What does that tell you? | Nothing ran at all, because of the error | Earlier lines ran; a later one failed | The error must be in the very first line | The program has a SyntaxError somewhere | 1 | Python runs line by line, so lines before a runtime error have already run. A SyntaxError would stop it before anything printed.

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

---
drill | print

=== math | Python as a calculator
Python does arithmetic with the usual signs, plus a few that are new:

```python
print(7 + 3, 7 - 3, 7 * 3)
print(7 / 2)       # division always gives a decimal
print(7 // 2)      # whole-number division: how many full times
print(7 % 2)       # remainder
print(2 ** 10)     # power
```

!def Operators | `+ - *` add, subtract and multiply. `/` divides and gives a decimal. `//` divides and drops the remainder. `%` gives the remainder. `**` raises to a power.

---
`//` and `%` answer everyday questions. A clinic has 50 masks and packs them in boxes of 12: how many full boxes, and how many left over? Or: how many hours and minutes is 135 minutes?

```python
masks = 50
print(masks // 12, "full boxes,", masks % 12, "left over")
minutes = 135
print(minutes // 60, "h", minutes % 60, "min")
print(17 % 2 == 1)    # an odd number leaves remainder 1
```

---
Two built-in helpers you will use constantly: `round` and `abs`. Decimals in computers are stored in binary, so tiny rounding errors appear; `round` cleans them for display:

```python
print(0.1 + 0.2)
print(round(0.1 + 0.2, 2))
print(round(1234.5678, 1))
print(abs(-12))
print(max(3, 9, 4), min(3, 9, 4))
```

?check | What is `17 % 5`? | 3.4 | 3 | 2 | 12 | 2 | 17 is 3 fives (15) with 2 left over, and % gives the left-over part.

---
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

?check | Why does `0.1 + 0.2 == 0.3` give False? | Python has a bug when adding decimals | 0.1 and 0.2 are stored only approximately | == does not work on decimal numbers at all | 0.3 is too small a number to store exactly | 1 | Most decimal fractions cannot be stored exactly in binary, so the sum is very slightly off. Use math.isclose or round before comparing.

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

?check | A nurse needs 50 bandages and they come in packs of 12. Which gives the number of packs to order? | `50 // 12`, the whole number of packs | `math.ceil(50 / 12)` | `round(50 / 12)`, the nearest number | `50 % 12`, the remainder | 1 | 50 / 12 is about 4.17; you need 5 packs. ceil always rounds up. // gives only the 4 full packs, and round would also give 4.

---
drill | math

=== order | Order of operations
Python follows the same order as school maths: brackets first, then powers, then `* / // %`, then `+ -`. Operations of the same level go left to right:

```python
print(2 + 3 * 4)
print((2 + 3) * 4)
print(2 ** 3 ** 2)    # powers go right to left: 2 ** 9
print(10 - 4 - 3)
print(100 / 10 / 2)
```

!def Precedence | The order in which Python works out the parts of an expression: brackets, then `**`, then `* / // %`, then `+ -`. When in doubt, add brackets: they cost nothing and make your meaning clear.

---
Real formulas need brackets in the right places. The average of three readings is the sum divided by three, so the sum must be in brackets:

```python
a, b, c = 72, 95, 64
wrong = a + b + c / 3
right = (a + b + c) / 3
print(wrong, round(right, 1))
weight, height = 70, 1.75
print(round(weight / height ** 2, 1))   # BMI: power first, then divide
```

?check | What is `2 + 3 * 4 ** 2`? | 400 | 50 | 80 | 22 | 1 | Power first: 4 ** 2 is 16. Then 3 * 16 is 48. Then 2 + 48 is 50.

---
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

---
drill | order

=== mistakes | Mistakes to watch for
- **Missing quotes or brackets.** `print(Hello)` looks for a name called Hello; `print("Hello"` is missing a bracket. Both stop with an error.
- **Capital letters.** Python is case-sensitive: `Print("hi")` is an error.
- **Expecting `/` to give a whole number.** `6 / 3` is `2.0`. Use `//` for whole-number division.
- **Forgetting brackets in formulas.** `a + b / 2` divides only b.
- **Trusting long decimals.** `0.1 + 0.2` is `0.30000000000000004`; round for display.
- **Mixing text and numbers.** `"42" + 8` raises a TypeError; `"42" + "8"` gives "428".
- **Reading a traceback from the top.** The last line names the error; start there.
- **`-3 ** 2`** is −9; write `(-3) ** 2` for 9.
- **`//` when you need to round up.** Use `math.ceil(a / b)` for "how many boxes".
- **Comparing floats with `==`.** Use `math.isclose` or round first.

=== summary | Summary
| Task | Code |
|---|---|
| show something | `print("text", 42)`, `print(a, b, sep="-", end="")` |
| new line inside text | `"one\ntwo"` |
| comment | `# explains why` |
| arithmetic | `+ - * / // % **` |
| helpers | `round(x, 2)`, `abs(x)`, `max(a, b)`, `min(a, b)` |
| order | brackets, `**`, `* / // %`, `+ -` |

**Interview questions.** *What is the difference between `/` and `//`?* `/` always gives a decimal; `//` gives the whole part of the division. *How do you test whether a number is even?* `n % 2 == 0`. *Why is `0.1 + 0.2` not exactly `0.3`?* Computers store decimals in binary, which cannot hold most decimal fractions exactly.
| more number tools | `type(x)`, `import math`, `math.sqrt`, `math.ceil`, `math.floor`, `math.isclose`; `1.5e6`; `1_000_000` |
| errors | SyntaxError stops before running; runtime errors stop at their line; read tracebacks from the bottom |

=== exam | Running Python exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the clinic day calculator
Put everything together. Write these small functions; each one is a single calculation, written as `return` followed by the formula. (You will learn functions properly in lesson 9: for now, put your formula after `return`.)

1. `boxes(items, per_box)`: how many **full** boxes the items fill.
2. `left_over(items, per_box)`: how many items are left after filling full boxes.
3. `hours_minutes(minutes)`: return the text such as `"2 h 15 min"` for 135 minutes. Use `f"{h} h {m} min"` with the right `h` and `m`.
4. `average3(a, b, c)`: the average of three numbers, rounded to 1 decimal.
5. `bmi(weight, height)`: weight divided by height squared, rounded to 1 decimal.
6. `is_even(n)`: `True` when `n` is even.

project | day
<!-- deepened -->
