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
drill | order

=== mistakes | Mistakes to watch for
- **Missing quotes or brackets.** `print(Hello)` looks for a name called Hello; `print("Hello"` is missing a bracket. Both stop with an error.
- **Capital letters.** Python is case-sensitive: `Print("hi")` is an error.
- **Expecting `/` to give a whole number.** `6 / 3` is `2.0`. Use `//` for whole-number division.
- **Forgetting brackets in formulas.** `a + b / 2` divides only b.
- **Trusting long decimals.** `0.1 + 0.2` is `0.30000000000000004`; round for display.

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
