=== why | Why loops exist
Computers are useful because they repeat work without getting tired. A loop runs the same lines again and again: once for every patient in a list, once for every day of the month, or until a condition changes. Without loops you would copy the same line hundreds of times, and the code would break the day the data grew.

```python
readings = [72, 95, 64, 130, 88]
for hr in readings:
    if hr > 120:
        print(hr, "too fast")
    else:
        print(hr, "ok")
print("checked", len(readings), "readings")
```

The indented lines run five times, once per reading. The last line runs once, after the loop ends.

?check | In the example, how many times does `print("checked", ...)` run? | 5 | 1 | 0 | 6 | 1 | It is not indented under the for, so it runs once, after the loop has finished.

=== forloop | The for loop
A `for` loop takes each item of a collection in turn, puts it in a name, and runs the block:

```python
for city in ["Lahore", "Karachi", "Quetta"]:
    print("Delivering to", city)

for letter in "PK301":
    print(letter)
```

!def for loop | `for name in collection:` runs the indented block once per item, with `name` set to the current item. It works on anything you can go through item by item: lists, tuples, strings, sets, dictionaries, files and ranges.

---
The loop name is an ordinary variable: after the loop it still holds the last item. Pick a clear singular name (`for patient in patients`) so the code reads like English.

Looping over a dictionary gives its keys; use `.items()` for both key and value:

```python
stock = {"insulin": 12, "warfarin": 3}
for med, boxes in stock.items():
    print(med, "has", boxes, "boxes")
```

?check | After `for x in [4, 8, 15]: pass`, what is `x`? | 4 | 15 | None | NameError | 1 | The loop name keeps the last value it was given, 15.

---
drill | forloop

=== range | Counting with range
`range` makes a sequence of whole numbers, which is how you repeat something a set number of times or step through positions:

```python
for i in range(3):
    print("dose", i)
print(list(range(2, 7)))
print(list(range(0, 20, 5)))
print(list(range(10, 0, -3)))
```

!def range | `range(stop)` counts 0, 1, … up to but not including `stop`. `range(start, stop)` starts elsewhere, and `range(start, stop, step)` jumps by `step`, which may be negative.

---
Like slicing, the stop value is **not** included: `range(1, 5)` is 1, 2, 3, 4. To count from 1 to 10, write `range(1, 11)`.

A real example: a loan of 120,000 rupees paid back at 10,000 a month. How much is left after each month?

```python
left = 120000
for month in range(1, 13):
    left -= 10000
    if month % 3 == 0:
        print("after month", month, ":", left)
```

?check | What is `list(range(1, 10, 3))`? | [1, 4, 7, 10] | [1, 4, 7] | [3, 6, 9] | [1, 3, 6, 9] | 1 | Start at 1, add 3 each time, stop before 10: 1, 4, 7.

---
drill | range

=== while | The while loop
A `while` loop repeats **as long as** a condition is True. Use it when you do not know in advance how many times you will repeat:

```python
balance = 10000
months = 0
while balance < 20000:
    balance = balance * 1.05      # 5% growth per month
    months += 1
print(months, "months, balance", round(balance))
```

!def while loop | `while condition:` checks the condition, runs the block if it is True, then checks again. It stops the first time the condition is False. Something inside the loop must change the condition, or it never stops.

---
Forgetting to change the condition gives an **infinite loop**: the program runs forever. Here, if you removed `stock -= 3`, it would never end:

```python
stock = 10
days = 0
while stock > 0:
    stock -= 3
    days += 1
print("runs out after", days, "days; left:", stock)
```

Ask yourself two questions about every `while` loop: what makes the condition False, and does the block move towards it?

?check | `n = 1` then `while n < 20: n = n * 3`. What is `n` afterwards? | 9 | 20 | 27 | 18 | 2 | n goes 1, 3, 9, 27. When it is 27 the condition 27 < 20 is False, so the loop stops.

---
drill | while

=== control | break, continue and else
`break` leaves the loop at once. `continue` skips the rest of this round and goes to the next item:

```python
for hr in [72, 88, 140, 95]:
    if hr > 130:
        print("ALARM at", hr)
        break
    print("ok", hr)

for t in [36.8, None, 38.2, None, 37.1]:
    if t is None:
        continue           # sensor gap: skip it
    print("temperature", t)
```

!def break and continue | `break` stops the whole loop immediately. `continue` stops only the current round and moves on to the next item. Both work in `for` and `while` loops.

---
A loop can have an `else` block. It runs only if the loop finished **without** a `break`. It answers "I searched and found nothing":

```python
donors = ["A+", "O+", "B-", "AB+"]
for blood in donors:
    if blood == "O-":
        print("found an O- donor")
        break
else:
    print("no O- donor today")
```

`while True:` with a `break` inside is a common way to loop until something happens, such as a valid answer.

?check | `for x in [1, 2, 3]:` `if x == 2: continue` then `print(x)`. What prints? | 1, 2 and 3 | 1 and 3 | only 1 | only 3 | 1 | continue skips the print for 2 only; the loop goes on to 3.

---
drill | control

=== accum | Totals, counts and the best so far
Most loops in data work follow one pattern: **set up** a result before the loop, **update** it inside, and **use** it after.

```python
sales = [120, 95, 160, 140, 80]
total = 0
best = sales[0]
over_100 = 0
for s in sales:
    total += s
    if s > best:
        best = s
    if s > 100:
        over_100 += 1
print(total, best, over_100, total / len(sales))
```

!def Accumulator | A variable that collects a result across a loop: a running total starting at 0, a count starting at 0, a list starting empty, or the best value seen so far starting at the first item.

---
Python has built-in shortcuts for the simplest cases, and you should use them once you understand the loop behind them:

```python
sales = [120, 95, 160, 140, 80]
print(sum(sales), max(sales), min(sales))
print(sum(1 for s in sales if s > 100))
big = [s for s in sales if s > 100]
print(big)
```

Write the loop yourself when the update is more than one step: a running balance with fees, the longest streak of rising sales, or a total that resets each month.

```python
temps = [37.1, 37.6, 38.2, 38.9, 37.0, 38.1, 38.4]
streak = longest = 0
for t in temps:
    streak = streak + 1 if t >= 37.5 else 0
    longest = max(longest, streak)
print("longest fever streak:", longest, "readings")
```

?check | `t = 0` then `for x in [2, 5, 1]: t = t + x * 2`. What is `t`? | 8 | 16 | 10 | 5 | 1 | Each item is doubled and added: 4 + 10 + 2 = 16.

---
drill | accum

=== enumzip | enumerate, zip and nested loops
`enumerate` gives the position with each item; `zip` walks two or more lists side by side:

```python
queue = ["Ayesha", "Bilal", "Chen"]
for place, name in enumerate(queue, start=1):
    print(place, name)

names = ["Ayesha", "Bilal", "Chen"]
ages = [34, 58, 71]
for n, a in zip(names, ages):
    print(n, "is", a)
```

!def enumerate and zip | `enumerate(items, start=0)` gives `(position, item)` pairs. `zip(a, b)` gives `(a_item, b_item)` pairs and stops at the shorter list.

---
A loop inside a loop runs the inner block once for every combination. With 3 wards and 4 days, the inner line runs 12 times:

```python
wards = {"A1": [3, 1, 0, 2], "B2": [0, 0, 1, 4], "C3": [2, 2, 2, 2]}
for ward, free in wards.items():
    total = 0
    for f in free:
        total += f
    print(ward, "free bed-days:", total)
```

Nested loops get slow fast: a loop of 1,000 inside a loop of 1,000 is a million rounds. When you only need to look something up, a dictionary or set is much faster than an inner loop.

?check | How many times does the inner line run in `for i in range(3):` `for j in range(4):` `print(i, j)`? | 7 | 12 | 34 | 16 | 1 | The inner loop runs 4 times for each of the 3 outer rounds: 3 × 4 = 12.

---
drill | enumzip

=== mistakes | Mistakes to watch for
- **Off by one with `range`.** `range(1, 10)` stops at 9. Add one to the stop value to include it.
- **A `while` loop that never ends.** Make sure the block changes something the condition depends on.
- **Changing a list while looping over it.** Removing items inside `for x in items` skips items. Build a new list instead.
- **Resetting the accumulator inside the loop.** `total = 0` must come before the loop, not inside it.
- **Wrong indentation.** A line indented under the loop runs every round; a line not indented runs once after.
- **`for i in range(len(items))` when you just need the items.** Loop over the items directly, or use `enumerate` when you need positions too.
- **An inner loop just to search.** Use `in` on a set or a dictionary lookup instead.

=== summary | Summary
| Task | Code |
|---|---|
| each item | `for x in items:` |
| key and value | `for k, v in d.items():` |
| a number of times | `for i in range(n):`, `range(start, stop, step)` |
| until a condition | `while cond:` |
| leave or skip | `break`, `continue`, `for … else` |
| totals | `total = 0` before, `total += x` inside, or `sum(items)` |
| position | `for i, x in enumerate(items, start=1):` |
| side by side | `for a, b in zip(xs, ys):` |

**Interview questions.** *When do you use `while` instead of `for`?* When you do not know how many rounds you need, only when to stop. *What does `else` on a loop do?* It runs when the loop ends without `break`, which is handy for searches. *How do you loop over two lists together?* With `zip`; it stops at the shorter one.

=== exam | Loops exam
You have studied every part of loops. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the savings planner
Put everything together. A family wants to plan their savings. Write the functions below in the editor. Do not change the lists you are given.

1. `months_to_goal(start, monthly, goal)`: start with `start` rupees and add `monthly` each month. Return how many months it takes to reach at least `goal` (0 if already there).
2. `with_interest(start, rate, months)`: return the balance after `months` months when it grows by `rate` per cent each month, rounded to 2 decimals.
3. `spending(expenses)`: `expenses` is a list of `(category, amount)` pairs. Return a dictionary from category to total amount.
4. `first_overspend(expenses, limit)`: return the position (from 1) of the first expense whose amount is above `limit`, or `None` if there is none.
5. `best_streak(balances)`: return the length of the longest run of months in which the balance went **up** compared with the month before. `[100, 120, 130, 90, 95]` gives 2.

project | savings
