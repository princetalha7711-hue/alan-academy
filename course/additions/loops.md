@@ forloop
**Tracing a loop.** The best way to understand any loop is to write a **trace table**: one row per round, showing the loop variable and every variable that changes. Programmers do this on paper when a loop misbehaves.

```anim A trace table for a for loop
F("The loop adds each bill to a total. Before it starts, total is 0.", T("total = 0\nfor bill in [1500, 2200, 900]:\n    total += bill"), P("round", ["start"]), P("bill", ["-"]), P("total", [0]))
F("Round 1: bill is the first item, 1500. total becomes 0 + 1500.", T("total += bill"), P("round", ["start", "1"]), P("bill", ["-", 1500], hl=[(0, 1)]), P("total", [0, 1500], mark=[(0, 1)]))
F("Round 2: bill is 2200. total becomes 1500 + 2200 = 3700.", T("total += bill"), P("round", ["start", "1", "2"]), P("bill", ["-", 1500, 2200], hl=[(0, 2)]), P("total", [0, 1500, 3700], mark=[(0, 2)]))
F("Round 3: bill is 900; total is 4600. The list has no more items, so the loop ends and the next line runs.", T("print(total)   # 4600"), P("round", ["start", "1", "2", "3"]), P("bill", ["-", 1500, 2200, 900], hl=[(0, 3)]), P("total", [0, 1500, 3700, 4600], mark=[(0, 3)]))
```

```python
total = 0
for bill in [1500, 2200, 900]:
    total += bill
    print("after", bill, "total is", total)
print("final", total)
```

---
**A for loop works on anything you can go through item by item**: lists, strings (character by character), ranges, the lines of a file, the keys of a dictionary, and more. Such things are called **iterables**.

```python
for ch in "B2-07":
    print(ch, ch.isdigit())
for ward in ("A1", "B2"):
    print("checking", ward)
beds = {"A1": 3, "B2": 0}
for ward in beds:                 # a dictionary gives its keys
    print(ward, beds[ward])
```

The loop variable is an ordinary variable. After the loop it keeps the **last** value, and changing it inside the loop does not change the list:

```python
doses = [100, 200, 300]
for d in doses:
    d = d * 2                    # changes only the name d, not the list
print(doses, d)
for i in range(len(doses)):
    doses[i] = doses[i] * 2      # change the list through its positions
print(doses)
```

The second loop shows the right way to change a list in place: go through the positions. Even better is usually to build a **new** list, with a comprehension (next page).

?check | `nums = [1, 2, 3]`, then `for n in nums: n = n * 10`. What is `nums`? | [10, 20, 30] | [1, 2, 3] | [1, 2, 3, 10, 20, 30] | an error | 1 | n is only a name for each item in turn; assigning to it does not change the list.

---
**Comprehensions: a loop that builds a list.** The pattern "start an empty list, loop, append" is so common that Python has a short form for it, the **list comprehension**: `[expression for item in items if condition]`. Read it as "the expression, for every item, keeping those where the condition holds".

```python
temps = [36.8, 38.4, 37.1, 39.2, 38.0]
fever = []
for t in temps:
    if t >= 38:
        fever.append(t)
print(fever)
print([t for t in temps if t >= 38])                 # the same, in one line
print([round(t * 9 / 5 + 32, 1) for t in temps])     # change every item
print(["fever" if t >= 38 else "ok" for t in temps]) # choose per item
print({t: t >= 38 for t in temps})                   # a dictionary comprehension
print(sum(t >= 38 for t in temps))                   # count without building a list
```

Use comprehensions for short, simple transformations. When the logic needs several steps or prints, a normal loop is clearer.

?check | What is `[n * 2 for n in [1, 2, 3, 4] if n % 2 == 0]`? | [2, 4, 6, 8] | [4, 8] | [2, 4] | [1, 2, 3, 4] | 1 | Only the even numbers 2 and 4 are kept, and each is doubled: [4, 8].

@@ range
**range does not build a list.** `range(1_000_000)` takes almost no memory: it produces each number only when the loop asks for it. Wrap it in `list()` to see the numbers, and use `len()` to count them without looping.

```python
r = range(2, 20, 3)
print(list(r), len(r), r[0], r[-1])
print(list(range(10, 0, -2)))       # counting down: the step is negative
print(list(range(5, 1)))            # empty: you cannot reach 1 from 5 going up
print(9 in range(0, 10), 10 in range(0, 10))
```

**Counting with range** is how you do something a fixed number of times, or step through positions:

```python
for day in range(1, 8):
    print("day", day, end="  ")
print()
balance = 10_000
for month in range(12):
    balance *= 1.01                 # 1% a month
print(round(balance, 2))
```

```anim How range(start, stop, step) counts
F("`range(2, 14, 3)` starts at 2.", T("list(range(2, 14, 3))"), P("values", [2], hl=True))
F("It adds the step, 3, each time: 2, 5, 8, 11.", T("2 + 3, + 3, + 3"), P("values", [2, 5, 8, 11], hl=[(0, 3)]))
F("The next value would be 14, which is the stop. range never includes the stop, so it ends at 11.", T("14 is not included"), P("values", [2, 5, 8, 11, 14], ghost=[(0, 4)]))
F("With a negative step it counts down: `range(10, 0, -3)` gives 10, 7, 4, 1.", T("list(range(10, 0, -3))"), P("values", [10, 7, 4, 1], mark=np.ones(4, bool)))
```

?check | How many numbers does `range(3, 30, 5)` produce? | 5 | 6 | 27 | 30 | 1 | 3, 8, 13, 18, 23 and 28: six numbers. 33 would pass the stop of 30.

@@ while
**while is for "until something happens".** Use `for` when you know what you are looping over (a list, a range). Use `while` when you loop **until a condition changes**, and you do not know in advance how many rounds that takes: until the balance reaches a target, until a test passes, until the user types a valid answer.

```python
balance, target, month = 50_000, 100_000, 0
while balance < target:
    balance *= 1.012          # 1.2% a month
    month += 1
print(f"{month} months: Rs {balance:,.0f}")
```

Every while loop needs three parts, or it never ends: a variable that the condition tests, a **change** to that variable inside the loop, and a condition that the change eventually makes False.

```anim The three parts of a while loop
F("Doubling a culture of 100 cells until it passes 1,000. First, the starting value.", T("cells = 100"), P("cells", [100], hl=True))
F("The condition is checked before each round: 100 < 1000 is True, so the block runs and cells doubles to 200.", T("while cells < 1000:\n    cells *= 2"), P("cells", [100, 200], hl=[(0, 1)]))
F("400, then 800: each time the condition is checked again, and each time it is still True.", T("cells < 1000 → True"), P("cells", [100, 200, 400, 800], hl=[(0, 3)]))
F("800 doubles to 1600. Now 1600 < 1000 is False, so the loop stops. Without the doubling line, cells would stay 100 and the loop would never end.", T("cells < 1000 → False: stop"), P("cells", [100, 200, 400, 800, 1600], mark=[(0, 4)]))
```

---
**Infinite loops and safety limits.** If the change is missing or goes the wrong way, the loop runs forever (in this browser you would see the timeout message). A common safety habit is a **maximum number of rounds**:

```python
dose, rounds = 10, 0
while dose != 1 and rounds < 100:        # a cap stops a runaway loop
    dose = dose // 2 if dose % 2 == 0 else dose * 3 + 1
    rounds += 1
print(dose, "after", rounds, "rounds")
```

`while True:` with a `break` is the standard shape for "keep trying until it works", for example re-asking for valid input or retrying a request:

```python
attempts = ["abc", "", "-5", "72"]          # what a user typed, one try at a time
for_try = iter(attempts)
while True:
    text = next(for_try)
    if text.isdigit() and int(text) > 0:
        rate = int(text)
        break
    print(f"{text!r} is not a valid heart rate, asking again")
print("accepted", rate)
```

?check | Which situation needs a while loop rather than a for loop? | Printing each name in a list | Doubling an amount until it passes a target | Adding up the numbers 1 to 100 | Going through the lines of a file | 1 | You do not know in advance how many doublings it takes, so you loop while the condition holds.

@@ control
**break when you have found it.** Searching is the classic use of `break`: stop as soon as you find what you need, instead of checking the rest. The `else` of a loop runs only if the loop finished **without** a break, which is exactly the "not found" case:

```python
patients = ["P0012", "P0042", "P0077", "P0103"]
for pid in patients:
    if pid == "P0042":
        print("found", pid)
        break
else:
    print("not found")
for pid in patients:
    if pid == "P9999":
        print("found")
        break
else:
    print("P9999 not found")
```

```anim break stops the loop; continue skips one round
F("Looking for the first reading above 120 in a list.", T("for r in [88, 95, 131, 140, 102]:"), P("readings", [88, 95, 131, 140, 102]))
F("88 and 95 are checked and do not match, so the loop goes on.", T("if r > 120: ..."), P("readings", [88, 95, 131, 140, 102], ghost=[(0, 0), (0, 1)]))
F("131 is above 120: `break` stops the whole loop. 140 and 102 are never checked.", T("break"), P("readings", [88, 95, 131, 140, 102], hl=[(0, 2)], ghost=[(0, 3), (0, 4)]))
F("With `continue` instead, a round is skipped but the loop carries on: skipping readings below 100 still checks every item.", T("if r < 100: continue"), P("readings", [88, 95, 131, 140, 102], ghost=[(0, 0), (0, 1)], mark=[(0, 2), (0, 3), (0, 4)]))
```

---
**continue to skip bad data.** `continue` jumps straight to the next round. It keeps the main logic unindented by dealing with the exceptions first, just like guard clauses in an if:

```python
lines = ["72", "", "n/a", "95", "-4", "88"]
good = []
for text in lines:
    if not text.strip():
        continue                       # skip blank lines
    if not text.isdigit():
        print("skipping", repr(text))
        continue                       # skip non-numbers
    good.append(int(text))
print(good, sum(good) / len(good))
```

**pass** does nothing at all. Python needs at least one line in a block, so `pass` holds the place while you write the rest:

```python
for ward in ["A1", "B2"]:
    pass                 # to do: check the beds
print("done")
```

?check | When does a loop's `else` block run? | Every time the loop runs | Only when the loop ends without break | Only when break is used | Only when the list is empty | 1 | The else runs after the loop finishes normally. A break skips it, so else means "not found" in a search.

@@ accum
**Five accumulator patterns.** Most loops that compute something use one of these. Each starts with a value **before** the loop and updates it inside:

| Pattern | Start | Update | Example |
|---|---|---|---|
| total | `total = 0` | `total += x` | bill total |
| count | `n = 0` | `n += 1` (inside an if) | patients with fever |
| list | `out = []` | `out.append(x)` | readings above a limit |
| best so far | `best = None` | replace when better | highest reading, latest date |
| dictionary of counts | `counts = {}` | `counts[k] = counts.get(k, 0) + 1` | patients per ward |

```python
temps = [36.8, 38.4, 37.1, 39.2, 38.0]
total, n_fever, fever, hottest = 0, 0, [], None
for t in temps:
    total += t
    if t >= 38:
        n_fever += 1
        fever.append(t)
    if hottest is None or t > hottest:
        hottest = t
print(round(total / len(temps), 2), n_fever, fever, hottest)
print(sum(temps) / len(temps), max(temps))    # built-ins do the common ones for you
```

---
Starting "best so far" at `None` rather than 0 matters: if every value is negative, a start of 0 would wrongly win. With `None`, the first value always becomes the best. To remember **which** item was best, keep it alongside:

```python
names = ["Asha", "Bilal", "Chen"]
stays = [3, 12, 7]
best_name, best_stay = None, None
for name, stay in zip(names, stays):
    if best_stay is None or stay > best_stay:
        best_name, best_stay = name, stay
print(best_name, best_stay)
print(max(zip(stays, names)))       # the same with max: compares stays first
changes = [-3, -8, -1]
print(max(changes))                 # -1: a start of 0 would have been wrong
```

```anim Best so far: keep the largest seen
F("Finding the longest stay. best starts as None: nothing seen yet.", T("best = None"), P("stays", [3, 12, 7, 5]), P("best", ["None"]))
F("3: there is no best yet, so 3 becomes the best.", T("best = 3"), P("stays", [3, 12, 7, 5], hl=[(0, 0)]), P("best", [3], mark=True))
F("12 is larger than 3, so it replaces it.", T("12 > 3 → best = 12"), P("stays", [3, 12, 7, 5], hl=[(0, 1)]), P("best", [12], mark=True))
F("7 and 5 are not larger than 12, so best stays 12. After the loop, best is the maximum.", T("best = 12"), P("stays", [3, 12, 7, 5], ghost=[(0, 2), (0, 3)]), P("best", [12], mark=True))
```

?check | All values in a list are negative. Why start "best so far" at None, not 0? | None is faster than 0 | 0 would beat every negative value and win wrongly | max does not work with negative numbers | None is required by Python | 1 | Starting at 0 means no negative value is ever larger, so the answer would be 0, which is not in the list.

@@ enumzip
**Nested loops: every pair.** A loop inside a loop runs the inner loop fully for **each** round of the outer one, so 3 wards × 4 days gives 12 rounds. Nested loops are how you go through a table, compare every item with every other, or build all combinations:

```python
wards = ["A1", "B2", "C3"]
days = ["Mon", "Tue", "Wed", "Thu"]
count = 0
for w in wards:
    for d in days:
        count += 1
print(count, "ward-days")
table = [[72, 80, 95], [110, 125, 131]]
for r, row in enumerate(table):
    for c, value in enumerate(row):
        if value > 120:
            print(f"patient {r}, hour {c}: {value}")
```

```anim A nested loop visits every pair
F("Outer loop over 2 wards, inner loop over 3 shifts.", T("for w in ['A1', 'B2']:\n    for s in ['day', 'eve', 'night']:"), P("visited", [["A1", "day"], ["", ""], ["", ""], ["", ""], ["", ""], ["", ""]], ghost=[(r, c) for r in range(1, 6) for c in range(2)]))
F("For A1, the inner loop runs all three shifts before the outer loop moves on.", T("w = 'A1'"), P("visited", [["A1", "day"], ["A1", "eve"], ["A1", "night"], ["", ""], ["", ""], ["", ""]], hl=[(r, c) for r in range(3) for c in range(2)], ghost=[(r, c) for r in range(3, 6) for c in range(2)]))
F("Then the outer loop takes B2, and the inner loop starts again from 'day'. 2 × 3 = 6 rounds in all.", T("w = 'B2'"), P("visited", [["A1", "day"], ["A1", "eve"], ["A1", "night"], ["B2", "day"], ["B2", "eve"], ["B2", "night"]], mark=[(r, c) for r in range(3, 6) for c in range(2)]))
```

The work grows fast: two nested loops over 10,000 items each is 100 million rounds, far too slow in plain Python. That is one reason NumPy and pandas exist (lessons 13 to 25).

---
**zip with more than two lists, and a dictionary at the end.** `zip` takes any number of lists and stops at the shortest; `dict(zip(keys, values))` turns two parallel lists into a lookup:

```python
names = ["Asha", "Bilal", "Chen"]
ages = [34, 71, 58]
wards = ["A1", "B2", "A1"]
for name, age, ward in zip(names, ages, wards):
    print(f"{name:<6}{age:>4}  {ward}")
age_of = dict(zip(names, ages))
print(age_of["Bilal"])
print(list(zip([1, 2, 3], ["a", "b"])))       # stops at the shorter list
for i, (name, age) in enumerate(zip(names, ages), start=1):
    print(i, name, age)
```

`zip` stopping silently at the shorter list can hide a missing value. Python 3.10 and later accept `zip(a, b, strict=True)`, which raises an error when the lengths differ.

?check | How many times does `print` run in `for a in range(3): for b in range(4): print(a, b)`? | 7 | 12 | 3 | 4 | 1 | The inner loop runs 4 times for each of the 3 outer rounds: 3 × 4 = 12.

@@ mistakes
- **Changing the loop variable to change a list.** Assign through positions, or build a new list.
- **Removing items from a list while looping over it.** Items get skipped; loop over a copy or build a new list.
- **A while loop with no change.** Make sure the condition can become False; add a safety cap.
- **Starting "best" at 0.** Start at `None` or use `max`.
- **Nested loops on big data.** They grow as rows × rows; use NumPy or pandas.
- **zip hiding a length mismatch.** Use `strict=True` or check lengths.

@@ summary
| trace tables | write the loop variable and every changing variable per round |
| comprehensions | `[f(x) for x in items if cond]`, `{k: v for ...}`, `sum(cond for x in items)` |
| range | lazy; `len(range(...))`; negative steps count down |
| while | for "until"; needs a change that ends it; `while True` + `break` for retries |
| loop else | runs when no break happened: the "not found" case |
| accumulators | total, count, list, best so far (start at None), dictionary of counts |
| nested loops | rounds multiply; `zip(a, b, c)`, `dict(zip(k, v))`, `strict=True` |
