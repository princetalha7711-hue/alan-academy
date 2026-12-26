=== why | Why variables exist
A program needs to remember things: a patient's age, the price of a box, today's total. A **variable** is a name that holds a value, so you can use it later, change it, and read your code like a sentence.

```python
price = 450
boxes = 3
total = price * boxes
print("Total:", total)
```

If the price changes, you change one line, and every calculation that uses `price` follows.

?check | In the example, what does `total` hold? | The text "price * boxes" | 1350 | 450 | Nothing until it is printed | 1 | Python works out price * boxes, 450 * 3, and stores the result 1350 under the name total.

=== assign | Making and naming variables
`=` means "store the value on the right under the name on the left". It is not the maths "equals": the right side is worked out first, then stored.

```python
age = 34
name = "Ayesha"
temp = 37.8
print(name, age, temp)
age = age + 1          # work out 35, then store it in age
print(age)
```

!def Variable | A name that refers to a value. `x = 5` creates the name `x` (or points an existing one somewhere new). Using a name before it has a value raises `NameError`.

---
Good names make code readable. Python has a few rules and some strong habits:

- Letters, digits and underscores only, and not starting with a digit: `ward_2` is fine, `2nd_ward` is not.
- Case matters: `Age` and `age` are two different names.
- Words you cannot use: `if`, `for`, `class`, `def`, `True` and other keywords.
- Habit: lower case words joined with underscores (`daily_total`), and names that say what the value **is**: `patients_today`, not `x` or `data2`.

```python
patients_today = 18
free_beds = 4
beds_needed = patients_today - free_beds
print(beds_needed)
```

---
Several names can be set in one line, which is common when values come in pairs:

```python
width, height = 1.2, 0.8
a = b = 0                  # both start at 0
print(width * height, a, b)
```

?check | Which of these is a valid variable name? | 2nd_dose | dose-2 | dose_2 | class | 2 | Names may use letters, digits and underscores but cannot start with a digit; a hyphen is minus; class is a keyword.

---
drill | assign

=== types | Types of values
Every value has a **type**, which decides what you can do with it. Four types cover most everyday data:

```python
print(type(34))         # int: whole number
print(type(37.8))       # float: decimal number
print(type("Ayesha"))   # str: text
print(type(True))       # bool: True or False
print(type(None))       # NoneType: "no value"
```

!def Type | The kind of a value: `int`, `float`, `str`, `bool`, and others such as `list`. The type decides which operations work: you can divide numbers, but not text.

---
The same operator does different things for different types, and some mixes are not allowed:

```python
print(3 + 4)          # numbers: addition
print("3" + "4")      # text: joining
print("ab" * 3)       # text: repeating
print(3 + 4.0)        # int and float mix fine: the result is a float
print(10 / 2)         # / always gives a float
```

Adding a number to text, as in `"Age: " + 34`, is a `TypeError`: Python will not guess whether you meant 34 as text or "Age: " as a number.

`None` means "no value yet", for example a test result that has not come back. It is not 0 and not an empty string.

?check | What is `type(7 / 7)`? | int | float | integer | str | 1 | / always gives a float, even when the answer is a whole number: 7 / 7 is 1.0.

---
drill | types

=== convert | Converting between types
Data from files, forms and websites arrives as text. Convert it before you calculate:

```python
age_text = "34"
weight_text = "72.5"
age = int(age_text)
weight = float(weight_text)
print(age + 1, weight * 2)
print(str(age) + " years")
print(int(7.9), round(7.9))
```

!def Conversion | `int(x)`, `float(x)`, `str(x)` and `bool(x)` make a new value of that type from `x`. `int` drops the decimal part of a float without rounding. Converting text that is not a number raises `ValueError`.

---
Some conversions are surprising, so learn them once:

```python
print(int("  42 "))      # spaces at the ends are fine
print(float("1e3"))       # scientific notation works
print(bool(0), bool(""), bool("0"), bool(3))
print(int(True) + int(True))
```

`int("4.5")` fails: text with a decimal point must go through `float` first: `int(float("4.5"))`. And `bool("0")` is `True`, because the text is not empty, even though it shows a zero.

?check | What is `int(9.99)`? | 10 | 9 | 9.99 | ValueError | 1 | int cuts off the decimal part without rounding; round(9.99) would give 10.

---
drill | convert

=== update | Updating values
Programs often change a variable based on its old value. The short forms `+=`, `-=`, `*=` and `/=` do that:

```python
balance = 10000
balance += 2500     # deposit
balance -= 800      # bill paid
balance *= 1.01     # 1% interest
print(round(balance, 2))
count = 0
count += 1
print(count)
```

!def Augmented assignment | `x += 5` is short for `x = x + 5`. The same works with `-=`, `*=`, `/=`, `//=` and `%=`.

---
Order matters: each line uses the value left by the line before. Python has a neat way to swap two values, without a third variable:

```python
morning, evening = "Ayesha", "Bilal"
morning, evening = evening, morning
print(morning, evening)
```

A variable is a **label**, not a box: `b = a` makes `b` refer to the same value as `a`. For numbers and text that is never a problem, because they cannot change; you will see in the Lists lesson why it matters for lists.

?check | `x = 4`, then `x *= 3`, then `x -= 2`. What is `x`? | 6 | 10 | 12 | 2 | 1 | 4 * 3 is 12, then 12 - 2 is 10.

---
drill | update

=== mistakes | Mistakes to watch for
- **Using a name before setting it.** `NameError`: check the spelling and that the line setting it ran first.
- **Mixing up `=` and `==`.** One stores, two compare.
- **Calculating with text.** `"34" + 1` fails and `"34" * 2` gives `"3434"`. Convert with `int` or `float` first.
- **`int("4.5")`.** Use `float` for text with a decimal point.
- **Vague names.** `x`, `temp2`, `data` make code hard to read; say what the value is.
- **Reusing built-in names.** `list = [1, 2]` or `sum = 0` hides the built-in function of that name.

=== summary | Summary
| Task | Code |
|---|---|
| store | `age = 34`, `a, b = 1, 2`, `a = b = 0` |
| name well | `daily_total`, not `x` |
| check a type | `type(x)` |
| main types | `int`, `float`, `str`, `bool`, `None` |
| convert | `int("34")`, `float("72.5")`, `str(34)`, `bool(x)` |
| update | `x += 1`, `x -= 2`, `x *= 1.05` |
| swap | `a, b = b, a` |

**Interview questions.** *Is Python statically or dynamically typed?* Dynamically: a name can refer to a value of any type, and the type belongs to the value, not the name. *What is `None`?* A special value meaning "no value", of type `NoneType`. *What is the difference between `int(x)` and `round(x)`?* int cuts off the decimal part; round goes to the nearest whole number.

=== exam | Variables and types exam
You have studied every part of variables and types. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the shop till
Put everything together. A small shop's till receives everything as text from the scanner. Write these functions (as in lesson 1, put your formula after `return`).

1. `to_price(text)`: turn text such as `" 450.50 "` into a float.
2. `line_cost(price_text, qty_text)`: the price times the quantity, both given as text, rounded to 2 decimals.
3. `change_due(paid, cost)`: the change to give back, rounded to 2 decimals.
4. `receipt_line(item, cost)`: return text such as `"tea: 901.0"`, using `str` or an f-string.
5. `after_day(start, sales, refunds)`: the till started with `start` rupees; return the amount after adding `sales` and taking away `refunds`.

project | till
