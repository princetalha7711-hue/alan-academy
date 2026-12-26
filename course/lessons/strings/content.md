=== why | Why text matters
Most real data arrives as text: names typed into forms, addresses, medicine names, product codes, messages, whole documents. Before you can count, sort or analyse it, you must clean it, take it apart and put it back together. In Python, text is a **string**.

```python
raw = "   ayesha KHAN  "
clean = raw.strip().title()
print(clean)
print(len(clean), "characters")
```

Three small steps turned a messy entry into a clean name. This lesson gives you every tool for that kind of work.

?check | What does `.strip()` do in the example? | Removes every space in the text | Removes end spaces | Removes all the capital letters | Splits the text into words | 1 | strip removes spaces (and tabs and newlines) only at the start and the end; spaces between words stay.

=== basics | Making and reading strings
Write a string between single or double quotes; both work the same. Triple quotes allow several lines:

```python
city = "Lahore"
note = 'Patient said "no pain"'
letter = """Dear Ayesha,
Your results are ready."""
print(note)
print(letter)
print(len(city))
```

!def String | An ordered sequence of characters, written in quotes. Strings cannot be changed: every method that seems to change one returns a **new** string.

---
Strings are read like lists: positions from 0, negative positions from the end, and slices.

```python
code = "PK-301-LHE"
print(code[0], code[-1])
print(code[3:6])
print(code[-3:])
print(code[::-1])
```

A backslash starts an **escape**: `\n` is a new line, `\t` a tab, `\"` a quote inside double quotes, and `\\` a real backslash.

```python
print("Name:\tAyesha\nWard:\tB2")
```

?check | What is `"Karachi"[-3:]`? | "Kar" | "chi" | "ach" | "i" | 1 | -3 starts three characters from the end and the empty stop means to the end: "chi".

---
Because strings cannot change, `code[0] = "Q"` is a TypeError. Build a new string instead, with slices and `+`:

```python
code = "PK-301"
code = "QR" + code[2:]
print(code)
print("ab" * 3)
```

---
drill | basics

=== clean | Cleaning text
Text typed by people is messy. These methods fix most of it, and each returns a new string:

```python
raw = "  Insulin  GLARGINE \n"
print(repr(raw.strip()))
print(raw.strip().lower())
print(raw.strip().upper())
print(raw.strip().title())
print("insulin glargine".capitalize())
print("08-12-2026".replace("-", "/"))
```

!def strip, lower, replace | `s.strip()` removes spaces at both ends (`lstrip` and `rstrip` do one end). `s.lower()` and `s.upper()` change the case. `s.replace(old, new)` swaps every `old` for `new`.

---
Methods can be **chained**: each one works on the result of the one before. A typical cleaning line for names or keys:

```python
names = ["  ayesha ", "AYESHA", "Ayesha  ", "bilal"]
clean = [n.strip().lower() for n in names]
print(clean)
print(len(set(clean)), "different people")
```

To remove repeated spaces inside text, split and join, which you will see in a later step: `" ".join("a   b".split())` gives `"a b"`.

?check | What is `"  Hello World ".strip().lower()`? | "hello world" | "helloworld" | "  hello world " | "Hello World" | 0 | strip removes the end spaces, then lower changes the case; the space between the words stays.

---
drill | clean

=== search | Searching in text
Check whether text contains something with `in`, and find where with `find`:

```python
note = "Patient has fever and dry cough since Monday"
print("fever" in note)
print("Fever" in note)
print(note.find("cough"))
print(note.find("rash"))
print(note.count("a"))
```

!def find and count | `s.find(sub)` gives the position where `sub` first starts, or `-1` if it is not there. `s.index(sub)` does the same but raises ValueError when missing. `s.count(sub)` counts how many times it appears.

---
`startswith` and `endswith` check the start or end, which is common with codes and file names. Searching is case-sensitive, so lower both sides first when case does not matter:

```python
files = ["scan_01.png", "report.PDF", "scan_02.png", "notes.txt"]
print([f for f in files if f.startswith("scan")])
print([f for f in files if f.lower().endswith(".pdf")])
note = "Allergic to PENICILLIN"
print("penicillin" in note.lower())
```

Checking types of characters: `isdigit()`, `isalpha()`, `isspace()` answer yes-or-no questions about every character:

```python
for t in ["42", "4.2", "abc", "PK301"]:
    print(t, t.isdigit(), t.isalpha())
```

?check | What is `"cardiology".find("x")`? | 0 | -1 | None | ValueError | 1 | find gives -1 when the text is not there. index would raise ValueError instead.

---
drill | search

=== splitjoin | Splitting and joining
`split` breaks a string into a list of parts; `join` glues a list of strings into one string:

```python
row = "Ayesha,34,B2,insulin"
parts = row.split(",")
print(parts)
name, age, ward, med = parts
print(name, int(age) + 1)
print("one  two   three".split())
```

!def split and join | `s.split(sep)` gives a list of the pieces between each `sep`; with no `sep` it splits on any run of spaces. `sep.join(items)` puts `sep` between the strings in `items`.

---
`join` is called on the **separator**, and every item must be a string:

```python
meds = ["insulin", "metformin", "aspirin"]
print(", ".join(meds))
print(" > ".join(["Lahore", "Multan", "Karachi"]))
ages = [34, 71, 19]
print("-".join(str(a) for a in ages))
```

---
Together they make a common cleaning trick, and they are how you read simple data lines:

```python
messy = "  insulin    glargine   100u "
print(" ".join(messy.split()))
line = "2026-12-26"
year, month, day = (int(x) for x in line.split("-"))
print(day, month, year)
```

?check | What is `"-".join(["a", "b", "c"])`? | "abc" | "a-b-c" | ["a", "b", "c"] | "-a-b-c-" | 1 | join puts the separator between the items, not at the ends.

---
drill | splitjoin

=== format | Formatting with f-strings
An **f-string** puts values straight into text. Write `f` before the quote and the expression in curly brackets:

```python
name, age, temp = "Bilal", 58, 38.456
print(f"{name} is {age} years old")
print(f"Temperature: {temp:.1f} °C")
print(f"Next year: {age + 1}")
```

!def f-string | `f"... {expression} ..."` builds a string with the value of each expression in place. After a colon you can give a format: `.2f` for 2 decimals, `,` for thousands separators, `%` for a percentage, `>8` to right-align in 8 characters.

---
Formats make numbers readable in reports:

```python
total = 1234567.891
rate = 0.0725
print(f"Total: {total:,.2f} rupees")
print(f"Rate: {rate:.1%}")
for med, n in [("insulin", 12), ("warfarin", 3), ("ibuprofen", 125)]:
    print(f"{med:<12}{n:>5}")
```

`<` aligns left and `>` aligns right, which lines up columns in a text report.

?check | What is `f"{3.14159:.2f}"`? | "3.14" | "3.1" | "3.14159" | 3.14 | 0 | .2f means two digits after the decimal point, as text.

---
drill | format

=== mistakes | Mistakes to watch for
- **Expecting a method to change the string.** `name.strip()` returns a new string; write `name = name.strip()`.
- **Adding a number to text.** `"Age: " + 34` is a TypeError. Use an f-string or `str(34)`.
- **Case-sensitive searches.** `"Fever" in note` misses "fever". Lower both sides.
- **`join` on numbers.** Every item must be a string: `",".join(str(x) for x in xs)`.
- **`find` returning -1.** `-1` is a valid position (the last character), so check `!= -1` or use `in`.
- **Comparing numbers stored as text.** `"10" < "9"` is True, because text compares character by character. Convert first.

=== summary | Summary
| Task | Code |
|---|---|
| make | `"text"`, `'text'`, `"""several lines"""`, `\n`, `\t` |
| read | `s[0]`, `s[-1]`, `s[2:5]`, `len(s)` |
| clean | `strip()`, `lower()`, `upper()`, `title()`, `replace(a, b)` |
| search | `x in s`, `s.find(x)`, `s.count(x)`, `startswith`, `endswith`, `isdigit()` |
| take apart | `s.split(",")`, `s.split()` |
| put together | `", ".join(items)`, `a + b`, `"ab" * 3` |
| format | `f"{x}"`, `f"{x:.2f}"`, `f"{x:,}"`, `f"{x:.1%}"`, `f"{x:>8}"` |

**Interview questions.** *Why are strings immutable, and what does that mean for performance?* They cannot change, so they are safe to share and use as keys; building a long string piece by piece with `+` in a loop makes many copies, so collect pieces in a list and `join` them. *What is the difference between `find` and `index`?* find returns -1 when missing; index raises ValueError. *How do you remove extra spaces inside a string?* `" ".join(s.split())`.

=== exam | Strings exam
You have studied every part of strings. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the prescription label printer
Put everything together. A pharmacy receives prescription lines as text such as `"  ayesha khan | METFORMIN 500mg | 2 "` (name, medicine and dose, boxes), and prints labels. Write these functions.

1. `clean_name(name)`: strip, squeeze repeated spaces to one, and capitalise each word.
2. `parse_line(line)`: split on `"|"`, clean each part, and return `(name, medicine, boxes)`: the name cleaned with `clean_name`, the medicine with spaces squeezed and in lower case, and boxes as a whole number.
3. `label(name, medicine, boxes)`: return `"Ayesha Khan: metformin 500mg x2"`.
4. `initials(name)`: return the capital initials with dots: `"Ayesha Khan"` gives `"A.K."`.
5. `mentions(lines, word)`: return how many of the text lines contain `word`, ignoring case.

project | labels
