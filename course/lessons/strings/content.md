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
**A string is a row of characters with positions.** Each character has a position, counting from **0**; negative positions count back from the end, so `-1` is the last character. Square brackets read one character, and a **slice** `[start:stop]` reads a run of them, stopping **before** `stop`:

```anim Positions in a string
s = "WARD-B2"
F("The string 'WARD-B2' has 7 characters, at positions 0 to 6.", T("s = 'WARD-B2'"), P("character", list(s)), P("position", list(range(7))))
F("`s[0]` is the first character, 'W'. `s[-1]` is the last, '2'.", T("s[0], s[-1]"), P("character", list(s), hl=[(0, 0), (0, 6)]), P("position", list(range(7))))
F("`s[0:4]` takes positions 0, 1, 2 and 3, and stops before 4: 'WARD'.", T("s[0:4]   # 'WARD'"), P("character", list(s), hl=[(0, i) for i in range(4)]), P("position", list(range(7))))
F("`s[5:]` leaves out the stop, so it runs to the end: 'B2'. `s[-2:]` gives the same: the last two characters.", T("s[5:]   # 'B2'"), P("character", list(s), hl=[(0, 5), (0, 6)]), P("negative", list(range(-7, 0))))
```

```python
code = "WARD-B2"
print(code[0], code[-1], len(code))
print(code[0:4], code[5:], code[-2:])
print(code[::-1])          # a step of -1 reverses the string
print(code[:100])          # a slice past the end just stops
try:
    print(code[7])
except IndexError as e:
    print("IndexError:", e)
```

The same rules apply to lists (lesson 4) and to NumPy arrays and pandas positions later, so they are worth getting completely right now.

?check | `pid = "PK-2026-0042"`. What is `pid[-4:]`? | "PK-2" | "0042" | "2026" | "42" | 1 | -4 is four characters from the end, and leaving out the stop runs to the end: the last four characters.

---
**Strings cannot be changed in place.** You cannot replace a character with `s[0] = "w"`; Python raises a TypeError. Instead you build a new string from pieces:

```python
ward = "b2"
try:
    ward[0] = "B"
except TypeError as e:
    print("TypeError:", e)
ward = ward[0].upper() + ward[1:]     # a new string from pieces
print(ward)
print("na" * 2 + " " + "=" * 10)      # * repeats, + joins
print("B2" in "WARD-B2", "C3" not in "WARD-B2")   # is one string inside another?
```

**Comparing strings** works character by character, by their code numbers, so it is case-sensitive: every capital letter comes before every lower-case one. `"Zebra" < "apple"` is True. To compare text the way people expect, put both sides in the same case first:

```python
print("apple" < "banana", "Zebra" < "apple")
print("ASHA" == "asha", "ASHA".lower() == "asha".lower())
print(sorted(["banana", "Apple", "cherry"]))
print(sorted(["banana", "Apple", "cherry"], key=str.lower))
print(ord("A"), ord("a"), chr(66))    # the code numbers behind the characters
```

?check | Why does `"Zebra" < "apple"` give True? | Z is the 26th letter, so it counts as smaller | Capitals come before lower-case letters | Shorter words always come first in Python | Python compares the lengths of the words | 1 | Strings compare by character codes, and every capital letter has a smaller code than every lower-case letter.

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
**Why cleaning matters.** Text typed by people or exported from systems is untidy: extra spaces, mixed capitals, different spellings of the same thing. To a computer `"B2"`, `" b2"` and `"B2 "` are three different values, so counts and lookups go wrong. Cleaning makes equal things equal.

```anim Chaining cleaning methods
s = "  ward b-2 "
F("Raw text from a form: spaces at both ends, lower case, a dash.", T("s = '  ward b-2 '"), P("raw", list(s.replace(" ", "·"))))
F("`.strip()` removes the spaces at both ends. The space in the middle stays.", T("s.strip()"), P("strip", list(s.strip().replace(" ", "·")), hl=[(0, 4)]))
F("`.upper()` makes every letter a capital.", T("s.strip().upper()"), P("upper", list(s.strip().upper().replace(" ", "·"))))
F("`.replace('-', '')` removes the dash, and `.replace('WARD ', '')` the word. Each method returns a new string, so they chain left to right.", T("s.strip().upper().replace('-', '').replace('WARD ', '')"), P("clean", list(s.strip().upper().replace("-", "").replace("WARD ", "")), mark=np.ones(2, bool)))
```

```python
raw = ["  b2", "B2 ", "ward b-2", "B2", "b2\n"]
clean = [r.strip().upper().replace("WARD ", "").replace("-", "") for r in raw]
print(clean)
print(len(set(raw)), "different raw values,", len(set(clean)), "after cleaning")
```

(The list in square brackets with `for` inside is a *comprehension*, covered in lesson 8; here, read it as "the cleaned version of every item".)

---
**More case and space methods.**

| Method | Does | Example |
|---|---|---|
| `s.title()` | First Letter Of Each Word | `"asha khan"` → `"Asha Khan"` |
| `s.capitalize()` | first letter only | `"asha khan"` → `"Asha khan"` |
| `s.casefold()` | strong lower case for comparing | handles letters like the German ß |
| `s.lstrip()`, `s.rstrip()` | strip one side | `"0042".lstrip("0")` → `"42"` |
| `s.strip(".,")` | strip chosen characters | `"...Note!.,".strip(".,!")` → `"Note"` |
| `s.zfill(4)` | pad with zeros | `"42".zfill(4)` → `"0042"` |
| `s.center(9, "*")`, `s.ljust(8)` | pad to a width | for simple text reports |

```python
print("asha KHAN".title(), "asha KHAN".capitalize())
print("0042".lstrip("0"), "42".zfill(4))
print("...Bed 12!!".strip(".!"))
print("|" + "B2".ljust(6) + "|" + "B2".rjust(6) + "|" + "B2".center(6) + "|")
```

`replace` swaps every match by default; a third argument limits how many. It is case-sensitive, so clean the case first when that matters:

```python
note = "BP high. bp checked again. BP normal."
print(note.replace("BP", "blood pressure"))
print(note.lower().replace("bp", "blood pressure"))
print(note.replace("BP", "blood pressure", 1))
```

?check | What does `"  Asha  Khan ".strip()` give? | "AshaKhan" | "Asha  Khan" | "Asha Khan" | "  Asha  Khan" | 1 | strip removes spaces at the two ends only; the double space between the words stays.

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
**Asking questions about text.** Besides `find` and `count`, strings have yes/no methods that return True or False. They are the building blocks of every text filter:

| Method | True when | Example |
|---|---|---|
| `sub in s` | `sub` appears anywhere | `"fever" in note` |
| `s.startswith(p)` | `s` begins with `p` | `pid.startswith("PK-")` |
| `s.endswith(e)` | `s` ends with `e` | `file.endswith(".csv")` |
| `s.isdigit()` | every character is a digit (and not empty) | `"0042".isdigit()` |
| `s.isalpha()` | every character is a letter | `"Asha".isalpha()` |
| `s.isspace()` | only spaces or tabs | |
| `s.isupper()`, `s.islower()` | the letters are all one case | |

```python
for pid in ["PK-0042", "pk-0007", "UK-0019", "PK-12a4"]:
    num = pid[3:]
    print(pid, pid.upper().startswith("PK-"), num.isdigit())
files = ["admissions.csv", "notes.txt", "beds.CSV"]
print([f for f in files if f.lower().endswith(".csv")])
print("fever" in "No fever today")     # careful: "in" finds it even after "No"
```

The last line is a classic trap in text search: `in` finds the word even when the sentence denies it. Real text analysis (NLP) needs more care, but simple checks like these cover a lot of cleaning work.

---
**Finding every match.** `find` gives only the first position. To find them all, start each new search just after the last match. `find` takes a start position as its second argument:

```python
note = "BP 120. BP 135. BP 128."
pos = note.find("BP")
while pos != -1:
    print("found at", pos, "->", note[pos:pos + 6])
    pos = note.find("BP", pos + 1)
print(note.rfind("BP"))          # the last match
print(note.count("BP"))
```

```anim find returns a position, or -1
s = "BP 120. BP 135."
F("A note with two blood pressure readings.", T("note = 'BP 120. BP 135.'"), P("note", list(s.replace(" ", "·"))), P("pos", list(range(len(s)))))
F("`note.find('BP')` returns where the first match starts: position 0.", T("note.find('BP')   # 0"), P("note", list(s.replace(" ", "·")), hl=[(0, 0), (0, 1)]), P("pos", list(range(len(s)))))
F("`note.find('BP', 1)` starts looking at position 1 and finds the second match at 8.", T("note.find('BP', 1)   # 8"), P("note", list(s.replace(" ", "·")), hl=[(0, 8), (0, 9)]), P("pos", list(range(len(s)))))
F("`note.find('HR')` finds nothing and returns -1, which is why code checks `!= -1` before using the position.", T("note.find('HR')   # -1"), P("result", [-1], hl=True))
```

?check | What does `"P-0042".isdigit()` give? | True, because it contains digits | False | 42 | an error | 1 | isdigit is True only when every character is a digit; P and - are not.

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
**Splitting real records.** Data often arrives as one line of text per record, with a separator between the fields. `split` turns a line into a list of fields, and you then convert each field to the right type:

```python
line = "P0042,Asha Khan,34,B2,37.8"
pid, name, age, ward, temp = line.split(",")
age, temp = int(age), float(temp)
print(pid, name.split()[0], age + 1, ward, temp > 37.5)
row = "2026-03-14"
year, month, day = (int(x) for x in row.split("-"))
print(year, month, day)
```

`split(sep, maxsplit)` limits the number of cuts, and `rsplit` cuts from the right, which is how you separate a file name from its extension or a name from the last word:

```python
print("Asha Bibi Khan".split(" ", 1))       # first name, then the rest
print("report.final.csv".rsplit(".", 1))    # name and extension
print("a,,b".split(","))                    # empty fields stay as ''
print("  two   spaces ".split())            # no argument: any run of spaces, ends ignored
print("line one\nline two".splitlines())
```

```anim split cuts at every separator; join glues with one
parts = "A1,B2,C3".split(",")
F("One line of text with commas between the values.", T("s = 'A1,B2,C3'"), P("s", list("A1,B2,C3"), hl=[(0, 2), (0, 5)]))
F("`s.split(',')` cuts at every comma and returns a list of the pieces. The commas are gone.", T("s.split(',')"), P("list", parts, mark=np.ones(3, bool)))
F("`' | '.join(parts)` goes the other way: it puts the separator between the pieces.", T("' | '.join(parts)"), P("joined", [" | ".join(parts)], hl=True))
F("join is called on the separator, not on the list. Every piece must already be a string.", T("'-'.join(['2026', '03', '14'])   # '2026-03-14'"), P("joined", ["2026-03-14"], mark=True))
```

---
**Joining builds text fast.** `"sep".join(pieces)` needs every piece to be a string; convert numbers with `str` first. It is also much faster than adding strings in a loop, because `+` makes a new string every time:

```python
readings = [72, 95, 64]
try:
    print(", ".join(readings))
except TypeError as e:
    print("TypeError:", e)
print(", ".join(str(r) for r in readings))
print("\n".join(["Ward A1: 3 free", "Ward B2: 0 free"]))
csv_line = ",".join(["P0042", "Asha Khan", str(34)])
print(csv_line)
```

Real CSV files can have commas *inside* a field (`"Khan, Asha"`), in quotes. Splitting by hand breaks on those; lesson 11 uses the `csv` module, which handles them, and lesson 19 uses pandas.

?check | What is `"-".join(["2026", "03", "14"])`? | ["2026-03-14"] | "2026-03-14" | "2026 03 14" | an error | 1 | join puts the separator between the strings and returns a single string.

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
**The format mini-language.** After the colon in `{value:format}` you can combine several instructions in a fixed order: fill and alignment, width, thousands separator, decimals, and type. You rarely need them all at once, but this table covers almost every case:

| Format | Example | Result |
|---|---|---|
| `.2f` | `f"{3.14159:.2f}"` | `3.14` |
| `,` | `f"{1234567:,}"` | `1,234,567` |
| `,.2f` | `f"{1234567.891:,.2f}"` | `1,234,567.89` |
| `.1%` | `f"{0.256:.1%}"` | `25.6%` |
| `>8` / `<8` / `^8` | `f"{'B2':>8}"` | `      B2` |
| `08.2f` | `f"{3.5:08.2f}"` | `00003.50` |
| `+` | `f"{5:+}"` | `+5` |
| `e` | `f"{1234567:.2e}"` | `1.23e+06` |
| `=` after a name | `f"{temp=}"` | `temp=37.8` (handy for debugging) |

```python
cost, share, temp = 1234567.891, 0.256, 37.8
print(f"Cost: Rs {cost:,.2f}")
print(f"Share: {share:.1%}")
print(f"{temp=}")
print(f"{'Ward':<6}{'Beds':>6}{'Free':>6}")
for ward, beds, free in [("A1", 20, 3), ("B2", 12, 0), ("C3", 8, 5)]:
    print(f"{ward:<6}{beds:>6}{free:>6}")
```

Widths line values up into columns, which turns quick printouts into readable reports.

```anim How a format specification is read
F("The value 1234.5 with the format `>12,.2f`. Python reads the format left to right.", T("f'{1234.5:>12,.2f}'"), P("format", [">", "12", ",", ".2", "f"]))
F("`f` means a fixed-point decimal number, and `.2` means 2 digits after the point: 1234.50.", T("f'{1234.5:.2f}'   # '1234.50'"), P("format", [">", "12", ",", ".2", "f"], hl=[(0, 3), (0, 4)]), O("→"), P("text", ["1234.50"]))
F("`,` adds a thousands separator: 1,234.50.", T("f'{1234.5:,.2f}'   # '1,234.50'"), P("format", [">", "12", ",", ".2", "f"], hl=[(0, 2)]), O("→"), P("text", ["1,234.50"]))
F("`>12` right-aligns the result in a space 12 characters wide, so numbers in a column line up on the right.", T("f'{1234.5:>12,.2f}'"), P("format", [">", "12", ",", ".2", "f"], hl=[(0, 0), (0, 1)]), O("→"), P("text", ["····1,234.50"], mark=True))
```

---
**Expressions inside the braces.** Anything that produces a value can go in the braces: arithmetic, method calls, even a condition. Keep it short; if the expression gets long, compute it on the line before and give it a name.

```python
name, visits, paid, due = "asha khan", 3, 4500, 6000
print(f"{name.title()} has made {visits} visit{'s' if visits != 1 else ''}.")
print(f"Paid {paid / due:.0%} of Rs {due:,}; Rs {due - paid:,} left.")
print(f"{'OVERDUE' if paid < due else 'paid':^12}")
```

Older code uses two other styles, which you will still meet: `"{} has {} visits".format(name, visits)` and `"%s has %d visits" % (name, visits)`. f-strings (Python 3.6 and later) are clearer and faster, so use them in new code.

?check | What does `f"{0.4567:.1%}"` give? | "0.5%" | "45.7%" | "45.6%" | "0.46" | 1 | % multiplies by 100 and adds a percent sign; .1 keeps one decimal: 45.67 rounds to 45.7.

---
drill | format

=== mistakes | Mistakes to watch for
- **Expecting a method to change the string.** `name.strip()` returns a new string; write `name = name.strip()`.
- **Adding a number to text.** `"Age: " + 34` is a TypeError. Use an f-string or `str(34)`.
- **Case-sensitive searches.** `"Fever" in note` misses "fever". Lower both sides.
- **`join` on numbers.** Every item must be a string: `",".join(str(x) for x in xs)`.
- **`find` returning -1.** `-1` is a valid position (the last character), so check `!= -1` or use `in`.
- **Comparing numbers stored as text.** `"10" < "9"` is True, because text compares character by character. Convert first.
- **Positions start at 0.** The first character is `s[0]`, the last `s[-1]`; a slice stops before its stop.
- **Changing a character in place.** Strings are immutable; build a new one.
- **Case-sensitive comparisons and searches.** Lower both sides first.
- **`"word" in text` ignores meaning.** It finds "fever" in "no fever".
- **join on numbers.** Convert with `str` first.
- **Splitting CSV by hand.** Quoted commas break it; use the csv module or pandas.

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
| positions | `s[0]`, `s[-1]`, `s[a:b]` stops before b, `s[::-1]` reverses; past the end: IndexError for one position, a slice just stops |
| tests | `in`, `startswith`, `endswith`, `isdigit`, `isalpha` |
| more cleaning | `title`, `capitalize`, `lstrip("0")`, `zfill`, `ljust`/`rjust`/`center` |
| splitting | `split(sep, maxsplit)`, `rsplit`, `splitlines`; `", ".join(str(x) for x in items)` |
| formats | `,.2f`, `.1%`, `>8`, `08.2f`, `{x=}` |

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
<!-- deepened -->
