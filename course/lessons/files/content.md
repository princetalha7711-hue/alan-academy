=== why | Why files and modules matter
Everything you have done so far disappears when the program ends. Real work reads data that already exists, in files, and saves results for later. And no one writes everything from scratch: Python comes with hundreds of ready-made **modules** for dates, statistics, random numbers, files and more.

```python
import statistics
with open("readings.txt", "w") as f:
    f.write("72\n95\n64\n130\n88\n")
with open("readings.txt") as f:
    values = [int(line) for line in f]
print(values)
print("median:", statistics.median(values))
```

This program saved data to a file, read it back, and used a module to do statistics. The code boxes in this course have their own small private disk, so files you write here stay until you reload the page.

?check | What does `import statistics` give you? | A new variable called statistics | Ready-made tools for statistics | A file called statistics | Nothing until you install it | 1 | It loads the statistics module that comes with Python, so you can use statistics.median, statistics.mean and others.

=== files | Reading and writing text files
Open a file with `open(path, mode)`, inside a `with` block so it is always closed. Mode `"w"` writes (replacing the file), `"a"` appends to the end, and `"r"` (the default) reads:

```python
with open("visits.txt", "w") as f:
    f.write("Ayesha\n")
    f.write("Bilal\n")
with open("visits.txt", "a") as f:
    f.write("Chen\n")
with open("visits.txt") as f:
    text = f.read()
print(repr(text))
```

!def File mode | The second argument to `open`: `"r"` read (default), `"w"` write and replace, `"a"` add to the end, `"x"` create a new file and fail if it exists. `write` needs strings and adds no newline by itself.

---
There are three common ways to read. Looping over the file gives one line at a time, which works even for files too big to fit in memory:

```python
with open("visits.txt", "w") as f:
    f.write("Ayesha\nBilal\nChen\n")
with open("visits.txt") as f:
    whole = f.read()            # everything as one string
with open("visits.txt") as f:
    lines = f.read().splitlines()   # a list, newlines removed
with open("visits.txt") as f:
    for line in f:
        print("->", line.strip())
print(lines)
```

Each line read from a file ends with `"\n"`, so `strip()` it before comparing or converting.

?check | What does mode `"w"` do to a file that already exists? | Adds new text to the end | Replaces its contents | Raises an error at once | Only reads it | 1 | "w" empties the file first and writes from the start. Use "a" to add to the end.

---
**Paths: where a file lives.** A **path** names a file. A *relative* path such as `"data/admissions.csv"` starts from the program's current folder; an *absolute* path such as `"/home/asha/data/admissions.csv"` (or `"C:\\Users\\asha\\data.csv"` on Windows) starts from the top of the disk. Most `FileNotFoundError`s are a relative path used from the wrong folder.

The `pathlib` module treats paths as objects, joins them with `/` on every operating system, and answers questions about them:

```python
from pathlib import Path
folder = Path("clinic_data")
folder.mkdir(exist_ok=True)                 # make the folder if needed
p = folder / "notes.txt"                    # join with / on any system
p.write_text("first line\nsecond line\n")
print(p, p.exists(), p.name, p.suffix, p.stem)
print(p.read_text().splitlines())
print(Path.cwd())                           # the current folder
print([f.name for f in folder.glob("*.txt")])   # every .txt file in the folder
```

`p.read_text()` and `p.write_text()` are handy one-liners for small files; for big ones, read line by line as below.

---
**Reading a big file line by line.** `for line in f` reads **one line at a time**, so a 10 GB log file uses almost no memory. `f.read()` reads the whole file into one string, which is fine for small files only. Each line keeps its `\n` at the end; `strip()` removes it.

```python
with open("log.txt", "w") as f:
    for i in range(1, 6):
        f.write(f"2026-03-0{i} 08:{i}0 admission P00{i}\n")
count = 0
with open("log.txt") as f:
    for line in f:                       # one line at a time
        date, time, event, pid = line.strip().split()
        if event == "admission":
            count += 1
print(count, "admissions")
with open("log.txt") as f:
    first = f.readline().strip()         # just one line
    rest = f.readlines()                 # the remaining lines, as a list
print(first, len(rest))
```

```anim Reading a file one line at a time
lines = ["P001,Asha,34\\n", "P002,Bilal,71\\n", "P003,Chen,58\\n"]
F("A small file of three lines. Each line ends with a hidden new-line character, \\n.", T("with open('patients.txt') as f:"), P("file", [[l] for l in lines]))
F("Round 1 of `for line in f` reads just the first line. strip() removes the \\n.", T("line.strip()   # 'P001,Asha,34'"), P("file", [[l] for l in lines], hl=[(0, 0)]), O("→"), P("line", [["P001,Asha,34"]], mark=True))
F("Round 2 reads the next line. The first line is no longer in memory, which is why huge files can be read this way.", T("line.strip()   # 'P002,Bilal,71'"), P("file", [[l] for l in lines], hl=[(1, 0)], ghost=[(0, 0)]), O("→"), P("line", [["P002,Bilal,71"]], mark=True))
F("After the last line the loop ends, and `with` closes the file.", T("f.closed   # True"), P("file", [[l] for l in lines], ghost=[(0, 0), (1, 0), (2, 0)]))
```

**Text encoding.** A file stores bytes; an **encoding** says how bytes become letters. UTF-8 covers every language (Urdu, Chinese, emoji) and is the standard today. If a file opens with garbled characters or a `UnicodeDecodeError`, pass the right encoding: `open(path, encoding="utf-8")`, or `encoding="latin-1"` for some older Western files.

```python
with open("names.txt", "w", encoding="utf-8") as f:
    f.write("Asha\nعائشہ\n李明\n")
with open("names.txt", encoding="utf-8") as f:
    print(f.read().splitlines())
```

?check | You must count lines in a 20 GB log file. Which approach uses little memory? | `len(open(p).read().split("\n"))` | Counting in a `for line in f` loop | `len(open(p).readlines())` on the file | Copying the whole file into a list first | 1 | for line in f reads one line at a time. read() and readlines() load the whole 20 GB into memory.

---
drill | files

=== csv | CSV files
A **CSV** (comma-separated values) file is a table in plain text: one row per line, values separated by commas, usually with a header row. It is the most common way to share data. The `csv` module reads and writes it correctly, including values that contain commas inside quotes:

```python
import csv
rows = [["name", "age", "ward"], ["Ayesha", 34, "B2"], ["Bilal", 58, "A1"], ["Chen", 71, "B2"]]
with open("patients.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
with open("patients.csv", newline="") as f:
    for row in csv.reader(f):
        print(row)
```

!def CSV | Comma-separated values: a plain-text table. `csv.reader` gives each row as a list of strings; `csv.DictReader` gives each row as a dictionary keyed by the header row.

---
`DictReader` is usually the most readable: each row is a dictionary, so you use column names instead of positions. Remember that every value comes back as **text**:

```python
import csv
with open("patients.csv", "w", newline="") as f:
    csv.writer(f).writerows([["name", "age", "ward"], ["Ayesha", 34, "B2"], ["Bilal", 58, "A1"], ["Chen", 71, "B2"]])
with open("patients.csv", newline="") as f:
    people = list(csv.DictReader(f))
print(people[0])
ages = [int(p["age"]) for p in people]
in_b2 = [p["name"] for p in people if p["ward"] == "B2"]
print(sum(ages) / len(ages), in_b2)
```

Splitting lines yourself with `line.split(",")` breaks as soon as a value such as `"Khan, Ayesha"` contains a comma. Use the `csv` module.

?check | What type is `p["age"]` from `csv.DictReader`? | int | str | float | It depends on the value | 1 | csv gives every value as text; convert it with int or float yourself.

---
**Why use the csv module instead of split.** A CSV field can contain a comma if it is in quotes (`"Khan, Asha"`), and a field can even contain a line break. Splitting on commas by hand breaks these rows; the `csv` module reads them correctly:

```python
import csv, io
text = 'pid,name,city\nP1,"Khan, Asha",Lahore\nP2,Bilal Ahmed,Karachi\n'
print([line.split(",") for line in text.splitlines()][1])    # wrong: 4 fields
rows = list(csv.reader(io.StringIO(text)))
print(rows[1])                                                 # right: 3 fields
```

Every value from `csv.reader` or `csv.DictReader` is a **string**. Convert numbers yourself, and decide what to do with blank cells:

```python
import csv, io
text = "pid,age,cost\nP1,34,45000\nP2,,120000\nP3,58,\n"
clean = []
for row in csv.DictReader(io.StringIO(text)):
    age = int(row["age"]) if row["age"] else None
    cost = float(row["cost"]) if row["cost"] else None
    clean.append({"pid": row["pid"], "age": age, "cost": cost})
print(clean)
known = [r["cost"] for r in clean if r["cost"] is not None]
print(sum(known) / len(known))
```

```anim csv.DictReader turns each row into a dictionary
F("A CSV file: the first line holds the column names.", T("pid,age,ward\nP1,34,A1\nP2,71,B2"), P("file", [["pid", "age", "ward"], ["P1", "34", "A1"], ["P2", "71", "B2"]], hl=[(0, 0), (0, 1), (0, 2)]))
F("DictReader uses the first line as keys. Row 1 becomes a dictionary from column name to value.", T("{'pid': 'P1', 'age': '34', 'ward': 'A1'}"), P("file", [["pid", "age", "ward"], ["P1", "34", "A1"], ["P2", "71", "B2"]], hl=[(1, 0), (1, 1), (1, 2)]), O("→"), P("row", [["pid", "P1"], ["age", "'34'"], ["ward", "A1"]], mark=[(1, 1)]))
F("Every value is text: '34' is a string, not a number. Convert it with int() before doing maths.", T("int(row['age'])   # 34"), P("row", [["pid", "P1"], ["age", "34"], ["ward", "A1"]], mark=[(1, 1)]))
```

---
**Writing CSV safely.** `csv.writer` and `csv.DictWriter` add quotes where a value needs them. Open the file with `newline=""`, as the csv documentation asks, or blank lines can appear between rows on Windows:

```python
import csv
rows = [{"pid": "P1", "name": "Khan, Asha", "age": 34}, {"pid": "P2", "name": "Bilal", "age": 71}]
with open("out.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["pid", "name", "age"])
    w.writeheader()
    w.writerows(rows)
print(open("out.csv").read())
with open("out.csv", newline="") as f:
    print([r["name"] for r in csv.DictReader(f)])
```

Other separators work through `delimiter=`: `csv.reader(f, delimiter=";")` for semicolon files and `"\t"` for tab-separated files. For any serious analysis, pandas' `read_csv` (lesson 19) does all of this, and type conversion, in one call.

?check | A row is `P1,"Khan, Asha",34`. How many fields does `line.split(",")` give? | 3, one per column | 4 | 2, because the quotes join them | 1, the whole line | 1 | split cuts at every comma, including the one inside the quotes, giving 4 pieces. csv.reader gives the correct 3.

---
drill | csv

=== json | JSON data
**JSON** is the format web services and apps use to send structured data: nested dictionaries and lists, with text, numbers, `true`, `false` and `null`. The `json` module turns JSON text into Python values and back:

```python
import json
text = '{"id": "P01", "name": "Ayesha", "age": 34, "meds": ["insulin"], "discharged": false}'
record = json.loads(text)
print(record["meds"][0], record["discharged"])
record["meds"].append("metformin")
print(json.dumps(record))
```

!def loads and dumps | `json.loads(text)` turns JSON text into Python dictionaries and lists. `json.dumps(value)` does the reverse. `json.load(f)` and `json.dump(value, f)` do the same with an open file.

---
Saving to a file and loading it back keeps your data between runs. `indent` makes the file readable for people:

```python
import json
ward = {"P01": {"name": "Ayesha", "age": 34}, "P02": {"name": "Bilal", "age": 58}}
with open("ward.json", "w") as f:
    json.dump(ward, f, indent=2)
with open("ward.json") as f:
    back = json.load(f)
print(back == ward)
print(open("ward.json").read()[:60])
```

JSON keys are always text, and JSON has no tuples or sets: a tuple comes back as a list. JSON `true`, `false`, `null` become `True`, `False`, `None`.

?check | What does `json.loads('[1, null, true]')` give? | [1, null, true] | [1, None, True] | "[1, None, True]" | It is an error | 1 | null becomes None and true becomes True in Python.

---
**JSON in practice.** JSON is the format of most web APIs and many configuration files. It maps directly to Python: objects become dictionaries, arrays become lists, and `true`, `false`, `null` become `True`, `False`, `None`.

| JSON | Python |
|---|---|
| `{"a": 1}` | `{"a": 1}` (dict) |
| `[1, 2]` | `[1, 2]` (list) |
| `"text"` | `"text"` |
| `3.5`, `42` | `3.5`, `42` |
| `true` / `false` | `True` / `False` |
| `null` | `None` |

Real JSON is usually **nested**: records inside lists inside records. Reach inside with keys and positions, step by step, and use `.get()` for fields that may be missing:

```python
import json
text = """{"clinic": "North", "patients": [
  {"pid": "P1", "name": "Asha", "visits": [{"date": "2026-03-01", "bp": [120, 80]}]},
  {"pid": "P2", "name": "Bilal", "visits": []}
]}"""
data = json.loads(text)
print(data["clinic"], len(data["patients"]))
first = data["patients"][0]
print(first["name"], first["visits"][0]["bp"][0])
for p in data["patients"]:
    last = p["visits"][-1]["date"] if p["visits"] else None
    print(p["pid"], p.get("phone", "no phone"), last)
print(json.dumps(data["patients"][0], indent=2))
```

```anim Reaching into nested JSON one step at a time
F("A JSON record from an API: a dictionary holding a list of patients, each holding a list of visits.", T("data = json.loads(text)"), P("data", [["clinic", "North"], ["patients", "[ ... 2 patients ... ]"]]))
F("`data['patients']` is a list. `[0]` takes its first patient, a dictionary.", T("data['patients'][0]"), P("patient", [["pid", "P1"], ["name", "Asha"], ["visits", "[ ... 1 visit ... ]"]], hl=[(2, 1)]))
F("`['visits'][0]` takes that patient's first visit; `['bp']` its blood pressure list.", T("data['patients'][0]['visits'][0]['bp']"), P("visit", [["date", "2026-03-01"], ["bp", "[120, 80]"]], hl=[(1, 1)]))
F("`[0]` takes the first number: 120. Each step is one key or one position.", T("...['bp'][0]   # 120"), P("value", [120], mark=True))
```

---
**What JSON cannot hold.** JSON has no dates, sets, tuples or NumPy numbers. `json.dumps` raises a TypeError for them; convert first (dates to ISO text, sets to sorted lists), or pass `default=str` to turn anything unknown into text:

```python
import json, datetime
record = {"pid": "P1", "admitted": datetime.date(2026, 3, 1), "wards": {"B2", "A1"}}
try:
    json.dumps(record)
except TypeError as e:
    print("TypeError:", e)
safe = {**record, "admitted": record["admitted"].isoformat(), "wards": sorted(record["wards"])}
print(json.dumps(safe))
print(json.dumps(record, default=str))
print(json.dumps({"name": "عائشہ"}, ensure_ascii=False))   # keep non-English letters readable
```

?check | Which value can `json.dumps` save without any conversion? | A set of ward codes such as {"A1"} | A list of dictionaries | A datetime.date for today's date | A tuple of two datetime dates | 1 | Lists and dictionaries map directly to JSON. Sets and dates need converting first; a tuple of dates fails because of the dates.

---
drill | json

=== modules | Using modules
`import` loads a module. You then use its tools with a dot. You can also import single names, or give a module a shorter name:

```python
import math
from statistics import mean, median
from datetime import date
import random as rnd

print(math.sqrt(144), math.pi)
print(mean([72, 95, 64]), median([72, 95, 64, 130]))
print(date(2026, 12, 26) - date(2026, 1, 1))
rnd.seed(1)
print(rnd.randint(1, 6))
```

!def Module | A file of Python code with tools you can reuse. The **standard library** comes with Python: `math`, `statistics`, `random`, `datetime`, `csv`, `json`, `collections` and many more. Others, such as `numpy` and `pandas`, are installed separately.

---
A few modules you will use again and again in data work:

```python
from datetime import date, timedelta
from collections import Counter
import statistics

due = date(2026, 12, 26) + timedelta(days=90)
print("follow-up on", due.isoformat())
print(Counter(["flu", "covid", "flu"]).most_common(1))
print(round(statistics.stdev([72, 95, 64, 130, 88]), 1))
```

Your own code can be a module too: save functions in `clinic.py` and `import clinic` from another file in the same folder. That is how big programs are split into parts.

```python
with open("clinic.py", "w") as f:
    f.write("def bmi(w, h):\n    return round(w / h ** 2, 1)\n")
import sys, os
sys.path.insert(0, os.getcwd())   # look for modules in this folder
import clinic
print(clinic.bmi(70, 1.75))
```

?check | After `from math import sqrt`, how do you call it? | math.sqrt(9) | sqrt(9) | math(9).sqrt | import sqrt(9) | 1 | from ... import brings the name in directly, so you write sqrt(9).

---
**Importing: four forms.** All four load the same module; they differ in which names you can use afterwards:

| Form | Use it as | When |
|---|---|---|
| `import statistics` | `statistics.mean(x)` | clearest: you see where each name comes from |
| `import numpy as np` | `np.array(x)` | a long name with a standard short alias |
| `from math import sqrt, pi` | `sqrt(x)` | a few names you use often |
| `from math import *` | `sqrt(x)` | avoid: you cannot tell where names came from, and they can clash |

```python
import statistics
from math import sqrt
import datetime as dt
hr = [72, 95, 64, 130, 88]
print(statistics.mean(hr), statistics.median(hr), round(statistics.stdev(hr), 2))
print(sqrt(144))
print(dt.date(2026, 3, 14).strftime("%A"))
```

---
**Useful standard library modules.** Python comes with a large standard library; before installing anything, check whether it already has the tool:

| Module | For |
|---|---|
| `math`, `statistics` | maths and basic statistics |
| `random` | random numbers and sampling (NumPy's generator for big data) |
| `datetime` | dates, times, durations |
| `pathlib`, `os`, `shutil` | files and folders |
| `csv`, `json` | data files |
| `collections` | `Counter` (counting), `defaultdict`, `namedtuple` |
| `itertools` | combinations, permutations, grouping |
| `re` | regular expressions for text patterns |
| `time` | measuring how long code takes |

```python
from collections import Counter
from itertools import combinations
import datetime as dt
wards = ["A1", "B2", "A1", "C3", "A1", "B2"]
print(Counter(wards).most_common(2))
print(list(combinations(["Asha", "Bilal", "Chen"], 2)))   # every pair for a rota
age = (dt.date(2026, 12, 26) - dt.date(1992, 5, 12)).days // 365
print(age, "years old")
```

**Your own modules.** Any `.py` file is a module. Put reusable functions in, say, `clinic_tools.py`, and `import clinic_tools` from another file in the same folder. The line `if __name__ == "__main__":` marks code that runs only when the file is run directly, not when it is imported, which is where quick tests go:

```python
from pathlib import Path
Path("clinic_tools.py").write_text('''
def bmi(w, h):
    return round(w / h ** 2, 1)

if __name__ == "__main__":
    print("testing:", bmi(70, 1.75))
''')
import sys, importlib
sys.path.insert(0, ".")             # look for modules in the current folder
import clinic_tools
importlib.reload(clinic_tools)
print(clinic_tools.bmi(82, 1.8))      # the test line did not run on import
```

Packages that are not in the standard library (NumPy, pandas, scikit-learn) are installed with `pip install name`, usually inside a **virtual environment** so each project keeps its own versions; ML Engineering lesson 2 covers this.

?check | Why avoid `from module import *`? | It makes every import much slower | Names hide their source and can clash | It only imports the first function in the file | Python 3 no longer allows it in any file | 1 | A star import dumps every name into your file, hiding where each came from and possibly overwriting your own names.

---
drill | modules

=== mistakes | Mistakes to watch for
- **Opening without `with`.** The file may stay open or not be fully written. Always use `with open(...) as f:`.
- **`"w"` when you meant `"a"`.** Writing replaces the file; your old data is gone.
- **Forgetting the newline.** `f.write("Ayesha")` twice gives `AyeshaAyesha` on one line.
- **Not stripping lines.** Each line ends with `"\n"`; `int("72\n")` works but `"Ayesha\n" == "Ayesha"` is False.
- **Splitting CSV lines by hand.** Commas inside quoted values break it. Use `csv`.
- **Using CSV values as numbers.** They are text until you convert them.
- **Naming your file like a module.** A file called `csv.py` or `random.py` hides the real module.
- **Relative paths from the wrong folder.** Print `Path.cwd()` and check the path.
- **`read()` on huge files.** Loop over the lines instead.
- **Garbled characters.** Pass the right `encoding`, usually `"utf-8"`.
- **Splitting CSV by hand.** Quoted commas break it; use `csv` or pandas.
- **Forgetting that CSV values are text.** Convert numbers and handle blanks.
- **Saving dates or sets to JSON.** Convert them first, or use `default=str`.
- **`from x import *`.** Import the module or the names you need.

=== summary | Summary
| Task | Code |
|---|---|
| write | `with open("f.txt", "w") as f: f.write("text\n")` |
| add | `open("f.txt", "a")` |
| read | `f.read()`, `f.read().splitlines()`, `for line in f:` |
| CSV | `csv.reader(f)`, `csv.DictReader(f)`, `csv.writer(f).writerows(rows)` |
| JSON | `json.loads(text)`, `json.dumps(x)`, `json.load(f)`, `json.dump(x, f, indent=2)` |
| import | `import math`, `from statistics import mean`, `import random as rnd` |
| useful modules | `math`, `statistics`, `random`, `datetime`, `collections`, `csv`, `json` |

**Interview questions.** *Why use `with` to open files?* It closes the file automatically, even if an error happens. *What is the difference between `json.load` and `json.loads`?* load reads from a file object; loads reads from a string. *How do you read a very large file?* Loop over it line by line instead of reading it all at once.
| paths | `pathlib.Path`, `/` to join, `exists`, `read_text`, `write_text`, `glob` |
| big files | `for line in f` reads one line at a time; `readline`, `readlines` |
| encoding | `open(p, encoding="utf-8")` |
| csv | quotes handled; values are text; `DictWriter` with `newline=""`; `delimiter=` |
| json | nested dicts and lists; `.get()` for optional keys; dates and sets need converting |
| modules | `import m`, `import m as x`, `from m import f`; Counter, combinations, datetime; `if __name__ == "__main__":` |

=== exam | Files and modules exam
You have studied every part of files and modules. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the lab results pipeline
Put everything together. A lab sends results as a CSV file with the columns `patient,test,value`. Write these functions; each takes file names as text.

1. `load_results(path)`: read the CSV and return a list of `(patient, test, value)` tuples, with `value` as a float.
2. `average_by_test(results)`: return a dictionary from each test to its average value, rounded to 2 decimals.
3. `flag_high(results, limits)`: `limits` is a dictionary from test to the highest normal value. Return the sorted list of patients who have **any** value above its limit (tests without a limit are never flagged).
4. `save_report(results, limits, path)`: write a JSON file with `{"averages": ..., "flagged": ...}` from the two functions above.
5. `log_line(path, text)`: add `text` as a new line at the end of the file at `path`, keeping what was there.

project | lab
<!-- deepened -->
