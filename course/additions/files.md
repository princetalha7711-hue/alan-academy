@@ files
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

?check | You must count lines in a 20 GB log file. Which approach uses little memory? | `len(open(p).read().split("\n"))` | Looping with `for line in f` and counting | `open(p).readlines()`, then len | Copying the file to a list first | 1 | for line in f reads one line at a time. read() and readlines() load the whole 20 GB into memory.

@@ csv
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

@@ json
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

?check | Which value can `json.dumps` save without any conversion? | A set of ward codes | A list of dictionaries | A datetime.date | A tuple of two dates | 1 | Lists and dictionaries map directly to JSON. Sets and dates need converting first; a tuple of dates fails because of the dates.

@@ modules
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
import importlib, clinic_tools
importlib.reload(clinic_tools)
print(clinic_tools.bmi(82, 1.8))      # the test line did not run on import
```

Packages that are not in the standard library (NumPy, pandas, scikit-learn) are installed with `pip install name`, usually inside a **virtual environment** so each project keeps its own versions; ML Engineering lesson 2 covers this.

?check | Why avoid `from module import *`? | It makes the import much slower | You cannot tell where names came from, and they can clash | It only imports the first function in the file | Python 3 no longer allows it | 1 | A star import dumps every name into your file, hiding where each came from and possibly overwriting your own names.

@@ mistakes
- **Relative paths from the wrong folder.** Print `Path.cwd()` and check the path.
- **`read()` on huge files.** Loop over the lines instead.
- **Garbled characters.** Pass the right `encoding`, usually `"utf-8"`.
- **Splitting CSV by hand.** Quoted commas break it; use `csv` or pandas.
- **Forgetting that CSV values are text.** Convert numbers and handle blanks.
- **Saving dates or sets to JSON.** Convert them first, or use `default=str`.
- **`from x import *`.** Import the module or the names you need.

@@ summary
| paths | `pathlib.Path`, `/` to join, `exists`, `read_text`, `write_text`, `glob` |
| big files | `for line in f` reads one line at a time; `readline`, `readlines` |
| encoding | `open(p, encoding="utf-8")` |
| csv | quotes handled; values are text; `DictWriter` with `newline=""`; `delimiter=` |
| json | nested dicts and lists; `.get()` for optional keys; dates and sets need converting |
| modules | `import m`, `import m as x`, `from m import f`; Counter, combinations, datetime; `if __name__ == "__main__":` |
