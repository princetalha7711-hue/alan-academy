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
drill | modules

=== mistakes | Mistakes to watch for
- **Opening without `with`.** The file may stay open or not be fully written. Always use `with open(...) as f:`.
- **`"w"` when you meant `"a"`.** Writing replaces the file; your old data is gone.
- **Forgetting the newline.** `f.write("Ayesha")` twice gives `AyeshaAyesha` on one line.
- **Not stripping lines.** Each line ends with `"\n"`; `int("72\n")` works but `"Ayesha\n" == "Ayesha"` is False.
- **Splitting CSV lines by hand.** Commas inside quoted values break it. Use `csv`.
- **Using CSV values as numbers.** They are text until you convert them.
- **Naming your file like a module.** A file called `csv.py` or `random.py` hides the real module.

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
