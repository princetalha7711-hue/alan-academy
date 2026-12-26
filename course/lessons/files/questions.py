# Files and modules lesson: question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

PEOPLE = ["Ayesha", "Bilal", "Chen", "Dana", "Emeka", "Farah"]

# ---------------- multiple choice ----------------
@mcq_t("files")
def m_mode(rng):
    a, b = rng.sample(PEOPLE, 2); m = rng.choice(["w", "a"]); setup = f"with open('q.txt', 'w') as f:\n    f.write('{a}\\n')\nwith open('q.txt', '{m}') as f:\n    f.write('{b}\\n')\nwith open('q.txt') as f:\n    lines = f.read().splitlines()"
    return finish(rng, "m_mode", f"What is `lines`?", setup, run(setup, "lines"), [repr([a, b]) if m == "w" else repr([b]), repr([a]), repr(f"{a}\n{b}\n")], "'w' replaces the file; 'a' adds to the end.")
@mcq_t("files")
def m_newline(rng):
    a, b = rng.sample(PEOPLE, 2); setup = f"with open('n.txt', 'w') as f:\n    f.write({a!r})\n    f.write({b!r})\ntext = open('n.txt').read()"
    return finish(rng, "m_newline", "What is `text`?", setup, repr(a + b), [repr(f"{a}\n{b}"), repr(f"{a} {b}"), repr([a, b])], "write adds no newline by itself.")
@mcq_t("files")
def m_strip(rng):
    a = rng.choice(PEOPLE); setup = f"with open('s.txt', 'w') as f:\n    f.write('{a}\\n')\nwith open('s.txt') as f:\n    first = f.readline()"
    e = rng.choice([f"first == {a!r}", f"first.strip() == {a!r}"])
    return finish(rng, "m_strip", f"What is `{e}`?", setup, run(setup, e), ["None", "TypeError"], "A line read from a file keeps its '\\n' at the end until you strip it.")
@mcq_t("csv")
def m_dict(rng):
    rows = [(n, rng.randint(18, 90)) for n in rng.sample(PEOPLE, 3)]; text = "name,age\\n" + "\\n".join(f"{n},{a}" for n, a in rows) + "\\n"
    setup = f"import csv, io\npeople = list(csv.DictReader(io.StringIO('{text}')))"; e = rng.choice(["people[0]['age']", "len(people)", "people[-1]['name']"])
    return finish(rng, "m_dict", f"A CSV of patients is read with DictReader. What is `{e}`?", setup, run(setup, e), [repr(rows[0][1]), "4", repr(rows[0][0])], "DictReader skips the header row, and every value is text.")
@mcq_t("csv")
def m_quote(rng):
    setup = "import csv, io\nrow = next(csv.reader(io.StringIO('\"Khan, Ayesha\",34\\n')))"; e = rng.choice(["len(row)", "row[0]"])
    return finish(rng, "m_quote", f"A CSV line is `\"Khan, Ayesha\",34`. With `csv.reader`, what is `{e}`?", setup, run(setup, e), ["3", "'\"Khan'", "'Khan'"], "csv understands quotes, so the comma inside the name does not split it.")
@mcq_t("csv")
def m_split(rng):
    return finish(rng, "m_split", "Why use the csv module instead of `line.split(',')`?", "", "Values can contain commas inside quotes", ["split is not allowed on files", "csv is always faster", "split removes the header"],
                  "A value such as \"Khan, Ayesha\" contains a comma; split would cut it in two.")
@mcq_t("json")
def m_loads(rng):
    t = rng.choice(['[1, null, true]', '{"a": false}', '{"n": 3, "x": [1, 2]}']); e = rng.choice([f"json.loads('{t}')"])
    return finish(rng, "m_loads", f"What is `{e}`?", "import json", run("import json", e), [repr(t), "SyntaxError", "None"], "JSON null, true and false become None, True and False.")
@mcq_t("json")
def m_tuple(rng):
    setup = "import json\nback = json.loads(json.dumps({'loc': (31.5, 74.3)}))"
    return finish(rng, "m_tuple", "What is `back['loc']`?", setup, "[31.5, 74.3]", ["(31.5, 74.3)", "'(31.5, 74.3)'", "TypeError"], "JSON has no tuples, so a tuple comes back as a list.")
@mcq_t("json")
def m_keys(rng):
    setup = "import json\nback = json.loads(json.dumps({1: 'a', 2: 'b'}))"
    return finish(rng, "m_keys", "What is `list(back)`?", setup, "['1', '2']", ["[1, 2]", "['a', 'b']", "TypeError"], "JSON keys are always text, so number keys come back as strings.")
@mcq_t("modules")
def m_from(rng):
    return finish(rng, "m_from", "After `from statistics import median`, which line works?", "", "median([3, 1, 2])", ["statistics.median([3, 1, 2])", "import median([3, 1, 2])", "median.statistics([3, 1, 2])"],
                  "from ... import brings the name in directly; the module name itself is not defined.")
@mcq_t("modules")
def m_math(rng):
    e = rng.choice(["math.sqrt(144)", "math.floor(7.8)", "math.ceil(7.2)", "round(math.pi, 2)"])
    return finish(rng, "m_math", f"What is `{e}`?", "import math", run("import math", e), ["7", "12", "8.0", "3.1"], "math has square roots, rounding down (floor) and up (ceil), and constants such as pi.")
@mcq_t("modules")
def m_date(rng):
    d = rng.randint(1, 120); setup = f"from datetime import date, timedelta\nx = (date(2026, 1, 1) + timedelta(days={d})).isoformat()"
    return finish(rng, "m_date", f"What is `x`?", setup, run(setup, "x"), [repr(f"2026-01-{d:02d}") if d < 32 else repr("2026-12-31"), "TypeError", repr("2026-01-01")], "timedelta adds days to a date, rolling over into later months.")

# ---------------- coding tasks ----------------
@code_t("files")
def k_write(rng):
    xs = rng.sample(PEOPLE, 3)
    return task("k_write", "Save a list", "Write every name in `names` to `queue.txt`, one per line. Then read the file back into `back`, a list without newlines.",
                "import os\nif os.path.exists('queue.txt'): os.remove('queue.txt')\n" + f"names = {xs!r}", "", [["back", xs, f"`back` should be {xs}."], ["open('queue.txt').read()", "".join(n + "\n" for n in xs), "Each name should be on its own line, ending with a newline."]],
                "with open('queue.txt', 'w') as f: for n in names: f.write(n + '\\n')", "with open('queue.txt', 'w') as f:\n    for n in names:\n        f.write(n + '\\n')\nwith open('queue.txt') as f:\n    back = f.read().splitlines()")
@code_t("files")
def k_sum(rng):
    xs = [rng.randint(55, 150) for _ in range(6)]
    return task("k_sum", "Read numbers", "The file `hr.txt` has one heart rate per line. Read it and set `rates` to the list of numbers and `top` to the highest.",
                "with open('hr.txt', 'w') as f:\n    f.write('\\n'.join(map(str, " + repr(xs) + ")) + '\\n')", "", [["rates", xs, f"`rates` should be {xs}."], ["top", max(xs), f"`top` should be {max(xs)}."]],
                "for line in f: rates.append(int(line))", "with open('hr.txt') as f:\n    rates = [int(line) for line in f]\ntop = max(rates)")
@code_t("csv")
def k_dictreader(rng):
    rows = [(n, rng.randint(18, 90), rng.choice(["A1", "B2"])) for n in rng.sample(PEOPLE, 5)]; w = rng.choice(["A1", "B2"])
    exp_n = [n for n, a, x in rows if x == w]; exp_a = round(sum(a for _, a, _ in rows) / len(rows), 1)
    data = "name,age,ward\n" + "".join(f"{n},{a},{x}\n" for n, a, x in rows)
    return task("k_dictreader", "Read a CSV", f"`patients.csv` has the columns name, age, ward. Use `csv.DictReader` to set `in_ward` to the names in ward **{w}**, and `avg_age` to the average age rounded to 1 decimal.",
                f"with open('patients.csv', 'w') as f:\n    f.write({data!r})", "import csv\n", [["in_ward", exp_n, f"`in_ward` should be {exp_n}."], ["avg_age", exp_a, f"`avg_age` should be {exp_a}."]],
                "list(csv.DictReader(f)); ages are text, so use int.", f"import csv\nwith open('patients.csv', newline='') as f:\n    people = list(csv.DictReader(f))\nin_ward = [p['name'] for p in people if p['ward'] == {w!r}]\navg_age = round(sum(int(p['age']) for p in people) / len(people), 1)")
@code_t("csv")
def k_writer(rng):
    st = {m: rng.randint(0, 40) for m in rng.sample(["insulin", "warfarin", "aspirin", "ibuprofen"], 3)}
    exp = "med,boxes\r\n" + "".join(f"{m},{n}\r\n" for m, n in st.items())
    return task("k_writer", "Write a CSV", "Write `stock` to `stock.csv` with the header row `med,boxes` and one row per medicine, using `csv.writer`.",
                "import os\nif os.path.exists('stock.csv'): os.remove('stock.csv')\n" + f"stock = {st!r}", "import csv\n", [["open('stock.csv', newline='').read()", exp, "stock.csv should have the header and one row per medicine."]],
                "w = csv.writer(f); w.writerow(['med', 'boxes']); then w.writerow([m, n]) for each", "import csv\nwith open('stock.csv', 'w', newline='') as f:\n    w = csv.writer(f)\n    w.writerow(['med', 'boxes'])\n    for m, n in stock.items():\n        w.writerow([m, n])")
@code_t("json")
def k_loads(rng):
    n, a, m = rng.choice(PEOPLE), rng.randint(18, 90), rng.sample(["insulin", "warfarin", "aspirin"], 2)
    import json as _j; t = _j.dumps({"name": n, "age": a, "meds": m, "discharged": False})
    return task("k_loads", "Read JSON", "A hospital system sent the JSON text in `text`. Turn it into a dictionary `rec`, then set `first_med` to the first medicine and `out` to whether the patient is discharged.",
                f"text = {t!r}", "import json\n", [["rec", _j.loads(t), "rec should be the decoded dictionary."], ["first_med", m[0], f"`first_med` should be {m[0]!r}."], ["out", False, "`out` should be False."]],
                "rec = json.loads(text)", "import json\nrec = json.loads(text)\nfirst_med = rec['meds'][0]\nout = rec['discharged']")
@code_t("json")
def k_save(rng):
    w = {f"P0{i}": {"name": n, "age": rng.randint(18, 90)} for i, n in enumerate(rng.sample(PEOPLE, 2), start=1)}
    return task("k_save", "Save and load JSON", "Save `ward` to `ward.json` with `json.dump`, then load it back into `back`.",
                "import os\nif os.path.exists('ward.json'): os.remove('ward.json')\n" + f"ward = {w!r}", "import json\n", [["back", w, "back should equal ward."], ["__import__('json').load(open('ward.json'))", w, "ward.json should hold the ward data."]],
                "json.dump(ward, f) then json.load(f)", "import json\nwith open('ward.json', 'w') as f:\n    json.dump(ward, f)\nwith open('ward.json') as f:\n    back = json.load(f)")
@code_t("modules")
def k_stats(rng):
    xs = [rng.randint(55, 150) for _ in range(7)]; import statistics as _s
    return task("k_stats", "Use statistics", "Using the `statistics` module, set `mid` to the median of `hr` and `spread` to the standard deviation, rounded to 1 decimal.",
                f"hr = {xs!r}", "", [["mid", _s.median(xs), f"`mid` should be {_s.median(xs)}."], ["spread", round(_s.stdev(xs), 1), f"`spread` should be {round(_s.stdev(xs), 1)}."]],
                "import statistics; statistics.median(hr); statistics.stdev(hr)", "import statistics\nmid = statistics.median(hr)\nspread = round(statistics.stdev(hr), 1)")
@code_t("modules")
def k_followup(rng):
    y, m, d, k = 2026, rng.randint(1, 12), rng.randint(1, 28), rng.choice([14, 30, 90])
    from datetime import date as _d, timedelta as _t; exp = (_d(y, m, d) + _t(days=k)).isoformat()
    return task("k_followup", "Follow-up date", f"A patient was seen on `seen`. Set `due` to the date {k} days later as text in the form `YYYY-MM-DD`, using `datetime`.",
                f"from datetime import date\nseen = date({y}, {m}, {d})", "", [["due", exp, f"`due` should be {exp!r}."]], "from datetime import timedelta; (seen + timedelta(days=...)).isoformat()",
                f"from datetime import timedelta\ndue = (seen + timedelta(days={k})).isoformat()")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
