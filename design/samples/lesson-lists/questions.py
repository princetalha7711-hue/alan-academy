# Question generators for the Lists lesson.
# Every call builds a new question from random real-world data, so tests never repeat.
#   mcq(sub, rng)  -> {"key","q","code","o":[4 options],"a":index,"why"}
#   code(sub, rng) -> {"key","title","prompt","setup","starter","checks","hint","solution"}
# Answers are computed by running Python, never typed by hand.
import random

# ---------- real-world scenes ----------
SCENES = [
    dict(name="clinic", var="patients", thing="patient", things="patients", where="the clinic's waiting list",
         items=["Ayesha", "Bilal", "Chen", "Dana", "Emeka", "Farah", "Gita", "Hamza", "Ines", "Jamal", "Kiran", "Lena"]),
    dict(name="pharmacy", var="meds", thing="medicine", things="medicines", where="today's prescription list",
         items=["metformin", "amoxicillin", "insulin", "atorvastatin", "omeprazole", "amlodipine", "salbutamol", "paracetamol", "ibuprofen", "warfarin"]),
    dict(name="delivery", var="stops", thing="stop", things="stops", where="a courier's route for the day",
         items=["Lahore", "Karachi", "Islamabad", "Multan", "Peshawar", "Quetta", "Faisalabad", "Sialkot", "Hyderabad", "Gujranwala"]),
    dict(name="shop", var="orders", thing="order", things="orders", where="an online shop's order queue",
         items=["ORD-101", "ORD-102", "ORD-103", "ORD-104", "ORD-105", "ORD-106", "ORD-107", "ORD-108", "ORD-109", "ORD-110"]),
    dict(name="airport", var="flights", thing="flight", things="flights", where="the departures board",
         items=["PK301", "EK623", "QR611", "TK715", "PK785", "EY232", "SV735", "FZ338", "WY324", "GF771"]),
]
NUMS = [
    dict(var="hr", who="The ward doctor", what="heart rate", unit="bpm", lo=55, hi=150, where="a patient's heart rate, one reading per hour"),
    dict(var="sales", who="The store manager", what="daily sales", unit="units", lo=10, hi=300, where="a shop's sales for each day this week"),
    dict(var="temps", who="The triage nurse", what="temperature", unit="°C", lo=35, hi=41, where="body temperatures of patients in the emergency room", dec=True),
    dict(var="scores", who="The teacher", what="exam score", unit="marks", lo=30, hi=100, where="the scores of a class in a statistics exam"),
    dict(var="glucose", who="The diabetes specialist", what="glucose", unit="mg/dL", lo=70, hi=250, where="a diabetic patient's glucose readings this week"),
]
def scene(rng): return rng.choice(SCENES)
def nums(rng, n=None):
    s = rng.choice(NUMS); n = n or rng.randint(6, 9)
    xs = [round(rng.uniform(s["lo"], s["hi"]), 1) for _ in range(n)] if s.get("dec") else [rng.randint(s["lo"], s["hi"]) for _ in range(n)]
    return s, xs

def run(setup, expr):
    ns = {}; exec(setup, ns)
    try: return repr(eval(expr, ns))
    except Exception as e: return type(e).__name__

def finish(rng, key, q, code, right, wrongs, why):
    opts = [right]
    for w in wrongs:
        if w not in opts: opts.append(w)
    filler = ["None", "[]", "IndexError", "ValueError", "TypeError", "True", "False", "0", "1"]
    rng.shuffle(filler)
    for f in filler:
        if len(opts) >= 4: break
        if f not in opts: opts.append(f)
    opts = opts[:4]; order = list(range(4)); rng.shuffle(order)
    return dict(key=key, q=q, code=code, o=[opts[i] for i in order], a=order.index(0), why=why)

# ---------- multiple-choice templates, by subtopic ----------
MCQ = {}
def mcq_t(sub):
    def wrap(f): MCQ.setdefault(sub, []).append(f); return f
    return wrap

@mcq_t("create")
def c_len(rng):
    s = scene(rng); xs = rng.sample(s["items"], rng.randint(3, 5)); dup = rng.choice(xs); xs2 = xs + [dup]; rng.shuffle(xs2)
    setup = f"{s['var']} = {xs2!r}"
    return finish(rng, "c_len", f"In {s['where']}, one {s['thing']} was entered twice by mistake. What does `len({s['var']})` give?", setup,
                  run(setup, f"len({s['var']})"), [repr(len(xs2) - 1), repr(len(set(xs2)) - 1), repr(len(xs2) + 1)],
                  "len counts every item, repeats included.")
@mcq_t("create")
def c_range(rng):
    a = rng.randint(1, 5); b = a + rng.randint(3, 5); setup = ""
    return finish(rng, "c_range", f"A nurse numbers the beds on a ward with `beds = list(range({a}, {b}))`. Which list is `beds`?", f"beds = list(range({a}, {b}))",
                  repr(list(range(a, b))), [repr(list(range(a, b + 1))), repr(list(range(a - 1, b))), repr(list(range(a + 1, b + 1)))],
                  f"range({a}, {b}) starts at {a} and stops before {b}.")
@mcq_t("create")
def c_mixed(rng):
    s = scene(rng); it = rng.choice(s["items"]); n = rng.randint(2, 9)
    setup = f"record = [{it!r}, {n}, [{n}, {n + 1}]]"
    return finish(rng, "c_mixed", f"A record in {s['where']} is stored as a list. How many items does it hold?", setup,
                  run(setup, "len(record)"), ["4", "2", "TypeError"], "The inner list counts as one item, so there are three: a string, a number and a list.")

@mcq_t("index")
def i_value(rng):
    s = scene(rng); xs = rng.sample(s["items"], rng.randint(5, 7)); k = rng.choice([0, 1, 2, -1, -2])
    setup = f"{s['var']} = {xs!r}"
    return finish(rng, "i_value", f"`{s['var']}` holds {s['where']}, in order. What is `{s['var']}[{k}]`?", setup,
                  run(setup, f"{s['var']}[{k}]"), [repr(xs[k + 1]) if k < len(xs) - 1 else repr(xs[0]), repr(xs[k - 1]), repr(xs[abs(k)] if abs(k) < len(xs) else xs[0])],
                  "Positions start at 0, and negative positions count back from the end: -1 is the last item.")
@mcq_t("index")
def i_error(rng):
    s = scene(rng); n = rng.randint(4, 7); xs = rng.sample(s["items"], n); setup = f"{s['var']} = {xs!r}"
    return finish(rng, "i_error", f"`{s['var']}` has {n} {s['things']}. Which of these stops the program with an IndexError?", setup,
                  f"{s['var']}[{n}]", [f"{s['var']}[{n - 1}]", f"{s['var']}[-{n}]", f"{s['var']}[{n - 2}:{n + 3}]"],
                  f"With {n} items the positions are 0 to {n - 1}. Index {n} does not exist. Negative -{n} is the first item, and slices never raise an error.")
@mcq_t("index")
def i_sum(rng):
    s, xs = nums(rng); i, j = rng.sample([0, 1, 2, -1, -2], 2); setup = f"{s['var']} = {xs!r}"
    return finish(rng, "i_sum", f"`{s['var']}` holds {s['where']}. A report needs `{s['var']}[{i}] + {s['var']}[{j}]`. What is it?", setup,
                  run(setup, f"round({s['var']}[{i}] + {s['var']}[{j}], 1)"),
                  [run(setup, f"round({s['var']}[{i + 1 if i >= 0 else i - 1}] + {s['var']}[{j}], 1)"), run(setup, f"round({s['var']}[{i}] + {s['var']}[{j + 1 if j >= 0 else j - 1}], 1)"), run(setup, f"round({s['var']}[{abs(i)}] + {s['var']}[{abs(j)}], 1)")],
                  "Find each value by its position first (from 0, or from the end for negatives), then add.")

@mcq_t("slice")
def s_range(rng):
    s, xs = nums(rng); i = rng.randint(1, 3); j = i + rng.randint(2, 3); setup = f"{s['var']} = {xs!r}"
    return finish(rng, "s_range", f"`{s['var']}` holds {s['where']}. What is `{s['var']}[{i}:{j}]`?", setup,
                  run(setup, f"{s['var']}[{i}:{j}]"), [run(setup, f"{s['var']}[{i}:{j + 1}]"), run(setup, f"{s['var']}[{i - 1}:{j}]"), run(setup, f"{s['var']}[{i + 1}:{j + 1}]")],
                  f"A slice starts at position {i} and stops just before position {j}.")
@mcq_t("slice")
def s_which(rng):
    s, xs = nums(rng); k = rng.randint(2, 4); v = s["var"]
    return finish(rng, "s_which", f"`{v}` holds {s['where']}. {s['who']} wants the **last {k}** values. Which code gives them?", f"{v} = {xs!r}",
                  f"{v}[-{k}:]", [f"{v}[:{k}]", f"{v}[-{k}]", f"{v}[{k}:]"], f"A negative start counts from the end, and an empty stop means 'to the end'. {v}[-{k}] would be one value, not a list.")
@mcq_t("slice")
def s_step(rng):
    s, xs = nums(rng); setup = f"{s['var']} = {xs!r}"; st = rng.choice(["::2", "1::2", "::-1"])
    return finish(rng, "s_step", f"`{s['var']}` holds {s['where']}. What is `{s['var']}[{st}]`?", setup,
                  run(setup, f"{s['var']}[{st}]"), [run(setup, f"{s['var']}[{x}]") for x in ["::2", "1::2", "::-1", "::3"] if x != st],
                  "The third number is the step: 2 takes every second item, and -1 walks backwards through the whole list.")

@mcq_t("change")
def ch_assign(rng):
    meds = rng.sample(SCENES[1]["items"], 4); i = rng.randrange(4); new = rng.choice([m for m in SCENES[1]["items"] if m not in meds])
    setup = f"plan = {meds!r}\nplan[{i}] = {new!r}"
    return finish(rng, "ch_assign", f"A patient's medicines are in `plan`. The doctor switches the medicine at position {i} to {new}. After the code below, what is `plan`?", setup,
                  run(setup, "plan"), [repr(meds[:i] + [new] + meds[i:]), repr(meds[:i + 1] + [new] + meds[i + 2:]) if i < 3 else repr(meds + [new]), repr(meds)],
                  "Assigning to a position replaces that one item; the list keeps its length.")
@mcq_t("change")
def ch_slice(rng):
    xs = rng.sample(range(10, 99), 5); i = rng.randint(0, 2); k = rng.randint(1, 3)
    setup = f"doses = {xs!r}\ndoses[{i}:{i + 2}] = {[0] * k!r}"
    return finish(rng, "ch_slice", f"A dosing schedule is in `doses`. After this change, how many doses does it hold?", setup,
                  run(setup, "len(doses)"), [repr(5), repr(5 - k), repr(5 + k)], f"Slice assignment swaps 2 items for {k} new ones, so the length becomes 5 - 2 + {k}.")
@mcq_t("change")
def ch_keep(rng):
    p = rng.choice([10, 15, 20, 25])
    return finish(rng, "ch_keep", f"A shop wants sale prices {p}% lower but must keep the original prices for its records. Which line does that?", "prices = [12.0, 4.5, 30.0]",
                  f"sale = [x * {1 - p / 100} for x in prices]", [f"prices = [x * {1 - p / 100} for x in prices]", f"for x in prices: x = x * {1 - p / 100}", f"sale = prices; sale[0] = sale[0] * {1 - p / 100}"],
                  "A comprehension builds a new list and leaves the old one alone. Reassigning prices loses the originals; changing x in a loop changes nothing; sale = prices is the same list.")

@mcq_t("add")
def a_appext(rng):
    s = scene(rng); xs = rng.sample(s["items"], 3); new = [x for x in s["items"] if x not in xs][:2]; m = rng.choice(["append", "extend"])
    setup = f"{s['var']} = {xs!r}\n{s['var']}.{m}({new!r})"
    return finish(rng, "a_appext", f"Two new {s['things']} arrive for {s['where']}. After the code below, what is `len({s['var']})`?", setup,
                  run(setup, f"len({s['var']})"), [repr(5 if m == "append" else 4), repr(3), "TypeError"],
                  "append adds its argument as ONE item (here a whole list); extend adds every item of the other list.")
@mcq_t("add")
def a_insert(rng):
    s = scene(rng); xs = rng.sample(s["items"], 3); new = [x for x in s["items"] if x not in xs][0]; pos = rng.randint(0, 2)
    setup = f"{s['var']} = {xs!r}\n{s['var']}.insert({pos}, {new!r})"
    return finish(rng, "a_insert", f"An urgent {s['thing']} is added to {s['where']}. What is `{s['var']}` after this code?", setup,
                  run(setup, s["var"]), [repr(xs[:pos + 1] + [new] + xs[pos + 1:]), repr(xs + [new]), repr([new] + xs) if pos else repr(xs[:1] + [new] + xs[1:])],
                  f"insert({pos}, item) puts the item at position {pos} and pushes the rest along.")
@mcq_t("add")
def a_none(rng):
    s = scene(rng); xs = rng.sample(s["items"], 3); new = [x for x in s["items"] if x not in xs][0]
    setup = f"{s['var']} = {xs!r}\n{s['var']} = {s['var']}.append({new!r})"
    return finish(rng, "a_none", f"A new developer adds a {s['thing']} to {s['where']} like this. What is `{s['var']}` afterwards?", setup,
                  run(setup, s["var"]), [repr(xs + [new]), repr(xs), "AttributeError"],
                  "append changes the list and returns None, so the name now points at None. Write the call on its own line, without '='.")

@mcq_t("remove")
def r_value(rng):
    s = scene(rng); xs = rng.sample(s["items"], 4); d = rng.choice(xs); xs = xs + [d]; rng.shuffle(xs)
    setup = f"{s['var']} = {xs!r}\n{s['var']}.remove({d!r})"
    allgone = [x for x in xs if x != d]
    return finish(rng, "r_value", f"{d} appears twice in {s['where']}. After `.remove({d!r})`, what is `{s['var']}`?", setup,
                  run(setup, s["var"]), [repr(allgone), repr(xs), repr(xs[:-1])], "remove deletes only the FIRST matching item. To remove every copy, build a new list with a comprehension.")
@mcq_t("remove")
def r_pop(rng):
    s = scene(rng); xs = rng.sample(s["items"], 5); i = rng.choice(["", "0", "1"])
    setup = f"{s['var']} = {xs!r}\nout = {s['var']}.pop({i})"
    return finish(rng, "r_pop", f"The next {s['thing']} is taken from {s['where']} with `out = {s['var']}.pop({i})`. What is `out`?", setup,
                  run(setup, "out"), [repr(xs[0]) if i == "" else repr(xs[-1]), "None", repr(xs[1]) if i != "1" else repr(xs[2])],
                  "pop() removes and returns the last item; pop(i) removes and returns the item at position i.")
@mcq_t("remove")
def r_missing(rng):
    s = scene(rng); xs = rng.sample(s["items"], 4); miss = [x for x in s["items"] if x not in xs][0]
    return finish(rng, "r_missing", f"Someone tries `{s['var']}.remove({miss!r})`, but {miss} is not in {s['where']}. What happens?", f"{s['var']} = {xs!r}",
                  "ValueError", ["Nothing; the list stays the same", "IndexError", "It removes the last item instead"],
                  "remove raises ValueError when the value is missing. Check with `if x in list:` first.")

@mcq_t("search")
def se_count(rng):
    pool = ["fever", "cough", "rash", "headache", "nausea"]; xs = [rng.choice(pool) for _ in range(rng.randint(8, 11))]; t = rng.choice(xs)
    setup = f"symptoms = {xs!r}"
    return finish(rng, "se_count", f"`symptoms` lists the main complaint of each patient this morning. The clinic manager asks how many had {t}. What does `symptoms.count({t!r})` give?", setup,
                  run(setup, f"symptoms.count({t!r})"), [repr(xs.count(t) + 1), repr(xs.index(t)), repr(len(set(xs)))], "count returns how many items equal the value.")
@mcq_t("search")
def se_index(rng):
    s = scene(rng); xs = rng.sample(s["items"], 6); t = rng.choice(xs[1:])
    setup = f"{s['var']} = {xs!r}"
    return finish(rng, "se_index", f"Where in {s['where']} is {t}? What does `{s['var']}.index({t!r})` give?", setup,
                  run(setup, f"{s['var']}.index({t!r})"), [repr(xs.index(t) + 1), repr(xs.index(t) - 1), "True"], "index gives the position counted from 0, not from 1.")
@mcq_t("search")
def se_avg(rng):
    s, xs = nums(rng, rng.randint(4, 5)); setup = f"{s['var']} = {xs!r}"
    return finish(rng, "se_avg", f"`{s['var']}` holds {s['where']}. What is `round(sum({s['var']}) / len({s['var']}), 1)`?", setup,
                  run(setup, f"round(sum({s['var']}) / len({s['var']}), 1)"), [run(setup, f"round(sum({s['var']}) / (len({s['var']}) - 1), 1)"), run(setup, f"round(max({s['var']}) / len({s['var']}), 1)"), run(setup, f"round(sum({s['var']}[1:]) / len({s['var']}), 1)")],
                  "Average = total ÷ count: sum adds the values and len counts them.")

@mcq_t("sort")
def so_top(rng):
    s, xs = nums(rng); k = rng.randint(2, 3); setup = f"{s['var']} = {xs!r}"
    return finish(rng, "so_top", f"`{s['var']}` holds {s['where']}. What is `sorted({s['var']}, reverse=True)[:{k}]`?", setup,
                  run(setup, f"sorted({s['var']}, reverse=True)[:{k}]"), [run(setup, f"sorted({s['var']})[:{k}]"), run(setup, f"{s['var']}[:{k}]"), run(setup, f"sorted({s['var']}, reverse=True)[:{k + 1}]")],
                  "reverse=True sorts from highest to lowest; the slice then keeps the first k.")
@mcq_t("sort")
def so_none(rng):
    s, xs = nums(rng, 4); setup = f"{s['var']} = {xs!r}\nranked = {s['var']}.sort()"
    return finish(rng, "so_none", f"An analyst writes `ranked = {s['var']}.sort()` to rank {s['where']}. What is `ranked`?", setup,
                  run(setup, "ranked"), [repr(sorted(xs)), repr(xs), repr(sorted(xs, reverse=True))], ".sort() sorts the list in place and returns None. Use ranked = sorted(...) for a new list.")
@mcq_t("sort")
def so_key(rng):
    s = scene(rng); xs = rng.sample(s["items"], 4); setup = f"{s['var']} = {xs!r}"
    return finish(rng, "so_key", f"What is `sorted({s['var']}, key=len)` for these {s['things']}?", setup,
                  run(setup, f"sorted({s['var']}, key=len)"), [run(setup, f"sorted({s['var']})"), run(setup, f"sorted({s['var']}, key=len, reverse=True)"), repr(xs)],
                  "key=len sorts by the length of each string, shortest first. Items of equal length keep their original order.")

@mcq_t("copy")
def co_alias(rng):
    xs = rng.sample(range(60, 200), 4); v = rng.randint(60, 200); m = rng.choice(["b = a", "b = a.copy()", "b = a[:]", "b = list(a)"])
    setup = f"a = {xs!r}\n{m}\nb.append({v})"
    return finish(rng, "co_alias", f"`a` holds today's glucose readings and `b` is meant as a working copy. After the code below, what is `a`?", setup,
                  run(setup, "a"), [repr(xs + [v]) if m != "b = a" else repr(xs), repr([v]), repr(xs[:-1] + [v])],
                  "b = a gives the same list a second name, so a changes too. a.copy(), a[:] and list(a) make a new list.")
@mcq_t("copy")
def co_is(rng):
    m = rng.choice(["b = a", "b = a.copy()"]); setup = f"a = [1, 2, 3]\n{m}"
    return finish(rng, "co_is", f"After `{m}`, what is `a is b`?", setup, run(setup, "a is b"), [run(setup, "not (a is b)"), "None", "TypeError"],
                  "`is` asks whether two names point at the very same object. Assignment shares the object; .copy() makes a new one.")
@mcq_t("copy")
def co_shallow(rng):
    v = rng.randint(10, 99); setup = f"wards = [[1, 2], [3, 4]]\nbackup = wards.copy()\nwards[0].append({v})"
    return finish(rng, "co_shallow", f"Each inner list is one ward's beds. After the code below, what is `backup`?", setup,
                  run(setup, "backup"), ["[[1, 2], [3, 4]]", f"[[1, 2, {v}], [3, 4], {v}]", f"[[1, 2], [3, 4, {v}]]"],
                  ".copy() is shallow: the outer list is new, but the inner lists are shared. Use copy.deepcopy for a fully separate copy.")

@mcq_t("loop")
def l_filter(rng):
    s, xs = nums(rng); th = sorted(xs)[len(xs) // 2]; setup = f"{s['var']} = {xs!r}"
    return finish(rng, "l_filter", f"`{s['var']}` holds {s['where']}. What does `[x for x in {s['var']} if x > {th}]` give?", setup,
                  run(setup, f"[x for x in {s['var']} if x > {th}]"), [run(setup, f"[x for x in {s['var']} if x >= {th}]"), run(setup, f"[x for x in {s['var']} if x < {th}]"), run(setup, f"sorted([x for x in {s['var']} if x > {th}])")],
                  "The comprehension keeps, in their original order, only the items that pass the test.")
@mcq_t("loop")
def l_enum(rng):
    s = scene(rng); xs = rng.sample(s["items"], 3); setup = f"{s['var']} = {xs!r}\npairs = [(i, x) for i, x in enumerate({s['var']})]"
    return finish(rng, "l_enum", f"What is `pairs` after this code over {s['where']}?", setup, run(setup, "pairs"),
                  [repr([(i + 1, x) for i, x in enumerate(xs)]), repr(list(enumerate(xs))[1:]), repr([(x, i) for i, x in enumerate(xs)])], "enumerate gives (position, item) pairs, starting at position 0.")
@mcq_t("loop")
def l_mod(rng):
    xs = [rng.choice([1, 2, 2, 3]) for _ in range(5)]; setup = f"x = {xs!r}\nfor v in x:\n    if v == 2:\n        x.remove(v)"
    return finish(rng, "l_mod", f"A script tries to remove every 2 from `x` while looping over it. What is `x` afterwards?", setup, run(setup, "x"),
                  [repr([v for v in xs if v != 2]), repr(xs), "IndexError"],
                  "Removing while looping makes the loop skip the next item, so some 2s can survive. Build a new list instead: [v for v in x if v != 2].")

@mcq_t("nested")
def n_cell(rng):
    g = [[rng.randint(1, 9) for _ in range(3)] for _ in range(3)]; r, c = rng.randrange(3), rng.randrange(3); setup = f"beds = {g!r}"
    return finish(rng, "n_cell", f"`beds` stores free beds per ward (rows) and per day (columns). What is `beds[{r}][{c}]`?", setup,
                  run(setup, f"beds[{r}][{c}]"), [run(setup, f"beds[{c}][{r}]") if r != c else run(setup, f"beds[{(r + 1) % 3}][{c}]"), run(setup, f"beds[{r}][{(c + 1) % 3}]"), run(setup, f"beds[{r}]")],
                  "The first index picks the row, the second the item in that row.")
@mcq_t("nested")
def n_len(rng):
    rows, cols = rng.randint(2, 5), rng.randint(2, 5); setup = f"table = [[0] * {cols} for _ in range({rows})]"
    return finish(rng, "n_len", f"A timetable has {rows} rows (rooms) and {cols} columns (time slots). What is `len(table)`?", setup,
                  run(setup, "len(table)"), [repr(cols), repr(rows * cols), repr(rows + cols)], "len of the outer list counts its rows; len(table[0]) counts the columns.")

# ---------- coding templates (real-world tasks) ----------
CODE = {}
def code_t(sub):
    def wrap(f): CODE.setdefault(sub, []).append(f); return f
    return wrap
def task(key, title, prompt, setup, starter, checks, hint, solution):
    return dict(key=key, title=title, prompt=prompt, setup=setup, starter=starter, checks=checks, hint=hint, solution=solution)

@code_t("create")
def k_create(rng):
    s = scene(rng); xs = rng.sample(s["items"], 3)
    return task("k_create", "Start a list", f"Three {s['things']} are confirmed for {s['where']}: {', '.join(xs)}. Make a list `{s['var']}` with them in that order, and set `n` to how many there are using `len`.",
                "", f"{s['var']} = \nn = ", [[s["var"], xs, f"`{s['var']}` should be {xs!r}."], ["n", 3, "`n` should be 3."]],
                "Square brackets, items separated by commas. Then n = len(...).", f"{s['var']} = {xs!r}\nn = len({s['var']})")
@code_t("index")
def k_index(rng):
    s = scene(rng); xs = rng.sample(s["items"], rng.randint(5, 8)); w = rng.choice([("first", 0), ("last", -1), ("second", 1), ("second to last", -2)])
    return task("k_index", "Pick one item", f"`{s['var']}` holds {s['where']}, in order. The supervisor asks for the **{w[0]}** {s['thing']}. Store it in `pick`.",
                f"{s['var']} = {xs!r}", "pick = ", [["pick", xs[w[1]], f"`pick` should be {xs[w[1]]!r}."], [s["var"], xs, f"Do not change `{s['var']}`."]],
                "Positions start at 0; -1 is the last item.", f"pick = {s['var']}[{w[1]}]")
@code_t("slice")
def k_slice(rng):
    s, xs = nums(rng, rng.randint(7, 10)); k = rng.randint(2, 4); f = rng.choice(["first", "last"])
    exp = xs[:k] if f == "first" else xs[-k:]
    return task("k_slice", "Take a part", f"`{s['var']}` holds {s['where']}. {s['who']} wants to see only the **{f} {k}** values. Put them in `part`, keeping `{s['var']}` unchanged.",
                f"{s['var']} = {xs!r}", "part = ", [["part", exp, f"`part` should be {exp}."], [s["var"], xs, f"`{s['var']}` should not change."]],
                "list[:k] is the first k; list[-k:] the last k.", f"part = {s['var']}[:{k}]" if f == "first" else f"part = {s['var']}[-{k}:]")
@code_t("change")
def k_medswap(rng):
    meds = rng.sample(SCENES[1]["items"], 4); old = rng.choice(meds); new = rng.choice([m for m in SCENES[1]["items"] if m not in meds]); exp = [new if m == old else m for m in meds]
    return task("k_medswap", "Change a medicine", f"You work at the clinic desk. A patient's current medicines are in `plan`. The doctor says: stop **{old}** and give **{new}** in its place, at the same position. Update `plan` itself.",
                f"plan = {meds!r}", "", [["plan", exp, f"`plan` should be {exp}."]],
                "Find the position with plan.index(...), then assign to that position.", f"plan[plan.index({old!r})] = {new!r}")
@code_t("change")
def k_price(rng):
    xs = [round(rng.uniform(5, 60), 2) for _ in range(5)]; p = rng.choice([10, 20, 30]); exp = [round(x * (1 - p / 100), 2) for x in xs]
    return task("k_price", "Sale prices", f"A pharmacy runs a {p}% discount week. Make `sale` with every price in `prices` reduced by {p}%, rounded to 2 decimals. The original `prices` must stay for the accounts.",
                f"prices = {xs!r}", "sale = ", [["sale", exp, f"`sale` should be {exp}."], ["prices", xs, "`prices` should not change."]],
                f"[round(x * {1 - p / 100}, 2) for x in prices]", f"sale = [round(x * {1 - p / 100}, 2) for x in prices]")
@code_t("add")
def k_restock(rng):
    s = SCENES[2]; xs = rng.sample(s["items"], 3); rest = [c for c in s["items"] if c not in xs]; a, b = rest[0], rest[1]; more = rest[2:4]; pos = rng.randint(0, 2)
    exp = xs.copy(); exp.append(a); exp.insert(pos, b); exp.extend(more)
    return task("k_restock", "Update a route", f"The courier's `route` changes three times today, in this order: add **{a}** at the end; an urgent parcel puts **{b}** at position **{pos}**; then every city in `extra` is added at the end.",
                f"route = {xs!r}\nextra = {more!r}", "", [["route", exp, f"`route` should be {exp}."]],
                "append for one item at the end, insert(position, item), extend(list) for many.", f"route.append({a!r})\nroute.insert({pos}, {b!r})\nroute.extend(extra)")
@code_t("remove")
def k_discharge(rng):
    xs = rng.sample(SCENES[0]["items"], 6); gone = xs[rng.randint(1, 4)]; exp = xs.copy(); exp.remove(gone); last = exp.pop()
    return task("k_discharge", "Discharge and transfer", f"`ward` lists the patients on Ward 3. **{gone}** is discharged: remove the name. Then the last patient in the list is transferred: take them out and keep the name in `moved`.",
                f"ward = {xs!r}", "", [["ward", exp, f"`ward` should be {exp}."], ["moved", last, f"`moved` should be {last!r}."]],
                "remove(name) by value; pop() takes and returns the last item.", f"ward.remove({gone!r})\nmoved = ward.pop()")
@code_t("search")
def k_audit(rng):
    pool = ["fever", "cough", "rash", "headache", "nausea"]; xs = [rng.choice(pool) for _ in range(rng.randint(8, 12))]; s = rng.choice(xs); t = rng.choice([p for p in pool + ["dizziness"] if p != s])
    return task("k_audit", "Morning audit", f"`symptoms` lists each patient's main complaint this morning. For the health officer: set `n` to how many had **{s}**, `first` to the position of the first {s}, and `any_other` to whether anyone had **{t}** (True or False).",
                f"symptoms = {xs!r}", "n = \nfirst = \nany_other = ", [["n", xs.count(s), f"`n` should be {xs.count(s)}."], ["first", xs.index(s), f"`first` should be {xs.index(s)}."], ["any_other", t in xs, f"`any_other` should be {t in xs}."]],
                "count, index, and `in`.", f"n = symptoms.count({s!r})\nfirst = symptoms.index({s!r})\nany_other = {t!r} in symptoms")
@code_t("sort")
def k_triage(rng):
    s, xs = nums(rng); k = rng.randint(2, 4); exp = sorted(xs, reverse=True)[:k]
    return task("k_triage", "Highest first", f"`{s['var']}` holds {s['where']}. {s['who']} wants the **{k} highest** values, highest first, in `top`, without changing the order of `{s['var']}`.",
                f"{s['var']} = {xs!r}", "top = ", [["top", exp, f"`top` should be {exp}."], [s["var"], xs, f"`{s['var']}` changed order: use sorted(), not .sort()."]],
                "sorted(list, reverse=True)[:k]", f"top = sorted({s['var']}, reverse=True)[:{k}]")
@code_t("copy")
def k_backup(rng):
    xs = [rng.randint(70, 250) for _ in range(5)]; v = rng.randint(70, 250)
    return task("k_backup", "Keep the raw data", f"Before cleaning a patient's glucose readings, an analyst keeps `raw` as a backup, then adds a corrected reading {v} to `clean`. The starter code also changes `raw`. Fix it.",
                f"readings = {xs!r}", f"raw = readings\nclean = readings\nclean.append({v})", [["raw", xs, f"`raw` should still be {xs}."], ["clean", xs + [v], f"`clean` should be {xs + [v]}."]],
                "Each name needs its own list: .copy().", f"raw = readings.copy()\nclean = readings.copy()\nclean.append({v})")
@code_t("loop")
def k_fever(rng):
    xs = [round(rng.uniform(35.5, 40.5), 1) for _ in range(rng.randint(7, 10))]; th = rng.choice([37.5, 38.0, 38.5]); exp = [x for x in xs if x >= th]; f = [round(x * 9 / 5 + 32, 1) for x in exp]
    return task("k_fever", "Fever screening", f"`temps` holds temperatures (°C) taken at the hospital entrance. Make `fever` with every temperature of **{th} or more**, in order, and `fever_f` with the same values in Fahrenheit (°C × 9/5 + 32), rounded to 1 decimal.",
                f"temps = {xs!r}", "fever = \nfever_f = ", [["fever", exp, f"`fever` should be {exp}."], ["fever_f", f, f"`fever_f` should be {f}."]],
                "Two comprehensions: one with an if, one with a calculation.", f"fever = [t for t in temps if t >= {th}]\nfever_f = [round(t * 9 / 5 + 32, 1) for t in fever]")
@code_t("nested")
def k_beds(rng):
    g = [[rng.randint(0, 9) for _ in range(3)] for _ in range(rng.randint(3, 4))]; r = rng.randrange(len(g)); c = rng.randrange(3)
    return task("k_beds", "Free beds", f"`beds` stores free beds: one row per ward, one column per day (Mon, Tue, Wed). Set `cell` to ward **{r}**'s free beds on day **{c}** (both from 0), and `monday` to the list of every ward's Monday value.",
                f"beds = {g!r}", "cell = \nmonday = ", [["cell", g[r][c], f"`cell` should be {g[r][c]}."], ["monday", [row[0] for row in g], f"`monday` should be {[row[0] for row in g]}."]],
                "beds[r][c]; a column takes one value from each row.", f"cell = beds[{r}][{c}]\nmonday = [row[0] for row in beds]")

SUBS = ["create", "index", "slice", "change", "add", "remove", "search", "sort", "copy", "loop", "nested"]

def make_test(subs, kind, n, seed, seen=()):
    """Build a fresh test: mix templates across the given subtopics, skip question keys seen before when possible."""
    rng = random.Random(seed); out = []; used = set(); seen = set(seen)
    pool_m = [(s, f) for s in subs for f in MCQ.get(s, [])]; pool_c = [(s, f) for s in subs for f in CODE.get(s, [])]
    kinds = ["mcq"] * n if kind == "mcq" else ["code"] * n if kind == "code" else [("mcq" if i % 2 == 0 else "code") for i in range(n)]
    for i, k in enumerate(kinds):
        pool = pool_m if k == "mcq" else pool_c
        rng.shuffle(pool); fresh = sorted(pool, key=lambda p: (p[1].__name__ in used) * 2 + (p[1].__name__ in seen))
        s, f = fresh[0]; used.add(f.__name__)
        q = f(random.Random(rng.random())); q["kind"] = k; q["sub"] = s; q["uid"] = f"{f.__name__}:{rng.random():.12f}"; out.append(q)
    return out

def grade_code(q, code):
    import io, contextlib
    ns = {}; out = io.StringIO()
    try:
        exec(q["setup"], ns)
        with contextlib.redirect_stdout(out): exec(code, ns)
    except Exception as e:
        return False, f"Your code stopped with an error: {type(e).__name__}: {e}", out.getvalue()
    for expr, want, msg in q["checks"]:
        try: got = eval(expr, ns)
        except NameError as e: return False, f"I can't find {e.name!r}. Did you create it with that exact name?", out.getvalue()
        if got != want: return False, msg + f" Yours is {got!r}.", out.getvalue()
    return True, "Correct!", out.getvalue()

if __name__ == "__main__":
    bad = 0
    for s in SUBS:
        assert s in MCQ and s in CODE, s
    for s, fs in MCQ.items():
        for f in fs:
            for seed in range(400):
                q = f(random.Random(seed))
                if len(set(q["o"])) != 4: bad += 1; print("DUP OPTIONS", f.__name__, seed, q["o"]); break
                if not (0 <= q["a"] < 4): bad += 1; print("BAD ANSWER", f.__name__); break
    for s, fs in CODE.items():
        for f in fs:
            for seed in range(400):
                q = f(random.Random(seed))
                if not grade_code(q, q["solution"])[0]: bad += 1; print("SOLUTION FAILS", f.__name__, seed, grade_code(q, q["solution"])); break
                if grade_code(q, q["starter"])[0]: bad += 1; print("STARTER PASSES", f.__name__, seed); break
    t = make_test(SUBS, "both", 10, 1); assert len(t) == 10 and len({q["key"] for q in t}) >= 8
    print(sum(len(v) for v in MCQ.values()), "MCQ templates,", sum(len(v) for v in CODE.values()), "coding templates:", "all good" if not bad else f"{bad} problems")
