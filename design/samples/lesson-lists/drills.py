# Practice drills for "Lists in Python".
# Each drill is a function gen(rng) that returns one fresh exercise as a dict:
#   prompt  - what the student must do (markdown)
#   setup   - code run before the student's code (the data)
#   starter - what the editor starts with
#   checks  - list of [python expression, expected value, message shown if wrong]
#   hint, solution
# The page calls gen with a new seed every time the student asks for another example.
import random

NAMES = ["Ayesha", "Bilal", "Chen", "Dana", "Emeka", "Farah", "Gita", "Hamza", "Ines", "Jamal", "Kiran", "Lena", "Musa", "Noor", "Omar", "Priya"]
CITIES = ["Lahore", "Karachi", "Islamabad", "Multan", "Peshawar", "Quetta", "Faisalabad", "Sialkot"]

DRILLS = {}
def drill(title, topic):
    def wrap(f):
        DRILLS[f.__name__] = {"gen": f, "title": title, "topic": topic}
        return f
    return wrap

@drill("Pick out one item", "index")
def pick_item(rng):
    xs = rng.sample(NAMES, rng.randint(5, 8))
    pos = rng.choice(["first", "last", "second", "third", "second to last"])
    idx = {"first": 0, "last": -1, "second": 1, "third": 2, "second to last": -2}[pos]
    return dict(
        prompt=f"`queue` holds the patients waiting today, in arrival order. Store the **{pos}** patient in a variable called `nxt`.",
        setup=f"queue = {xs!r}", starter="nxt = ",
        checks=[["nxt", xs[idx], f"`nxt` should be {xs[idx]!r}, the {pos} name in the list."], ["queue", xs, "Do not change `queue`; only read from it."]],
        hint="Positions start at 0. Negative positions count from the end: -1 is the last item.",
        solution=f"nxt = queue[{idx}]")

@drill("Slice a part of a list", "slice")
def slice_part(rng):
    n = rng.randint(7, 10)
    xs = [rng.randint(50, 180) for _ in range(n)]
    kind = rng.choice(["range", "first", "last", "every_other"])
    if kind == "range":
        i = rng.randint(1, 3); j = rng.randint(i + 2, n - 1)
        task = f"the readings from position **{i}** up to, but not including, position **{j}**"; sol = f"part = readings[{i}:{j}]"; exp = xs[i:j]
    elif kind == "first":
        k = rng.randint(2, 4); task = f"the **first {k}** readings"; sol = f"part = readings[:{k}]"; exp = xs[:k]
    elif kind == "last":
        k = rng.randint(2, 4); task = f"the **last {k}** readings"; sol = f"part = readings[-{k}:]"; exp = xs[-k:]
    else:
        task = "**every second** reading, starting with the first"; sol = "part = readings[::2]"; exp = xs[::2]
    return dict(
        prompt=f"`readings` holds a patient's heart rate, one reading per hour. Make a new list `part` with {task}.",
        setup=f"readings = {xs!r}", starter="part = ",
        checks=[["part", exp, f"`part` should be {exp}."], ["readings", xs, "`readings` itself should stay the same."]],
        hint="A slice is list[start:stop:step]. stop is not included; leave start or stop empty to mean 'from the beginning' or 'to the end'.",
        solution=sol)

@drill("Change items in place", "change")
def change_items(rng):
    prices = [round(rng.uniform(2, 40), 2) for _ in range(rng.randint(4, 6))]
    i = rng.randrange(len(prices)); new = round(rng.uniform(2, 40), 2)
    exp = prices.copy(); exp[i] = new
    pct = rng.choice([10, 20, 25])
    exp2 = [round(p * (1 - pct / 100), 2) for p in exp]
    return dict(
        prompt=(f"`prices` holds today's prices. First, the item at position **{i}** now costs **{new}**: change it in the list. "
                f"Then make a new list `sale` with every price reduced by **{pct}%**, rounded to 2 decimal places. Keep `prices` with the full prices."),
        setup=f"prices = {prices!r}", starter="# change one price\n\n# make the sale list\nsale = ",
        checks=[["prices", exp, f"After your change, `prices` should be {exp}."], ["sale", exp2, f"`sale` should be {exp2}."]],
        hint=f"Assign to a position with prices[{i}] = ... . For the sale list, a list comprehension works: [round(p * {1 - pct/100}, 2) for p in prices].",
        solution=f"prices[{i}] = {new}\nsale = [round(p * {1 - pct/100}, 2) for p in prices]")

@drill("Add items", "add")
def add_items(rng):
    xs = rng.sample(CITIES, 3); rest = [c for c in CITIES if c not in xs]
    a = rest[0]; b = rest[1]; more = rest[2:4]; pos = rng.randint(0, 2)
    exp = xs.copy(); exp.append(a); exp.insert(pos, b); exp.extend(more)
    return dict(
        prompt=(f"`route` is a delivery route. Make three changes to it, in this order: add **{a!r}** at the end; "
                f"insert **{b!r}** at position **{pos}**; then add every city in `extra` to the end."),
        setup=f"route = {xs!r}\nextra = {more!r}", starter="",
        checks=[["route", exp, f"`route` should end up as {exp}."], ["len(route)", len(exp), f"`route` should have {len(exp)} cities."]],
        hint="append adds one item at the end, insert(position, item) adds one item anywhere, extend(other_list) adds every item of another list.",
        solution=f"route.append({a!r})\nroute.insert({pos}, {b!r})\nroute.extend(extra)")

@drill("Remove items", "remove")
def remove_items(rng):
    xs = rng.sample(NAMES, 7)
    gone = xs[rng.randint(1, 5)]
    exp = xs.copy(); exp.remove(gone); last = exp.pop(); first = exp.pop(0)
    return dict(
        prompt=(f"`ward` lists the patients on a ward. **{gone}** has been discharged: remove that name. "
                "Then the last patient in the list moves to another ward: take them out and keep their name in `moved`. "
                "Finally take out the first patient and keep their name in `first_out`."),
        setup=f"ward = {xs!r}", starter="",
        checks=[["ward", exp, f"`ward` should end up as {exp}."], ["moved", last, f"`moved` should be {last!r}."], ["first_out", first, f"`first_out` should be {first!r}."]],
        hint="remove(value) deletes the first matching value. pop() removes and returns the last item; pop(0) the first one.",
        solution=f"ward.remove({gone!r})\nmoved = ward.pop()\nfirst_out = ward.pop(0)")

@drill("Search and count", "search")
def search_count(rng):
    pool = ["fever", "cough", "rash", "headache", "nausea"]
    xs = [rng.choice(pool) for _ in range(rng.randint(8, 12))]
    s = rng.choice(xs); t = rng.choice([p for p in pool + ["dizziness", "back pain"] if p != s])
    return dict(
        prompt=(f"`symptoms` lists the main symptom of each patient seen this morning. Set `n` to how many patients had **{s}**, "
                f"`where` to the position of the first {s}, and `has_other` to True or False: did anyone have **{t}**?"),
        setup=f"symptoms = {xs!r}", starter="n = \nwhere = \nhas_other = ",
        checks=[["n", xs.count(s), f"`n` should be {xs.count(s)}."], ["where", xs.index(s), f"`where` should be {xs.index(s)}."], ["has_other", t in xs, f"`has_other` should be {t in xs}."]],
        hint="count(value) counts matches, index(value) finds the first position, and `value in list` gives True or False.",
        solution=f"n = symptoms.count({s!r})\nwhere = symptoms.index({s!r})\nhas_other = {t!r} in symptoms")

@drill("Sort and take the top", "sort")
def sort_top(rng):
    xs = rng.sample(range(40, 100), rng.randint(6, 9)); k = rng.randint(2, 4)
    exp = sorted(xs, reverse=True)[:k]
    return dict(
        prompt=f"`scores` holds exam scores. Make `top` with the **{k} highest** scores, highest first, **without changing `scores`**.",
        setup=f"scores = {xs!r}", starter="top = ",
        checks=[["top", exp, f"`top` should be {exp}."], ["scores", xs, "`scores` changed order. Use sorted(), which returns a new list, not .sort(), which changes the list itself."]],
        hint="sorted(list, reverse=True) gives a new list from highest to lowest; then slice the first k.",
        solution=f"top = sorted(scores, reverse=True)[:{k}]")

@drill("Copy, don't alias", "copy")
def copy_alias(rng):
    xs = [rng.randint(1, 9) for _ in range(5)]; v = rng.randint(10, 99)
    exp_b = xs + [v]
    return dict(
        prompt=(f"The starter code makes `backup` from `data`, then adds {v} to `backup`. Run it: `data` changes too. "
                "Fix the first line so `backup` is a real copy and `data` stays as it was."),
        setup=f"data = {xs!r}", starter=f"backup = data\nbackup.append({v})",
        checks=[["data", xs, f"`data` should still be {xs}. The two names point at one list: make a copy."], ["backup", exp_b, f"`backup` should be {exp_b}."]],
        hint="b = a gives the same list a second name. b = a.copy() (or a[:] or list(a)) makes a new list.",
        solution=f"backup = data.copy()\nbackup.append({v})")

@drill("Filter with a comprehension", "comprehension")
def comp_filter(rng):
    xs = [round(rng.uniform(35.5, 40.5), 1) for _ in range(rng.randint(7, 10))]; th = rng.choice([37.5, 38.0, 38.5])
    exp = [x for x in xs if x >= th]
    return dict(
        prompt=f"`temps` holds body temperatures in °C. Make `fever` with every temperature of **{th} or more**, in the same order.",
        setup=f"temps = {xs!r}", starter="fever = ",
        checks=[["fever", exp, f"`fever` should be {exp}."]],
        hint="[x for x in temps if x >= ...] keeps the items that pass the test.",
        solution=f"fever = [t for t in temps if t >= {th}]")

@drill("Nested lists", "nested")
def nested(rng):
    rows = [[rng.randint(1, 9) for _ in range(3)] for _ in range(3)]; r = rng.randrange(3); c = rng.randrange(3)
    return dict(
        prompt=(f"`grid` is a 3 by 3 table stored as a list of rows. Set `cell` to the value in row **{r}**, column **{c}** (both counted from 0), "
                "and `col` to the whole of column 0 as a list."),
        setup=f"grid = {rows!r}", starter="cell = \ncol = ",
        checks=[["cell", rows[r][c], f"`cell` should be {rows[r][c]}."], ["col", [row[0] for row in rows], f"`col` should be {[row[0] for row in rows]}."]],
        hint="grid[r] is a whole row, and grid[r][c] one value from it. A column needs one value from each row: [row[0] for row in grid].",
        solution=f"cell = grid[{r}][{c}]\ncol = [row[0] for row in grid]")

def make(name, seed):
    d = DRILLS[name]; ex = d["gen"](random.Random(seed)); ex["title"] = d["title"]; ex["topic"] = d["topic"]; return ex

def grade(ex, code):
    """Run the student's code on the exercise data and return (ok, message, printed output)."""
    import io, contextlib
    ns = {}; out = io.StringIO()
    try:
        exec(ex["setup"], ns)
        with contextlib.redirect_stdout(out):
            exec(code, ns)
    except Exception as e:
        return False, f"Your code stopped with an error: {type(e).__name__}: {e}", out.getvalue()
    for expr, want, msg in ex["checks"]:
        try:
            got = eval(expr, ns)
        except NameError as e:
            return False, f"I can't find {e.name!r}. Did you create it with that exact name?", out.getvalue()
        if got != want:
            return False, msg + f" Yours is {got!r}.", out.getvalue()
    return True, "Correct!", out.getvalue()

if __name__ == "__main__":
    # self-check: every drill, many seeds, the solution passes and the starter fails
    bad = 0
    for name in DRILLS:
        for seed in range(300):
            ex = make(name, seed)
            ok, msg, _ = grade(ex, ex["solution"])
            if not ok: bad += 1; print("SOLUTION FAILS", name, seed, msg); break
            ok2, _, _ = grade(ex, ex["starter"])
            if ok2: bad += 1; print("STARTER PASSES", name, seed); break
    print(len(DRILLS), "drills,", "all good" if not bad else f"{bad} problems")
