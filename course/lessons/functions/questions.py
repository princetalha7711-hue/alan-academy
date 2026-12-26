# Functions lesson: question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

PEOPLE = ["Ayesha", "Bilal", "Chen", "Dana", "Emeka", "Farah", "Gita", "Hamza"]

# ---------------- multiple choice ----------------
@mcq_t("define")
def m_call(rng):
    a, b = rng.randint(2, 9), rng.randint(2, 9); setup = f"def f(x, y):\n    return x * 10 + y\nr = f({a}, {b})"
    return finish(rng, "m_call", "What is `r`?", setup, run(setup, "r"), [repr(b * 10 + a), repr(a + b), "None"], "Arguments are matched to parameters by position: x is the first, y the second.")
@mcq_t("define")
def m_noparen(rng):
    return finish(rng, "m_noparen", "`def total(): return 42`. Which line puts 42 in `t`?", "", "t = total()", ["t = total", "t = def total()", "t = return total"], "total is the function itself; total() calls it and gives back its result.")
@mcq_t("define")
def m_twice(rng):
    n = rng.randint(2, 4); setup = f"count = []\ndef visit():\n    count.append(1)\n" + "visit()\n" * n
    return finish(rng, "m_twice", "How many items are in `count`?", setup, repr(n), [repr(n - 1), "1", "0"], "Defining the function runs nothing; each call runs the body once.")
@mcq_t("params")
def m_default(rng):
    a, d = rng.randint(2, 9), rng.randint(2, 5); e = rng.choice([f"f({a})", f"f({a}, 1)", f"f(b=3, a={a})"]); setup = f"def f(a, b={d}):\n    return a * b"
    return finish(rng, "m_default", f"What is `{e}`?", setup, run(setup, e), [repr(a), repr(a + d), "TypeError"], "A left-out parameter uses its default; named arguments can come in any order.")
@mcq_t("params")
def m_shared(rng):
    w = rng.sample(["fever", "cough", "rash", "pain"], 2); setup = f"def add(note, notes=[]):\n    notes.append(note)\n    return notes\nadd({w[0]!r})\nr = add({w[1]!r})"
    return finish(rng, "m_shared", "What is `r`?", setup, run(setup, "r"), [repr([w[1]]), repr(w[1]), "None"], "The default list is made once and shared, so it still holds the first note.")
@mcq_t("params")
def m_args(rng):
    xs = [rng.randint(1, 20) for _ in range(rng.randint(2, 5))]; setup = f"def total(*amounts):\n    return sum(amounts)\nr = total({', '.join(map(str, xs))})"
    return finish(rng, "m_args", "What is `r`?", setup, repr(sum(xs)), [repr(xs[0]), repr(len(xs)), "TypeError"], "*amounts collects all the arguments into a tuple.")
@mcq_t("returns")
def m_none(rng):
    x = rng.randint(2, 9); setup = f"def f(x):\n    print(x * 2)\ny = f({x})"
    return finish(rng, "m_none", "What is `y`?", setup, "None", [repr(x * 2), repr(x), "NameError"], "f prints but returns nothing, so the call gives back None.")
@mcq_t("returns")
def m_early(rng):
    a = rng.choice([8, 30, 70]); setup = f"def fee(age):\n    if age < 12:\n        return 200\n    if age >= 65:\n        return 200\n    return 500\nr = fee({a})"
    return finish(rng, "m_early", "What is `r`?", setup, run(setup, "r"), ["200", "500", "None"], "The first return that runs ends the function.")
@mcq_t("returns")
def m_tuple(rng):
    xs = [rng.randint(10, 99) for _ in range(5)]; setup = f"def span(v):\n    return min(v), max(v)\nr = span({xs!r})"
    return finish(rng, "m_tuple", "What is `r`?", setup, run(setup, "r"), [repr([min(xs), max(xs)]), repr(min(xs)), repr(max(xs) - min(xs))], "return a, b gives back a tuple.")
@mcq_t("scope")
def m_local(rng):
    x = rng.randint(1, 9); setup = f"x = {x}\ndef f():\n    x = 100\n    return x\nr = f()"
    e = rng.choice(["x", "r"])
    return finish(rng, "m_local", f"What is `{e}` afterwards?", setup, run(setup, e), [repr(x), "100", "None"], "Assigning inside f makes a new local x; the outer x does not change.")
@mcq_t("scope")
def m_read(rng):
    r = rng.choice([0.05, 0.1, 0.17]); a = rng.choice([100, 200, 1000]); setup = f"rate = {r}\ndef tax(amount):\n    return amount * rate\nrate = 0.5\nt = tax({a})"
    return finish(rng, "m_read", "What is `t`?", setup, run(setup, "t"), [repr(a * r), "NameError", repr(a)], "The function reads rate when it is called, and by then rate is 0.5. Passing it as a parameter avoids this surprise.")
@mcq_t("scope")
def m_mutate(rng):
    xs = rng.sample(PEOPLE, 3); setup = f"q = {xs!r}\ndef add(queue, name):\n    queue.append(name)\nadd(q, 'Zara')"
    return finish(rng, "m_mutate", "What is `q`?", setup, run(setup, "q"), [repr(xs), "None", repr(["Zara"] + xs)], "The list is not copied: the function changes the caller's list.")
@mcq_t("hofs")
def m_key(rng):
    ws = rng.sample(["tea", "coffee", "cake", "juice", "bun", "samosa"], 4); e = rng.choice(["sorted(ws, key=len)", "max(ws, key=len)", "min(ws, key=len)"]); setup = f"ws = {ws!r}"
    return finish(rng, "m_key", f"What is `{e}`?", setup, run(setup, e), [repr(sorted(ws)), repr(ws[0]), repr(ws[-1])], "key=len compares the words by their length.")
@mcq_t("hofs")
def m_lambda(rng):
    k = rng.randint(2, 5); x = rng.randint(2, 9); setup = f"f = lambda n: n * {k} + 1\nr = f({x})"
    return finish(rng, "m_lambda", "What is `r`?", setup, repr(x * k + 1), [repr(x * k), repr((x + 1) * k), "None"], "A lambda returns the value of its expression.")
@mcq_t("hofs")
def m_rule(rng):
    xs = [rng.randint(50, 150) for _ in range(6)]; lim = rng.choice([100, 120]); setup = f"def flag(v, rule):\n    return [x for x in v if rule(x)]\nr = flag({xs!r}, lambda x: x > {lim})"
    return finish(rng, "m_rule", "What is `r`?", setup, run(setup, "r"), [repr([x for x in xs if x <= lim]), repr(xs), "[]" if any(x > lim for x in xs) else "None"], "flag keeps the readings for which the rule returns True.")

# ---------------- coding tasks ----------------
@code_t("define")
def k_isadult(rng):
    return task("k_isadult", "A yes-or-no function", "Write `is_adult(age)` that returns `True` when age is 18 or more and `False` otherwise.",
                "", "def is_adult(age):\n    pass\n", [["is_adult(18)", True, "is_adult(18) should be True."], ["is_adult(17)", False, "is_adult(17) should be False."], ["is_adult(70)", True, "is_adult(70) should be True."]],
                "return age >= 18", "def is_adult(age):\n    return age >= 18")
@code_t("define")
def k_bmi(rng):
    w, h = rng.randint(45, 110), round(rng.uniform(1.5, 1.9), 2)
    return task("k_bmi", "BMI function", f"Write `bmi(weight, height)` that returns weight divided by height squared, rounded to 1 decimal. Then set `mine` to `bmi({w}, {h})`.",
                "", "def bmi(weight, height):\n    pass\n", [["bmi(70, 1.75)", 22.9, "bmi(70, 1.75) should be 22.9."], ["mine", round(w / h ** 2, 1), f"`mine` should be {round(w / h ** 2, 1)}."]],
                "return round(weight / height ** 2, 1)", f"def bmi(weight, height):\n    return round(weight / height ** 2, 1)\nmine = bmi({w}, {h})")
@code_t("params")
def k_price(rng):
    a = rng.choice([1000, 2500, 800])
    return task("k_price", "Defaults", "Write `price(amount, tax=0.17, discount=0)` that returns `amount * (1 - discount) * (1 + tax)` rounded to 2 decimals.",
                "", "def price(amount, tax=0.17, discount=0):\n    pass\n", [[f"price({a})", round(a * 1.17, 2), f"price({a}) should be {round(a * 1.17, 2)}."], [f"price({a}, discount=0.1)", round(a * 0.9 * 1.17, 2), "the discount should apply"], [f"price({a}, tax=0)", round(a, 2), "tax=0 should give the amount"]],
                "Use the parameters in one return line.", "def price(amount, tax=0.17, discount=0):\n    return round(amount * (1 - discount) * (1 + tax), 2)")
@code_t("params")
def k_notes(rng):
    return task("k_notes", "Fix the shared default", "`add_note(note, notes=None)` should add the note to `notes` and return it, starting a **new** empty list when none is given. Two calls without a list must not share one.",
                "", "def add_note(note, notes=[]):\n    notes.append(note)\n    return notes\n", [["add_note('a')", ["a"], "add_note('a') should be ['a']."], ["add_note('b')", ["b"], "A second call should not see the first note."], ["add_note('c', ['x'])", ["x", "c"], "With a list given, add to it."]],
                "Default to None; inside, if notes is None: notes = []", "def add_note(note, notes=None):\n    if notes is None:\n        notes = []\n    notes.append(note)\n    return notes")
@code_t("returns")
def k_summary(rng):
    xs = [rng.randint(55, 150) for _ in range(6)]
    return task("k_summary", "Return three values", "Write `summary(values)` that returns `(lowest, highest, average)`, the average rounded to 1 decimal. Then unpack `summary(hr)` into `lo`, `hi` and `avg`.",
                f"hr = {xs!r}", "def summary(values):\n    pass\n", [["summary([1, 2, 6])", (1, 6, 3.0), "summary([1, 2, 6]) should be (1, 6, 3.0)."], ["lo", min(xs), f"`lo` should be {min(xs)}."], ["avg", round(sum(xs) / len(xs), 1), "avg is wrong."]],
                "return min(values), max(values), round(sum(values) / len(values), 1)", "def summary(values):\n    return min(values), max(values), round(sum(values) / len(values), 1)\nlo, hi, avg = summary(hr)")
@code_t("returns")
def k_fee(rng):
    return task("k_fee", "Early returns", "Write `fee(age)`: return 200 for children under 12 and adults 65 or older, otherwise 500. Use `return` inside `if` statements.",
                "", "def fee(age):\n    pass\n", [["[fee(a) for a in (5, 11, 12, 64, 65, 90)]", [200, 200, 500, 500, 200, 200], "Check the limits: under 12, and 65 or older."]],
                "if age < 12 or age >= 65: return 200, then return 500", "def fee(age):\n    if age < 12 or age >= 65:\n        return 200\n    return 500")
@code_t("scope")
def k_pure(rng):
    r = rng.choice([0.05, 0.1, 0.17])
    return task("k_pure", "No outside names", f"`with_tax` below depends on the outside name `rate`. Rewrite it as `with_tax(amount, rate={r})` so everything it needs comes in through parameters. Return the amount with tax, rounded to 2 decimals.",
                "rate = 0.99", f"def with_tax(amount):\n    return round(amount * (1 + rate), 2)\n", [["with_tax(100)", round(100 * (1 + r), 2), f"with_tax(100) should be {round(100 * (1 + r), 2)}."], ["with_tax(100, 0)", 100, "with_tax(100, 0) should be 100."]],
                "Add rate as a parameter with a default.", f"def with_tax(amount, rate={r}):\n    return round(amount * (1 + rate), 2)")
@code_t("scope")
def k_nomutate(rng):
    xs = rng.sample(PEOPLE, 3)
    return task("k_nomutate", "Return a new list", "Write `arrive(queue, name)` that returns a **new** list with the name at the end, leaving the caller's list unchanged.",
                f"q = {xs!r}", "def arrive(queue, name):\n    queue.append(name)\n    return queue\n", [["arrive(q, 'Zara')", xs + ["Zara"], "arrive should return the queue with the name added."], ["(arrive(q, 'Zara'), q)[1]", xs, "q must not change."]],
                "return queue + [name]", "def arrive(queue, name):\n    return queue + [name]")
@code_t("hofs")
def k_sortage(rng):
    ps = [(n, rng.randint(18, 90)) for n in rng.sample(PEOPLE, 5)]; exp = [p[0] for p in sorted(ps, key=lambda p: p[1], reverse=True)]
    return task("k_sortage", "Sort with a key", "`patients` holds `(name, age)` pairs. Set `oldest_first` to the names from oldest to youngest, using `sorted` with a `lambda` key.",
                f"patients = {ps!r}", "oldest_first = ", [["oldest_first", exp, f"`oldest_first` should be {exp}."]], "sorted(patients, key=lambda p: p[1], reverse=True), then take the names.",
                "oldest_first = [p[0] for p in sorted(patients, key=lambda p: p[1], reverse=True)]")
@code_t("hofs")
def k_apply(rng):
    xs = [rng.choice([1200, 450, 7800, 999, 300]) for _ in range(5)]
    return task("k_apply", "Pass a rule", "Write `apply_all(values, rule)` that returns a new list with `rule` applied to every value. Then set `doubled` to `apply_all(prices, lambda p: p * 2)`.",
                f"prices = {xs!r}", "def apply_all(values, rule):\n    pass\n", [["apply_all([1, 2], lambda x: x + 1)", [2, 3], "apply_all([1, 2], lambda x: x + 1) should be [2, 3]."], ["doubled", [x * 2 for x in xs], "doubled is wrong."]],
                "return [rule(v) for v in values]", "def apply_all(values, rule):\n    return [rule(v) for v in values]\ndoubled = apply_all(prices, lambda p: p * 2)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
