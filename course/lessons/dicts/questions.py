# Dictionaries lesson: question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import random as _r

STOCKS = ["insulin", "metformin", "amoxicillin", "warfarin", "salbutamol", "ibuprofen", "omeprazole", "amlodipine", "paracetamol", "atorvastatin"]
PEOPLE = ["Ayesha", "Bilal", "Chen", "Dana", "Emeka", "Farah", "Gita", "Hamza", "Ines", "Jamal"]
CITIES = {"LHE": "Lahore", "KHI": "Karachi", "ISB": "Islamabad", "MUX": "Multan", "PEW": "Peshawar", "UET": "Quetta", "LYP": "Faisalabad"}
DEPTS = ["cardio", "ortho", "ENT", "neuro", "derm", "peds"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]

def stock(rng, n=None):
    ks = rng.sample(STOCKS, n or rng.randint(3, 5)); return {k: rng.randint(0, 40) for k in ks}
def scores(rng, n=None):
    ks = rng.sample(PEOPLE, n or rng.randint(4, 5)); vs = rng.sample(range(40, 100), len(ks)); return dict(zip(ks, vs))
def sales(rng, n=None):
    ks = DAYS[:n or rng.randint(4, 6)]; vs = rng.sample(range(50, 300), len(ks)); return dict(zip(ks, vs))

# ---------------- multiple choice ----------------
@mcq_t("create")
def d_len(rng):
    ks = rng.sample(PEOPLE, 3); dup = rng.choice(ks); items = [(k, rng.randint(20, 80)) for k in ks] + [(dup, rng.randint(20, 80))]
    src = "{" + ", ".join(f"{k!r}: {v}" for k, v in items) + "}"
    return finish(rng, "d_len", f"A receptionist typed ages into a dictionary and repeated one patient by mistake. What is `len(ages)`?", f"ages = {src}",
                  "3", ["4", "KeyError", "2"], f"{dup!r} appears twice, so the later value replaces the earlier one. Three different keys remain.")
@mcq_t("create")
def d_zip(rng):
    ks = rng.sample(STOCKS, 3); vs = [rng.randint(1, 30) for _ in ks]; setup = f"meds = {ks!r}\nboxes = {vs!r}\nstock = dict(zip(meds, boxes))"
    k = rng.choice(ks)
    return finish(rng, "d_zip", f"A pharmacy has two lined-up lists and joins them. What is `stock[{k!r}]`?", setup,
                  run(setup, f"stock[{k!r}]"), [repr(ks.index(k)), repr(vs), "KeyError"], "zip pairs the lists item by item, so each medicine gets the box count at the same position.")
@mcq_t("create")
def d_key(rng):
    good = rng.choice(["(31.5, 74.3)", "'PK301'", "2024"]);
    return finish(rng, "d_key", "A courier app stores locations in a dictionary. Which of these **cannot** be a key?", "",
                  "[31.5, 74.3]", [good, "'Lahore'", "42"] if good != "42" else [good, "'Lahore'", "'ISB'"], "A list can change, so it cannot be a key (TypeError: unhashable type). Strings, numbers and tuples can.")
@mcq_t("read")
def d_get(rng):
    d = stock(rng); miss = rng.choice([s for s in STOCKS if s not in d]); dflt = rng.choice([0, "'none'", -1]); setup = f"stock = {d!r}"
    return finish(rng, "d_get", f"What does `stock.get({miss!r}, {dflt})` give?", setup,
                  run(setup, f"stock.get({miss!r}, {dflt})"), ["KeyError", "None", repr(next(iter(d.values())))], f"{miss!r} is not a key, so get returns the default you passed.")
@mcq_t("read")
def d_keyerr(rng):
    p = {"name": rng.choice(PEOPLE), "age": rng.randint(20, 80), "ward": rng.choice(["A1", "B2", "C3"])}; k = rng.choice(["Name", "blood", "Age"]); setup = f"patient = {p!r}"
    return finish(rng, "d_keyerr", f"What happens with `patient[{k!r}]`?", setup,
                  "KeyError", ["None", repr(p.get(k.lower(), "")), "''"], f"Keys are matched exactly. {k!r} is not a key, so [] stops with KeyError. get() would return None.")
@mcq_t("read")
def d_sum(rng):
    d = scores(rng); a, b = rng.sample(list(d), 2); setup = f"scores = {d!r}"
    return finish(rng, "d_sum", f"A teacher stores exam scores. What is `scores[{a!r}] + scores[{b!r}]`?", setup,
                  run(setup, f"scores[{a!r}] + scores[{b!r}]"), [repr(d[a]), repr(d[a] * 2), "TypeError"], "Each [key] reads one score; then the two numbers are added.")
@mcq_t("change")
def d_assign(rng):
    d = stock(rng, 2); k = next(iter(d)); new = rng.choice([s for s in STOCKS if s not in d]); a, b = rng.randint(1, 9), rng.randint(1, 30)
    setup = f"stock = {d!r}\nstock[{k!r}] -= {a}\nstock[{new!r}] = {b}"
    return finish(rng, "d_assign", "After these lines, what is `stock`?", setup, run(setup, "stock"),
                  [repr(d), repr({**d, k: d[k] - a}), "KeyError"], f"-= changes the existing key, and assigning to the new key {new!r} adds it at the end.")
@mcq_t("change")
def d_merge(rng):
    base = {"size": 14, "dark": False, "lang": "en"}; mine = {"size": rng.choice([16, 18, 20]), "dark": True}; setup = f"defaults = {base!r}\nmine = {mine!r}\nsettings = defaults | mine"
    e = rng.choice(["settings", "defaults"])
    return finish(rng, "d_merge", f"An app merges its default settings with a user's choices. What is `{e}`?", setup, run(setup, e),
                  [repr(mine), repr(mine | base), repr(base) if e == "settings" else repr(base | mine)], "| makes a new dictionary; when a key is in both, the right side wins. The originals do not change.")
@mcq_t("change")
def d_update(rng):
    p = {"name": rng.choice(PEOPLE), "ward": "A1"}; w = rng.choice(["B2", "C3", "D4"]); setup = f"p = {p!r}\nr = p.update({{'ward': {w!r}}})"
    return finish(rng, "d_update", "What is `r`?", setup, "None", [repr({**p, 'ward': w}), repr(w), "KeyError"], "update changes p in place and returns None, like list.append.")
@mcq_t("remove")
def d_pop(rng):
    d = stock(rng); k = rng.choice(list(d)); setup = f"stock = {d!r}\nn = stock.pop({k!r})"
    e = rng.choice(["n", "len(stock)"])
    return finish(rng, "d_pop", f"What is `{e}` after the pop?", setup, run(setup, e), [repr(k), repr(len(d)), "None"],
                  "pop removes the key and returns its value, so the dictionary has one item fewer.")
@mcq_t("remove")
def d_popmiss(rng):
    d = stock(rng); k = rng.choice([s for s in STOCKS if s not in d]); setup = f"stock = {d!r}"
    return finish(rng, "d_popmiss", f"What does `stock.pop({k!r})` do?", setup, "KeyError", ["None", "0", repr(d)],
                  "pop with no default raises KeyError for a missing key. stock.pop(key, None) would return None instead.")
@mcq_t("remove")
def d_popitem(rng):
    ks = sorted(rng.sample(["09:00", "09:10", "09:25", "09:40", "10:05"], 3)); d = dict(zip(ks, rng.sample(PEOPLE, 3))); setup = f"recent = {d!r}"
    return finish(rng, "d_popitem", "A clinic logs arrivals by time. What does `recent.popitem()` return?", setup,
                  run(setup, "recent.popitem()"), [repr(list(d.items())[0]), repr(list(d.values())[-1]), "KeyError"], "popitem removes and returns the most recently added pair, as a (key, value) tuple.")
@mcq_t("search")
def d_in(rng):
    d = stock(rng); v = rng.choice(list(d.values())); setup = f"stock = {d!r}"
    e = rng.choice([f"{v} in stock", f"{v} in stock.values()"])
    return finish(rng, "d_in", f"What is `{e}`?", setup, run(setup, e), ["KeyError", "None"], "in on a dictionary checks keys. Use .values() to check values.")
@mcq_t("search")
def d_maxkey(rng):
    d = sales(rng); setup = f"sales = {d!r}"; e = rng.choice(["max(sales, key=sales.get)", "max(sales.values())", "min(sales, key=sales.get)"])
    return finish(rng, "d_maxkey", f"`sales` holds a shop's units sold per day. What is `{e}`?", setup, run(setup, e),
                  [repr(max(d)), repr(max(d.items())), repr(min(d.values()))], "key=sales.get compares the values and returns the matching key; .values() works with the numbers alone.")
@mcq_t("search")
def d_avg(rng):
    d = sales(rng, 4); setup = f"sales = {d!r}"
    return finish(rng, "d_avg", "What is `sum(sales.values()) / len(sales)`?", setup, run(setup, "sum(sales.values()) / len(sales)"),
                  [repr(sum(d.values())), repr(sum(d.values()) // 3), "TypeError"], "Add the values, then divide by the number of keys.")
@mcq_t("loop")
def d_comp(rng):
    d = stock(rng); lim = rng.choice([5, 10, 15]); setup = f"stock = {d!r}"; e = f"{{m: n for m, n in stock.items() if n < {lim}}}"
    return finish(rng, "d_comp", f"A pharmacist wants only medicines with fewer than {lim} boxes. What is `{e}`?", setup, run(setup, e),
                  [repr({m: n for m, n in d.items() if n >= lim}), repr([m for m, n in d.items() if n < lim]), repr(d)], "The comprehension keeps each pair whose count is below the limit, and builds a dictionary.")
@mcq_t("loop")
def d_keysloop(rng):
    d = scores(rng, 3); setup = f"scores = {d!r}"
    return finish(rng, "d_keysloop", "What is `[x for x in scores]`?", setup, run(setup, "[x for x in scores]"),
                  [repr(list(d.values())), repr(list(d.items())), repr(set(d))], "Looping over a dictionary gives its keys, in insertion order.")
@mcq_t("loop")
def d_invert(rng):
    ks = rng.sample(list(CITIES), 3); d = {k: CITIES[k] for k in ks}; c = rng.choice(ks); setup = f"codes = {d!r}\nby_city = {{city: code for code, city in codes.items()}}"
    return finish(rng, "d_invert", f"An airline turns its code table around. What is `by_city[{d[c]!r}]`?", setup, repr(c),
                  [repr(d[c]), "KeyError", repr(list(d).index(c))], "The comprehension swaps each pair, so city names become keys and codes become values.")
@mcq_t("count")
def d_count(rng):
    xs = [rng.choice(DEPTS[:3]) for _ in range(rng.randint(6, 9))]; k = rng.choice(xs); setup = f"visits = {xs!r}\nc = {{}}\nfor d in visits:\n    c[d] = c.get(d, 0) + 1"
    return finish(rng, "d_count", f"After counting visits, what is `c[{k!r}]`?", setup, run(setup, f"c[{k!r}]"),
                  [repr(len(xs)), repr(xs.index(k)), "KeyError"], "Each visit adds one to its department's count, starting from 0.")
@mcq_t("count")
def d_counter(rng):
    xs = [rng.choice(DEPTS[:4]) for _ in range(rng.randint(7, 10))]; miss = DEPTS[5]; setup = f"from collections import Counter\nc = Counter({xs!r})"
    e = rng.choice([f"c[{miss!r}]", "c.most_common(1)[0][0]"])
    if e != f"c[{miss!r}]":
        from collections import Counter
        top = Counter(xs).most_common(2)
        if len(top) > 1 and top[0][1] == top[1][1]: e = f"c[{miss!r}]"
    return finish(rng, "d_counter", f"What is `{e}`?", setup, run(setup, e), ["KeyError", "None", repr(xs[0]) if repr(xs[0]) != run(setup, e) else repr(xs[-1])],
                  "A Counter gives 0 for a missing key, and most_common(1) is a list holding the top (item, count) pair.")
@mcq_t("count")
def d_group(rng):
    ps = [(n, rng.choice(["A1", "B2"])) for n in rng.sample(PEOPLE, 5)]; w = ps[0][1]; setup = f"patients = {ps!r}\nby_ward = {{}}\nfor name, ward in patients:\n    by_ward.setdefault(ward, []).append(name)"
    return finish(rng, "d_group", f"What is `by_ward[{w!r}]`?", setup, run(setup, f"by_ward[{w!r}]"),
                  [repr([n for n, x in ps if x != w]), repr(len([1 for n, x in ps if x == w])), repr(ps[0][0])], "setdefault gives the ward's list, creating it the first time, and each name is appended to it.")
@mcq_t("sort")
def d_sortv(rng):
    d = scores(rng); setup = f"scores = {d!r}"; e = rng.choice(["sorted(scores, key=scores.get)", "sorted(scores, key=scores.get, reverse=True)[0]", "sorted(scores)"])
    return finish(rng, "d_sortv", f"What is `{e}`?", setup, run(setup, e),
                  [repr(sorted(d.values())), repr(sorted(d)[0]), repr(list(d))], "sorted on a dictionary sorts its keys; key=scores.get orders them by score.")
@mcq_t("sort")
def d_sortitems(rng):
    d = sales(rng, 4); setup = f"sales = {d!r}"; e = "sorted(sales.items(), key=lambda p: p[1])[-1]"
    return finish(rng, "d_sortitems", f"What is `{e}`?", setup, run(setup, e),
                  [repr(sorted(d.items())[-1]), repr(max(d.values())), repr(max(d))], "Pairs sorted by their value (p[1]); the last one has the highest sales.")
@mcq_t("nested")
def d_nest(rng):
    w = {f"P0{i+1}": {"name": n, "meds": rng.sample(STOCKS, rng.randint(1, 3))} for i, n in enumerate(rng.sample(PEOPLE, 2))}
    pid = rng.choice(list(w)); setup = f"ward = {w!r}"; e = rng.choice([f"ward[{pid!r}]['meds'][-1]", f"len(ward[{pid!r}]['meds'])", f"ward[{pid!r}]['name']"])
    return finish(rng, "d_nest", f"What is `{e}`?", setup, run(setup, e), [repr(w[pid]["meds"]), repr(pid), "KeyError"], "Read from the outside in: the patient record, then its field, then the list position.")
@mcq_t("nested")
def d_nestsum(rng):
    w = {f"P0{i+1}": {"age": rng.randint(20, 85), "meds": rng.sample(STOCKS, rng.randint(0, 3))} for i in range(3)}; setup = f"ward = {w!r}"
    e = rng.choice(["sum(len(p['meds']) for p in ward.values())", "len([p for p in ward.values() if p['age'] > 50])"])
    return finish(rng, "d_nestsum", f"What is `{e}`?", setup, run(setup, e), ["3", "KeyError", "TypeError"], "ward.values() gives each patient record; the expression works on each one.")
@mcq_t("copy")
def d_alias(rng):
    d = stock(rng, 2); k = next(iter(d)); setup = f"original = {d!r}\nbackup = original\nbackup[{k!r}] = 0"
    return finish(rng, "d_alias", "What is `original` now?", setup, run(setup, "original"), [repr(d), "None", "KeyError"], "backup = original makes a second name for the same dictionary, so the change shows in both.")
@mcq_t("copy")
def d_shallow(rng):
    m = rng.sample(STOCKS, 2); setup = f"a = {{'P01': {m[:1]!r}}}\nb = a.copy()\nb['P01'].append({m[1]!r})"
    e = rng.choice(["a['P01']", "a is b"])
    return finish(rng, "d_shallow", f"What is `{e}`?", setup, run(setup, e), [repr(m[:1]), repr(m[1:]), "None"] if e != "a is b" else ["True", "KeyError", "None"],
                  "copy() makes a new outer dictionary, but the inner list is shared, so append shows through a too.")

# ---------------- coding tasks ----------------
@code_t("create")
def k_dzip(rng):
    ks = rng.sample(STOCKS, 4); vs = [rng.randint(0, 40) for _ in ks]
    return task("k_dzip", "Join two lists", f"A pharmacy keeps two lists that line up: `meds` and `boxes`. Make a dictionary `stock` from medicine to boxes, then set `n` to how many medicines there are.",
                f"meds = {ks!r}\nboxes = {vs!r}", "stock = \nn = ", [["stock", dict(zip(ks, vs)), f"`stock` should be {dict(zip(ks, vs))}."], ["n", 4, "`n` should be 4."]],
                "dict(zip(a, b)) pairs two lists; len() counts keys.", "stock = dict(zip(meds, boxes))\nn = len(stock)")
@code_t("create")
def k_record(rng):
    n = rng.choice(PEOPLE); a = rng.randint(18, 90); w = rng.choice(["A1", "B2", "C3"])
    exp = {"name": n, "age": a, "ward": w}
    return task("k_record", "A patient record", f"Admit **{n}**, aged **{a}**, to ward **{w}**. Make a dictionary `patient` with the keys `name`, `age` and `ward`.",
                "", "patient = ", [["patient", exp, f"`patient` should be {exp}."]], "Curly brackets, then key: value pairs separated by commas.", f"patient = {exp!r}")
@code_t("read")
def k_getdef(rng):
    p = {"name": rng.choice(PEOPLE), "age": rng.randint(20, 80)}; has_bt = rng.random() < .5
    if has_bt: p["blood"] = rng.choice(["A+", "O-", "B+"])
    exp = p.get("blood", "unknown")
    return task("k_getdef", "An optional field", "Some patient records have a `blood` field and some do not. Set `blood` to the record's blood type, or `'unknown'` if it is missing. Do not change `patient`.",
                f"patient = {p!r}", "blood = ", [["blood", exp, f"`blood` should be {exp!r}."], ["patient", p, "Do not change `patient`."]],
                "get(key, default) gives the default for a missing key.", "blood = patient.get('blood', 'unknown')")
@code_t("read")
def k_bill(rng):
    pr = {"consult": rng.choice([1500, 2000, 2500]), "xray": rng.choice([1200, 1800]), "blood test": rng.choice([800, 950]), "ECG": 1100}
    items = rng.sample(list(pr), 2); exp = sum(pr[i] for i in items)
    return task("k_bill", "Price a visit", f"`prices` holds a clinic's fees in rupees. A patient had a **{items[0]}** and a **{items[1]}**. Set `bill` to the total.",
                f"prices = {pr!r}", "bill = ", [["bill", exp, f"`bill` should be {exp}."]], "Read each fee with prices[...] and add them.", f"bill = prices[{items[0]!r}] + prices[{items[1]!r}]")
@code_t("change")
def k_sold(rng):
    d = stock(rng); k = rng.choice([m for m in d if d[m] > 2]) if any(v > 2 for v in d.values()) else None
    if k is None: d[next(iter(d))] = 10; k = next(iter(d))
    s = rng.randint(1, min(d[k], 6)); new = rng.choice([m for m in STOCKS if m not in d]); b = rng.randint(5, 30)
    exp = {**d, k: d[k] - s, new: b}
    return task("k_sold", "Update the stock", f"`stock` holds boxes per medicine. **{s}** boxes of {k} were sold, and a delivery brought **{b}** boxes of {new}, which was not stocked before. Update `stock` itself.",
                f"stock = {d!r}", "", [["stock", exp, f"`stock` should be {exp}."]], "stock[key] -= n changes a value; assigning to a new key adds it.", f"stock[{k!r}] -= {s}\nstock[{new!r}] = {b}")
@code_t("change")
def k_settings(rng):
    base = {"font": "Inter", "size": 14, "dark": False}; mine = {"size": rng.choice([16, 18]), "dark": True}
    return task("k_settings", "Merge settings", "`defaults` holds an app's default settings and `mine` holds what one user changed. Make `settings` with the user's choices winning, and leave `defaults` unchanged.",
                f"defaults = {base!r}\nmine = {mine!r}", "settings = ", [["settings", base | mine, f"`settings` should be {base | mine}."], ["defaults", base, "`defaults` should not change."]],
                "defaults | mine makes a new dictionary; the right side wins.", "settings = defaults | mine")
@code_t("remove")
def k_discharge(rng):
    beds = dict(zip([f"B{i}" for i in range(1, 6)], rng.sample(PEOPLE, 5))); b = rng.choice(list(beds)); exp = {k: v for k, v in beds.items() if k != b}
    return task("k_discharge", "Discharge a patient", f"`beds` maps bed numbers to patients. The patient in bed **{b}** goes home. Remove that bed from `beds` and store the patient's name in `left`.",
                f"beds = {beds!r}", "left = ", [["left", beds[b], f"`left` should be {beds[b]!r}."], ["beds", exp, f"`beds` should be {exp}."]],
                "pop removes a key and gives back its value.", f"left = beds.pop({b!r})")
@code_t("remove")
def k_outofstock(rng):
    d = stock(rng, 5); z = rng.sample(list(d), 2)
    for k in z: d[k] = 0
    exp = {k: v for k, v in d.items() if v > 0}
    return task("k_outofstock", "Drop empty shelves", "Make `in_stock`: a new dictionary with only the medicines that have more than 0 boxes. Leave `stock` unchanged.",
                f"stock = {d!r}", "in_stock = ", [["in_stock", exp, f"`in_stock` should be {exp}."], ["stock", d, "`stock` should not change."]],
                "{m: n for m, n in stock.items() if ...}", "in_stock = {m: n for m, n in stock.items() if n > 0}")
@code_t("search")
def k_bestday(rng):
    d = sales(rng)
    return task("k_bestday", "Best and worst day", "`sales` holds units sold per day. Set `best` to the day with the most sales, `worst` to the day with the fewest, and `avg` to the average per day.",
                f"sales = {d!r}", "best = \nworst = \navg = ", [["best", max(d, key=d.get), f"`best` should be {max(d, key=d.get)!r}."], ["worst", min(d, key=d.get), f"`worst` should be {min(d, key=d.get)!r}."], ["avg", sum(d.values()) / len(d), f"`avg` should be {sum(d.values()) / len(d)}."]],
                "max(d, key=d.get) gives the key with the biggest value.", "best = max(sales, key=sales.get)\nworst = min(sales, key=sales.get)\navg = sum(sales.values()) / len(sales)")
@code_t("search")
def k_check(rng):
    d = stock(rng); asked = rng.sample(STOCKS, 4); exp = [m for m in asked if m in d]
    return task("k_check", "Which do we carry?", f"A doctor sends a list `asked` of medicines. Set `have` to those that are keys in `stock`, in the order asked.",
                f"stock = {d!r}\nasked = {asked!r}", "have = ", [["have", exp, f"`have` should be {exp}."]], "`m in stock` checks the keys.", "have = [m for m in asked if m in stock]")
@code_t("loop")
def k_tax(rng):
    pr = {"tea": rng.choice([2.5, 3.0]), "coffee": rng.choice([3.5, 4.0]), "cake": 4.25}; t = rng.choice([10, 17, 18]); exp = {k: round(v * (1 + t / 100), 2) for k, v in pr.items()}
    return task("k_tax", "Add tax to a menu", f"A café adds **{t}%** sales tax. Make `with_tax`: the same items, each price times {1 + t / 100:g}, rounded to 2 decimals. Leave `prices` unchanged.",
                f"prices = {pr!r}", "with_tax = ", [["with_tax", exp, f"`with_tax` should be {exp}."], ["prices", pr, "`prices` should not change."]],
                "A dictionary comprehension with round(p * ..., 2).", f"with_tax = {{k: round(v * {1 + t / 100:g}, 2) for k, v in prices.items()}}")
@code_t("loop")
def k_report(rng):
    d = stock(rng, 3); lim = 5; exp = [f"{m}: {n}" + (" LOW" if n < lim else "") for m, n in d.items()]
    return task("k_report", "A stock report", f"Make `lines`: one string per medicine like `'insulin: 12'`, in the dictionary's order, with `' LOW'` added at the end when there are fewer than {lim} boxes.",
                f"stock = {d!r}", "lines = []\n", [["lines", exp, f"`lines` should be {exp}."]], "for med, n in stock.items(): build an f-string and append it.",
                "lines = []\nfor m, n in stock.items():\n    lines.append(f'{m}: {n}' + (' LOW' if n < 5 else ''))")
@code_t("count")
def k_countdept(rng):
    xs = [rng.choice(DEPTS[:4]) for _ in range(rng.randint(8, 12))]; c = {}
    for x in xs: c[x] = c.get(x, 0) + 1
    return task("k_countdept", "Count visits", "`visits` lists the department of every patient seen today. Make `counts`: a dictionary from department to how many visits it had.",
                f"visits = {xs!r}", "counts = {}\n", [["counts", c, f"`counts` should be {c}."]], "counts[d] = counts.get(d, 0) + 1 for each visit.",
                "counts = {}\nfor d in visits:\n    counts[d] = counts.get(d, 0) + 1")
@code_t("count")
def k_groupward(rng):
    ps = [(n, rng.choice(["A1", "B2", "C3"])) for n in rng.sample(PEOPLE, 6)]; g = {}
    for n, w in ps: g.setdefault(w, []).append(n)
    return task("k_groupward", "Group by ward", "`patients` is a list of `(name, ward)` pairs. Make `by_ward`: a dictionary from each ward to the list of its patients, in the order they appear.",
                f"patients = {ps!r}", "by_ward = {}\n", [["by_ward", g, f"`by_ward` should be {g}."]], "by_ward.setdefault(ward, []).append(name)",
                "by_ward = {}\nfor name, ward in patients:\n    by_ward.setdefault(ward, []).append(name)")
@code_t("sort")
def k_rank(rng):
    d = scores(rng, 5); k = rng.choice([2, 3]); exp = sorted(d, key=d.get, reverse=True)[:k]
    return task("k_rank", "Top of the class", f"`scores` holds exam marks. Set `top` to the names of the **{k}** highest scorers, best first.",
                f"scores = {d!r}", "top = ", [["top", exp, f"`top` should be {exp}."]], "sorted(scores, key=scores.get, reverse=True), then slice.", f"top = sorted(scores, key=scores.get, reverse=True)[:{k}]")
@code_t("sort")
def k_alphastock(rng):
    d = stock(rng); exp = sorted(d.items())
    return task("k_alphastock", "Shelf order", "Set `shelf` to a list of `(medicine, boxes)` pairs sorted A to Z by medicine name.",
                f"stock = {d!r}", "shelf = ", [["shelf", exp, f"`shelf` should be {exp}."]], "sorted(stock.items()) sorts pairs by their first item.", "shelf = sorted(stock.items())")
@code_t("nested")
def k_over50(rng):
    w = {f"P0{i+1}": {"name": n, "age": rng.randint(20, 85), "meds": rng.sample(STOCKS, rng.randint(0, 3))} for i, n in enumerate(rng.sample(PEOPLE, 4))}
    o = [p["name"] for p in w.values() if p["age"] > 50]; t = sum(len(p["meds"]) for p in w.values())
    return task("k_over50", "Ward round", "`ward` maps patient IDs to records. Set `older` to the names of patients over 50, in order, and `total` to how many medicines the whole ward takes.",
                f"ward = {w!r}", "older = \ntotal = ", [["older", o, f"`older` should be {o}."], ["total", t, f"`total` should be {t}."]],
                "Loop over ward.values(); each value is one record.", "older = [p['name'] for p in ward.values() if p['age'] > 50]\ntotal = sum(len(p['meds']) for p in ward.values())")
@code_t("nested")
def k_addmed(rng):
    w = {f"P0{i+1}": {"name": n, "meds": rng.sample(STOCKS[:5], rng.randint(1, 2))} for i, n in enumerate(rng.sample(PEOPLE, 2))}
    pid = rng.choice(list(w)); m = rng.choice([s for s in STOCKS if s not in w[pid]["meds"]])
    import copy; exp = copy.deepcopy(w); exp[pid]["meds"].append(m)
    return task("k_addmed", "Prescribe", f"The doctor adds **{m}** to the medicines of {w[pid]['name']} (ID {pid}). Change `ward` so that patient's `meds` list ends with it.",
                f"ward = {w!r}", "", [["ward", exp, f"`ward` should be {exp}."]], "ward[id]['meds'] is the list; append to it.", f"ward[{pid!r}]['meds'].append({m!r})")
@code_t("copy")
def k_safecopy(rng):
    w = {"P01": {"meds": rng.sample(STOCKS, 2)}}; m = rng.choice([s for s in STOCKS if s not in w["P01"]["meds"]])
    import copy; exp = copy.deepcopy(w); exp["P01"]["meds"].append(m)
    return task("k_safecopy", "A real backup", f"Make `backup`, a copy of `ward` that stays the same when `ward` changes later, then add **{m}** to `ward['P01']['meds']`.",
                f"ward = {w!r}", "import copy\nbackup = ward\n", [["backup", w, f"`backup` should still be {w}."], ["ward", exp, f"`ward` should be {exp}."]],
                "Nested data needs copy.deepcopy, before you change ward.", f"import copy\nbackup = copy.deepcopy(ward)\nward['P01']['meds'].append({m!r})")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
