# Tuples and sets lesson: question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

PEOPLE = ["Ayesha", "Bilal", "Chen", "Dana", "Emeka", "Farah", "Gita", "Hamza", "Ines", "Jamal"]
MEDS = ["insulin", "metformin", "amoxicillin", "warfarin", "aspirin", "ibuprofen", "omeprazole", "amlodipine"]
CITIES = ["Lahore", "Karachi", "Islamabad", "Multan", "Peshawar", "Quetta"]
VAX = ["flu", "covid", "hepB", "tetanus", "MMR"]

def flight(rng): return (rng.choice(["PK301", "EK623", "QR611", "TK715"]), *rng.sample(CITIES, 2), round(rng.uniform(1, 9), 1))

# ---------------- multiple choice ----------------
@mcq_t("tuple")
def t_index(rng):
    f = flight(rng); e = rng.choice(["f[0]", "f[-1]", "f[1:3]", "len(f)"]); setup = f"f = {f!r}"
    return finish(rng, "t_index", f"A departures board stores each flight as a tuple. What is `{e}`?", setup, run(setup, e),
                  [repr(f[1]), repr(list(f[1:3])), "IndexError"], "Tuples read exactly like lists: positions from 0, -1 for the last, slices give a new tuple.")
@mcq_t("tuple")
def t_type(rng):
    n = rng.randint(2, 99); e = rng.choice([f"type(({n}))", f"type(({n},))", f"type(({n}, {n+1}))"])
    return finish(rng, "t_type", f"What is `{e}.__name__`?", "", repr(eval(e).__name__), ["'list'", "'set'", "TypeError"],
                  "The comma makes a tuple. Brackets around a single value without a comma do nothing.")
@mcq_t("tuple")
def t_change(rng):
    bp = (rng.randint(100, 160), rng.randint(60, 100)); setup = f"bp = {bp!r}"
    return finish(rng, "t_change", f"A nurse tries `bp[0] = {bp[0] + 10}` on a blood pressure tuple. What happens?", setup, "TypeError",
                  [repr((bp[0] + 10, bp[1])), "None", "IndexError"], "Tuples cannot change, so item assignment raises TypeError. Make a new tuple instead.")
@mcq_t("unpack")
def u_swap(rng):
    a, b = rng.sample(range(1, 50), 2); setup = f"x, y = {a}, {b}\nx, y = y, x"
    return finish(rng, "u_swap", "What is `(x, y)` after these lines?", setup, repr((b, a)), [repr((a, b)), repr((b, b)), "ValueError"],
                  "The right side builds the tuple (y, x) first, then unpacks it into x and y: a swap.")
@mcq_t("unpack")
def u_star(rng):
    xs = rng.sample(range(10, 99), rng.randint(4, 6)); form = rng.choice(["first, *rest", "*rest, last", "first, *rest, last"]); setup = f"{form} = {xs!r}"
    return finish(rng, "u_star", f"What is `rest` after `{form} = {xs}`?", setup, run(setup, "rest"),
                  [repr(tuple(xs[1:])), repr(xs[1]), repr(xs)], "The starred name collects every item not taken by the others, as a list.")
@mcq_t("unpack")
def u_err(rng):
    xs = tuple(rng.sample(range(1, 9), 3)); setup = f"t = {xs!r}"
    return finish(rng, "u_err", f"What happens with `a, b = t`?", setup, "ValueError", [repr(xs[:2]), repr(xs[0]), "TypeError"],
                  "Three items do not fit into two names: ValueError: too many values to unpack.")
@mcq_t("tkey")
def k_lookup(rng):
    s = {(r, c): n for (r, c), n in zip([(1, "A"), (1, "B"), (2, "A"), (2, "B")], rng.sample(PEOPLE, 4))}; k = rng.choice(list(s)); setup = f"seats = {s!r}"
    return finish(rng, "k_lookup", f"A cinema stores seats by (row, letter). What is `seats[{k!r}]`?", setup, repr(s[k]),
                  [repr(list(s.values())[0]) if repr(list(s.values())[0]) != repr(s[k]) else repr(list(s.values())[1]), "KeyError", "TypeError"], "A tuple key is looked up like any other key.")
@mcq_t("tkey")
def k_hashable(rng):
    good = rng.choice(["(2, 'A')", "('B2', 4)", "(31.5, 74.3)"])
    return finish(rng, "k_hashable", "Which of these can go inside a set?", "", good, ["[2, 'A']", "{2: 'A'}", "{2, 'A'}"],
                  "Only the tuple cannot change, so only it is hashable. Lists, dictionaries and sets raise TypeError: unhashable type.")
@mcq_t("tkey")
def k_sortrec(rng):
    v = [(n, rng.randint(20, 85)) for n in rng.sample(PEOPLE, 4)]; setup = f"visits = {v!r}"; e = rng.choice(["sorted(visits)[0][0]", "max(visits, key=lambda v: v[1])[0]", "min(visits, key=lambda v: v[1])[1]"])
    return finish(rng, "k_sortrec", f"`visits` holds (name, age) tuples. What is `{e}`?", setup, run(setup, e),
                  [repr(v[0][0]), repr(v[-1][0]), "TypeError"], "Tuples sort by their first item; key=lambda v: v[1] compares the ages.")
@mcq_t("set")
def s_len(rng):
    xs = [rng.choice(PEOPLE[:4]) for _ in range(rng.randint(6, 9))]; setup = f"visits = {xs!r}"
    return finish(rng, "s_len", "A clinic logs every visit. What is `len(set(visits))`?", setup, run(setup, "len(set(visits))"),
                  [repr(len(xs)), repr(len(xs) - 1), "TypeError"], "set keeps each name once, so its length is the number of different patients.")
@mcq_t("set")
def s_empty(rng):
    e = rng.choice(["type({})", "type(set())", "type({1})"])
    return finish(rng, "s_empty", f"What is `{e}.__name__`?", "", repr(eval(e).__name__), ["'list'", "'tuple'", "TypeError"],
                  "{} is an empty dictionary; set() is an empty set; {1} has an item, so it is a set.")
@mcq_t("set")
def s_order(rng):
    xs = [rng.choice(PEOPLE[:5]) for _ in range(7)]; setup = f"calls = {xs!r}"
    return finish(rng, "s_order", "Which gives the names without repeats, in the order they first appear?", setup,
                  "list(dict.fromkeys(calls))", ["list(set(calls))", "sorted(set(calls))", "calls.unique()"], "A set loses the order; dict.fromkeys keeps the first time each value appears.")
@mcq_t("setedit")
def e_disc(rng):
    s = set(rng.sample(MEDS, 3)); m = rng.choice([x for x in MEDS if x not in s]); fn = rng.choice(["remove", "discard"]); setup = f"s = {set(sorted(s))!r}"
    return finish(rng, "e_disc", f"What does `s.{fn}({m!r})` do?", setup, "KeyError" if fn == "remove" else "Nothing, and no error",
                  ["Nothing, and no error" if fn == "remove" else "KeyError", f"Adds {m!r}", "Empties the set"], "remove raises KeyError for a missing value; discard quietly does nothing.")
@mcq_t("setedit")
def e_add(rng):
    s = set(rng.sample(MEDS, 3)); a = rng.choice(sorted(s)); b = rng.choice([x for x in MEDS if x not in s]); setup = f"s = {set(sorted(s))!r}\ns.add({a!r})\ns.add({b!r})"
    return finish(rng, "e_add", "What is `len(s)` now?", setup, run(setup, "len(s)"), ["5", "3", "None"] if run(setup, "len(s)") != "3" else ["5", "2", "None"],
                  f"Adding {a!r} changes nothing because it is already there; {b!r} is new.")
@mcq_t("setedit")
def e_in(rng):
    s = set(rng.sample(range(1000, 1100), 5)); x = rng.choice([rng.choice(sorted(s)), 1200]); setup = f"blocked = {set(sorted(s))!r}"
    return finish(rng, "e_in", f"A bank blocks some card endings. What is `{x} in blocked`?", setup, run(setup, f"{x} in blocked"), ["KeyError", "None"],
                  "in on a set answers instantly whether the value is there.")
@mcq_t("setops")
def o_op(rng):
    a = set(rng.sample(PEOPLE[:6], 4)); b = set(rng.sample(PEOPLE[:6], 3)); op = rng.choice(["|", "&", "-", "^"]); setup = f"mon = {set(sorted(a))!r}\ntue = {set(sorted(b))!r}"
    return finish(rng, "o_op", f"`mon` and `tue` hold patients seen each day. What is `sorted(mon {op} tue)`?", setup, run(setup, f"sorted(mon {op} tue)"),
                  [run(setup, f"sorted(mon {o} tue)") for o in ["|", "&", "-", "^"] if o != op], "| is either day, & is both, - is Monday only, ^ is exactly one day.")
@mcq_t("setops")
def o_which(rng):
    q, ans, w = rng.choice([("came on both days", "mon & tue", ["mon | tue", "mon - tue", "mon ^ tue"]), ("came on Monday but not Tuesday", "mon - tue", ["tue - mon", "mon & tue", "mon | tue"]),
                            ("came on at least one day", "mon | tue", ["mon & tue", "mon ^ tue", "mon - tue"])])
    return finish(rng, "o_which", f"Which gives the patients who {q}?", "", ans, w, "Union |, intersection &, difference -, symmetric difference ^.")
@mcq_t("setops")
def o_sub(rng):
    need = set(rng.sample(["gloves", "mask", "gown", "cap"], 2)); packed = set(rng.sample(["gloves", "mask", "gown", "cap", "apron"], 3)); setup = f"need = {set(sorted(need))!r}\npacked = {set(sorted(packed))!r}"
    return finish(rng, "o_sub", "Is everything needed packed? What is `need <= packed`?", setup, run(setup, "need <= packed"), ["TypeError", "None"], "<= asks whether every item of need is also in packed.")

# ---------------- coding tasks ----------------
@code_t("tuple")
def c_flight(rng):
    f = flight(rng)
    return task("c_flight", "Read a flight", "Each flight is a tuple `(code, from, to, hours)`. Set `dest` to where `f` goes and `hours` to its flight time.",
                f"f = {f!r}", "dest = \nhours = ", [["dest", f[2], f"`dest` should be {f[2]!r}."], ["hours", f[3], f"`hours` should be {f[3]}."]], "Positions 2 and 3, or -1 for the last.", "dest = f[2]\nhours = f[-1]")
@code_t("tuple")
def c_newbp(rng):
    bp = (rng.randint(100, 160), rng.randint(60, 100)); s = rng.randint(5, 20)
    return task("c_newbp", "A new reading", f"`bp` is a (top, bottom) blood pressure tuple. The top number has gone up by **{s}**. Make `bp` a new tuple with the new top and the same bottom.",
                f"bp = {bp!r}", "", [["bp", (bp[0] + s, bp[1]), f"`bp` should be {(bp[0] + s, bp[1])}."], ["type(bp).__name__", "tuple", "`bp` should still be a tuple."]],
                "You cannot change a tuple; build (new_top, bp[1]).", f"bp = (bp[0] + {s}, bp[1])")
@code_t("unpack")
def c_unpack(rng):
    loc = (round(rng.uniform(24, 36), 2), round(rng.uniform(61, 75), 2))
    return task("c_unpack", "Unpack a location", "`loc` is a (latitude, longitude) tuple from a courier's phone. Unpack it into `lat` and `lon` in one line.",
                f"loc = {loc!r}", "", [["lat", loc[0], f"`lat` should be {loc[0]}."], ["lon", loc[1], f"`lon` should be {loc[1]}."]], "lat, lon = loc", "lat, lon = loc")
@code_t("unpack")
def c_minmax(rng):
    xs = [rng.randint(55, 150) for _ in range(rng.randint(6, 9))]
    return task("c_minmax", "Lowest and highest", "Write a function `span(values)` that returns a tuple `(lowest, highest)`. Then use it on `hr` (hourly heart rates) and unpack the result into `low` and `high`.",
                f"hr = {xs!r}", "def span(values):\n    pass\n\n", [["span([3, 1, 2])", (1, 3), "span([3, 1, 2]) should be (1, 3)."], ["low", min(xs), f"`low` should be {min(xs)}."], ["high", max(xs), f"`high` should be {max(xs)}."]],
                "return min(values), max(values); then low, high = span(hr)", "def span(values):\n    return min(values), max(values)\n\nlow, high = span(hr)")
@code_t("unpack")
def c_firstlast(rng):
    xs = rng.sample(PEOPLE, rng.randint(5, 7))
    return task("c_firstlast", "First and last in line", "`queue` holds patients in arrival order. In one line, put the first name in `first`, the last in `last`, and everyone between in `middle`.",
                f"queue = {xs!r}", "", [["first", xs[0], f"`first` should be {xs[0]!r}."], ["last", xs[-1], f"`last` should be {xs[-1]!r}."], ["middle", xs[1:-1], f"`middle` should be {xs[1:-1]}."]],
                "first, *middle, last = queue", "first, *middle, last = queue")
@code_t("tkey")
def c_beds(rng):
    beds = {(w, n): rng.choice(["free", "taken"]) for w in ["A1", "B2"] for n in range(1, 4)}; w = rng.choice(["A1", "B2"]); exp = sorted(n for (x, n), s in beds.items() if x == w and s == "free")
    return task("c_beds", "Free beds", f"`beds` maps (ward, bed number) to `'free'` or `'taken'`. Set `free` to the sorted list of free bed numbers in ward **{w}**.",
                f"beds = {beds!r}", "free = ", [["free", exp, f"`free` should be {exp}."]], "Loop over beds.items() and unpack each key as (ward, n).", f"free = sorted(n for (w, n), s in beds.items() if w == {w!r} and s == 'free')")
@code_t("tkey")
def c_oldest(rng):
    v = [(n, rng.randint(18, 90), rng.choice(["cardio", "ortho"])) for n in rng.sample(PEOPLE, 5)]; o = max(v, key=lambda x: x[1])[0]; by = [x[0] for x in sorted(v, key=lambda x: x[1])]
    return task("c_oldest", "Sort records", "`visits` holds `(name, age, dept)` tuples. Set `oldest` to the oldest patient's name and `by_age` to all names from youngest to oldest.",
                f"visits = {v!r}", "oldest = \nby_age = ", [["oldest", o, f"`oldest` should be {o!r}."], ["by_age", by, f"`by_age` should be {by}."]],
                "key=lambda v: v[1] compares ages.", "oldest = max(visits, key=lambda v: v[1])[0]\nby_age = [v[0] for v in sorted(visits, key=lambda v: v[1])]")
@code_t("set")
def c_unique(rng):
    xs = [rng.choice(PEOPLE[:5]) for _ in range(rng.randint(7, 10))]; n = len(set(xs)); o = list(dict.fromkeys(xs))
    return task("c_unique", "Different patients", "`visits` logs every visit this week. Set `n` to the number of different patients, and `order` to their names without repeats, in the order they first came.",
                f"visits = {xs!r}", "n = \norder = ", [["n", n, f"`n` should be {n}."], ["order", o, f"`order` should be {o}."]], "len(set(...)); list(dict.fromkeys(...)) keeps order.", "n = len(set(visits))\norder = list(dict.fromkeys(visits))")
@code_t("set")
def c_tags(rng):
    xs = [rng.choice(["fever", "cough", "rash", "headache"]) for _ in range(rng.randint(6, 9))]; exp = sorted(set(xs))
    return task("c_tags", "Symptoms seen", "`notes` lists symptoms written down today, with repeats. Set `symptoms` to the different symptoms as a list sorted A to Z.",
                f"notes = {xs!r}", "symptoms = ", [["symptoms", exp, f"`symptoms` should be {exp}."]], "sorted(set(notes))", "symptoms = sorted(set(notes))")
@code_t("setedit")
def c_allergy(rng):
    s = set(rng.sample(["penicillin", "latex", "peanuts", "aspirin"], 2)); add = rng.choice([x for x in ["shellfish", "sulfa", "iodine"]]); rm = rng.choice(sorted(s)); gone = rng.choice(["codeine", "eggs"])
    exp = (s | {add}) - {rm}
    return task("c_allergy", "Update allergies", f"A patient's allergies are in the set `allergies`. Add **{add}**, remove **{rm}**, and remove **{gone}** without an error even though it is not there.",
                f"allergies = {set(sorted(s))!r}", "", [["allergies", exp, f"`allergies` should be {exp}."]], "add, remove, and discard for the one that may be missing.",
                f"allergies.add({add!r})\nallergies.remove({rm!r})\nallergies.discard({gone!r})")
@code_t("setedit")
def c_blocked(rng):
    bl = sorted(rng.sample(range(1000, 1100), 6)); cards = rng.sample(range(1000, 1100), 6) + [bl[0]]; exp = [c for c in cards if c in set(bl)]
    return task("c_blocked", "Check payments", "`blocked` lists blocked card endings. Make `bad` as a **set** of them, then set `flagged` to the payments in `cards` whose card is blocked, in order.",
                f"blocked = {bl!r}\ncards = {cards!r}", "bad = \nflagged = ", [["bad", set(bl), "`bad` should be a set of the blocked cards."], ["flagged", exp, f"`flagged` should be {exp}."]],
                "bad = set(blocked); then a comprehension with `in bad`.", "bad = set(blocked)\nflagged = [c for c in cards if c in bad]")
@code_t("setops")
def c_meds(rng):
    cur = set(rng.sample(MEDS, 3)); new = set(rng.sample(MEDS, 3)); al = set(rng.sample(MEDS + ["penicillin"], 2))
    return task("c_meds", "Check a prescription", "`current` is what the patient takes, `new` what the doctor prescribed, `allergic` their allergies. Set `already` to new medicines they already take, `alert` to new ones they are allergic to, and `safe` to the rest of `new`. All three are sets.",
                f"current = {set(sorted(cur))!r}\nnew = {set(sorted(new))!r}\nallergic = {set(sorted(al))!r}", "already = \nalert = \nsafe = ",
                [["already", new & cur, f"`already` should be {new & cur or 'set()'}."], ["alert", new & al, f"`alert` should be {new & al or 'set()'}."], ["safe", new - cur - al, f"`safe` should be {new - cur - al or 'set()'}."]],
                "& for shared items, - to take away.", "already = new & current\nalert = new & allergic\nsafe = new - current - allergic")
@code_t("setops")
def c_days(rng):
    a = set(rng.sample(PEOPLE, 5)); b = set(rng.sample(PEOPLE, 5))
    return task("c_days", "Two clinic days", "`mon` and `tue` hold the patients seen each day. Set `both` to those seen on both days, `either` to everyone seen, and `only_mon` to Monday only. Each should be a list sorted A to Z.",
                f"mon = {set(sorted(a))!r}\ntue = {set(sorted(b))!r}", "both = \neither = \nonly_mon = ",
                [["both", sorted(a & b), f"`both` should be {sorted(a & b)}."], ["either", sorted(a | b), f"`either` should be {sorted(a | b)}."], ["only_mon", sorted(a - b), f"`only_mon` should be {sorted(a - b)}."]],
                "sorted(mon & tue), and so on.", "both = sorted(mon & tue)\neither = sorted(mon | tue)\nonly_mon = sorted(mon - tue)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
