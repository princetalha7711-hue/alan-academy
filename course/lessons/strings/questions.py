# Strings lesson: question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

NAMES = ["ayesha khan", "bilal ahmed", "chen wei", "dana malik", "emeka obi", "farah siddiqui", "gita rao", "hamza ali"]
CITIES = ["Lahore", "Karachi", "Islamabad", "Multan", "Peshawar", "Quetta", "Faisalabad"]
MEDS = ["insulin", "metformin", "amoxicillin", "warfarin", "aspirin", "ibuprofen", "omeprazole"]
CODES = ["PK-301-LHE", "EK-623-DXB", "QR-611-DOH", "TK-715-IST", "SV-735-JED"]

def messy(rng, s):
    s = "".join(c.upper() if rng.random() < .3 else c for c in s)
    return " " * rng.randint(0, 3) + s + " " * rng.randint(1, 3)

# ---------------- multiple choice ----------------
@mcq_t("basics")
def m_slice(rng):
    c = rng.choice(CODES); e = rng.choice(["c[0]", "c[-1]", "c[3:6]", "c[-3:]", "c[:2]", "len(c)"]); setup = f"c = {c!r}"
    return finish(rng, "m_slice", f"A flight code is stored as text. What is `{e}`?", setup, run(setup, e), [repr(c[1]), repr(c[3:7]), repr(c[-4:])], "Strings read like lists: positions from 0, -1 for the last, slices stop before the stop position.")
@mcq_t("basics")
def m_immut(rng):
    c = rng.choice(CITIES); setup = f"city = {c!r}"
    return finish(rng, "m_immut", f"What happens with `city[0] = 'X'`?", setup, "TypeError", [repr("X" + c[1:]), "None", "IndexError"], "Strings cannot be changed. Build a new one: 'X' + city[1:].")
@mcq_t("basics")
def m_mult(rng):
    s, n = rng.choice(["ab", "-", "na"]), rng.randint(2, 4); e = rng.choice([f"{s!r} * {n}", f"len({s!r} * {n})"])
    return finish(rng, "m_mult", f"What is `{e}`?", "", repr(eval(e)), [repr(s + str(n)), repr(n), "TypeError"], "* repeats a string; + joins two strings.")
@mcq_t("clean")
def m_chain(rng):
    n = messy(rng, rng.choice(NAMES)); e = rng.choice(["s.strip().lower()", "s.strip().title()", "s.upper().strip()"]); setup = f"s = {n!r}"
    return finish(rng, "m_chain", f"A receptionist typed `s`. What is `{e}`?", setup, run(setup, e), [repr(n.lower()), repr(n.strip()), repr(n.title())], "Each method works on the result of the one before; strip removes only the end spaces.")
@mcq_t("clean")
def m_replace(rng):
    d = f"{rng.randint(10, 28):02d}-{rng.randint(1, 12):02d}-2026"; setup = f"d = {d!r}"; e = rng.choice(["d.replace('-', '/')", "d.replace('-', '')", "d.replace('2026', '26')"])
    return finish(rng, "m_replace", f"What is `{e}`?", setup, run(setup, e), [repr(d), repr(d.replace("-", "/", 1)), "None"], "replace swaps every match, and returns a new string.")
@mcq_t("clean")
def m_noassign(rng):
    n = messy(rng, rng.choice(NAMES)); setup = f"name = {n!r}\nname.strip()"
    return finish(rng, "m_noassign", "What is `name` after these lines?", setup, repr(n), [repr(n.strip()), "None", repr(n.strip().title())], "strip returns a new string but the result was not saved; name is unchanged. Write name = name.strip().")
@mcq_t("search")
def m_find(rng):
    note = "patient has fever and dry cough since monday"; w = rng.choice(["fever", "cough", "rash", "monday", "Fever"]); e = rng.choice([f"note.find({w!r})", f"{w!r} in note"]); setup = f"note = {note!r}"
    return finish(rng, "m_find", f"What is `{e}`?", setup, run(setup, e), ["None", "ValueError", "-1" if run(setup, e) != "-1" else "0"], "find gives the start position or -1; in gives True or False; both are case-sensitive.")
@mcq_t("search")
def m_count(rng):
    w = rng.choice(MEDS); ch = rng.choice(sorted(set(w))); setup = f"w = {w!r}"
    return finish(rng, "m_count", f"What is `w.count({ch!r})`?", setup, run(setup, f"w.count({ch!r})"), [repr(w.find(ch)), repr(len(w)), "None"], "count gives how many times the text appears.")
@mcq_t("search")
def m_ends(rng):
    fs = rng.sample(["scan_01.png", "report.PDF", "scan_02.png", "notes.txt", "xray.png", "bill.pdf"], 4); setup = f"files = {fs!r}"; e = rng.choice(["[f for f in files if f.endswith('.png')]", "[f for f in files if f.lower().endswith('.pdf')]", "len([f for f in files if f.startswith('scan')])"])
    return finish(rng, "m_ends", f"What is `{e}`?", setup, run(setup, e), ["[]", repr(fs), "0"], "endswith and startswith check the end or start; lower() first ignores case.")
@mcq_t("splitjoin")
def m_split(rng):
    row = f"{rng.choice(['Ayesha', 'Bilal', 'Chen'])},{rng.randint(18, 90)},{rng.choice(['A1', 'B2'])}"; e = rng.choice(["row.split(',')", "len(row.split(','))", "row.split(',')[1]"]); setup = f"row = {row!r}"
    return finish(rng, "m_split", f"A data file has the line `row`. What is `{e}`?", setup, run(setup, e), [repr(row.split()), repr(len(row)), repr(int(row.split(",")[1]))], "split(',') gives a list of the text between commas; the pieces are still strings.")
@mcq_t("splitjoin")
def m_join(rng):
    xs = rng.sample(CITIES, 3); sep = rng.choice([", ", "-", " > "]); setup = f"xs = {xs!r}"
    return finish(rng, "m_join", f"What is `{sep!r}.join(xs)`?", setup, run(setup, f"{sep!r}.join(xs)"), [repr("".join(xs)), repr(sep + sep.join(xs) + sep), repr(xs)], "join puts the separator between items, not at the ends.")
@mcq_t("splitjoin")
def m_joinnum(rng):
    xs = [rng.randint(1, 99) for _ in range(3)]; setup = f"xs = {xs!r}"
    return finish(rng, "m_joinnum", "What happens with `','.join(xs)`?", setup, "TypeError", [repr(",".join(map(str, xs))), repr(str(xs)), "None"], "join needs strings. Convert first: ','.join(str(x) for x in xs).")
@mcq_t("format")
def m_dec(rng):
    x = round(rng.uniform(1, 100), 4); f = rng.choice([".1f", ".2f", ".0f"]); setup = f"x = {x}"
    return finish(rng, "m_dec", f"What is `f'{{x:{f}}}'`?", setup, repr(format(x, f)), [repr(str(x)), repr(str(round(x, 3))), repr(format(x, ".3f"))], "The number after the dot is how many decimals to show.")
@mcq_t("format")
def m_comma(rng):
    x = rng.randint(10000, 9999999); setup = f"x = {x}"
    return finish(rng, "m_comma", f"What is `f'{{x:,}}'`?", setup, repr(f"{x:,}"), [repr(str(x)), repr(f"{x:_}"), repr(f"{x:,.2f}")], "A comma in the format adds thousands separators.")
@mcq_t("format")
def m_pct(rng):
    r = round(rng.uniform(0.01, 0.6), 3); setup = f"r = {r}"
    return finish(rng, "m_pct", f"What is `f'{{r:.1%}}'`?", setup, repr(f"{r:.1%}"), [repr(f"{r:.1f}%"), repr(f"{r*100:.0f}"), repr(str(r))], "% multiplies by 100 and adds a percent sign.")

# ---------------- coding tasks ----------------
@code_t("basics")
def k_code(rng):
    c = rng.choice(CODES)
    return task("k_code", "Read a code", "Flight codes look like `'PK-301-LHE'`: airline, number, airport. Set `airline` to the first 2 characters, `number` to the 3 digits as an **int**, and `airport` to the last 3 characters.",
                f"c = {c!r}", "airline = \nnumber = \nairport = ", [["airline", c[:2], f"`airline` should be {c[:2]!r}."], ["number", int(c[3:6]), f"`number` should be {int(c[3:6])}."], ["airport", c[-3:], f"`airport` should be {c[-3:]!r}."]],
                "Slices: c[:2], c[3:6], c[-3:]; int() for the number.", "airline = c[:2]\nnumber = int(c[3:6])\nairport = c[-3:]")
@code_t("basics")
def k_mask(rng):
    p = "03" + "".join(str(rng.randint(0, 9)) for _ in range(9))
    return task("k_mask", "Hide a phone number", "Set `shown` to the phone number with every digit but the last 4 replaced by `'*'`.",
                f"phone = {p!r}", "shown = ", [["shown", "*" * (len(p) - 4) + p[-4:], f"`shown` should be {'*' * (len(p) - 4) + p[-4:]!r}."]], "'*' * (len(phone) - 4) + phone[-4:]", "shown = '*' * (len(phone) - 4) + phone[-4:]")
@code_t("clean")
def k_clean(rng):
    xs = [messy(rng, rng.choice(NAMES)) for _ in range(5)]; exp = [x.strip().title() for x in xs]
    return task("k_clean", "Clean names", "Set `clean` to every name in `raw` with the end spaces removed and each word capitalised, in order.",
                f"raw = {xs!r}", "clean = ", [["clean", exp, f"`clean` should be {exp}."]], "[n.strip().title() for n in raw]", "clean = [n.strip().title() for n in raw]")
@code_t("clean")
def k_unique(rng):
    base = rng.sample(MEDS, 3); xs = [messy(rng, rng.choice(base)) for _ in range(7)]; exp = sorted({x.strip().lower() for x in xs})
    return task("k_unique", "Same medicine, different spelling", "`orders` has medicine names typed by different staff, with stray spaces and capitals. Set `meds` to the different medicines, cleaned to lower case, sorted A to Z.",
                f"orders = {xs!r}", "meds = ", [["meds", exp, f"`meds` should be {exp}."]], "sorted({o.strip().lower() for o in orders})", "meds = sorted({o.strip().lower() for o in orders})")
@code_t("search")
def k_allergy(rng):
    notes = [rng.choice(["No known allergies", "Allergic to PENICILLIN", "penicillin rash 2019", "Latex allergy", "allergic to Penicillin and latex"]) for _ in range(5)]
    exp = [i for i, n in enumerate(notes) if "penicillin" in n.lower()]
    return task("k_allergy", "Find penicillin allergies", "Set `flagged` to the positions (from 0) of the notes that mention penicillin, in any case.",
                f"notes = {notes!r}", "flagged = ", [["flagged", exp, f"`flagged` should be {exp}."]], "Lower each note, then use in, with enumerate for the positions.", "flagged = [i for i, n in enumerate(notes) if 'penicillin' in n.lower()]")
@code_t("search")
def k_digits(rng):
    xs = [rng.choice(["42", "4.2", "abc", "17", "", "08", "n/a", "100"]) for _ in range(6)]; exp = [int(x) for x in xs if x.isdigit()]
    return task("k_digits", "Keep whole numbers", "`raw` comes from a form. Set `nums` to the entries made only of digits, converted to int, in order.",
                f"raw = {xs!r}", "nums = ", [["nums", exp, f"`nums` should be {exp}."]], "isdigit() checks every character is a digit.", "nums = [int(x) for x in raw if x.isdigit()]")
@code_t("splitjoin")
def k_parse(rng):
    n, a, w = rng.choice(["Ayesha", "Bilal", "Chen"]), rng.randint(18, 90), rng.choice(["A1", "B2"]); m = rng.sample(MEDS, 2)
    line = f"{n},{a},{w},{';'.join(m)}"
    return task("k_parse", "Read a data line", "Each line of a file is `name,age,ward,meds` with medicines separated by `;`. Set `name`, `age` (an int), `ward`, and `meds` (a list).",
                f"line = {line!r}", "", [["name", n, f"`name` should be {n!r}."], ["age", a, f"`age` should be {a}."], ["ward", w, f"`ward` should be {w!r}."], ["meds", m, f"`meds` should be {m}."]],
                "name, age, ward, meds = line.split(','), then convert and split again.", "name, age, ward, meds = line.split(',')\nage = int(age)\nmeds = meds.split(';')")
@code_t("splitjoin")
def k_route(rng):
    xs = rng.sample(CITIES, rng.randint(3, 5)); m = "  ".join(" " * rng.randint(0, 2) + c.lower() for c in xs)
    exp = " > ".join(c.title() for c in m.split())
    return task("k_route", "Tidy a route", "`raw` is a courier's route typed with messy spaces and lower case. Set `route` to the cities capitalised and joined with `' > '`.",
                f"raw = {m!r}", "route = ", [["route", exp, f"`route` should be {exp!r}."]], "' > '.join(c.title() for c in raw.split())", "route = ' > '.join(c.title() for c in raw.split())")
@code_t("format")
def k_receipt(rng):
    n, t = rng.choice(["Ayesha", "Bilal"]), round(rng.uniform(1000, 99999), 2)
    exp = f"{n} owes {t:,.2f} rupees"
    return task("k_receipt", "Format a bill", "Set `msg` to text like `'Ayesha owes 12,345.60 rupees'`: the total with thousands separators and 2 decimals.",
                f"name = {n!r}\ntotal = {t}", "msg = ", [["msg", exp, f"`msg` should be {exp!r}."]], "f'{name} owes {total:,.2f} rupees'", "msg = f'{name} owes {total:,.2f} rupees'")
@code_t("format")
def k_table(rng):
    d = {m: rng.randint(1, 300) for m in rng.sample(MEDS, 3)}; exp = [f"{m:<12}{n:>5}" for m, n in d.items()]
    return task("k_table", "Line up columns", "Make `lines`: one string per medicine with the name left-aligned in 12 characters and the count right-aligned in 5, like `f'{name:<12}{n:>5}'`.",
                f"stock = {d!r}", "lines = ", [["lines", exp, f"`lines` should be {exp}."]], "A comprehension over stock.items() with an f-string.", "lines = [f'{m:<12}{n:>5}' for m, n in stock.items()]")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
