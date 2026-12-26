# Variables and types lesson: question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

# ---------------- multiple choice ----------------
@mcq_t("assign")
def m_seq(rng):
    a, b = rng.randint(2, 9), rng.randint(2, 9); setup = f"x = {a}\ny = x + {b}\nx = {a * 10}"
    e = rng.choice(["y", "x"])
    return finish(rng, "m_seq", f"What is `{e}` after these lines?", setup, run(setup, e), [repr(a * 10 + b), repr(a), repr(a + b) if e == "x" else repr(a * 10)], "Each line runs in order; y keeps the value it got when its line ran.")
@mcq_t("assign")
def m_name(rng):
    good = rng.choice(["dose_2", "free_beds", "_total", "ward2"])
    return finish(rng, "m_name", "Which is a valid variable name?", "", good, ["2nd_dose", "free-beds", "for"], "Letters, digits and underscores, not starting with a digit, and not a keyword such as for.")
@mcq_t("assign")
def m_nameerr(rng):
    setup = "patients = 18"; e = rng.choice(["Patients + 1", "patient + 1"])
    return finish(rng, "m_nameerr", f"`patients = 18`. What happens with `{e}`?", setup, "NameError", ["19", "TypeError", "None"], "Names are case-sensitive and must match exactly; this name was never set.")
@mcq_t("types")
def m_type(rng):
    v = rng.choice(["34", "37.8", "'34'", "True", "None", "7 / 7", "7 // 7", "3 + 4.0"]); setup = ""
    return finish(rng, "m_type", f"What is `type({v}).__name__`?", "", repr(type(eval(v)).__name__), ["'int'", "'float'", "'str'", "'bool'"], "int is whole, float has a decimal point, str is text, bool is True or False; / always gives a float.")
@mcq_t("types")
def m_plus(rng):
    a, b = rng.randint(1, 9), rng.randint(1, 9); e = rng.choice([f"'{a}' + '{b}'", f"{a} + {b}", f"'{a}' * {b}", f"'{a}' + {b}"])
    try: r = repr(eval(e))
    except TypeError: r = "TypeError"
    return finish(rng, "m_plus", f"What is `{e}`?", "", r, [repr(a + b), repr(f"{a}{b}"), "TypeError", repr(str(a) * b)], "+ adds numbers but joins text; text and a number cannot be added.")
@mcq_t("types")
def m_none(rng):
    return finish(rng, "m_none", "A lab result has not come back yet. Which value best says 'no value yet'?", "", "None", ["0", "''", "False"], "None means no value; 0, an empty string and False are real values.")
@mcq_t("convert")
def m_int(rng):
    v = rng.choice(["int(9.99)", "round(9.99)", "int('  42 ')", "float('72.5')", "int(float('4.5'))", "int('4.5')", "str(34) + '1'", "bool('0')", "bool(0)"])
    try: r = repr(eval(v))
    except ValueError: r = "ValueError"
    return finish(rng, "m_int", f"What is `{v}`?", "", r, ["ValueError", "10", "9", "True", "'341'", "False"], "int cuts off decimals and fails on text with a decimal point; bool of non-empty text is True.")
@mcq_t("convert")
def m_form(rng):
    a = rng.randint(18, 80); setup = f"age = '{a}'"; e = rng.choice(["int(age) + 1", "age * 2", "len(age)"])
    return finish(rng, "m_form", f"A form gives `age = '{a}'`. What is `{e}`?", setup, run(setup, e), [repr(a * 2), repr(a + 1) if e != "int(age) + 1" else repr(f"{a}1"), "TypeError"], "Text from a form must be converted before arithmetic; * on text repeats it.")
@mcq_t("convert")
def m_err(rng):
    v = rng.choice(["'twelve'", "'4,5'", "''"])
    return finish(rng, "m_err", f"What does `int({v})` do?", "", "ValueError", ["0", "TypeError", "None"], "The text cannot be read as a whole number, so int raises ValueError.")
@mcq_t("update")
def m_aug(rng):
    a, b, c = rng.randint(2, 9), rng.randint(2, 5), rng.randint(1, 9); setup = f"x = {a}\nx *= {b}\nx -= {c}"
    return finish(rng, "m_aug", "What is `x`?", setup, run(setup, "x"), [repr(a * (b - c)), repr(a * b), repr(a - c)], "Each line uses the value left by the one before.")
@mcq_t("update")
def m_swap(rng):
    a, b = rng.sample(["Ayesha", "Bilal", "Chen", "Dana"], 2); setup = f"m, e = {a!r}, {b!r}\nm, e = e, m"
    return finish(rng, "m_swap", "What is `m`?", setup, repr(b), [repr(a), "None", "ValueError"], "The right side is built first, then unpacked: a swap.")
@mcq_t("update")
def m_bank(rng):
    s = rng.choice([1000, 5000, 10000]); d, w = rng.choice([500, 2500]), rng.choice([200, 800]); setup = f"bal = {s}\nbal += {d}\nbal -= {w}"
    return finish(rng, "m_bank", "A bank account changes during the day. What is `bal`?", setup, run(setup, "bal"), [repr(s + d), repr(s - w), repr(s + d + w)], "+= adds to the old value and -= takes away from it.")

# ---------------- coding tasks ----------------
@code_t("assign")
def k_beds(rng):
    p, f = rng.randint(10, 40), rng.randint(0, 9)
    return task("k_beds", "Beds needed", f"Make three variables: `patients_today` set to {p}, `free_beds` set to {f}, and `beds_needed` worked out from the other two.",
                "", "", [["patients_today", p, f"`patients_today` should be {p}."], ["free_beds", f, f"`free_beds` should be {f}."], ["beds_needed", p - f, f"`beds_needed` should be {p - f}."]],
                "beds_needed = patients_today - free_beds", f"patients_today = {p}\nfree_beds = {f}\nbeds_needed = patients_today - free_beds")
@code_t("assign")
def k_area(rng):
    w, h = round(rng.uniform(1, 9), 1), round(rng.uniform(1, 9), 1)
    return task("k_area", "Room size", "Set `width` and `height` in one line from the values in the brief, then `area` to width times height, rounded to 2 decimals.",
                "", f"# width is {w}, height is {h}\n", [["width", w, f"`width` should be {w}."], ["height", h, f"`height` should be {h}."], ["area", round(w * h, 2), f"`area` should be {round(w * h, 2)}."]],
                "width, height = ..., ...", f"width, height = {w}, {h}\narea = round(width * height, 2)")
@code_t("types")
def k_kinds(rng):
    return task("k_kinds", "Pick the right type", "Make `age` a whole number 34, `temp` the decimal 37.8, `name` the text Ayesha, `fever` the value `True`, and `result` the value meaning 'no value yet'.",
                "", "", [["type(age).__name__", "int", "`age` should be an int."], ["type(temp).__name__", "float", "`temp` should be a float."], ["name", "Ayesha", "`name` should be 'Ayesha'."], ["fever", True, "`fever` should be True."], ["result is None", True, "`result` should be None."]],
                "34, 37.8, 'Ayesha', True, None", "age = 34\ntemp = 37.8\nname = 'Ayesha'\nfever = True\nresult = None")
@code_t("types")
def k_label(rng):
    n = rng.randint(2, 30)
    return task("k_label", "Text and numbers", "Set `label` to the text `'Beds: '` followed by the number in `beds`. Adding text and a number directly fails, so convert first.",
                f"beds = {n}", "label = 'Beds: ' + beds\n", [["label", f"Beds: {n}", f"`label` should be 'Beds: {n}'."]], "'Beds: ' + str(beds), or an f-string", "label = 'Beds: ' + str(beds)")
@code_t("convert")
def k_form(rng):
    a, w = rng.randint(18, 80), round(rng.uniform(45, 110), 1)
    return task("k_form", "Read a form", "A form sent `age_text` and `weight_text` as text. Set `age` to a whole number, `weight` to a float, and `next_year` to age plus 1.",
                f"age_text = ' {a} '\nweight_text = '{w}'", "", [["age", a, f"`age` should be {a}."], ["weight", w, f"`weight` should be {w}."], ["next_year", a + 1, f"`next_year` should be {a + 1}."]],
                "int(age_text), float(weight_text)", "age = int(age_text)\nweight = float(weight_text)\nnext_year = age + 1")
@code_t("convert")
def k_decimal(rng):
    t = f"{rng.randint(1, 99)}.{rng.randint(1, 9)}"
    return task("k_decimal", "Text with a decimal point", "Set `whole` to the whole-number part of the text `reading`. `int(reading)` fails here, so go through `float` first.",
                f"reading = '{t}'", "whole = int(reading)\n", [["whole", int(float(t)), f"`whole` should be {int(float(t))}."]], "int(float(reading))", "whole = int(float(reading))")
@code_t("update")
def k_till(rng):
    s, a, b, c = rng.choice([5000, 10000]), rng.randint(100, 3000), rng.randint(100, 3000), rng.randint(50, 500)
    return task("k_till", "A day at the till", f"`cash` starts at {s}. Two sales of {a} and {b} come in and one refund of {c} goes out. Update `cash` with `+=` and `-=`.",
                f"cash = {s}", "", [["cash", s + a + b - c, f"`cash` should be {s + a + b - c}."]], "cash += ..., cash -= ...", f"cash += {a}\ncash += {b}\ncash -= {c}")
@code_t("update")
def k_swap(rng):
    a, b = rng.sample(["Ayesha", "Bilal", "Chen", "Dana"], 2)
    return task("k_swap", "Swap shifts", "Two nurses swap shifts. Swap the values of `morning` and `evening` in one line.",
                f"morning, evening = {a!r}, {b!r}", "", [["morning", b, f"`morning` should be {b!r}."], ["evening", a, f"`evening` should be {a!r}."]], "morning, evening = evening, morning", "morning, evening = evening, morning")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
