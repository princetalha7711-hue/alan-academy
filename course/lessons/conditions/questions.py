# Conditions lesson: question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

PEOPLE = ["Ayesha", "Bilal", "Chen", "Dana", "Emeka", "Farah", "Gita", "Hamza"]

def branch(setup, var):
    return run(setup, var)

# ---------------- multiple choice ----------------
@mcq_t("compare")
def m_cmp(rng):
    a, b = rng.randint(10, 30), rng.randint(10, 30); op = rng.choice(["==", "!=", "<", ">=", "<="]); setup = f"a, b = {a}, {b}"
    return finish(rng, "m_cmp", f"What is `a {op} b`?", setup, run(setup, f"a {op} b"), ["None", "TypeError"], "A comparison always gives True or False.")
@mcq_t("compare")
def m_chain(rng):
    lo, hi = rng.choice([(18.5, 25), (36.5, 37.5), (60, 100)]); x = rng.choice([lo, hi, round((lo + hi) / 2, 1), hi + 1]); setup = f"x = {x}"; e = f"{lo} <= x < {hi}"
    return finish(rng, "m_chain", f"What is `{e}`?", setup, run(setup, e), ["None", "SyntaxError"], f"A chain means {lo} <= x and x < {hi}; both parts must be True.")
@mcq_t("compare")
def m_text(rng):
    w = rng.choice(["Yes", " yes", "YES ", "yes"]); setup = f"answer = {w!r}"; e = rng.choice(["answer == 'yes'", "answer.strip().lower() == 'yes'"])
    return finish(rng, "m_text", f"A form stores what a user typed. What is `{e}`?", setup, run(setup, e), ["None", "TypeError"], "Text comparisons are exact; strip() removes spaces and lower() removes case differences.")
@mcq_t("logic")
def m_and(rng):
    t = round(rng.uniform(36, 40.5), 1); c = rng.choice([True, False]); age = rng.randint(5, 90); e = rng.choice(["t > 38 and cough", "age > 65 or t > 39.5", "not cough and t < 37.5"])
    setup = f"t, cough, age = {t}, {c}, {age}"
    return finish(rng, "m_and", f"A screening rule checks a patient. What is `{e}`?", setup, run(setup, e), ["None", "TypeError"], "and needs both parts True; or needs at least one; not flips the value.")
@mcq_t("logic")
def m_prec(rng):
    a, b, c = [rng.choice([True, False]) for _ in range(3)]; e = f"{a} or {b} and {c}"
    return finish(rng, "m_prec", f"What is `{e}`?", "", repr(eval(e)), ["None", "SyntaxError"], f"and is done before or: {b} and {c} first, then {a} or that.")
@mcq_t("logic")
def m_short(rng):
    setup = "count, total = 0, 0"
    return finish(rng, "m_short", "What does `count > 0 and total / count > 50` give?", setup, "False", ["ZeroDivisionError", "True", "None"],
                  "count > 0 is False, so and stops there: the division never runs.")
@mcq_t("ifelse")
def m_if(rng):
    t = rng.choice([3000, 4999, 5000, 7200]); setup = f"total = {t}\nif total >= 5000:\n    fee = 0\nelse:\n    fee = 250"
    return finish(rng, "m_if", "A shop sets its delivery fee. What is `fee`?", setup, run(setup, "fee"), ["None", "NameError"] + (["250"] if t >= 5000 else ["0"]), "Exactly one branch runs, depending on the condition.")
@mcq_t("ifelse")
def m_after(rng):
    x = rng.randint(1, 20); setup = f"x = {x}\nif x > 10:\n    x = x - 5\nelse:\n    x = x + 5\nx = x * 2"
    return finish(rng, "m_after", "What is `x` at the end?", setup, run(setup, "x"), [repr(x * 2), repr((x - 5) if x <= 10 else (x + 5)), repr(x)], "One branch changes x, then the unindented last line always runs.")
@mcq_t("elif")
def m_bmi(rng):
    b = round(rng.uniform(15, 35), 1); setup = f"bmi = {b}\nif bmi < 18.5:\n    g = 'under'\nelif bmi < 25:\n    g = 'healthy'\nelif bmi < 30:\n    g = 'over'\nelse:\n    g = 'obese'"
    return finish(rng, "m_bmi", "Which group is set?", setup, run(setup, "g"), ["'under'", "'healthy'", "'over'", "'obese'"], "Python runs the first branch whose condition is True and skips the rest.")
@mcq_t("elif")
def m_order(rng):
    s = rng.choice([55, 75, 93]); setup = f"score = {s}\nif score >= 50:\n    grade = 'C'\nelif score >= 70:\n    grade = 'B'\nelif score >= 90:\n    grade = 'A'"
    return finish(rng, "m_order", "The conditions are in this order. What is `grade`?", setup, run(setup, "grade"), ["'A'", "'B'", "NameError"], "score >= 50 comes first and catches every passing score, so the later branches never run.")
@mcq_t("elif")
def m_temp(rng):
    t = round(rng.uniform(36, 40.5), 1); setup = f"t = {t}\nif t >= 39:\n    s = 'high'\nelif t >= 37.5:\n    s = 'mild'\nelse:\n    s = 'normal'"
    return finish(rng, "m_temp", "A thermometer reading is classified. What is `s`?", setup, run(setup, "s"), ["'high'", "'mild'", "'normal'"], "Check the conditions from the top; the first True one wins.")
@mcq_t("truthy")
def m_bool(rng):
    v = rng.choice(["0", "''", "[]", "None", "{}", "[0]", "' '", "0.0", "'0'", "(None,)"])
    return finish(rng, "m_bool", f"What is `bool({v})`?", "", repr(bool(eval(v))), ["None", "TypeError"], "Empty or zero values are falsy; anything else, even [0] or '0', is truthy.")
@mcq_t("truthy")
def m_or(rng):
    n = rng.choice(["", "Ayesha", "  "]); setup = f"name = {n!r}"
    return finish(rng, "m_or", "What is `name or 'Unknown'`?", setup, run(setup, "name or 'Unknown'"), ["True", "None", "''"], "or gives the first truthy value; an empty string is falsy but a string of spaces is not.")
@mcq_t("truthy")
def m_none(rng):
    r = rng.choice([0, None, 72]); setup = f"reading = {r}\nif not reading:\n    msg = 'missing'\nelse:\n    msg = 'ok'"
    return finish(rng, "m_none", "A heart monitor gives `reading`. What is `msg`?", setup, run(setup, "msg"), ["'missing'", "'ok'", "NameError"], "not reading is True for 0 as well as None: 0 counts as missing here, which is why `is None` is safer.")
@mcq_t("inline")
def m_tern(rng):
    a = rng.randint(3, 80); setup = f"age = {a}"; e = "'child' if age < 16 else 'adult'"
    return finish(rng, "m_tern", f"What is `{e}`?", setup, run(setup, e), ["'child'", "'adult'", "True"], "The value before if is used when the condition is True, the one after else when it is False.")
@mcq_t("inline")
def m_comp(rng):
    xs = [rng.choice([450, 1200, 800, 3000, 999, 1000]) for _ in range(3)]; setup = f"prices = {xs!r}"; e = "['big' if p > 1000 else 'small' for p in prices]"
    return finish(rng, "m_comp", f"What is `{e}`?", setup, run(setup, e), [repr(["big" if p >= 1000 else "small" for p in xs]), repr(["small" if p > 1000 else "big" for p in xs]), "SyntaxError"],
                  "Each price gets 'big' only when it is strictly more than 1000.")
@mcq_t("inline")
def m_match(rng):
    c = rng.choice([200, 404, 500, 503, 302]); setup = f"code = {c}\nmatch code:\n    case 200:\n        msg = 'OK'\n    case 404:\n        msg = 'Not found'\n    case 500 | 503:\n        msg = 'Server problem'\n    case _:\n        msg = 'Other'"
    return finish(rng, "m_match", "A web service returns a status code. What is `msg`?", setup, run(setup, "msg"), ["'OK'", "'Not found'", "'Server problem'", "'Other'"], "match runs the first case that fits; 500 | 503 means either; _ catches everything else.")

# ---------------- coding tasks ----------------
@code_t("compare")
def k_adult(rng):
    a = rng.randint(10, 30); n = rng.choice(["Karachi", "karachi", " Karachi"])
    return task("k_adult", "Two checks", "Set `adult` to whether `age` is 18 or more, and `same` to whether `city` is Karachi, ignoring capital letters and spaces at the ends.",
                f"age = {a}\ncity = {n!r}", "adult = \nsame = ", [["adult", a >= 18, f"`adult` should be {a >= 18}."], ["same", True, "`same` should be True: clean the text first."]],
                "age >= 18; city.strip().lower() == 'karachi'", "adult = age >= 18\nsame = city.strip().lower() == 'karachi'")
@code_t("compare")
def k_range(rng):
    xs = [round(rng.uniform(35.5, 40), 1) for _ in range(rng.randint(5, 8))]; exp = [t for t in xs if 36.1 <= t <= 37.2]
    return task("k_range", "Normal temperatures", "`temps` holds patients' temperatures. Set `normal` to those from 36.1 to 37.2 inclusive, in order.",
                f"temps = {xs!r}", "normal = ", [["normal", exp, f"`normal` should be {exp}."]], "A chained comparison: 36.1 <= t <= 37.2", "normal = [t for t in temps if 36.1 <= t <= 37.2]")
@code_t("logic")
def k_risk(rng):
    age = rng.randint(20, 85); preg = rng.choice([True, False]); diab = rng.choice([True, False])
    exp = age > 65 or (preg and age > 35) or diab
    return task("k_risk", "High-risk patient", "A clinic marks a patient as high risk if they are over 65, **or** pregnant and over 35, **or** diabetic. Set `high_risk` to True or False.",
                f"age = {age}\npregnant = {preg}\ndiabetic = {diab}", "high_risk = ", [["high_risk", exp, f"`high_risk` should be {exp}."]],
                "Use or between the three rules, and brackets around the and part.", "high_risk = age > 65 or (pregnant and age > 35) or diabetic")
@code_t("logic")
def k_loan(rng):
    inc = rng.choice([40000, 80000, 120000]); score = rng.randint(500, 800); late = rng.choice([True, False]); exp = inc >= 60000 and score >= 650 and not late
    return task("k_loan", "Loan check", "A bank approves a loan when monthly income is at least 60,000, the credit score is at least 650, and the customer has **no** late payments. Set `approved`.",
                f"income = {inc}\nscore = {score}\nlate = {late}", "approved = ", [["approved", exp, f"`approved` should be {exp}."]], "Three conditions joined with and; use not late.",
                "approved = income >= 60000 and score >= 650 and not late")
@code_t("ifelse")
def k_delivery(rng):
    t = rng.choice([1500, 4999, 5000, 9000]); exp = t + (0 if t >= 5000 else 250)
    return task("k_delivery", "Delivery fee", "An online shop gives free delivery for orders of 5,000 rupees or more; otherwise delivery costs 250. Use `if`/`else` to set `fee`, then set `pay` to the total plus the fee.",
                f"total = {t}", "", [["fee", 0 if t >= 5000 else 250, f"`fee` should be {0 if t >= 5000 else 250}."], ["pay", exp, f"`pay` should be {exp}."]],
                "if total >= 5000: fee = 0  else: fee = 250", "if total >= 5000:\n    fee = 0\nelse:\n    fee = 250\npay = total + fee")
@code_t("ifelse")
def k_passfail(rng):
    s = [rng.randint(20, 100) for _ in range(rng.randint(5, 7))]; exp = ["pass" if x >= 50 else "fail" for x in s]
    return task("k_passfail", "Pass or fail", "`scores` holds exam marks. Make `results`: `'pass'` for 50 or more and `'fail'` otherwise, one per score, using a loop with `if`/`else`.",
                f"scores = {s!r}", "results = []\nfor s in scores:\n    pass\n", [["results", exp, f"`results` should be {exp}."]], "Inside the loop: if s >= 50: results.append('pass') else: ...",
                "results = []\nfor s in scores:\n    if s >= 50:\n        results.append('pass')\n    else:\n        results.append('fail')")
@code_t("elif")
def k_bmi(rng):
    w = rng.randint(45, 110); h = round(rng.uniform(1.5, 1.9), 2); b = w / h ** 2
    g = "underweight" if b < 18.5 else "healthy" if b < 25 else "overweight" if b < 30 else "obese"
    return task("k_bmi", "BMI group", "Compute `bmi` as weight divided by height squared. Then set `group` to `'underweight'` (below 18.5), `'healthy'` (below 25), `'overweight'` (below 30) or `'obese'`.",
                f"weight = {w}\nheight = {h}", "bmi = \n", [["round(bmi, 2)", round(b, 2), f"`bmi` should be about {b:.2f}."], ["group", g, f"`group` should be {g!r}."]],
                "bmi = weight / height ** 2, then if / elif / elif / else from the lowest limit.",
                "bmi = weight / height ** 2\nif bmi < 18.5:\n    group = 'underweight'\nelif bmi < 25:\n    group = 'healthy'\nelif bmi < 30:\n    group = 'overweight'\nelse:\n    group = 'obese'")
@code_t("elif")
def k_grade(rng):
    s = [rng.randint(30, 100) for _ in range(rng.randint(5, 7))]; g = lambda x: "A" if x >= 90 else "B" if x >= 75 else "C" if x >= 50 else "F"; exp = [g(x) for x in s]
    return task("k_grade", "Letter grades", "Give each score a grade: `'A'` for 90 or more, `'B'` for 75 or more, `'C'` for 50 or more, otherwise `'F'`. Put them in `grades`, in order.",
                f"scores = {s!r}", "grades = []\n", [["grades", exp, f"`grades` should be {exp}."]], "Test the highest limit first.",
                "grades = []\nfor x in scores:\n    if x >= 90:\n        grades.append('A')\n    elif x >= 75:\n        grades.append('B')\n    elif x >= 50:\n        grades.append('C')\n    else:\n        grades.append('F')")
@code_t("truthy")
def k_display(rng):
    n = rng.choice(["", "   ", " Ayesha ", "Bilal"]); a = rng.choice([[], ["latex"]]); exp_n = n.strip() or "Unknown"; exp_a = "none recorded" if not a else ", ".join(a)
    return task("k_display", "Show a record", "Set `shown` to the name without spaces at the ends, or `'Unknown'` if nothing is left. Set `allergy_text` to `'none recorded'` if `allergies` is empty, otherwise the allergies joined with `', '`.",
                f"name = {n!r}\nallergies = {a!r}", "shown = \nallergy_text = ", [["shown", exp_n, f"`shown` should be {exp_n!r}."], ["allergy_text", exp_a, f"`allergy_text` should be {exp_a!r}."]],
                "name.strip() or 'Unknown'; an empty list is falsy.", "shown = name.strip() or 'Unknown'\nallergy_text = ', '.join(allergies) if allergies else 'none recorded'")
@code_t("truthy")
def k_missing(rng):
    xs = [rng.choice([None, 0, rng.randint(1, 9)]) for _ in range(7)]; exp = [x for x in xs if x is not None]
    return task("k_missing", "Keep real readings", "`counts` holds daily counts of new cases from a sensor; `None` means the sensor was off, but `0` is a real count. Set `real` to every value that is not `None`, in order.",
                f"counts = {xs!r}", "real = ", [["real", exp, f"`real` should be {exp}."]], "Use `is not None`, because 0 is falsy.", "real = [x for x in counts if x is not None]")
@code_t("inline")
def k_ticket(rng):
    ages = [rng.randint(2, 80) for _ in range(5)]; exp = ["child" if a < 16 else "senior" if a >= 65 else "adult" for a in ages]
    return task("k_ticket", "Ticket types", "A museum sells `'child'` tickets under 16, `'senior'` tickets at 65 or more, and `'adult'` otherwise. Set `tickets` with one type per age, in one line.",
                f"ages = {ages!r}", "tickets = ", [["tickets", exp, f"`tickets` should be {exp}."]], "Two conditional expressions can be chained: 'a' if ... else 'b' if ... else 'c'",
                "tickets = ['child' if a < 16 else 'senior' if a >= 65 else 'adult' for a in ages]")
@code_t("inline")
def k_status(rng):
    c = rng.choice([200, 201, 404, 500, 503, 418])
    exp = "OK" if c in (200, 201) else "Not found" if c == 404 else "Server problem" if c in (500, 503) else "Other"
    return task("k_status", "Status message", "Use `match` to set `msg` from the web status `code`: `'OK'` for 200 or 201, `'Not found'` for 404, `'Server problem'` for 500 or 503, and `'Other'` for anything else.",
                f"code = {c}", "", [["msg", exp, f"`msg` should be {exp!r}."]], "case 200 | 201: ... and case _: for the rest.",
                "match code:\n    case 200 | 201:\n        msg = 'OK'\n    case 404:\n        msg = 'Not found'\n    case 500 | 503:\n        msg = 'Server problem'\n    case _:\n        msg = 'Other'")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
