# Running Python lesson: question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import io as _io, contextlib as _cl

def printed(code):
    o = _io.StringIO()
    with _cl.redirect_stdout(o): exec(code, {})
    return o.getvalue()

# ---------------- multiple choice ----------------
@mcq_t("print")
def m_sep(rng):
    a, b, c = rng.choice([("2026", "12", "26"), ("A1", "B2", "C3"), ("09", "30", "00")]); s = rng.choice(["-", "", ", ", "/"]); code = f"print({a!r}, {b!r}, {c!r}, sep={s!r})"
    out = printed(code).rstrip("\n")
    return finish(rng, "m_sep", f"What does `{code}` show?", "", out, [f"{a} {b} {c}", f"{a}{s}{b}{s}{c}{s}", f"{a!r}{s}{b!r}{s}{c!r}"], "sep goes between the values, and not at the end.")
@mcq_t("print")
def m_values(rng):
    n = rng.randint(2, 30); code = rng.choice([f"print('Patients:', {n})", f"print('Beds', {n} + 2)", f"print({n}, 'x', 2, '=', {n} * 2)"])
    out = printed(code).rstrip("\n")
    return finish(rng, "m_values", f"What does `{code}` show?", "", out, [out.replace(" ", ""), out.replace(str(n), repr(str(n))), "An error"], "print shows each value with one space between them, working out any sums first.")
@mcq_t("print")
def m_comment(rng):
    n = rng.randint(2, 9); code = f"print({n} * 2)  # print({n} * 3)"
    return finish(rng, "m_comment", f"What does `{code}` show?", "", str(n * 2), [str(n * 3), f"{n * 2} {n * 3}", "An error"], "Everything after # is a comment and is ignored.")
@mcq_t("math")
def m_op(rng):
    a, b = rng.randint(10, 60), rng.randint(2, 9); op = rng.choice(["/", "//", "%", "**"]) if a < 20 else rng.choice(["/", "//", "%"]); e = f"{a} {op} {b}"
    return finish(rng, "m_op", f"What is `{e}`?", "", repr(eval(e)), [repr(eval(f"{a} {o} {b}")) for o in ["/", "//", "%", "*"] if o != op], "/ gives a decimal, // the whole part, % the remainder, ** a power.")
@mcq_t("math")
def m_boxes(rng):
    n, k = rng.randint(30, 200), rng.choice([6, 10, 12, 24]); e = rng.choice([f"{n} // {k}", f"{n} % {k}"])
    return finish(rng, "m_boxes", f"A pharmacy packs {n} pills in strips of {k}. What is `{e}`?", "", repr(eval(e)), [repr(round(n / k, 2)), repr(n // k + 1), repr(k - n % k)], "// counts the full strips and % the pills left over.")
@mcq_t("math")
def m_round(rng):
    x = round(rng.uniform(1, 999), 4); d = rng.choice([0, 1, 2]); e = f"round({x}, {d})"
    return finish(rng, "m_round", f"What is `{e}`?", "", repr(eval(e)), [repr(int(x)), repr(round(x, d + 1)), repr(x)], "round keeps the given number of decimals.")
@mcq_t("order")
def m_prec(rng):
    a, b, c = rng.randint(2, 6), rng.randint(2, 6), rng.randint(2, 4); e = rng.choice([f"{a} + {b} * {c}", f"({a} + {b}) * {c}", f"{a} * {b} ** 2", f"{a} - {b} - {c}", f"{a * b * 4} / {b} / 2"])
    alt = [f"({a} + {b}) * {c}", f"{a} + {b} * {c}", f"({a} * {b}) ** 2", f"{a} - ({b} - {c})", f"{a * b * 4} / ({b} / 2)"]
    return finish(rng, "m_prec", f"What is `{e}`?", "", repr(eval(e)), [repr(eval(x)) for x in alt if repr(eval(x)) != repr(eval(e))][:3], "Brackets first, then **, then * and /, then + and -, left to right within a level.")
@mcq_t("order")
def m_avg(rng):
    xs = [rng.randint(60, 100) for _ in range(3)]
    return finish(rng, "m_avg", f"Which expression gives the average of {xs[0]}, {xs[1]} and {xs[2]}?", "", f"({xs[0]} + {xs[1]} + {xs[2]}) / 3",
                  [f"{xs[0]} + {xs[1]} + {xs[2]} / 3", f"{xs[0]} + {xs[1]} + {xs[2]} // 3", f"({xs[0]} + {xs[1]} + {xs[2]}) % 3"], "The sum must be worked out first, so it needs brackets.")
@mcq_t("order")
def m_pow(rng):
    return finish(rng, "m_pow", "What is `2 ** 3 ** 2`?", "", "512", ["64", "36", "12"], "Powers are worked out right to left: 3 ** 2 is 9, then 2 ** 9 is 512.")

# ---------------- coding tasks ----------------
@code_t("print")
def k_hello(rng):
    n, w = rng.choice(["Ayesha", "Bilal", "Chen"]), rng.choice(["A1", "B2", "C3"])
    exp = f"Patient: {n}\nWard: {w}\n"
    return task("k_hello", "Print two lines", f"Print exactly two lines: `Patient: {n}` and then `Ward: {w}`.", "", "", [["__out__", exp, f"The output should be two lines: Patient: {n} / Ward: {w}."]],
                "Two print calls, or one with \\n inside the text.", f"print('Patient: {n}')\nprint('Ward: {w}')")
@code_t("print")
def k_date(rng):
    y, m, d = 2026, rng.randint(1, 12), rng.randint(1, 28)
    return task("k_date", "Use sep", f"Print the date as `{d:02d}/{m:02d}/{y}` using **one** `print` call with three values and `sep`.", "", "", [["__out__", f"{d:02d}/{m:02d}/{y}\n", f"The output should be {d:02d}/{m:02d}/{y}."]],
                "print('dd', 'mm', 'yyyy', sep='/')", f"print('{d:02d}', '{m:02d}', '{y}', sep='/')")
@code_t("math")
def k_pack(rng):
    n, k = rng.randint(30, 300), rng.choice([6, 10, 12, 24])
    return task("k_pack", "Full boxes", f"There are `masks` masks and each box holds {k}. Set `full` to the number of full boxes and `extra` to the masks left over.",
                f"masks = {n}", "full = \nextra = ", [["full", n // k, f"`full` should be {n // k}."], ["extra", n % k, f"`extra` should be {n % k}."]], f"masks // {k} and masks % {k}", f"full = masks // {k}\nextra = masks % {k}")
@code_t("math")
def k_time(rng):
    m = rng.randint(61, 600)
    return task("k_time", "Hours and minutes", "An operation took `minutes` minutes. Set `h` to the full hours and `m` to the minutes left over.",
                f"minutes = {m}", "h = \nm = ", [["h", m // 60, f"`h` should be {m // 60}."], ["m", m % 60, f"`m` should be {m % 60}."]], "// 60 and % 60", "h = minutes // 60\nm = minutes % 60")
@code_t("order")
def k_avg(rng):
    xs = [rng.randint(55, 140) for _ in range(3)]
    return task("k_avg", "Average reading", "Set `avg` to the average of the three heart rates `a`, `b` and `c`, rounded to 1 decimal.",
                f"a, b, c = {xs[0]}, {xs[1]}, {xs[2]}", "avg = ", [["avg", round(sum(xs) / 3, 1), f"`avg` should be {round(sum(xs) / 3, 1)}."]], "Brackets around the sum, then / 3, then round(..., 1).", "avg = round((a + b + c) / 3, 1)")
@code_t("order")
def k_bmi(rng):
    w, h = rng.randint(45, 110), round(rng.uniform(1.5, 1.9), 2)
    return task("k_bmi", "BMI", "Set `bmi` to weight divided by height squared, rounded to 1 decimal.",
                f"weight = {w}\nheight = {h}", "bmi = ", [["bmi", round(w / h ** 2, 1), f"`bmi` should be {round(w / h ** 2, 1)}."]], "weight / height ** 2: the power is done first.", "bmi = round(weight / height ** 2, 1)")
@code_t("order")
def k_total(rng):
    p, q, t = rng.choice([450, 1200, 950]), rng.randint(2, 6), rng.choice([5, 10, 17])
    exp = round(p * q * (1 + t / 100), 2)
    return task("k_total", "Price with tax", f"Set `total` to the price of `qty` boxes at `price` each, plus {t}% tax, rounded to 2 decimals.",
                f"price = {p}\nqty = {q}", "total = ", [["total", exp, f"`total` should be {exp}."]], f"price * qty * (1 + {t} / 100)", f"total = round(price * qty * (1 + {t} / 100), 2)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
