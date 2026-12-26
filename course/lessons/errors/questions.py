# Errors and debugging lesson: question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

ERRS = [("int('abc')", "ValueError"), ("'5' + 3", "TypeError"), ("[1, 2][5]", "IndexError"), ("{'a': 1}['b']", "KeyError"), ("10 / 0", "ZeroDivisionError"),
        ("[1].lower()", "AttributeError"), ("undefined_name + 1", "NameError"), ("float('3,5')", "ValueError"), ("len(5)", "TypeError"), ("'abc'.index('z')", "ValueError")]
ALL = sorted({e for _, e in ERRS})

def err_of(expr):
    try: eval(expr); return "no error"
    except Exception as e: return type(e).__name__

# ---------------- multiple choice ----------------
@mcq_t("types")
def m_which(rng):
    x, e = rng.choice(ERRS)
    return finish(rng, "m_which", f"Which error does `{x}` raise?", "", e, rng.sample([a for a in ALL if a != e], 3), f"{e}: read the last line of the traceback; it names the type of problem.")
@mcq_t("types")
def m_fix(rng):
    a = rng.randint(18, 80); setup = f"age = '{a}'"
    return finish(rng, "m_fix", f"`age = '{a}'` and `age + 1` raises TypeError. Which line fixes it?", setup, "int(age) + 1", ["age + '1'", "str(age + 1)", "age.int() + 1"], "Convert the text to a number first, then add.")
@mcq_t("types")
def m_last(rng):
    return finish(rng, "m_last", "Where in a traceback do you find the error type and message?", "", "The last line", ["The first line", "The middle line", "It is not shown"],
                  "Read a traceback from the bottom: the last line gives the type and message; the lines above show where.")
@mcq_t("tryexcept")
def m_count(rng):
    xs = [rng.choice([str(rng.randint(1, 90)), "", "n/a", "x"]) for _ in range(6)]; setup = f"good = 0\nfor a in {xs!r}:\n    try:\n        int(a)\n        good += 1\n    except ValueError:\n        pass"
    return finish(rng, "m_count", "A form sends ages as text. What is `good`?", setup, run(setup, "good"), [repr(len(xs)), "ValueError", "0"] if run(setup, "good") != "0" else [repr(len(xs)), "ValueError", "1"],
                  "Each text that int can read adds one; the others raise ValueError, which is caught.")
@mcq_t("tryexcept")
def m_flow(rng):
    b = rng.choice([0, 2, 5]); setup = f"try:\n    r = 10 / {b}\n    msg = 'ok'\nexcept ZeroDivisionError:\n    msg = 'zero'"
    return finish(rng, "m_flow", "What is `msg`?", setup, run(setup, "msg"), ["'ok'", "'zero'", "ZeroDivisionError"], "except runs only if that error happened in the try block.")
@mcq_t("tryexcept")
def m_wrong(rng):
    setup = "try:\n    x = {'a': 1}['b']\n    msg = 'ok'\nexcept ValueError:\n    msg = 'caught'"
    return finish(rng, "m_wrong", "What happens?", "", "KeyError stops the program", ["msg is 'caught'", "msg is 'ok'", "msg is None"], "The except only names ValueError, so the KeyError is not caught.")
@mcq_t("raise")
def m_raise(rng):
    x = rng.choice([-3, 0, 4]); setup = f"def f(x):\n    if x < 0:\n        raise ValueError('neg')\n    return x * 2\ntry:\n    r = f({x})\nexcept ValueError as e:\n    r = str(e)"
    return finish(rng, "m_raise", "What is `r`?", setup, run(setup, "r"), [repr(x * 2) if x < 0 else "'neg'", "None", "ValueError"], "raise ends the function and the caller's except receives the error, whose str is the message.")
@mcq_t("raise")
def m_type(rng):
    case, ans, w = rng.choice([("a height of -2 metres", "ValueError", ["TypeError", "KeyError", "IndexError"]), ("a list passed where a number is needed", "TypeError", ["ValueError", "KeyError", "NameError"]),
                               ("a patient ID that is not in the records dictionary", "KeyError", ["ValueError", "IndexError", "NameError"])])
    return finish(rng, "m_type", f"Your function gets {case}. Which error type fits best to raise?", "", ans, w, "ValueError: bad value; TypeError: wrong kind of value; KeyError: missing key.")
@mcq_t("raise")
def m_up(rng):
    setup = "def parse(t):\n    return float(t)\ndef read(t):\n    return parse(t)\ntry:\n    r = read('abc')\nexcept ValueError:\n    r = 'caught in caller'"
    return finish(rng, "m_up", "What is `r`?", setup, run(setup, "r"), ["None", "ValueError", "'abc'"], "An uncaught error travels up through the calls until an except catches it.")
@mcq_t("cleanup")
def m_finally(rng):
    t = rng.choice(["'12'", "'x'"]); setup = f"log = []\ntry:\n    int({t})\n    log.append('ok')\nexcept ValueError:\n    log.append('bad')\nelse:\n    log.append('else')\nfinally:\n    log.append('end')"
    return finish(rng, "m_finally", "What is `log`?", setup, run(setup, "log"), [repr(["ok", "end"]), repr(["bad", "else", "end"]), repr(["ok", "else"])], "else runs only without an error; finally always runs.")
@mcq_t("cleanup")
def m_with(rng):
    return finish(rng, "m_with", "Why open files with `with open(path) as f:`?", "", "The file closes even if an error happens", ["It reads faster", "It locks the file forever", "It is required for text files"],
                  "When the with block ends, for any reason, the file is closed.")
@mcq_t("cleanup")
def m_retfin(rng):
    setup = "log = []\ndef f():\n    try:\n        return 'done'\n    finally:\n        log.append('cleaned')\nr = f()"
    e = rng.choice(["r", "log"])
    return finish(rng, "m_retfin", f"What is `{e}`?", setup, run(setup, e), ["[]", "None", "'cleaned'"] if e == "log" else ["None", "'cleaned'", "[]"], "finally runs even when the try block returns.")
@mcq_t("debug")
def m_assert(rng):
    a, b = rng.randint(1, 9), rng.randint(1, 9); c = rng.choice([a + b, a + b + 1]); setup = f"try:\n    assert {a} + {b} == {c}, 'sum'\n    r = 'passed'\nexcept AssertionError as e:\n    r = 'failed: ' + str(e)"
    return finish(rng, "m_assert", "What is `r`?", setup, run(setup, "r"), ["'passed'", "'failed: sum'", "None"], "assert does nothing when the condition is True and raises AssertionError with the message when it is False.")
@mcq_t("debug")
def m_bug(rng):
    xs = [rng.randint(10, 50) for _ in range(4)]; setup = f"def average(xs):\n    total = 0\n    for x in xs:\n        total = x\n    return total / len(xs)\nr = average({xs!r})"
    return finish(rng, "m_bug", "This function has a bug but no error. What is `r`?", setup, run(setup, "r"), [repr(sum(xs) / len(xs)), repr(sum(xs)), "ZeroDivisionError"], "total = x replaces the total each time instead of adding (+=), so only the last value is used.")
@mcq_t("debug")
def m_step(rng):
    return finish(rng, "m_step", "A function gives a wrong answer with no error. What is the best first step?", "", "Reproduce it with the smallest input", ["Rewrite the whole function", "Add try/except around it", "Restart the computer"],
                  "Reproduce with a small input, look at the values, compare with what you expect, then fix the cause.")

# ---------------- coding tasks ----------------
@code_t("types")
def k_fixtype(rng):
    a = rng.randint(18, 80); n = rng.randint(1, 10)
    return task("k_fixtype", "Fix the TypeError", f"The form gave `age` as text. Set `next_year` to the age plus {n}, as a number.",
                f"age = '{a}'", f"next_year = age + {n}\n", [["next_year", a + n, f"`next_year` should be {a + n}."]], "int(age) converts the text first.", f"next_year = int(age) + {n}")
@code_t("types")
def k_name(rng):
    xs = [rng.randint(1, 9) for _ in range(4)]
    return task("k_name", "Fix the NameError", "This code has a typo that causes a NameError. Fix it so `total` is the sum of `counts`.",
                f"counts = {xs!r}", "total = 0\nfor c in counts:\n    total += count\n", [["total", sum(xs), f"`total` should be {sum(xs)}."]], "The loop name is c, not count.", "total = 0\nfor c in counts:\n    total += c")
@code_t("tryexcept")
def k_parse(rng):
    xs = [rng.choice([str(rng.randint(1, 90)), "", "n/a", " 42 ", "x"]) for _ in range(7)]; g = []; b = 0
    for a in xs:
        try: g.append(int(a))
        except ValueError: b += 1
    if not b: return k_parse(rng)
    return task("k_parse", "Skip bad ages", "Turn every text in `raw` into a whole number with `int`. Put the ones that work in `ages`, in order, and count the others in `skipped`. Use `try`/`except ValueError`.",
                f"raw = {xs!r}", "ages = []\nskipped = 0\n", [["ages", g, f"`ages` should be {g}."], ["skipped", b, f"`skipped` should be {b}."]], "Inside the loop: try: ages.append(int(a)) except ValueError: skipped += 1",
                "ages = []\nskipped = 0\nfor a in raw:\n    try:\n        ages.append(int(a))\n    except ValueError:\n        skipped += 1")
@code_t("tryexcept")
def k_ratio(rng):
    return task("k_ratio", "Safe division", "Write `safe_ratio(a, b)` that returns `a / b`, or `None` when `b` is 0. Catch `ZeroDivisionError`; do not check b with if.",
                "", "def safe_ratio(a, b):\n    return a / b\n", [["safe_ratio(10, 4)", 2.5, "safe_ratio(10, 4) should be 2.5."], ["safe_ratio(3, 0)", None, "safe_ratio(3, 0) should be None."]],
                "try: return a / b  except ZeroDivisionError: return None", "def safe_ratio(a, b):\n    try:\n        return a / b\n    except ZeroDivisionError:\n        return None")
@code_t("raise")
def k_bmi(rng):
    return task("k_bmi", "Refuse bad input", "Write `bmi(weight, height)` that returns weight / height² rounded to 1 decimal, and raises `ValueError` when either value is 0 or less.",
                "def raises(f, *a):\n    try:\n        f(*a)\n    except ValueError:\n        return True\n    return False", "def bmi(weight, height):\n    return round(weight / height ** 2, 1)\n",
                [["bmi(70, 1.75)", 22.9, "bmi(70, 1.75) should be 22.9."], ["raises(bmi, 70, 0)", True, "bmi(70, 0) should raise ValueError."], ["raises(bmi, -5, 1.7)", True, "bmi(-5, 1.7) should raise ValueError."]],
                "if height <= 0 or weight <= 0: raise ValueError('...')", "def bmi(weight, height):\n    if weight <= 0 or height <= 0:\n        raise ValueError('weight and height must be above 0')\n    return round(weight / height ** 2, 1)")
@code_t("raise")
def k_temp(rng):
    lo, hi = 30, 45
    return task("k_temp", "Possible temperatures", f"Write `parse_temp(text)` that returns the text as a float, and raises `ValueError` if it is not between {lo} and {hi} (a non-number already raises ValueError by itself).",
                "def raises(f, *a):\n    try:\n        f(*a)\n    except ValueError:\n        return True\n    return False", "def parse_temp(text):\n    return float(text)\n",
                [["parse_temp('37.2')", 37.2, "parse_temp('37.2') should be 37.2."], ["raises(parse_temp, '98.6')", True, "98.6 is not a possible body temperature in °C."], ["raises(parse_temp, 'abc')", True, "'abc' should raise ValueError."]],
                f"t = float(text); if not {lo} <= t <= {hi}: raise ValueError(...)", f"def parse_temp(text):\n    t = float(text)\n    if not {lo} <= t <= {hi}:\n        raise ValueError('not a possible temperature')\n    return t")
@code_t("cleanup")
def k_log(rng):
    return task("k_log", "Always log", "Write `read_count(text, log)` that returns `int(text)`, or `None` if that raises ValueError, and **always** appends `'done'` to the list `log`, using `finally`.",
                "log = []", "def read_count(text, log):\n    pass\n", [["read_count('12', log)", 12, "read_count('12', log) should be 12."], ["read_count('x', log)", None, "read_count('x', log) should be None."], ["log", ["done", "done"], "log should get 'done' after each call."]],
                "try: return int(text) / except ValueError: return None / finally: log.append('done')", "def read_count(text, log):\n    try:\n        return int(text)\n    except ValueError:\n        return None\n    finally:\n        log.append('done')")
@code_t("cleanup")
def k_file(rng):
    lines = rng.sample(["fever", "cough", "rash", "headache", "nausea"], 3)
    return task("k_file", "Write and read a file", "Using `with`, write each item of `notes` to `notes.txt` on its own line, then read the file back and set `back` to its lines as a list (without the newline characters).",
                f"notes = {lines!r}", "", [["back", lines, f"`back` should be {lines}."]], "with open('notes.txt', 'w') as f: f.write(item + '\\n'); then read().splitlines()",
                "with open('notes.txt', 'w') as f:\n    for n in notes:\n        f.write(n + '\\n')\nwith open('notes.txt') as f:\n    back = f.read().splitlines()")
@code_t("debug")
def k_avgbug(rng):
    xs = [rng.randint(10, 50) for _ in range(5)]
    return task("k_avgbug", "Find the bug", "`average` runs without errors but gives the wrong answer. Fix it, then add `assert average([10, 20, 30]) == 20` below it.",
                f"xs = {xs!r}", "def average(xs):\n    total = 0\n    for x in xs:\n        total = x\n    return total / len(xs)\n", [["average(xs)", sum(xs) / len(xs), "average(xs) is still wrong."], ["average([2, 4])", 3, "average([2, 4]) should be 3."]],
                "total = x replaces the total; it should add.", "def average(xs):\n    total = 0\n    for x in xs:\n        total += x\n    return total / len(xs)\nassert average([10, 20, 30]) == 20")
@code_t("debug")
def k_discount(rng):
    return task("k_discount", "Guard with assert", "Write `discount(price, pct)` that returns the price after `pct` per cent off, rounded to 2 decimals, with an `assert` that `pct` is between 0 and 100.",
                "def fails(f, *a):\n    try:\n        f(*a)\n    except AssertionError:\n        return True\n    return False", "def discount(price, pct):\n    pass\n",
                [["discount(200, 15)", 170.0, "discount(200, 15) should be 170.0."], ["fails(discount, 100, 120)", True, "discount(100, 120) should fail the assert."], ["fails(discount, 100, -5)", True, "discount(100, -5) should fail the assert."]],
                "assert 0 <= pct <= 100, '...'", "def discount(price, pct):\n    assert 0 <= pct <= 100, 'pct must be 0 to 100'\n    return round(price * (1 - pct / 100), 2)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
