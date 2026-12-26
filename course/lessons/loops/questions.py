# Loops lesson: question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

PEOPLE = ["Ayesha", "Bilal", "Chen", "Dana", "Emeka", "Farah", "Gita", "Hamza"]
CITIES = ["Lahore", "Karachi", "Islamabad", "Multan", "Peshawar", "Quetta"]

def ints(rng, lo, hi, n=None): return [rng.randint(lo, hi) for _ in range(n or rng.randint(5, 8))]

# ---------------- multiple choice ----------------
@mcq_t("forloop")
def f_count(rng):
    xs = ints(rng, 55, 150); lim = rng.choice([100, 110, 120]); setup = f"hr = {xs!r}\nn = 0\nfor x in hr:\n    if x > {lim}:\n        n += 1"
    return finish(rng, "f_count", "A monitor logs heart rates. What is `n`?", setup, run(setup, "n"), [repr(len(xs)), repr(sum(1 for x in xs if x >= lim) + 1), "0"], f"n goes up by one for each reading above {lim}.")
@mcq_t("forloop")
def f_last(rng):
    xs = rng.sample(CITIES, 4); setup = f"for city in {xs!r}:\n    pass"
    return finish(rng, "f_last", "What is `city` after this loop?", setup, repr(xs[-1]), [repr(xs[0]), "None", "NameError"], "The loop name keeps the last item it was given.")
@mcq_t("forloop")
def f_str(rng):
    w = rng.choice(["PK301", "EK623", "QR611"]); setup = f"code = {w!r}\ndigits = ''\nfor ch in code:\n    if ch.isdigit():\n        digits += ch"
    return finish(rng, "f_str", "What is `digits`?", setup, run(setup, "digits"), [repr(w[:2]), repr(w), repr(int(w[2:]))], "A for loop over a string gives one character at a time.")
@mcq_t("range")
def r_list(rng):
    a = rng.randint(0, 5); b = a + rng.randint(5, 15); s = rng.choice([1, 2, 3, 5]); e = f"list(range({a}, {b}, {s}))"
    return finish(rng, "r_list", f"What is `{e}`?", "", repr(eval(e)), [repr(list(range(a, b + 1, s))), repr(list(range(a + s, b, s))), repr(list(range(a, b)))[:60] if s != 1 else repr(list(range(a, b - 1)))],
                  "Start at the first number, add the step, and stop before the stop value.")
@mcq_t("range")
def r_len(rng):
    a, b = rng.randint(1, 10), rng.randint(15, 40); e = f"len(range({a}, {b}))"
    return finish(rng, "r_len", f"What is `{e}`?", "", repr(eval(e)), [repr(b - a + 1), repr(b), repr(b - a - 1)], "range(a, b) has b - a numbers, because b itself is not included.")
@mcq_t("range")
def r_loan(rng):
    L, p, m = rng.choice([60000, 90000, 120000]), rng.choice([5000, 10000]), rng.randint(3, 8); setup = f"left = {L}\nfor month in range({m}):\n    left -= {p}"
    return finish(rng, "r_loan", "A loan is repaid in equal parts. What is `left`?", setup, run(setup, "left"), [repr(L - p * (m - 1)), repr(L - p * (m + 1)), repr(L)], f"range({m}) runs the loop {m} times.")
@mcq_t("while")
def w_mult(rng):
    s, k, lim = rng.randint(1, 3), rng.choice([2, 3]), rng.choice([20, 50, 100]); setup = f"n = {s}\nwhile n < {lim}:\n    n = n * {k}"
    return finish(rng, "w_mult", "What is `n` afterwards?", setup, run(setup, "n"), [repr(lim), repr(eval(run(setup, "n")) // k), repr(eval(run(setup, "n")) * k)], "The loop stops the first time the condition is False, which is just past the limit.")
@mcq_t("while")
def w_stock(rng):
    st, use = rng.randint(10, 40), rng.randint(3, 7); setup = f"stock, days = {st}, 0\nwhile stock > 0:\n    stock -= {use}\n    days += 1"
    return finish(rng, "w_stock", "A pharmacy uses the same number of boxes every day. What is `days`?", setup, run(setup, "days"), [repr(st // use), repr(st // use + 2), "0"], "Count the rounds until stock is 0 or less.")
@mcq_t("while")
def w_inf(rng):
    return finish(rng, "w_inf", "Which loop never stops?", "", "n = 1\nwhile n > 0: n += 1", ["n = 1\nwhile n < 5: n += 1", "n = 10\nwhile n > 0: n -= 3", "n = 0\nwhile n != 4: n += 2"],
                  "n keeps growing, so n > 0 stays True forever. The others move towards making their condition False.")
@mcq_t("control")
def c_break(rng):
    xs = ints(rng, 60, 150); lim = rng.choice([120, 130]); setup = f"seen = 0\nfor hr in {xs!r}:\n    if hr > {lim}:\n        break\n    seen += 1"
    return finish(rng, "c_break", "What is `seen`?", setup, run(setup, "seen"), [repr(len(xs)), repr(sum(1 for x in xs if x <= lim)) if sum(1 for x in xs if x <= lim) != eval(run(setup, "seen")) else repr(len(xs) - 1), "0"],
                  "break stops the loop at the first reading over the limit; later readings are never counted.")
@mcq_t("control")
def c_cont(rng):
    xs = [rng.choice([None, rng.randint(1, 9)]) for _ in range(6)]; setup = f"total = 0\nfor x in {xs!r}:\n    if x is None:\n        continue\n    total += x"
    return finish(rng, "c_cont", "What is `total`?", setup, run(setup, "total"), ["TypeError", "0", repr(len(xs))], "continue skips the None values; every number is added.")
@mcq_t("control")
def c_else(rng):
    want = rng.choice(["O-", "AB+"]); xs = rng.sample(["A+", "O+", "B-", "AB+", "A-", "O-"], 3); setup = f"msg = 'start'\nfor b in {xs!r}:\n    if b == {want!r}:\n        msg = 'found'\n        break\nelse:\n    msg = 'none'"
    return finish(rng, "c_else", "What is `msg`?", setup, run(setup, "msg"), ["'start'", "'found'", "'none'"], "The else runs only if the loop finished without break.")
@mcq_t("accum")
def a_sum(rng):
    xs = ints(rng, 1, 9, 4); k = rng.choice([2, 3]); setup = f"t = 0\nfor x in {xs!r}:\n    t = t + x * {k}"
    return finish(rng, "a_sum", "What is `t`?", setup, run(setup, "t"), [repr(sum(xs)), repr(sum(xs) + k), repr(xs[-1] * k)], "Each item is multiplied, then added to the running total.")
@mcq_t("accum")
def a_reset(rng):
    xs = ints(rng, 10, 99, 4); setup = f"for x in {xs!r}:\n    total = 0\n    total += x"
    return finish(rng, "a_reset", "The total is set up inside the loop by mistake. What is `total`?", setup, repr(xs[-1]), [repr(sum(xs)), "0", repr(xs[0])], "total is reset to 0 every round, so only the last item survives.")
@mcq_t("accum")
def a_best(rng):
    xs = ints(rng, 50, 300); setup = f"sales = {xs!r}\nbest = sales[0]\nfor s in sales:\n    if s < best:\n        best = s"
    return finish(rng, "a_best", "What is `best`?", setup, run(setup, "best"), [repr(max(xs)), repr(xs[0]), repr(xs[-1])], "The comparison is <, so best keeps the smallest value seen.")
@mcq_t("enumzip")
def e_enum(rng):
    xs = rng.sample(PEOPLE, 4); k = rng.randrange(4); st = rng.choice([0, 1]); setup = f"pos = None\nfor i, name in enumerate({xs!r}, start={st}):\n    if name == {xs[k]!r}:\n        pos = i"
    return finish(rng, "e_enum", "What is `pos`?", setup, run(setup, "pos"), [repr(k + 1 - st), repr(k + 2), "None"], f"enumerate counts from start={st}.")
@mcq_t("enumzip")
def e_zip(rng):
    a = rng.sample(PEOPLE, rng.randint(3, 5)); b = [rng.randint(20, 80) for _ in range(rng.randint(2, 5))]; setup = f"pairs = list(zip({a!r}, {b!r}))"
    return finish(rng, "e_zip", "What is `len(pairs)`?", setup, run(setup, "len(pairs)"), [repr(max(len(a), len(b))), repr(len(a) + len(b)), "ValueError"], "zip stops at the shorter list.")
@mcq_t("enumzip")
def e_nest(rng):
    a, b = rng.randint(2, 5), rng.randint(2, 5); setup = f"n = 0\nfor i in range({a}):\n    for j in range({b}):\n        n += 1"
    return finish(rng, "e_nest", "What is `n`?", setup, repr(a * b), [repr(a + b), repr(a), repr(b * b) if b * b != a * b else repr(a * b + 1)], "The inner loop runs fully for every round of the outer loop.")

# ---------------- coding tasks ----------------
@code_t("forloop")
def k_flag(rng):
    xs = ints(rng, 55, 150); exp = [f"{x} high" if x > 120 else f"{x} ok" for x in xs]
    return task("k_flag", "Flag readings", "`hr` holds heart rates. Use a `for` loop to build `notes`: `'<rate> high'` for readings above 120 and `'<rate> ok'` otherwise, such as `'130 high'`.",
                f"hr = {xs!r}", "notes = []\n", [["notes", exp, f"`notes` should be {exp}."]], "for x in hr: then if/else and notes.append(f'{x} ...')",
                "notes = []\nfor x in hr:\n    if x > 120:\n        notes.append(f'{x} high')\n    else:\n        notes.append(f'{x} ok')")
@code_t("forloop")
def k_stockloop(rng):
    d = {m: rng.randint(0, 20) for m in rng.sample(["insulin", "warfarin", "aspirin", "ibuprofen", "omeprazole"], 4)}; d[rng.choice(list(d))] = rng.randint(0, 4); exp = [m for m, n in d.items() if n < 5]
    return task("k_stockloop", "Reorder list", "Loop over `stock` and put every medicine with fewer than 5 boxes in `reorder`, in order.",
                f"stock = {d!r}", "reorder = []\n", [["reorder", exp, f"`reorder` should be {exp}."]], "for med, n in stock.items():", "reorder = []\nfor med, n in stock.items():\n    if n < 5:\n        reorder.append(med)")
@code_t("range")
def k_times(rng):
    start, gap, n = rng.choice([6, 7, 8]), rng.choice([4, 6, 8]), rng.randint(3, 4); exp = [start + gap * i for i in range(n) if start + gap * i < 24]
    return task("k_times", "Dose times", f"A patient takes a dose every **{gap}** hours starting at hour **{start}**. Use `range` to make `doses`: the hours of the doses today, below 24, from first to last. At most {n} doses.",
                "", "doses = ", [["doses", exp, f"`doses` should be {exp}."]], f"list(range(start, stop, step)), then keep at most {n}.", f"doses = list(range({start}, 24, {gap}))[:{n}]")
@code_t("range")
def k_balance(rng):
    L, p = rng.choice([60000, 100000]), rng.choice([5000, 8000]); m = rng.randint(4, 8); exp = [L - p * i for i in range(1, m + 1)]
    return task("k_balance", "Loan balance", f"A loan of {L} is repaid at {p} per month. Set `left` to a list of what is still owed after each of the first **{m}** months.",
                f"loan = {L}\npay = {p}", "left = []\n", [["left", exp, f"`left` should be {exp}."]], f"for month in range(1, {m + 1}): append loan - pay * month",
                f"left = []\nfor month in range(1, {m + 1}):\n    left.append(loan - pay * month)")
@code_t("while")
def k_double(rng):
    s, r, g = rng.choice([10000, 50000]), rng.choice([5, 8, 10]), rng.choice([2, 3]); b = s; m = 0
    while b < s * g: b *= 1 + r / 100; m += 1
    return task("k_double", "Savings goal", f"Savings start at `start` and grow by **{r}%** a month. Use a `while` loop to set `months` to how many months it takes to reach at least {g} times the start.",
                f"start = {s}", "balance = start\nmonths = 0\n", [["months", m, f"`months` should be {m}."]], f"while balance < start * {g}: grow the balance and add one month.",
                f"balance = start\nmonths = 0\nwhile balance < start * {g}:\n    balance *= {1 + r / 100}\n    months += 1")
@code_t("while")
def k_runout(rng):
    st, use = rng.randint(20, 60), rng.randint(3, 8); d = 0; s = st
    while s > 0: s -= use; d += 1
    return task("k_runout", "When stock runs out", f"A ward has `stock` masks and uses **{use}** a day. Set `days` to the number of days until the stock is used up (0 or less).",
                f"stock = {st}", "days = 0\n", [["days", d, f"`days` should be {d}."]], "while stock > 0: take away the day's use and count a day.", f"days = 0\nwhile stock > 0:\n    stock -= {use}\n    days += 1")
@code_t("control")
def k_alarm(rng):
    xs = ints(rng, 60, 150, 8); lim = 130; f = next((i for i, x in enumerate(xs) if x > lim), None)
    return task("k_alarm", "First alarm", f"Find the first heart rate above {lim}. Set `alarm` to its position (from 0) and stop looking once found. If there is none, `alarm` stays `None`.",
                f"hr = {xs!r}", "alarm = None\n", [["alarm", f, f"`alarm` should be {f}."]] + ([] if f is not None else [["hr", xs, "Do not change hr."]]), "for i, x in enumerate(hr): ... break",
                f"alarm = None\nfor i, x in enumerate(hr):\n    if x > {lim}:\n        alarm = i\n        break") if f is not None else k_alarm(rng)
@code_t("control")
def k_skip(rng):
    xs = [rng.choice([None, round(rng.uniform(36, 39.5), 1)]) for _ in range(7)]
    if all(x is None for x in xs): xs[0] = 37.0
    v = [x for x in xs if x is not None]; tot = 0
    for x in v: tot += x
    exp = round(tot / len(v), 2)
    return task("k_skip", "Average with gaps", "`temps` has some `None` values where the sensor was off. Use a loop with `continue` to skip them, then set `avg` to the average of the real readings, rounded to 2 decimals.",
                f"temps = {xs!r}", "total = 0\ncount = 0\n", [["avg", exp, f"`avg` should be {exp}."]], "if t is None: continue; then add to total and count.",
                "total = 0\ncount = 0\nfor t in temps:\n    if t is None:\n        continue\n    total += t\n    count += 1\navg = round(total / count, 2)")
@code_t("accum")
def k_stats(rng):
    xs = ints(rng, 50, 300); lim = 150
    return task("k_stats", "Week in numbers", f"`sales` holds daily sales. Without `sum`, `max` or `len`, use one loop to set `total`, `best` (the biggest day) and `big_days` (how many days sold more than {lim}).",
                f"sales = {xs!r}", "total = 0\nbest = sales[0]\nbig_days = 0\n", [["total", sum(xs), f"`total` should be {sum(xs)}."], ["best", max(xs), f"`best` should be {max(xs)}."], ["big_days", sum(1 for x in xs if x > lim), f"`big_days` should be {sum(1 for x in xs if x > lim)}."]],
                "Update all three inside the same for loop.", f"total = 0\nbest = sales[0]\nbig_days = 0\nfor s in sales:\n    total += s\n    if s > best:\n        best = s\n    if s > {lim}:\n        big_days += 1")
@code_t("accum")
def k_streak(rng):
    xs = [round(rng.uniform(36.5, 39), 1) for _ in range(9)]; st = lo = 0
    for t in xs: st = st + 1 if t >= 37.5 else 0; lo = max(lo, st)
    return task("k_streak", "Longest fever", "`temps` holds a patient's readings in order. Set `longest` to the longest run of readings in a row at 37.5 or above.",
                f"temps = {xs!r}", "streak = 0\nlongest = 0\n", [["longest", lo, f"`longest` should be {lo}."]],
                "Add one to the streak or reset it to 0; keep the biggest streak.", "streak = 0\nlongest = 0\nfor t in temps:\n    streak = streak + 1 if t >= 37.5 else 0\n    longest = max(longest, streak)") if lo else k_streak(rng)
@code_t("enumzip")
def k_board(rng):
    xs = rng.sample(PEOPLE, rng.randint(3, 5)); exp = [f"{i}. {n}" for i, n in enumerate(xs, start=1)]
    return task("k_board", "Waiting board", "Make `board`: one line per patient like `'1. Ayesha'`, numbered from 1, using `enumerate`.",
                f"queue = {xs!r}", "board = []\n", [["board", exp, f"`board` should be {exp}."]], "for i, name in enumerate(queue, start=1):", "board = []\nfor i, name in enumerate(queue, start=1):\n    board.append(f'{i}. {name}')")
@code_t("enumzip")
def k_zipbill(rng):
    items = rng.sample(["consult", "xray", "blood test", "ECG", "scan"], 3); qty = [rng.randint(1, 3) for _ in items]; price = [rng.choice([800, 1200, 2500]) for _ in items]
    exp = sum(q * p for q, p in zip(qty, price))
    return task("k_zipbill", "Line totals", "`qty` and `price` line up with `items`. Use `zip` to set `bill` to the total of quantity times price for every line.",
                f"items = {items!r}\nqty = {qty!r}\nprice = {price!r}", "bill = 0\n", [["bill", exp, f"`bill` should be {exp}."]], "for q, p in zip(qty, price): bill += q * p",
                "bill = 0\nfor q, p in zip(qty, price):\n    bill += q * p")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
