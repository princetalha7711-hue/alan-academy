# NumPy lesson 3 (vectorised maths and broadcasting): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import numpy as np

NP = "import numpy as np\n"
def arr(rng, lo, hi, n=None): return [rng.randint(lo, hi) for _ in range(n or rng.randint(4, 6))]
def grid(rng, r, c, lo=1, hi=9): return [[rng.randint(lo, hi) for _ in range(c)] for _ in range(r)]

# ---------------- multiple choice ----------------
@mcq_t("ops")
def m_elem(rng):
    a, b = arr(rng, 1, 9, 3), arr(rng, 1, 9, 3); op = rng.choice(["*", "+", "-", "//", "%"]); e = f"(np.array({a}) {op} np.array({b})).tolist()"
    return finish(rng, "m_elem", f"What is `{e}`?", NP, run(NP, e), [repr(int(np.dot(a, b))), repr(a + b), repr([x * 2 for x in a]), repr([x + y for x, y in zip(a, b)])], "Operators between arrays of the same shape pair up matching positions.")
@mcq_t("ops")
def m_scalar(rng):
    a = arr(rng, 100, 2000, 3); t = rng.choice([1.1, 1.17, 0.9]); e = f"np.round(np.array({a}) * {t}, 2).tolist()"
    return finish(rng, "m_scalar", f"Prices are multiplied by {t}. What is `{e}`?", NP, run(NP, e), [repr(a), repr([round(x + t, 2) for x in a]), "TypeError"], "A single number is applied to every element.")
@mcq_t("ops")
def m_mismatch(rng):
    n, m = rng.randint(3, 5), rng.randint(2, 6)
    while m == n or m == 1: m = rng.randint(2, 6)
    e = f"np.ones({n}) + np.ones({m})"
    return finish(rng, "m_mismatch", f"What does `{e}` give?", NP, "ValueError", [f"an array of {max(n, m)} values", f"an array of {n + m} values", f"an array of {min(n, m)} values"], f"Shapes ({n},) and ({m},) cannot be broadcast together.")
@mcq_t("ops")
def m_allany(rng):
    a, b = arr(rng, 120, 160, 4), arr(rng, 120, 160, 4); f = rng.choice(["all", "any", "sum"]); setup = NP + f"before = np.array({a})\nafter = np.array({b})"; e = f"(after < before).{f}()"
    e2 = f"bool({e})" if f != "sum" else f"int({e})"
    return finish(rng, "m_allany", f"`before = np.array({a})`, `after = np.array({b})`. What is `{e}`?", setup, run(setup, e2), ["True", "False", "0", "4", "2"], "all: every one True; any: at least one; sum: how many.")
@mcq_t("funcs")
def m_func(rng):
    xs = [round(rng.uniform(-9, 9), 1) for _ in range(3)]; f = rng.choice(["np.abs", "np.floor", "np.ceil", "np.round"]); e = f"{f}(np.array({xs})).tolist()"
    return finish(rng, "m_func", f"What is `{e}`?", NP, run(NP, e), [repr([abs(x) for x in xs]), repr([float(np.floor(x)) for x in xs]), repr([float(np.ceil(x)) for x in xs]), repr([float(round(x)) for x in xs]), repr(xs)], "abs drops the sign; floor rounds down; ceil rounds up; round goes to the nearest (halves to even).")
@mcq_t("funcs")
def m_clip(rng):
    a = arr(rng, -50, 300, 5); lo, hi = 0, rng.choice([100, 200]); e = f"np.clip(np.array({a}), {lo}, {hi}).tolist()"
    return finish(rng, "m_clip", f"What is `{e}`?", NP, run(NP, e), [repr([x for x in a if lo <= x <= hi]), repr([max(x, hi) for x in a]), repr([min(x, lo) for x in a])], "clip raises values below lo to lo and lowers values above hi to hi; nothing is removed.")
@mcq_t("funcs")
def m_maxs(rng):
    a, b = arr(rng, 1, 9, 4), arr(rng, 1, 9, 4); e = rng.choice([f"np.maximum(np.array({a}), np.array({b})).tolist()", f"int(np.max(np.array({a})))", f"np.maximum(np.array({a}) - 5, 0).tolist()"])
    return finish(rng, "m_maxs", f"What is `{e}`?", NP, run(NP, e), [repr(max(a)), repr([max(x, y) for x, y in zip(a, b)]), repr([x - 5 for x in a]), repr(max(a + b))], "np.max summarises one array; np.maximum compares two arrays position by position.")
@mcq_t("funcs")
def m_special(rng):
    e = rng.choice(["np.array([1.0]) / 0", "np.array([0.0]) / 0", "np.log(np.array([0.0]))", "np.sqrt(np.array([-1.0]))", "np.array([-2.0]) / 0"]); setup = NP + "np.seterr(all='ignore')"
    return finish(rng, "m_special", f"What is `({e}).tolist()`?", setup, run(setup, f"({e}).tolist()"), ["[inf]", "[nan]", "[-inf]", "ZeroDivisionError", "[0.0]"], "Positive / 0 is inf, negative / 0 is -inf, 0/0 and sqrt(-1) are nan, log(0) is -inf.")
@mcq_t("funcs")
def m_round_even(rng):
    x = rng.choice([0.5, 1.5, 2.5, 3.5, 4.5]); e = f"float(np.round({x}))"
    return finish(rng, "m_round_even", f"What is `{e}`?", NP, run(NP, e), [repr(float(int(x) + 1)), repr(float(int(x))), repr(x)], "Exact halves go to the nearest even number (banker's rounding).")
@mcq_t("bcast")
def m_shape(rng):
    pairs = [((3, 4), (4,)), ((3, 4), (3,)), ((3, 4), (3, 1)), ((3, 1), (1, 4)), ((2, 3, 4), (3, 4)), ((5,), (5, 1)), ((4, 2), (2, 4)), ((6,), ())]
    a, b = rng.choice(pairs); e = f"(np.zeros({a}) + np.zeros({b})).shape"
    return finish(rng, "m_shape", f"What is `{e}`?", NP, run(NP, e), ["ValueError", repr(a), repr(b), repr(tuple(max(x, y) for x, y in zip(a[::-1], b[::-1]))[::-1] if len(a) == len(b) else a + b)], "Line the shapes up from the right; sizes must be equal or 1; size 1 stretches.")
@mcq_t("bcast")
def m_rowmean(rng):
    r, c = rng.randint(3, 6), rng.randint(3, 6)
    while r == c: c = rng.randint(3, 6)
    e = rng.choice(["(t - t.mean(axis=1)).shape", "(t - t.mean(axis=1, keepdims=True)).shape", "(t - t.mean(axis=0)).shape", "(t - t.mean(axis=1).reshape(-1, 1)).shape"]); setup = NP + f"t = np.ones(({r}, {c}))"
    return finish(rng, "m_rowmean", f"`t = np.ones(({r}, {c}))`. What is `{e}`?", setup, run(setup, e), ["ValueError", repr((r, c)), repr((r,)), repr((c, r))], "Row means have shape (rows,) and line up with the columns unless you keep them as a column.")
@mcq_t("bcast")
def m_outer(rng):
    a, b = arr(rng, 1, 5, 2), arr(rng, 1, 5, 3); e = f"(np.array({a})[:, None] * np.array({b})).tolist()"
    return finish(rng, "m_outer", f"What is `{e}`?", NP, run(NP, e), [repr([x * y for x, y in zip(a, b)]), "ValueError", repr([[x * y for x in a] for y in b])], "A (2, 1) column times a (3,) row gives a (2, 3) table of every product.")
@mcq_t("patterns")
def m_axis_shape(rng):
    n, k = rng.choice([100, 50, 20]), rng.randint(3, 8); e = rng.choice(["X.mean(axis=0).shape", "X.std(axis=1).shape", "((X - X.mean(axis=0)) / X.std(axis=0)).shape", "(X @ np.ones(%d)).shape" % k])
    setup = NP + f"X = np.random.default_rng(0).normal(size=({n}, {k}))"
    return finish(rng, "m_axis_shape", f"`X` has shape ({n}, {k}). What is `{e}`?", setup, run(setup, e), [repr((n,)), repr((k,)), repr((n, k)), repr((k, n))], "axis=0 gives one value per column, axis=1 one value per row; broadcasting keeps X's shape.")
@mcq_t("patterns")
def m_zscore(rng):
    return finish(rng, "m_zscore", "After `z = (X - X.mean(axis=0)) / X.std(axis=0)`, what is true of every column of `z`?", "", "Mean 0 and standard deviation 1", ["Values between 0 and 1 only", "Mean 1 and standard deviation 0", "It is sorted from low to high"], "Subtracting the mean centres each column on 0; dividing by its standard deviation gives spread 1.")
@mcq_t("patterns")
def m_cumsum(rng):
    a = arr(rng, 1, 20, 5); f = rng.choice(["np.cumsum", "np.diff"]); e = f"{f}(np.array({a})).tolist()"
    return finish(rng, "m_cumsum", f"What is `{e}`?", NP, run(NP, e), [repr([sum(a[:i + 1]) for i in range(5)]), repr([a[i + 1] - a[i] for i in range(4)]), repr(sum(a)), repr(a[::-1])], "cumsum gives running totals; diff gives each value minus the one before (one shorter).")

# ---------------- coding tasks ----------------
@code_t("ops")
def k_bill(rng):
    p, q = [rng.choice([450, 1200, 980, 2450]) for _ in range(4)], [rng.randint(1, 4) for _ in range(4)]
    return task("k_bill", "Totals without a loop", "`price` and `qty` are arrays. Set `lines` to price times quantity for each item and `total` to their sum, with no loop.",
                NP + f"price = np.array({p})\nqty = np.array({q})", "", [["lines.tolist()", [a * b for a, b in zip(p, q)], "lines is wrong."], ["int(total)", sum(a * b for a, b in zip(p, q)), "total is wrong."]],
                "lines = price * qty; total = lines.sum()", "lines = price * qty\ntotal = lines.sum()")
@code_t("ops")
def k_bmi(rng):
    w = [rng.randint(45, 110) for _ in range(4)]; h = [round(rng.uniform(1.5, 1.9), 2) for _ in range(4)]
    return task("k_bmi", "BMI for everyone", "Set `bmi` to every patient's weight divided by height squared, rounded to 1 decimal, in one line.",
                NP + f"w = np.array({w})\nh = np.array({h})", "bmi = ", [["bmi.tolist()", np.round(np.array(w) / np.array(h) ** 2, 1).tolist(), "bmi is wrong."]],
                "np.round(w / h ** 2, 1)", "bmi = np.round(w / h ** 2, 1)")
@code_t("ops")
def k_improve(rng):
    a, b = arr(rng, 120, 170, 5), arr(rng, 115, 165, 5)
    return task("k_improve", "Who improved?", "`before` and `after` are blood pressures. Set `drop` to before minus after, `n_better` to how many patients dropped, and `everyone` to whether all of them dropped (a Python bool).",
                NP + f"before = np.array({a})\nafter = np.array({b})", "", [["drop.tolist()", [x - y for x, y in zip(a, b)], "drop is wrong."], ["int(n_better)", sum(x > y for x, y in zip(a, b)), "n_better is wrong."], ["everyone", all(x > y for x, y in zip(a, b)), "everyone is wrong."]],
                "drop = before - after; (drop > 0).sum(); bool((drop > 0).all())", "drop = before - after\nn_better = (drop > 0).sum()\neveryone = bool((drop > 0).all())")
@code_t("funcs")
def k_clip(rng):
    a = arr(rng, -30, 250, 6)
    return task("k_clip", "Clean a sensor", "Set `fixed` to the readings with values below 0 raised to 0 and values above 200 lowered to 200, in one call, and `relu` to `np.maximum(r - 100, 0)`.",
                NP + f"r = np.array({a})", "", [["fixed.tolist()", [min(max(x, 0), 200) for x in a], "fixed is wrong."], ["relu.tolist()", [max(x - 100, 0) for x in a], "relu is wrong."]],
                "np.clip(r, 0, 200)", "fixed = np.clip(r, 0, 200)\nrelu = np.maximum(r - 100, 0)")
@code_t("funcs")
def k_rate(rng):
    cases = arr(rng, 0, 40, 5); cases[rng.randint(0, 4)] = 0; deaths = [rng.randint(0, c) if c else 0 for c in cases]
    exp = [round(d / c, 4) if c else 0.0 for d, c in zip(deaths, cases)]
    return task("k_rate", "Rates with zero cases", "Set `rate` to deaths divided by cases, with 0 wherever cases is 0 and no warning. Use `np.divide(..., out=np.zeros(len(cases)), where=cases > 0)`, then round to 4 decimals.",
                NP + f"cases = np.array({cases})\ndeaths = np.array({deaths})", "", [["rate.tolist()", exp, "rate is wrong."]],
                "np.round(np.divide(deaths, cases, out=np.zeros(len(cases)), where=cases > 0), 4)", "rate = np.round(np.divide(deaths, cases, out=np.zeros(len(cases)), where=cases > 0), 4)")
@code_t("funcs")
def k_log(rng):
    a = [rng.choice([1, 10, 100, 1000, 10000]) for _ in range(5)]
    return task("k_log", "Orders of magnitude", "Set `mag` to the base-10 log of every count, as ints (round first), and `growth` to `np.exp(1)` rounded to 3 decimals as a float.",
                NP + f"counts = np.array({a})", "", [["mag.tolist()", [int(round(np.log10(x))) for x in a], "mag is wrong."], ["growth", 2.718, "growth should be 2.718."]],
                "np.round(np.log10(counts)).astype(int)", "mag = np.round(np.log10(counts)).astype(int)\ngrowth = round(float(np.exp(1)), 3)")
@code_t("bcast")
def k_units(rng):
    g = [[rng.randint(50, 100), rng.randint(150, 190)] for _ in range(4)]
    return task("k_units", "Convert each column", "`v` has columns kg and cm. Set `imp` to `v` with column 0 times 2.2046 and column 1 times 0.3937 in one multiplication by a factor array, rounded to 1 decimal.",
                NP + f"v = np.array({g})", "", [["imp.tolist()", np.round(np.array(g) * np.array([2.2046, 0.3937]), 1).tolist(), "imp is wrong."]],
                "np.round(v * np.array([2.2046, 0.3937]), 1)", "imp = np.round(v * np.array([2.2046, 0.3937]), 1)")
@code_t("bcast")
def k_centre(rng):
    g = grid(rng, 3, 4, 50, 150); t = np.array(g)
    return task("k_centre", "Each row against its own average", "Set `rel` to every reading minus its own row's mean, rounded to 2 decimals. Keep the row means as a column so broadcasting pairs them with rows.",
                NP + f"t = np.array({g})", "", [["rel.tolist()", np.round(t - t.mean(axis=1, keepdims=True), 2).tolist(), "rel is wrong: did the row means broadcast along the rows?"]],
                "np.round(t - t.mean(axis=1, keepdims=True), 2)", "rel = np.round(t - t.mean(axis=1, keepdims=True), 2)")
@code_t("bcast")
def k_table(rng):
    p, d = arr(rng, 100, 999, 3), rng.sample([0.0, 0.1, 0.2, 0.25, 0.3], 3)
    return task("k_table", "A price table", "Set `table` to a table with one row per price and one column per discount, holding price × (1 − discount), rounded to 2 decimals. Use broadcasting: a column of prices against a row of discounts.",
                NP + f"prices = np.array({p})\ndisc = np.array({d})", "", [["table.shape", (3, 3), "table should have one row per price and one column per discount."], ["table.tolist()", np.round(np.array(p)[:, None] * (1 - np.array(d)), 2).tolist(), "table values are wrong."]],
                "np.round(prices[:, None] * (1 - disc), 2)", "table = np.round(prices[:, None] * (1 - disc), 2)")
@code_t("patterns")
def k_z(rng):
    g = [[rng.randint(55, 140), round(rng.uniform(36, 40), 1)] for _ in range(5)]; X = np.array(g)
    return task("k_z", "Standardise features", "Set `z` to every column of `X` minus its mean, divided by its standard deviation, rounded to 3 decimals.",
                NP + f"X = np.array({g})", "z = ", [["z.tolist()", np.round((X - X.mean(axis=0)) / X.std(axis=0), 3).tolist(), "z is wrong."]],
                "np.round((X - X.mean(axis=0)) / X.std(axis=0), 3)", "z = np.round((X - X.mean(axis=0)) / X.std(axis=0), 3)")
@code_t("patterns")
def k_score(rng):
    g = [[rng.randint(0, 1) for _ in range(3)] for _ in range(5)]; w = [rng.choice([1.0, 1.5, 2.0, 2.5]) for _ in range(3)]
    return task("k_score", "Risk scores", "Each row of `f` says whether a patient has three risk factors (1 or 0). Set `score` to each patient's weighted sum, using `w`, and `top` to the row number of the highest score (the first if tied).",
                NP + f"f = np.array({g})\nw = np.array({w})", "", [["score.tolist()", (np.array(g) * np.array(w)).sum(axis=1).tolist(), "score is wrong."], ["int(top)", int((np.array(g) * np.array(w)).sum(axis=1).argmax()), "top is wrong."]],
                "(f * w).sum(axis=1), then argmax()", "score = (f * w).sum(axis=1)\ntop = score.argmax()")
@code_t("patterns")
def k_change(rng):
    p = arr(rng, 90, 130, 5)
    return task("k_change", "Daily change", "`price` holds closing prices. Set `change` to each day's change from the day before and `pct` to that change as a percentage of the previous day's price, rounded to 2 decimals.",
                NP + f"price = np.array({p})", "", [["change.tolist()", [p[i + 1] - p[i] for i in range(4)], "change is wrong."], ["pct.tolist()", np.round(np.diff(p) / np.array(p[:-1]) * 100, 2).tolist(), "pct is wrong."]],
                "np.diff(price), then divide by price[:-1]", "change = np.diff(price)\npct = np.round(change / price[:-1] * 100, 2)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
