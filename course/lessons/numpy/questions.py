# NumPy lesson: question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import numpy as np

def arr(rng, lo, hi, n=None): return [rng.randint(lo, hi) for _ in range(n or rng.randint(5, 7))]
def grid(rng, r, c, lo=50, hi=150): return [[rng.randint(lo, hi) for _ in range(c)] for _ in range(r)]
NP = "import numpy as np\n"

# ---------------- multiple choice ----------------
@mcq_t("arrays")
def m_shape(rng):
    r, c = rng.randint(2, 4), rng.randint(2, 5); e = rng.choice([f"np.arange({r * c}).reshape({r}, {c}).shape", f"np.zeros(({r}, {c})).size", f"np.ones({r * c}).ndim"])
    return finish(rng, "m_shape", f"What is `{e}`?", NP, run(NP, e), [repr((c, r)), repr(r * c + 1), repr((r * c,))], "shape is (rows, columns), size is the total count, ndim the number of dimensions.")
@mcq_t("arrays")
def m_dtype(rng):
    e = rng.choice(["np.array([1, 2, 3]).dtype.kind", "np.array([1, 2.5, 3]).dtype.kind", "np.array([1, '2']).dtype.kind"])
    return finish(rng, "m_dtype", f"What is `{e}`? (`'i'` int, `'f'` float, `'U'` text)", NP, run(NP, e), ["'i'", "'f'", "'U'", "'b'"], "Every element shares one type: one decimal makes all floats, one string makes all text.")
@mcq_t("arrays")
def m_range(rng):
    a, b, s = rng.randint(0, 5), rng.randint(15, 30), rng.choice([3, 4, 5]); e = f"np.arange({a}, {b}, {s}).tolist()"
    return finish(rng, "m_range", f"What is `{e}`?", NP, run(NP, e), [repr(list(range(a, b + 1, s))), repr(list(range(a + s, b, s))), repr(list(range(a, b, s + 1)))], "arange works like range: start, stop (not included), step.")
@mcq_t("vector")
def m_mul(rng):
    a, b = arr(rng, 1, 9, 3), arr(rng, 1, 9, 3); op = rng.choice(["*", "+", "-"]); e = f"(np.array({a}) {op} np.array({b})).tolist()"
    return finish(rng, "m_mul", f"What is `{e}`?", NP, run(NP, e), [repr(int(np.dot(a, b))), repr(a + b), repr([x * 2 for x in a])], "Arithmetic between arrays of the same shape works element by element.")
@mcq_t("vector")
def m_scalar(rng):
    a = arr(rng, 100, 2000, 3); t = rng.choice([1.1, 1.17, 0.9]); e = f"np.round(np.array({a}) * {t}, 2).tolist()"
    return finish(rng, "m_scalar", f"Prices get multiplied by {t}. What is `{e}`?", NP, run(NP, e), [repr(a), repr([round(x + t, 2) for x in a]), "TypeError"], "A number is applied to every element.")
@mcq_t("vector")
def m_bcast(rng):
    g = grid(rng, 2, 3, 1, 9); e = "(g - g.mean(axis=0)).shape"; setup = NP + f"g = np.array({g})"
    return finish(rng, "m_bcast", "What is `(g - g.mean(axis=0)).shape` for a 2 × 3 array `g`?", setup, run(setup, e), ["(3,)", "(2,)", "ValueError"], "The column means have shape (3,), which broadcasts across both rows.")
@mcq_t("mask")
def m_filter(rng):
    a = arr(rng, 50, 150); lim = rng.choice([90, 100, 120]); e = rng.choice([f"a[a > {lim}].tolist()", f"int((a > {lim}).sum())", f"a[(a > 70) & (a < {lim})].tolist()"]); setup = NP + f"a = np.array({a})"
    return finish(rng, "m_filter", f"`a` holds heart rates. What is `{e}`?", setup, run(setup, e), [repr([x > lim for x in a]), repr(len(a)), repr([x for x in a if x <= lim])], "A mask keeps the elements where it is True; summing a mask counts the Trues.")
@mcq_t("mask")
def m_index(rng):
    g = grid(rng, 3, 4, 0, 9); r, c = rng.randrange(3), rng.randrange(4); e = rng.choice([f"int(g[{r}, {c}])", f"g[:, {c}].tolist()", f"g[{r}].tolist()"]); setup = NP + f"g = np.array({g})"
    return finish(rng, "m_index", f"What is `{e}`?", setup, run(setup, e), [repr(g[c % 3][r]), repr(g[r]), repr([row[c] for row in g][::-1])], "g[r, c] is row r, column c; g[:, c] is a whole column; g[r] a whole row.")
@mcq_t("mask")
def m_andor(rng):
    return finish(rng, "m_andor", "Which line keeps the readings of `a` between 60 and 100?", "", "a[(a > 60) & (a < 100)]", ["a[a > 60 and a < 100]", "a[60 < a < 100]", "a[(a > 60) and (a < 100)]"],
                  "With arrays use & and |, with each comparison in brackets; and, or and chained comparisons do not work element by element.")
@mcq_t("agg")
def m_axis(rng):
    g = grid(rng, 2, 3, 50, 200); ax = rng.choice([0, 1]); e = rng.choice([f"g.sum(axis={ax}).tolist()", f"g.argmax(axis={ax}).tolist()"]); setup = NP + f"g = np.array({g})"
    alt = 1 - ax
    return finish(rng, "m_axis", f"`g` holds sales: rows are shops, columns are days. What is `{e}`?", setup, run(setup, e), [run(setup, e.replace(f"axis={ax}", f"axis={alt}")), repr(int(np.sum(g))), "[0, 0]"],
                  "axis=0 gives one result per column; axis=1 gives one result per row.")
@mcq_t("agg")
def m_mean(rng):
    a = arr(rng, 1, 20, 4); e = rng.choice(["float(a.mean())", "int(a.argmax())", "float((a > 10).mean())"]); setup = NP + f"a = np.array({a})"
    return finish(rng, "m_mean", f"What is `{e}`?", setup, run(setup, e), [repr(max(a)), repr(sum(a)), repr(len(a))], "mean averages; argmax gives a position; the mean of a mask is the share of Trues.")
@mcq_t("agg")
def m_seed(rng):
    return finish(rng, "m_seed", "Why give `np.random.default_rng(42)` a seed?", "", "So the same numbers come out every run", ["To make the numbers more random", "It sets the largest number", "It is required for normal()"],
                  "A seed fixes the sequence, so results can be repeated and checked.")

# ---------------- coding tasks ----------------
@code_t("arrays")
def k_make(rng):
    a = arr(rng, 55, 150, 6)
    return task("k_make", "Make an array", "Turn `hr` into a NumPy array `a`. Set `n` to how many readings there are using its `size`, and `grid` to `a` reshaped into 2 rows of 3.",
                NP + f"hr = {a!r}", "import numpy as np\n", [["a.tolist()", a, "a should hold the readings."], ["int(n)", 6, "n should be 6."], ["grid.shape", (2, 3), "grid should be 2 × 3."], ["grid.tolist()", [a[:3], a[3:]], "grid should keep the order."]],
                "np.array(hr), a.size, a.reshape(2, 3)", "import numpy as np\na = np.array(hr)\nn = a.size\ngrid = a.reshape(2, 3)")
@code_t("arrays")
def k_space(rng):
    a, b, k = rng.choice([0, 10]), rng.choice([100, 50]), rng.choice([5, 6, 11])
    return task("k_space", "Evenly spaced values", f"Set `doses` to {k} evenly spaced values from {a} to {b} (both included), using `np.linspace`.",
                NP, "import numpy as np\ndoses = ", [["np.round(doses, 6).tolist()", [round(x, 6) for x in np.linspace(a, b, k).tolist()], f"doses should be {k} values from {a} to {b}."]],
                f"np.linspace({a}, {b}, {k})", f"import numpy as np\ndoses = np.linspace({a}, {b}, {k})")
@code_t("vector")
def k_bill(rng):
    p, q = [rng.choice([450, 1200, 980, 2450]) for _ in range(4)], [rng.randint(1, 4) for _ in range(4)]
    return task("k_bill", "Totals without a loop", "`price` and `qty` are arrays. Set `lines` to price times quantity for each item and `total` to their sum, with no loop.",
                NP + f"price = np.array({p})\nqty = np.array({q})", "", [["lines.tolist()", [a * b for a, b in zip(p, q)], "lines is wrong."], ["int(total)", sum(a * b for a, b in zip(p, q)), "total is wrong."]],
                "lines = price * qty; total = lines.sum()", "lines = price * qty\ntotal = lines.sum()")
@code_t("vector")
def k_bmi(rng):
    w = [rng.randint(45, 110) for _ in range(4)]; h = [round(rng.uniform(1.5, 1.9), 2) for _ in range(4)]
    return task("k_bmi", "BMI for everyone", "Set `bmi` to every patient's weight divided by height squared, rounded to 1 decimal, in one line.",
                NP + f"w = np.array({w})\nh = np.array({h})", "bmi = ", [["bmi.tolist()", np.round(np.array(w) / np.array(h) ** 2, 1).tolist(), "bmi is wrong."]],
                "np.round(w / h ** 2, 1)", "bmi = np.round(w / h ** 2, 1)")
@code_t("mask")
def k_high(rng):
    a = arr(rng, 50, 150, 8); lim = 100
    if not any(x > lim for x in a): a[0] = 130
    return task("k_high", "Filter with a mask", f"Set `high` to the readings above {lim}, `count` to how many there are, and `labels` to `'alert'` for readings above {lim} and `'ok'` otherwise (use `np.where`).",
                NP + f"hr = np.array({a})", "", [["high.tolist()", [x for x in a if x > lim], "high is wrong."], ["int(count)", sum(x > lim for x in a), "count is wrong."], ["labels.tolist()", ["alert" if x > lim else "ok" for x in a], "labels is wrong."]],
                "hr[hr > 100], (hr > 100).sum(), np.where(hr > 100, 'alert', 'ok')", "high = hr[hr > 100]\ncount = (hr > 100).sum()\nlabels = np.where(hr > 100, 'alert', 'ok')")
@code_t("mask")
def k_column(rng):
    g = [[rng.randint(55, 150), round(rng.uniform(36, 40), 1)] for _ in range(5)]
    return task("k_column", "Columns and conditions", "`v` has one row per patient with columns heart rate and temperature. Set `temps` to the temperature column, and `fever_hr` to the heart rates of patients with a temperature of 38 or more.",
                NP + f"v = np.array({g})", "", [["temps.tolist()", [r[1] for r in g], "temps is wrong."], ["fever_hr.tolist()", [float(r[0]) for r in g if r[1] >= 38], "fever_hr is wrong."]],
                "v[:, 1], and v[v[:, 1] >= 38, 0]", "temps = v[:, 1]\nfever_hr = v[v[:, 1] >= 38, 0]")
@code_t("agg")
def k_shops(rng):
    g = grid(rng, 3, 4, 50, 300)
    return task("k_shops", "Sales by shop and day", "`sales` has one row per shop and one column per day. Set `per_day` to the total for each day, `per_shop` to the total for each shop, and `best_shop` to the row number of the shop with the most sales.",
                NP + f"sales = np.array({g})", "", [["per_day.tolist()", np.array(g).sum(axis=0).tolist(), "per_day is wrong."], ["per_shop.tolist()", np.array(g).sum(axis=1).tolist(), "per_shop is wrong."], ["int(best_shop)", int(np.array(g).sum(axis=1).argmax()), "best_shop is wrong."]],
                "axis=0 for days, axis=1 for shops, then argmax.", "per_day = sales.sum(axis=0)\nper_shop = sales.sum(axis=1)\nbest_shop = per_shop.argmax()")
@code_t("agg")
def k_sim(rng):
    s = rng.randint(1, 99); x = np.random.default_rng(s).normal(120, 15, 500)
    return task("k_sim", "Simulate and summarise", f"Make a generator with seed {s}, draw 500 blood pressures from a normal distribution with mean 120 and spread 15, and set `share_high` to the share above 140, rounded to 3 decimals.",
                NP, "import numpy as np\n", [["share_high", round(float((x > 140).mean()), 3), f"share_high should be {round(float((x > 140).mean()), 3)}."]],
                f"rng = np.random.default_rng({s}); bp = rng.normal(120, 15, 500); round((bp > 140).mean(), 3)", f"import numpy as np\nrng = np.random.default_rng({s})\nbp = rng.normal(120, 15, 500)\nshare_high = round(float((bp > 140).mean()), 3)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
