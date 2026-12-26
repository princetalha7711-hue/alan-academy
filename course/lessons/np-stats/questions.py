# NumPy lesson 5 (summaries, axes, sorting, missing values): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import numpy as np

NP = "import numpy as np\n"
def arr(rng, lo, hi, n=None): return [rng.randint(lo, hi) for _ in range(n or rng.randint(5, 7))]
def grid(rng, r, c, lo=50, hi=150): return [[rng.randint(lo, hi) for _ in range(c)] for _ in range(r)]

# ---------------- multiple choice ----------------
@mcq_t("agg")
def m_basic(rng):
    a = arr(rng, 1, 30, 5); f = rng.choice(["a.sum()", "a.max()", "a.argmax()", "a.argmin()", "np.ptp(a)", "np.median(a)"]); setup = NP + f"a = np.array({a})"; e = f"float({f})" if "median" in f else f"int({f})"
    return finish(rng, "m_basic", f"`a = np.array({a})`. What is `{e}`?", setup, run(setup, e), [repr(max(a)), repr(a.index(max(a))), repr(sum(a) // 5), repr(min(a)), repr(float(sorted(a)[2]))], "argmax/argmin give positions; ptp is max − min; the median is the middle of the sorted values.")
@mcq_t("agg")
def m_robust(rng):
    a = sorted(arr(rng, 20, 40, 4)) + [rng.randint(300, 900)]; setup = NP + f"a = np.array({a})"
    return finish(rng, "m_robust", f"`a = np.array({a})`. Which is closer to a typical value, and what is it?", setup, f"the median, {float(np.median(a))}", [f"the mean, {round(float(np.mean(a)), 1)}", f"the max, {max(a)}", f"the std, {round(float(np.std(a)), 1)}"], "One outlier drags the mean; the median stays in the middle.")
@mcq_t("agg")
def m_ddof(rng):
    a = arr(rng, 1, 20, 4); d = rng.choice([0, 1]); setup = NP + f"a = np.array({a})"; e = f"round(float(a.std(ddof={d})), 3)"
    return finish(rng, "m_ddof", f"`a = np.array({a})`. What is `{e}`?", setup, run(setup, e), [repr(round(float(np.std(a, ddof=1 - d)), 3)), repr(round(float(np.var(a, ddof=d)), 3)), repr(round(float(np.mean(a)), 3))], "std is the square root of the average squared difference from the mean; ddof=1 divides by n − 1.")
@mcq_t("axis")
def m_axis(rng):
    g = grid(rng, 2, 3, 1, 9); f = rng.choice(["sum", "max", "argmax", "mean"]); ax = rng.choice([0, 1]); setup = NP + f"t = np.array({g})"; e = f"t.{f}(axis={ax}).tolist()"
    return finish(rng, "m_axis", f"`t = np.array({g})`. What is `{e}`?", setup, run(setup, e), [run(setup, f"t.{f}(axis={1 - ax}).tolist()"), repr(sum(map(sum, g))), run(setup, f"t.sum(axis={ax}).tolist()" if f != "sum" else f"t.max(axis={ax}).tolist()")], "axis=0 gives one result per column; axis=1 one per row.")
@mcq_t("axis")
def m_ashape(rng):
    shp = rng.choice([(4, 3, 7), (10, 5), (2, 6, 8), (32, 28, 28)]); ax = rng.choice([0, 1, -1, (0, 1)] if len(shp) == 3 else [0, 1]); kd = rng.choice([False, True]) if not isinstance(ax, tuple) else False
    setup = NP + f"x = np.zeros({shp})"; e = f"x.sum(axis={ax}{', keepdims=True' if kd else ''}).shape"
    return finish(rng, "m_ashape", f"`x` has shape {shp}. What is `{e}`?", setup, run(setup, e), [repr(shp), repr(shp[1:]), repr(shp[:-1]), repr(shp[:1])], "The named axis disappears; with keepdims=True it stays with size 1.")
@mcq_t("axis")
def m_share(rng):
    return finish(rng, "m_share", "`t` has shape (shops, days). Which expression gives each value as a share of its shop's own total?", "", "t / t.sum(axis=1, keepdims=True)", ["t / t.sum()", "t / t.sum(axis=0)", "t.sum(axis=1) / t"], "Row totals kept as a column broadcast across each row.")
@mcq_t("sort")
def m_argsort(rng):
    a = rng.sample(range(10, 99), 5); f = rng.choice(["np.argsort(a)", "np.sort(a)", "np.argsort(a)[::-1][:2]", "a[np.argsort(a)][-1:]"]); setup = NP + f"a = np.array({a})"; e = f"{f}.tolist()"
    return finish(rng, "m_argsort", f"`a = np.array({a})`. What is `{e}`?", setup, run(setup, e), [repr(sorted(a)), repr(sorted(range(5), key=lambda i: a[i])), repr(sorted(a)[::-1][:2]), repr([max(a)])], "argsort gives the positions that would sort the array; indexing with them gives the sorted values.")
@mcq_t("sort")
def m_sortnone(rng):
    return finish(rng, "m_sortnone", "`b = a.sort()` for a NumPy array `a`. What is `b`?", "", "None", ["a sorted copy of a", "the positions in sorted order", "a reversed copy of a"], "a.sort() sorts a in place and returns None; np.sort(a) returns a sorted copy.")
@mcq_t("sort")
def m_unique(rng):
    a = [rng.choice([1, 2, 3, 4]) for _ in range(7)]; f = rng.choice(["vals", "counts"]); setup = NP + f"vals, counts = np.unique(np.array({a}), return_counts=True)"; e = f"{f}.tolist()"
    v = sorted(set(a)); c = [a.count(x) for x in v]
    return finish(rng, "m_unique", f"`vals, counts = np.unique(np.array({a}), return_counts=True)`. What is `{e}`?", setup, run(setup, e), [repr(v), repr(c), repr(list(dict.fromkeys(a))), repr(len(a))], "unique returns the distinct values sorted, and how many times each appears.")
@mcq_t("sort")
def m_rowsort(rng):
    return finish(rng, "m_rowsort", "`t` has columns id and score. What goes wrong with `np.sort(t, axis=0)`?", "", "Columns sort separately, splitting rows", ["Nothing: it sorts the whole rows by id", "It raises an error for any 2-D array", "It sorts only the first row and stops"], "Sorting each column separately breaks rows apart; use t[np.argsort(t[:, 1])].")
@mcq_t("missing")
def m_nan(rng):
    a = [float(x) for x in arr(rng, 50, 100, 4)]; a[rng.randint(0, 3)] = float("nan"); f = rng.choice(["np.mean(a)", "np.nanmean(a)", "np.isnan(a).sum()", "np.nanmax(a)", "np.nansum(a)"])
    setup = NP + f"a = np.array({a})".replace("nan", "np.nan"); e = f"round(float({f}), 2)"
    return finish(rng, "m_nan", f"`a = np.array({a})`. What is `{e}`?".replace("nan,", "np.nan,").replace("nan]", "np.nan]"), setup, run(setup, e), ["nan", repr(round(sum(x for x in a if x == x) / 4, 2)), "1.0", "0.0"], "nan spreads through normal summaries; the nan- versions skip it; isnan(...).sum() counts the gaps.")
@mcq_t("missing")
def m_nancount(rng):
    return finish(rng, "m_nancount", "Which line counts the missing values in each column of `t`?", "", "np.isnan(t).sum(axis=0)", ["(t == np.nan).sum(axis=0)", "np.nansum(t, axis=0)", "t.isnan().count(axis=0)"], "isnan marks gaps as True; sum down axis 0 counts them. == np.nan is always False.")
@mcq_t("dist")
def m_pct(rng):
    a = list(range(1, rng.choice([11, 21, 101]))); p = rng.choice([50, 25, 90]); f = rng.choice(["percentile", "quantile"]); q = p if f == "percentile" else p / 100; setup = NP + f"a = np.arange(1, {len(a) + 1})"; e = f"float(np.{f}(a, {q}))"
    return finish(rng, "m_pct", f"`a = np.arange(1, {len(a) + 1})`. What is `{e}`?", setup, run(setup, e), [repr(float(p)), repr(float(len(a) * p / 100)), "ValueError", repr(float(np.median(a)))], "percentile takes 0–100, quantile takes 0–1; the value is interpolated between data points.")
@mcq_t("dist")
def m_corr(rng):
    r = rng.choice([0.97, -0.95, 0.02]); meaning = {0.97: "They rise together, almost in a straight line", -0.95: "One falls as the other rises, almost in a straight line", 0.02: "No straight-line relation between them"}
    return finish(rng, "m_corr", f"The correlation between two variables is {r}. What does it say?", "", meaning[r], [v for k, v in meaning.items() if k != r] + ["One causes the other to change"], "Correlation runs from −1 to +1 and measures straight-line association, not cause.")
@mcq_t("dist")
def m_hist(rng):
    a = arr(rng, 0, 99, 8); setup = NP + f"counts, edges = np.histogram(np.array({a}), bins=[0, 25, 50, 75, 100])"; e = "counts.tolist()"
    return finish(rng, "m_hist", f"What is `counts.tolist()` after `counts, edges = np.histogram(np.array({a}), bins=[0, 25, 50, 75, 100])`?", setup, run(setup, e), [repr([sum(lo <= x <= lo + 25 for x in a) for lo in (0, 25, 50, 75)]), repr(sorted(a)[:4]), repr([2, 2, 2, 2])], "Each count is how many values fall in [edge, next edge); the last bin includes its right edge.")

# ---------------- coding tasks ----------------
@code_t("agg")
def k_summary(rng):
    a = arr(rng, 40, 250, 7)
    return task("k_summary", "A quick summary", "`sales` holds a week. Set `total`, `best_day` (the position of the highest day), `spread` (max − min) and `typical` (the median, as a float).",
                NP + f"sales = np.array({a})", "", [["int(total)", sum(a), "total is wrong."], ["int(best_day)", a.index(max(a)), "best_day is wrong."], ["int(spread)", max(a) - min(a), "spread is wrong."], ["float(typical)", float(np.median(a)), "typical is wrong."]],
                "sales.sum(), sales.argmax(), np.ptp(sales), np.median(sales)", "total = sales.sum()\nbest_day = sales.argmax()\nspread = np.ptp(sales)\ntypical = float(np.median(sales))")
@code_t("agg")
def k_std(rng):
    a = arr(rng, 55, 110, 6)
    return task("k_std", "Spread, two ways", "Set `pop` to the standard deviation of `hr` as NumPy computes it by default, and `sample` to the version that divides by n − 1, both rounded to 3 decimals.",
                NP + f"hr = np.array({a})", "", [["pop", round(float(np.std(a)), 3), "pop is wrong."], ["sample", round(float(np.std(a, ddof=1)), 3), "sample is wrong: use ddof=1."]],
                "round(float(hr.std()), 3), round(float(hr.std(ddof=1)), 3)", "pop = round(float(hr.std()), 3)\nsample = round(float(hr.std(ddof=1)), 3)")
@code_t("axis")
def k_shops(rng):
    g = grid(rng, 3, 4, 50, 300)
    return task("k_shops", "Sales by shop and day", "`sales` has one row per shop and one column per day. Set `per_day` to the total for each day, `per_shop` to the total for each shop, and `best_shop` to the row number of the shop with the most sales.",
                NP + f"sales = np.array({g})", "", [["per_day.tolist()", np.array(g).sum(axis=0).tolist(), "per_day is wrong."], ["per_shop.tolist()", np.array(g).sum(axis=1).tolist(), "per_shop is wrong."], ["int(best_shop)", int(np.array(g).sum(axis=1).argmax()), "best_shop is wrong."]],
                "axis=0 for days, axis=1 for shops, then argmax.", "per_day = sales.sum(axis=0)\nper_shop = sales.sum(axis=1)\nbest_shop = per_shop.argmax()")
@code_t("axis")
def k_share(rng):
    g = grid(rng, 2, 4, 20, 200); t = np.array(g)
    return task("k_share", "Share of each shop's week", "Set `share` to each value divided by its own row's total (keep the totals as a column), rounded to 3 decimals, and `best_days` to each shop's best day (column position).",
                NP + f"t = np.array({g})", "", [["share.tolist()", np.round(t / t.sum(axis=1, keepdims=True), 3).tolist(), "share is wrong."], ["best_days.tolist()", t.argmax(axis=1).tolist(), "best_days is wrong."]],
                "t / t.sum(axis=1, keepdims=True); t.argmax(axis=1)", "share = np.round(t / t.sum(axis=1, keepdims=True), 3)\nbest_days = t.argmax(axis=1)")
@code_t("axis")
def k_3d(rng):
    w, s, d = rng.randint(2, 4), rng.randint(2, 3), 7; seed = rng.randint(0, 99); x = np.random.default_rng(seed).integers(50, 200, (w, s, d))
    return task("k_3d", "Weeks, shops, days", f"`sales` has shape ({w}, {s}, 7): weeks, shops, days. Set `per_shop` to each shop's total over all weeks and days, and `per_week` to each week's total.",
                NP + f"sales = np.random.default_rng({seed}).integers(50, 200, ({w}, {s}, 7))", "", [["per_shop.tolist()", x.sum(axis=(0, 2)).tolist(), "per_shop is wrong."], ["per_week.tolist()", x.sum(axis=(1, 2)).tolist(), "per_week is wrong."]],
                "sales.sum(axis=(0, 2)) and sales.sum(axis=(1, 2))", "per_shop = sales.sum(axis=(0, 2))\nper_week = sales.sum(axis=(1, 2))")
@code_t("sort")
def k_top(rng):
    names = rng.sample(["Asha", "Bilal", "Chen", "Dana", "Emeka", "Farah"], 5); s = rng.sample(range(40, 100), 5); k = rng.choice([2, 3]); order = sorted(range(5), key=lambda i: -s[i])[:k]
    return task("k_top", "The top performers", f"Set `top` to the names of the {k} highest scores, best first, and `lowest` to the lowest score.",
                NP + f"names = np.array({names!r})\nscores = np.array({s})", "", [["top.tolist()", [names[i] for i in order], "top is wrong."], ["int(lowest)", min(s), "lowest is wrong."]],
                f"names[np.argsort(scores)[::-1][:{k}]], scores.min()", f"top = names[np.argsort(scores)[::-1][:{k}]]\nlowest = scores.min()")
@code_t("sort")
def k_rows(rng):
    ids = rng.sample(range(100, 200), 4); hr = rng.sample(range(55, 150), 4); rows = [[i, h] for i, h in zip(ids, hr)]
    return task("k_rows", "Sort whole rows", "`p` has columns id and heart rate. Set `by_hr` to the rows sorted by heart rate, highest first, keeping each id with its own rate.",
                NP + f"p = np.array({rows})", "by_hr = ", [["by_hr.tolist()", sorted(rows, key=lambda r: -r[1]), "by_hr is wrong: sort the rows by column 1."]],
                "p[np.argsort(p[:, 1])[::-1]]", "by_hr = p[np.argsort(p[:, 1])[::-1]]")
@code_t("sort")
def k_counts(rng):
    w = [rng.choice(["A", "B", "C", "D"]) for _ in range(9)]; v = sorted(set(w)); c = [w.count(x) for x in v]
    return task("k_counts", "Busiest ward", "Set `vals, counts` with `np.unique(..., return_counts=True)` and `busiest` to the ward that appears most (the first in sorted order if tied).",
                NP + f"wards = np.array({w!r})", "", [["vals.tolist()", v, "vals is wrong."], ["counts.tolist()", c, "counts is wrong."], ["str(busiest)", v[c.index(max(c))], "busiest is wrong."]],
                "vals, counts = np.unique(wards, return_counts=True); vals[counts.argmax()]", "vals, counts = np.unique(wards, return_counts=True)\nbusiest = vals[counts.argmax()]")
@code_t("missing")
def k_gaps(rng):
    g = [[float(x) for x in r] for r in grid(rng, 3, 3, 60, 130)]; g[0][1] = float("nan"); g[2][rng.randint(0, 2)] = float("nan"); t = np.array(g)
    src = repr(g).replace("nan", "np.nan")
    return task("k_gaps", "Count and skip gaps", "Set `n_missing` to the number of gaps in `t`, `per_col` to the gaps in each column, and `avg` to each row's average ignoring gaps, rounded to 1 decimal.",
                NP + f"t = np.array({src})", "", [["int(n_missing)", int(np.isnan(t).sum()), "n_missing is wrong."], ["per_col.tolist()", np.isnan(t).sum(axis=0).tolist(), "per_col is wrong."], ["avg.tolist()", np.round(np.nanmean(t, axis=1), 1).tolist(), "avg is wrong."]],
                "np.isnan(t).sum(), np.isnan(t).sum(axis=0), np.round(np.nanmean(t, axis=1), 1)", "n_missing = np.isnan(t).sum()\nper_col = np.isnan(t).sum(axis=0)\navg = np.round(np.nanmean(t, axis=1), 1)")
@code_t("missing")
def k_fill(rng):
    g = [[float(x) for x in r] for r in grid(rng, 4, 2, 60, 130)]; g[1][0] = float("nan"); g[3][1] = float("nan"); t = np.array(g)
    src = repr(g).replace("nan", "np.nan")
    return task("k_fill", "Drop or fill", "Set `complete` to the rows of `t` with no gaps, and `filled` to `t` with each gap replaced by its column's mean (ignoring gaps), rounded to 2 decimals.",
                NP + f"t = np.array({src})", "", [["complete.tolist()", t[~np.isnan(t).any(axis=1)].tolist(), "complete is wrong."], ["filled.tolist()", np.round(np.where(np.isnan(t), np.nanmean(t, axis=0), t), 2).tolist(), "filled is wrong."]],
                "t[~np.isnan(t).any(axis=1)]; np.where(np.isnan(t), np.nanmean(t, axis=0), t)", "complete = t[~np.isnan(t).any(axis=1)]\nfilled = np.round(np.where(np.isnan(t), np.nanmean(t, axis=0), t), 2)")
@code_t("dist")
def k_iqr(rng):
    seed = rng.randint(0, 99); x = np.random.default_rng(seed).normal(30, 8, 300)
    q1, q3 = np.percentile(x, [25, 75]); iqr = q3 - q1; n = int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum())
    return task("k_iqr", "Outliers by the IQR rule", "Set `q1, q3` to the 25th and 75th percentiles of `wait`, `iqr` to their difference, and `n_out` to how many values are below q1 − 1.5 × iqr or above q3 + 1.5 × iqr.",
                NP + f"wait = np.random.default_rng({seed}).normal(30, 8, 300)", "", [["round(float(iqr), 6)", round(float(iqr), 6), "iqr is wrong."], ["int(n_out)", n, "n_out is wrong."]],
                "q1, q3 = np.percentile(wait, [25, 75])", "q1, q3 = np.percentile(wait, [25, 75])\niqr = q3 - q1\nn_out = ((wait < q1 - 1.5 * iqr) | (wait > q3 + 1.5 * iqr)).sum()")
@code_t("dist")
def k_corr(rng):
    a = sorted(rng.sample(range(20, 80), 6)); b = [int(100 + x * rng.uniform(0.6, 0.9) + rng.randint(-5, 5)) for x in a]
    return task("k_corr", "Do they move together?", "Set `r` to the correlation between `age` and `bp` (use `np.corrcoef` and take the value at [0, 1]), rounded to 3 decimals, and `strong` to whether its size is above 0.7.",
                NP + f"age = np.array({a})\nbp = np.array({b})", "", [["r", round(float(np.corrcoef(a, b)[0, 1]), 3), "r is wrong."], ["bool(strong)", abs(float(np.corrcoef(a, b)[0, 1])) > 0.7, "strong is wrong."]],
                "round(float(np.corrcoef(age, bp)[0, 1]), 3); abs(r) > 0.7", "r = round(float(np.corrcoef(age, bp)[0, 1]), 3)\nstrong = abs(r) > 0.7")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
