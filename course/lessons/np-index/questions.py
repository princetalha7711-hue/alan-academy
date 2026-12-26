# NumPy lesson 2 (indexing, slicing and views): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import numpy as np

NP = "import numpy as np\n"
def arr(rng, lo, hi, n=None): return [rng.randint(lo, hi) for _ in range(n or rng.randint(6, 8))]
def grid(rng, r, c, lo=50, hi=150): return [[rng.randint(lo, hi) for _ in range(c)] for _ in range(r)]

# ---------------- multiple choice ----------------
@mcq_t("one")
def m_slice(rng):
    a = arr(rng, 10, 99, 8); s = rng.choice(["[2:5]", "[:3]", "[-3:]", "[::2]", "[1:7:3]", "[::-1]", "[5:100]", "[-2]", "[1:-1]"]); setup = NP + f"a = np.array({a})"
    e = f"a{s}.tolist()" if s != "[-2]" else "int(a[-2])"
    return finish(rng, "m_slice", f"`a = np.array({a})`. What is `{e}`?", setup, run(setup, e), [repr(a[2:6]), repr(a[:4]), repr(a[-1]), repr(a[1::2])], "A slice starts at start, stops before stop and moves by step; negative positions count from the end.")
@mcq_t("one")
def m_index_err(rng):
    n = rng.randint(4, 7); e = rng.choice([f"a[{n}]", f"a[{n}:{n + 3}].tolist()", f"a[-{n}]"]); setup = NP + f"a = np.arange({n})"
    return finish(rng, "m_index_err", f"`a = np.arange({n})`. What does `{e}` give?", setup, run(setup, e), ["IndexError", "[]", "0", repr(n - 1)], "A single position past the end is an IndexError; a slice past the end just stops (here giving an empty result).")
@mcq_t("one")
def m_len_slice(rng):
    a, b = rng.randint(0, 5), rng.randint(8, 15); s = rng.choice([1, 2, 3]); setup = NP + "a = np.arange(20)"
    e = f"len(a[{a}:{b}:{s}])"
    return finish(rng, "m_len_slice", f"`a = np.arange(20)`. What is `{e}`?", setup, run(setup, e), [repr(b - a + 1), repr((b - a) // s + 1 if (b - a) % s == 0 else b - a), repr(b - a - 1)], "Count the positions start, start+step, ... that are below stop.")
@mcq_t("two")
def m_2d(rng):
    g = grid(rng, 3, 4, 10, 99); e = rng.choice(["t[1, 2]", "t[0].tolist()", "t[:, 0].tolist()", "t[-1, -1]", "t[:2, 1:3].tolist()", "t[1:, ::2].tolist()"]); setup = NP + f"t = np.array({g})"
    if e in ("t[1, 2]", "t[-1, -1]"): e = f"int({e})"
    return finish(rng, "m_2d", f"`t = np.array({g})`. What is `{e}`?", setup, run(setup, e), [repr(g[2][1]), repr([r[0] for r in g][:2]), repr(g[1]), repr([g[0][1], g[1][2]])], "The first index chooses rows, the second columns; `:` means all.")
@mcq_t("two")
def m_shape2(rng):
    r, c = rng.randint(3, 6), rng.randint(3, 6); e = rng.choice(["t[:, 1].shape", "t[:, 1:2].shape", "t[1].shape", "t[1:2].shape", "t[:2, :2].shape"]); setup = NP + f"t = np.zeros(({r}, {c}))"
    return finish(rng, "m_shape2", f"`t = np.zeros(({r}, {c}))`. What is `{e}`?", setup, run(setup, e), [repr((r, 1)), repr((r,)), repr((1, c)), repr((c,)), repr((2, 2))], "A position removes its dimension; a slice keeps it, even with length 1.")
@mcq_t("two")
def m_img(rng):
    h, w = rng.choice([(480, 640), (100, 200), (64, 64)]); e = rng.choice(["img[10, 20].shape", "img[:, :, 0].shape", "img[..., 2].shape", "img[5].shape"]); setup = NP + f"img = np.zeros(({h}, {w}, 3))"
    return finish(rng, "m_img", f"`img` is an image of shape ({h}, {w}, 3). What is `{e}`?", setup, run(setup, e), [repr((3,)), repr((h, w)), repr((w, 3)), repr((h, w, 3))], "Each position removes one dimension; `...` stands for all the dimensions in between.")
@mcq_t("views")
def m_view(rng):
    a = arr(rng, 1, 9, 5); v = rng.randint(-9, -1); kind = rng.choice(["slice", "copy", "fancy", "mask"])
    make = {"slice": "b = a[1:3]", "copy": "b = a[1:3].copy()", "fancy": "b = a[[1, 2]]", "mask": "b = a[a > 0]"}[kind]
    setup = NP + f"a = np.array({a})\n{make}\nb[0] = {v}"; e = "a.tolist()"
    return finish(rng, "m_view", f"`a = np.array({a})`, then `{make}` and `b[0] = {v}`. What is `a`?", setup, run(setup, e), [repr(a), repr([a[0], v] + a[2:]), repr([v] + a[1:])], "Only a slice shares memory with a; .copy(), fancy indexing and masks give independent copies.")
@mcq_t("views")
def m_shares(rng):
    e = rng.choice(["a[2:5]", "a[[2, 3, 4]]", "a.reshape(2, -1)", "a[a > 3]", "a.copy()", "a[::2]"]); setup = NP + "a = np.arange(10)"
    return finish(rng, "m_shares", f"`a = np.arange(10)`. Does `np.shares_memory(a, {e})` give True or False?", setup, run(setup, f"bool(np.shares_memory(a, {e}))"), ["True", "False", "TypeError", "None"], "Slices and reshape give views (True); fancy indexing, masks and copy give copies (False).")
@mcq_t("views")
def m_func(rng):
    return finish(rng, "m_func", "A function receives an array `x`, does `part = x[:10]` and then sets `part[part < 0] = 0`. What happens to the caller's array?", "", "Its first 10 values change too", ["Nothing: functions get a copy", "Python raises an error", "Only part is changed, never x"], "part is a view of x, so writing into it writes into the caller's array. Use x[:10].copy().")
@mcq_t("fancy")
def m_fancy(rng):
    a = arr(rng, 10, 99, 6); idx = rng.sample(range(6), 3); setup = NP + f"a = np.array({a})"; e = f"a[{idx}].tolist()"
    return finish(rng, "m_fancy", f"`a = np.array({a})`. What is `{e}`?", setup, run(setup, e), [repr(sorted(a[i] for i in idx)), repr(a[min(idx):max(idx)]), repr(idx)], "A list of positions returns exactly those elements, in the order listed.")
@mcq_t("fancy")
def m_pairs(rng):
    setup = NP + "t = np.arange(12).reshape(3, 4)"; r, c = rng.sample(range(3), 2), rng.sample(range(4), 2); e = f"t[{r}, {c}].tolist()"
    return finish(rng, "m_pairs", f"`t = np.arange(12).reshape(3, 4)`. What is `{e}`?", setup, run(setup, e), [repr([[r[0] * 4 + c[0], r[0] * 4 + c[1]], [r[1] * 4 + c[0], r[1] * 4 + c[1]]]), repr(r + c), repr([r[0] * 4 + c[1], r[1] * 4 + c[0]])], "Two lists pair up: (r[0], c[0]) and (r[1], c[1]). Use np.ix_ for a block.")
@mcq_t("fancy")
def m_mask(rng):
    a = arr(rng, 50, 150); lim = rng.choice([80, 100, 120]); e = rng.choice([f"a[a > {lim}].tolist()", f"int((a > {lim}).sum())", f"a[(a > 60) & (a < {lim})].tolist()", f"a[~(a > {lim})].tolist()"]); setup = NP + f"a = np.array({a})"
    return finish(rng, "m_mask", f"`a = np.array({a})`. What is `{e}`?", setup, run(setup, e), [repr([x > lim for x in a]), repr(len(a)), repr([x for x in a if x >= lim]), repr([x for x in a if x < 60])], "A mask keeps elements where it is True; summing it counts the Trues; ~ flips it.")
@mcq_t("fancy")
def m_and(rng):
    return finish(rng, "m_and", "`a[a > 1 and a < 5]` on an array raises which error?", "", "ValueError: truth value is ambiguous", ["TypeError: and is not supported for arrays", "IndexError: index 5 is out of bounds", "No error: it returns the filtered values"], "`and` needs one True/False for the whole array. Use (a > 1) & (a < 5).")
@mcq_t("where")
def m_where3(rng):
    a = arr(rng, 1, 30, 5); lim = rng.choice([10, 15, 20]); x = rng.choice(["0", "a * 2", f"{lim}"]); e = f"np.where(a > {lim}, {x}, a).tolist()"; setup = NP + f"a = np.array({a})"
    return finish(rng, "m_where3", f"`a = np.array({a})`. What is `{e}`?", setup, run(setup, e), [repr([v for v in a if v > lim]), repr([i for i, v in enumerate(a) if v > lim]), repr(a)], "Where the condition is True np.where takes the first choice, else the second, element by element.")
@mcq_t("where")
def m_where1(rng):
    a = arr(rng, 1, 30, 6); lim = 15
    if not any(v > lim for v in a): a[1] = 22
    e = f"np.where(a > {lim})[0].tolist()"; setup = NP + f"a = np.array({a})"
    return finish(rng, "m_where1", f"`a = np.array({a})`. What is `{e}`?", setup, run(setup, e), [repr([v for v in a if v > lim]), repr([v > lim for v in a]), repr(len([v for v in a if v > lim]))], "With one argument np.where returns the positions where the condition is True.")
@mcq_t("where")
def m_arg(rng):
    a = rng.sample(range(10, 99), 6); f = rng.choice(["argmax", "argmin"]); setup = NP + f"a = np.array({a})"; e = f"int(a.{f}())"
    return finish(rng, "m_arg", f"`a = np.array({a})`. What is `{e}`?", setup, run(setup, e), [repr(max(a) if f == "argmax" else min(a)), repr(a.index(min(a)) if f == "argmax" else a.index(max(a))), repr(len(a) - 1)], "argmax and argmin give the position, not the value.")

# ---------------- coding tasks ----------------
@code_t("one")
def k_week(rng):
    a = arr(rng, 40, 200, 7)
    return task("k_week", "Weekdays and weekends", "`week` holds sales from Monday to Sunday. Set `weekdays` to the first five, `weekend` to the last two, and `backwards` to the whole week reversed. Use slices.",
                NP + f"week = np.array({a})", "", [["weekdays.tolist()", a[:5], "weekdays is wrong."], ["weekend.tolist()", a[5:], "weekend is wrong."], ["backwards.tolist()", a[::-1], "backwards is wrong."]],
                "week[:5], week[5:], week[::-1]", "weekdays = week[:5]\nweekend = week[5:]\nbackwards = week[::-1]")
@code_t("one")
def k_every(rng):
    a = arr(rng, 10, 99, 10); k = rng.choice([2, 3])
    return task("k_every", "Every k-th reading", f"Set `sampled` to every {k}-th reading starting with the first, and `inner` to all readings except the first and the last.",
                NP + f"r = np.array({a})", "", [["sampled.tolist()", a[::k], "sampled is wrong."], ["inner.tolist()", a[1:-1], "inner is wrong."]],
                f"r[::{k}], r[1:-1]", f"sampled = r[::{k}]\ninner = r[1:-1]")
@code_t("two")
def k_table(rng):
    g = grid(rng, 4, 5, 50, 150); p, h = rng.randint(0, 3), rng.randint(0, 4)
    return task("k_table", "Rows, columns, blocks", f"`t` has one row per patient and one column per hour. Set `one` to patient {p}'s reading at hour {h}, `hour0` to hour 0 for every patient, `pat` to all of patient {p}'s readings, and `block` to patients 1 and 2 at hours 2 to 4.",
                NP + f"t = np.array({g})", "", [["int(one)", g[p][h], "one is wrong."], ["hour0.tolist()", [r[0] for r in g], "hour0 is wrong."], ["pat.tolist()", g[p], "pat is wrong."], ["block.tolist()", [r[2:5] for r in g[1:3]], "block is wrong."]],
                f"t[{p}, {h}], t[:, 0], t[{p}], t[1:3, 2:5]", f"one = t[{p}, {h}]\nhour0 = t[:, 0]\npat = t[{p}]\nblock = t[1:3, 2:5]")
@code_t("two")
def k_channel(rng):
    h, w = rng.randint(2, 4), rng.randint(3, 5); px = np.random.default_rng(rng.randint(0, 999)).integers(0, 256, (h, w, 3)).tolist()
    return task("k_channel", "Colour channels", "`img` is a small colour image of shape (height, width, 3). Set `red` to its red channel (index 0 of the last dimension) and `corner` to the 3 colour values of the bottom-right pixel.",
                NP + f"img = np.array({px})", "", [["red.tolist()", np.array(px)[:, :, 0].tolist(), "red is wrong."], ["corner.tolist()", px[-1][-1], "corner is wrong."]],
                "img[:, :, 0] and img[-1, -1]", "red = img[:, :, 0]\ncorner = img[-1, -1]")
@code_t("views")
def k_safe(rng):
    a = arr(rng, 50, 250, 6); lim = 150
    if not any(x > lim for x in a[:3]): a[0] = 210
    return task("k_safe", "Change a part, not the whole", f"Set `start` to an independent copy of the first 3 readings, then cap the values in `start` at {lim} (set anything above {lim} to {lim}). `r` must not change.",
                NP + f"r = np.array({a})", "", [["start.tolist()", [min(x, lim) for x in a[:3]], "start is wrong."], ["r.tolist()", a, "r was changed: did you copy first?"]],
                "start = r[:3].copy(); start[start > 150] = 150", "start = r[:3].copy()\nstart[start > 150] = 150")
@code_t("views")
def k_viewfix(rng):
    a = arr(rng, -20, 20, 6)
    if all(x >= 0 for x in a): a[2] = -7
    return task("k_viewfix", "Clean in place on purpose", "This time you **do** want to change the original. Make `tail` a view of `x` from position 2 to the end, then set its negative values to 0 through `tail`.",
                NP + f"x = np.array({a})", "", [["x.tolist()", a[:2] + [max(v, 0) for v in a[2:]], "x should now have no negatives from position 2 on."], ["bool(np.shares_memory(tail, x))", True, "tail should be a view (a slice), not a copy."]],
                "tail = x[2:]; tail[tail < 0] = 0", "tail = x[2:]\ntail[tail < 0] = 0")
@code_t("fancy")
def k_rank(rng):
    names = rng.sample(["Asha", "Bilal", "Chen", "Dana", "Emeka", "Farah", "Goran"], 5); s = rng.sample(range(40, 100), 5)
    order = sorted(range(5), key=lambda i: -s[i])
    return task("k_rank", "Rank by score", "Set `order` to the positions of `scores` from highest to lowest (use `np.argsort` and reverse it), `ranked` to the names in that order, and `top2` to the two best scores.",
                NP + f"names = np.array({names!r})\nscores = np.array({s})", "", [["order.tolist()", order, "order is wrong."], ["ranked.tolist()", [names[i] for i in order], "ranked is wrong."], ["top2.tolist()", [s[i] for i in order[:2]], "top2 is wrong."]],
                "order = np.argsort(scores)[::-1]; names[order]; scores[order[:2]]", "order = np.argsort(scores)[::-1]\nranked = names[order]\ntop2 = scores[order[:2]]")
@code_t("fancy")
def k_filter(rng):
    hr = arr(rng, 55, 150, 7); age = arr(rng, 20, 90, 7)
    if not any(h > 100 and g > 65 for h, g in zip(hr, age)): hr[0], age[0] = 130, 78
    return task("k_filter", "Two conditions", "Set `risk` to the heart rates of patients with a rate above 100 **and** an age above 65, and `n_low` to how many rates are below 60 or above 140.",
                NP + f"hr = np.array({hr})\nage = np.array({age})", "", [["risk.tolist()", [h for h, g in zip(hr, age) if h > 100 and g > 65], "risk is wrong."], ["int(n_low)", sum(h < 60 or h > 140 for h in hr), "n_low is wrong."]],
                "hr[(hr > 100) & (age > 65)], ((hr < 60) | (hr > 140)).sum()", "risk = hr[(hr > 100) & (age > 65)]\nn_low = ((hr < 60) | (hr > 140)).sum()")
@code_t("fancy")
def k_rows(rng):
    g = grid(rng, 5, 3, 50, 150); lim = 100
    if not any(r[0] > lim for r in g): g[1][0] = 130
    return task("k_rows", "Filter whole rows", f"`v` has one row per patient: heart rate, systolic, diastolic. Set `high_rows` to the whole rows whose heart rate (column 0) is above {lim}.",
                NP + f"v = np.array({g})", "high_rows = ", [["high_rows.tolist()", [r for r in g if r[0] > lim], "high_rows is wrong."]],
                "v[v[:, 0] > 100]", "high_rows = v[v[:, 0] > 100]")
@code_t("where")
def k_label(rng):
    a = arr(rng, 50, 150, 6); lim = rng.choice([100, 110])
    return task("k_label", "Labels and caps", f"Set `labels` to 'alert' where the reading is above {lim} and 'ok' otherwise, and `capped` to a new array with readings above {lim} replaced by {lim}. Leave `r` unchanged.",
                NP + f"r = np.array({a})", "", [["labels.tolist()", ["alert" if x > lim else "ok" for x in a], "labels is wrong."], ["capped.tolist()", [min(x, lim) for x in a], "capped is wrong."], ["r.tolist()", a, "r should not change."]],
                f"np.where(r > {lim}, 'alert', 'ok') and np.where(r > {lim}, {lim}, r)", f"labels = np.where(r > {lim}, 'alert', 'ok')\ncapped = np.where(r > {lim}, {lim}, r)")
@code_t("where")
def k_find(rng):
    g = grid(rng, 3, 4, 50, 150); lim = 120
    if not any(v > lim for r in g for v in r): g[2][1] = 140
    pairs = [(r, c) for r in range(3) for c in range(4) if g[r][c] > lim]
    return task("k_find", "Where are the alerts?", f"Set `pairs` to a list of `(row, column)` tuples of Python ints for every reading above {lim}, in row order. Use `np.where`.",
                NP + f"t = np.array({g})", "", [["pairs", pairs, "pairs is wrong."]],
                "rows, cols = np.where(t > 120); then zip them, converting with int()", "rows, cols = np.where(t > 120)\npairs = [(int(r), int(c)) for r, c in zip(rows, cols)]")
@code_t("where")
def k_clean(rng):
    t = [round(rng.uniform(36, 40), 1) for _ in range(6)]; t[rng.randint(0, 5)] = -1.0
    return task("k_clean", "Mark sensor failures", "In `temps`, -1 means the sensor failed. Replace every -1 with `np.nan` in place, then set `avg` to the mean of the real readings with `np.nanmean`, rounded to 2 decimals.",
                NP + f"temps = np.array({t})", "", [["int(np.isnan(temps).sum())", t.count(-1.0), "the -1 values should now be nan."], ["avg", round(float(np.nanmean([x for x in t if x != -1])), 2), "avg is wrong."]],
                "temps[temps == -1] = np.nan; round(float(np.nanmean(temps)), 2)", "temps[temps == -1] = np.nan\navg = round(float(np.nanmean(temps)), 2)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
