# NumPy lesson 4 (reshaping and combining arrays): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import numpy as np

NP = "import numpy as np\n"
def arr(rng, lo, hi, n): return [rng.randint(lo, hi) for _ in range(n)]

# ---------------- multiple choice ----------------
@mcq_t("reshape")
def m_rs(rng):
    n = rng.choice([12, 24, 30, 36]); ds = [d for d in (2, 3, 4, 5, 6) if n % d == 0]; a, b = rng.sample(ds, 2)
    e = rng.choice([f"np.arange({n}).reshape({a}, -1).shape", f"np.arange({n}).reshape(-1, {a}, {b}).shape" if n % (a * b) == 0 else f"np.arange({n}).reshape({b}, -1).shape", f"np.arange({n}).reshape({a}, {b}).shape"])
    return finish(rng, "m_rs", f"What is `{e}`?", NP, run(NP, e), ["ValueError", repr((n // a, a)), repr((a, b)), repr((n,))], "The size must stay the same; -1 is worked out from the others.")
@mcq_t("reshape")
def m_order(rng):
    n = rng.choice([6, 8]); r = 2; setup = NP + f"a = np.arange({n})"; e = rng.choice([f"a.reshape({r}, -1).tolist()", f"a.reshape(-1, {r}).tolist()", f"a.reshape(-1, {r})[:, 0].tolist()"])
    return finish(rng, "m_order", f"`a = np.arange({n})`. What is `{e}`?", setup, run(setup, e), [repr(np.arange(n).reshape(-1, r).T.tolist()), repr(np.arange(n).reshape(r, -1).T.tolist()), repr(list(range(0, n, 2))[:3])], "reshape fills row by row, in the original order.")
@mcq_t("reshape")
def m_ravel(rng):
    v = rng.randint(50, 99); f = rng.choice(["ravel", "flatten"]); setup = NP + f"t = np.arange(6).reshape(2, 3)\nr = t.{f}()\nr[0] = {v}"
    return finish(rng, "m_ravel", f"`t = np.arange(6).reshape(2, 3)`, then `r = t.{f}()` and `r[0] = {v}`. What is `int(t[0, 0])`?", setup, run(setup, "int(t[0, 0])"), ["0", repr(v), "IndexError", "None"], "ravel returns a view when it can, so the change shows in t; flatten always copies.")
@mcq_t("reshape")
def m_feature(rng):
    n = rng.choice([50, 120, 200]); e = rng.choice(["x.reshape(-1, 1).shape", "x.T.shape", "x.reshape(1, -1).shape", "x[:, None].shape"]); setup = NP + f"x = np.zeros({n})"
    return finish(rng, "m_feature", f"`x = np.zeros({n})`. What is `{e}`?", setup, run(setup, e), [repr((n, 1)), repr((n,)), repr((1, n)), repr((1, 1))], "A 1-D array has nothing to transpose; reshape(-1, 1) and [:, None] make a column.")
@mcq_t("axes")
def m_T(rng):
    shp = rng.choice([(2, 5), (3, 7), (4, 1)]); setup = NP + f"t = np.zeros({shp})"; e = "t.T.shape"
    return finish(rng, "m_T", f"`t` has shape {shp}. What is `t.T.shape`?", setup, run(setup, e), [repr(shp), repr((shp[0] * shp[1],)), "ValueError"], "Transposing swaps rows and columns.")
@mcq_t("axes")
def m_transpose(rng):
    shp = (32, 28, 24, 3); perm = rng.choice([(0, 3, 1, 2), (3, 0, 1, 2), (0, 2, 1, 3)]); setup = NP + f"x = np.zeros({shp})"; e = f"np.transpose(x, {perm}).shape"
    return finish(rng, "m_transpose", f"`x` has shape {shp}. What is `{e}`?", setup, run(setup, e), [repr(shp), repr(shp[::-1]), repr(tuple(sorted(shp)))], "The new axis i is the old axis perm[i].")
@mcq_t("axes")
def m_squeeze(rng):
    shp = rng.choice([(1, 5, 1), (3, 1), (1, 4), (1, 1, 6)]); f = rng.choice(["np.squeeze(a)", "np.expand_dims(a, 0)", "a[:, None]"]); setup = NP + f"a = np.zeros({shp})"; e = f"{f}.shape"
    return finish(rng, "m_squeeze", f"`a` has shape {shp}. What is `{e}`?", setup, run(setup, e), [repr(tuple(s for s in shp if s != 1)), repr((1,) + shp), repr(shp)], "squeeze removes size-1 axes; expand_dims and None add one.")
@mcq_t("join")
def m_concat(rng):
    r1, r2, c = rng.randint(1, 4), rng.randint(1, 4), rng.randint(2, 5); ax = rng.choice([0, 1]); setup = NP + f"a = np.zeros(({r1}, {c}))\nb = np.zeros(({r2}, {c}))"; e = f"np.concatenate([a, b], axis={ax}).shape"
    return finish(rng, "m_concat", f"`a` has shape ({r1}, {c}), `b` has shape ({r2}, {c}). What is `{e}`?", setup, run(setup, e), [repr((r1 + r2, c)), "ValueError", repr((r1, c * 2)), repr((2, r1, c))], "axis=0 adds rows and needs equal columns; axis=1 adds columns and needs equal rows.")
@mcq_t("join")
def m_stack(rng):
    n, k = rng.randint(3, 6), rng.randint(2, 4); f = rng.choice(["np.stack(xs)", "np.stack(xs, axis=1)", "np.concatenate(xs)", "np.vstack(xs)", "np.column_stack(xs)", "np.hstack(xs)"]); setup = NP + f"xs = [np.zeros({n}) for _ in range({k})]"; e = f"{f}.shape"
    return finish(rng, "m_stack", f"`xs` is a list of {k} arrays, each of shape ({n},). What is `{e}`?", setup, run(setup, e), [repr((k, n)), repr((n, k)), repr((n * k,)), repr((k,))], "stack makes a new axis; concatenate and hstack join 1-D arrays end to end; vstack makes them rows; column_stack makes them columns.")
@mcq_t("join")
def m_batch(rng):
    return finish(rng, "m_batch", "You have a list of 10 images, each (64, 64). Which call gives one array of shape (10, 64, 64)?", "", "np.stack(images)", ["np.concatenate(images)", "np.hstack(images)", "np.array(images).T"], "stack adds the new batch axis at the front; concatenate gives (640, 64).")
@mcq_t("split")
def m_split(rng):
    n, k = rng.choice([(12, 3), (12, 4), (10, 3), (9, 2)]); f = rng.choice(["split", "array_split"]); setup = NP + f"a = np.arange({n})"; e = f"[len(p) for p in np.{f}(a, {k})]"
    return finish(rng, "m_split", f"`a = np.arange({n})`. What is `{e}`?", setup, run(setup, e), [repr([n // k] * k), "ValueError", repr([n // k] * (k - 1) + [n - n // k * (k - 1)]), repr([k] * (n // k))], "split needs equal parts; array_split makes the first parts one longer when it cannot.")
@mcq_t("split")
def m_rep(rng):
    a = arr(rng, 1, 9, 3); k = rng.choice([2, 3]); f = rng.choice(["repeat", "tile"]); e = f"np.{f}(np.array({a}), {k}).tolist()"
    return finish(rng, "m_rep", f"What is `{e}`?", NP, run(NP, e), [repr([x for x in a for _ in range(k)]), repr(a * k), repr([x * k for x in a])], "repeat repeats each element in place; tile repeats the whole array.")

# ---------------- coding tasks ----------------
@code_t("reshape")
def k_days(rng):
    d, h = rng.randint(2, 4), rng.choice([4, 6]); s = arr(rng, 55, 140, d * h)
    return task("k_days", "One row per day", f"`stream` holds {d * h} readings, {h} per day in order. Set `days` to one row per day, `n_days` to its number of rows, and `flat` to the table back as one row (with `ravel`).",
                NP + f"stream = np.array({s})", "", [["days.tolist()", np.array(s).reshape(d, h).tolist(), "days is wrong."], ["int(n_days)", d, "n_days is wrong."], ["flat.tolist()", s, "flat is wrong."]],
                f"stream.reshape(-1, {h}), days.shape[0], days.ravel()", f"days = stream.reshape(-1, {h})\nn_days = days.shape[0]\nflat = days.ravel()")
@code_t("reshape")
def k_byhour(rng):
    n, p = rng.randint(3, 4), 2; s = arr(rng, 55, 140, n * p)
    return task("k_byhour", "Data sent hour by hour", f"`stream` was sent hour by hour: hour 0 for patients 0 and 1, then hour 1 for both, and so on, for {n} hours. Set `by_patient` to a table with one row per patient and one column per hour.",
                NP + f"stream = np.array({s})", "by_patient = ", [["by_patient.tolist()", np.array(s).reshape(n, p).T.tolist(), "by_patient is wrong: reshape to hours × patients, then transpose."]],
                "stream.reshape(-1, 2).T", "by_patient = stream.reshape(-1, 2).T")
@code_t("reshape")
def k_col(rng):
    a = arr(rng, 20, 90, rng.randint(4, 7))
    return task("k_col", "A feature column", "Set `X` to `age` as a column (one row per patient), and `n_samples, n_features` to its shape.",
                NP + f"age = np.array({a})", "", [["X.shape", (len(a), 1), "X should be a column."], ["X.ravel().tolist()", a, "X should hold the ages."], ["(n_samples, n_features)", (len(a), 1), "unpack X.shape."]],
                "X = age.reshape(-1, 1); n_samples, n_features = X.shape", "X = age.reshape(-1, 1)\nn_samples, n_features = X.shape")
@code_t("axes")
def k_chw(rng):
    h, w = rng.randint(2, 5), rng.randint(2, 5)
    return task("k_chw", "Channels first", f"`img` has shape ({h}, {w}, 3): height, width, channels. Set `chw` to the same image as channels, height, width, and `batch` to `chw` with a batch axis of size 1 added at the front.",
                NP + f"img = np.arange({h * w * 3}).reshape({h}, {w}, 3)", "", [["chw.shape", (3, h, w), "chw has the wrong shape."], ["int(chw[1, 0, 1])", int(np.arange(h * w * 3).reshape(h, w, 3)[0, 1, 1]), "chw[c, y, x] should equal img[y, x, c]."], ["batch.shape", (1, 3, h, w), "batch has the wrong shape."]],
                "np.transpose(img, (2, 0, 1)), then chw[np.newaxis]", "chw = np.transpose(img, (2, 0, 1))\nbatch = chw[np.newaxis]")
@code_t("axes")
def k_sq(rng):
    p = [[round(rng.random(), 2)] for _ in range(4)]
    return task("k_sq", "Tidy a model's output", "`pred` has shape (4, 1). Set `p` to shape (4,) with `np.squeeze`, and `labels` to 1 where p is at least 0.5 and 0 otherwise, as ints.",
                NP + f"pred = np.array({p})", "", [["p.shape", (4,), "p should be 1-D."], ["labels.tolist()", [int(x[0] >= 0.5) for x in p], "labels is wrong."]],
                "np.squeeze(pred); (p >= 0.5).astype(int)", "p = np.squeeze(pred)\nlabels = (p >= 0.5).astype(int)")
@code_t("join")
def k_features(rng):
    n = rng.randint(3, 5); hr, t, bp = arr(rng, 55, 140, n), [round(rng.uniform(36, 39), 1) for _ in range(n)], arr(rng, 100, 160, n)
    return task("k_features", "Build a feature table", "Set `X` to a table with one row per patient and columns hr, temp, bp, using `np.column_stack` (or `np.stack(..., axis=1)`).",
                NP + f"hr = np.array({hr})\ntemp = np.array({t})\nbp = np.array({bp})", "X = ", [["X.shape", (n, 3), "X should have one row per patient and 3 columns."], ["X.tolist()", np.column_stack([hr, t, bp]).tolist(), "X values are wrong."]],
                "np.column_stack([hr, temp, bp])", "X = np.column_stack([hr, temp, bp])")
@code_t("join")
def k_months(rng):
    a, b = [arr(rng, 50, 200, 3) for _ in range(2)], [arr(rng, 50, 200, 3) for _ in range(rng.randint(1, 3))]
    return task("k_months", "Stack two months", "`jan` and `feb` have one row per day and 3 columns. Set `both` to feb's rows under jan's, and `wide` to `jan` and `jan * 2` side by side.",
                NP + f"jan = np.array({a})\nfeb = np.array({b})", "", [["both.tolist()", a + b, "both is wrong."], ["wide.tolist()", np.hstack([np.array(a), np.array(a) * 2]).tolist(), "wide is wrong."]],
                "np.vstack([jan, feb]) and np.hstack([jan, jan * 2])", "both = np.vstack([jan, feb])\nwide = np.hstack([jan, jan * 2])")
@code_t("join")
def k_loopjoin(rng):
    d = rng.randint(3, 5)
    return task("k_loopjoin", "Join once at the end", f"For each day in `range({d})`, make an array `np.full((2, 3), day)` and add it to the list `pieces`. Then set `week` to all pieces joined along the rows.",
                NP, "import numpy as np\npieces = []\n", [["week.shape", (2 * d, 3), "week has the wrong shape."], ["week[:, 0].tolist()", [i for i in range(d) for _ in range(2)], "the rows are in the wrong order."]],
                "pieces.append(np.full((2, 3), day)); then np.concatenate(pieces, axis=0)", f"import numpy as np\npieces = []\nfor day in range({d}):\n    pieces.append(np.full((2, 3), day))\nweek = np.concatenate(pieces, axis=0)")
@code_t("split")
def k_tt(rng):
    n = rng.choice([10, 20, 15]); share = rng.choice([0.8, 0.7, 0.6]); cut = int(n * share)
    return task("k_tt", "Train and test", f"`X` has {n} rows. Set `cut` to `int(len(X) * {share})`, `train` to the rows before it and `test` to the rest.",
                NP + f"X = np.arange({n * 2}).reshape({n}, 2)", "", [["cut", cut, "cut is wrong."], ["train.shape", (cut, 2), "train is wrong."], ["test.shape", (n - cut, 2), "test is wrong."], ["int(test[0, 0])", cut * 2, "test should start right after train."]],
                "cut = int(len(X) * share); X[:cut], X[cut:]", f"cut = int(len(X) * {share})\ntrain = X[:cut]\ntest = X[cut:]")
@code_t("split")
def k_labels(rng):
    w = rng.sample(["A", "B", "C", "D"], 3); b = rng.randint(2, 4)
    return task("k_labels", "Label every bed", f"Each ward in `wards` has {b} beds. Set `ward_col` to each ward repeated {b} times (A A ... B B ...), and `bed_col` to bed numbers 1 to {b} repeated for every ward.",
                NP + f"wards = np.array({w!r})", "", [["ward_col.tolist()", [x for x in w for _ in range(b)], "ward_col is wrong."], ["bed_col.tolist()", list(range(1, b + 1)) * 3, "bed_col is wrong."]],
                f"np.repeat(wards, {b}) and np.tile(np.arange(1, {b + 1}), len(wards))", f"ward_col = np.repeat(wards, {b})\nbed_col = np.tile(np.arange(1, {b + 1}), len(wards))")
@code_t("split")
def k_halves(rng):
    g = [arr(rng, 10, 99, 4) for _ in range(3)]
    return task("k_halves", "Split the columns", "`t` has 4 columns. Set `left, right` to its first two and last two columns using `np.split` along axis 1.",
                NP + f"t = np.array({g})", "", [["left.tolist()", [r[:2] for r in g], "left is wrong."], ["right.tolist()", [r[2:] for r in g], "right is wrong."]],
                "left, right = np.split(t, 2, axis=1)", "left, right = np.split(t, 2, axis=1)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
