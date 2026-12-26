# NumPy lesson 6 (random numbers and linear algebra): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import numpy as np

NP = "import numpy as np\n"
def arr(rng, lo, hi, n): return [rng.randint(lo, hi) for _ in range(n)]

# ---------------- multiple choice ----------------
@mcq_t("rng")
def m_range(rng):
    lo, hi = rng.choice([(1, 7), (0, 10), (1, 6), (5, 15)]); e = f"set(np.random.default_rng(0).integers({lo}, {hi}, 10_000).tolist()) == set(range({lo}, {hi}))"
    return finish(rng, "m_range", f"Which values can `rng.integers({lo}, {hi})` return?", "", f"{lo} to {hi - 1}", [f"{lo} to {hi}", f"{lo + 1} to {hi}", f"{lo - 1} to {hi}"], "The high value is excluded, as with range.")
@mcq_t("rng")
def m_seed(rng):
    s = rng.randint(0, 99); kind = rng.choice(["same", "next", "other"])
    code = {"same": f"a = np.random.default_rng({s}).integers(0, 100, 3)\nb = np.random.default_rng({s}).integers(0, 100, 3)",
            "next": f"g = np.random.default_rng({s})\na = g.integers(0, 100, 3)\nb = g.integers(0, 100, 3)",
            "other": f"a = np.random.default_rng({s}).integers(0, 100, 3)\nb = np.random.default_rng({s + 1}).integers(0, 100, 3)"}[kind]
    setup = NP + code
    return finish(rng, "m_seed", "After running this code, is `np.array_equal(a, b)` True or False?", code, run(setup, "bool(np.array_equal(a, b))"), ["True", "False", "TypeError", "None"], "The same seed gives the same numbers; one generator moves on; another seed starts elsewhere.")
@mcq_t("rng")
def m_choice(rng):
    n, k = rng.choice([(5, 5), (5, 3), (4, 6)]); setup = NP + f"g = np.random.default_rng(1)"; e = f"len(set(g.choice({n}, size={k}, replace=False).tolist()))"
    return finish(rng, "m_choice", f"What does `g.choice({n}, size={k}, replace=False)` give?", setup, run(setup, f"len(set(g.choice({n}, size={k}, replace=False).tolist()))") if k <= n else "ValueError", [repr(k), repr(n), "ValueError", "a list with repeats"], "Without replacement each value can be picked once, so you cannot pick more than there are.")
@mcq_t("rng")
def m_split(rng):
    return finish(rng, "m_split", "Which keeps every row of `X` with its label in `y` when shuffling?", "", "o = rng.permutation(len(X)); X[o], y[o]", ["rng.permutation(X), rng.permutation(y)", "rng.shuffle(X); rng.shuffle(y)", "np.sort(X), np.sort(y)"], "One order applied to both arrays keeps them matched; two shuffles give two different orders.")
@mcq_t("dists")
def m_dist(rng):
    case, ans = rng.choice([("the number of calls to a help line in a minute", "Poisson"), ("adult heights", "Normal"), ("how many of 30 patients respond to a drug that works for 40%", "Binomial"), ("a random arrival time within one hour, all minutes equally likely", "Uniform"), ("the time until the next customer arrives", "Exponential")])
    return finish(rng, "m_dist", f"Which distribution fits {case}?", "", ans, [d for d in ["Poisson", "Normal", "Binomial", "Uniform", "Exponential"] if d != ans][:3], "Counts per period: Poisson; successes in n tries: binomial; bell-shaped measures: normal; equally likely in a range: uniform; waiting times: exponential.")
@mcq_t("dists")
def m_rule(rng):
    k, share = rng.choice([(1, "about 68%"), (2, "about 95%"), (3, "about 99.7%")])
    return finish(rng, "m_rule", f"For a normal distribution, what share of values lies within {k} standard deviation{'s' if k > 1 else ''} of the mean?", "", share, [s for s in ["about 68%", "about 95%", "about 99.7%", "about 50%"] if s != share], "The 68–95–99.7 rule.")
@mcq_t("dists")
def m_mean(rng):
    m, s = rng.choice([120, 75, 36]), rng.choice([5, 10, 15]); setup = NP + f"x = np.random.default_rng(0).normal({m}, {s}, 100_000)"; e = "round(float(x.mean()))"
    return finish(rng, "m_mean", f"`x = rng.normal({m}, {s}, 100_000)`. Rounded to a whole number, what is `x.mean()`?", setup, run(setup, e), [repr(s), repr(m + s), repr(m * s), "0"], "With many draws the sample mean is very close to the mean you asked for.")
@mcq_t("sim")
def m_prec(rng):
    n, k = rng.choice([(1000, 10), (10_000, 10), (100, 4)]); return finish(rng, "m_prec", f"A simulation with {n:,} trials has an error of about ±e. Roughly how many trials make the error e / {k}?", "", f"{n * k * k:,}", [f"{n * k:,}", f"{n + k:,}", f"{n // k:,}"], "Error shrinks with the square root of the trials: k times more precise needs k² times as many.")
@mcq_t("sim")
def m_boot(rng):
    return finish(rng, "m_boot", "In the bootstrap, each resample is drawn how?", "", "From the data, with replacement, the same size", ["From a normal distribution with the data's mean", "From the data, without replacement, half the size", "From new data collected each time"], "Resampling the observed data with replacement shows how much a statistic would vary between samples.")
@mcq_t("sim")
def m_count(rng):
    lam, d = rng.choice([4, 5, 6]), rng.choice([6, 7, 8]); setup = NP + f"a = np.random.default_rng(0).poisson({lam}, 100_000)"; e = f"round(float((a > {d}).mean()), 2)"
    return finish(rng, "m_count", f"`a = rng.poisson({lam}, 100_000)`. Which expression estimates the share of hours with more than {d} arrivals?", setup, f"(a > {d}).mean()", [f"a.mean() > {d}", f"(a > {d}).sum()", f"np.mean(a) / {d}"], "A comparison gives True/False per trial; the mean of those is the share of True.")
@mcq_t("vectors")
def m_dot(rng):
    a, b = arr(rng, 1, 5, 3), arr(rng, 1, 5, 3); e = f"int(np.array({a}) @ np.array({b}))"
    return finish(rng, "m_dot", f"What is `{e}`?", NP, run(NP, e), [repr([x * y for x, y in zip(a, b)]), repr(sum(a) * sum(b)), repr(sum(a) + sum(b))], "The dot product multiplies matching elements and adds them up.")
@mcq_t("vectors")
def m_norm(rng):
    a = rng.choice([[3, 4], [6, 8], [5, 12], [1, 2, 2]]); b = [0] * len(a); e = rng.choice([f"float(np.linalg.norm(np.array({a})))", f"float(np.abs(np.array({a}) - np.array({b})).sum())"])
    return finish(rng, "m_norm", f"What is `{e}`?", NP, run(NP, e), [repr(float(sum(a))), repr(float(np.linalg.norm(a))), repr(float(sum(x * x for x in a)))], "norm is the square root of the sum of squares; the sum of absolute differences is the Manhattan distance.")
@mcq_t("vectors")
def m_cos(rng):
    a = arr(rng, 1, 5, 3); k = rng.choice([2, 3]); e = f"round(float(np.array({a}) @ np.array({[x * k for x in a]}) / (np.linalg.norm({a}) * np.linalg.norm({[x * k for x in a]}))), 3)"
    return finish(rng, "m_cos", f"The second vector is the first times {k}. What is their cosine similarity, rounded to 3 decimals?", NP, run(NP, e), [repr(float(k)), "0.0", repr(round(1 / k, 3))], "Cosine similarity ignores length: vectors pointing the same way give 1.")
@mcq_t("matrix")
def m_mshape(rng):
    m, n, p = rng.randint(2, 6), rng.randint(2, 6), rng.randint(2, 6); ok = rng.choice([True, False]); n2 = n if ok else n + 1; setup = NP + f"A = np.ones(({m}, {n}))\nB = np.ones(({n2}, {p}))"; e = "(A @ B).shape"
    return finish(rng, "m_mshape", f"`A` has shape ({m}, {n}), `B` has shape ({n2}, {p}). What is `(A @ B).shape`?", setup, run(setup, e), ["ValueError", repr((m, p)), repr((n, n2)), repr((m, n2, p))], "(m, n) @ (n, p) gives (m, p); the inner sizes must match.")
@mcq_t("matrix")
def m_mprod(rng):
    A = [[rng.randint(0, 3) for _ in range(2)] for _ in range(2)]; B = [[rng.randint(0, 3) for _ in range(2)] for _ in range(2)]; op = rng.choice(["@", "*"]); e = f"(np.array({A}) {op} np.array({B})).tolist()"
    other = "*" if op == "@" else "@"
    return finish(rng, "m_mprod", f"What is `{e}`?", NP, run(NP, e), [run(NP, f"(np.array({A}) {other} np.array({B})).tolist()"), run(NP, f"(np.array({B}) {op} np.array({A})).tolist()"), repr(int(np.sum(np.array(A) @ np.array(B))))], "@ combines rows of the first with columns of the second; * multiplies matching elements.")
@mcq_t("matrix")
def m_solve(rng):
    return finish(rng, "m_solve", "What is the recommended way to solve A x = b?", "", "np.linalg.solve(A, b)", ["np.linalg.inv(A) * b", "b / A", "A @ b"], "solve is faster and more accurate than an inverse, and * is not the matrix product.")

# ---------------- coding tasks ----------------
@code_t("rng")
def k_dice(rng):
    s, n = rng.randint(0, 99), rng.choice([1000, 5000])
    x = np.random.default_rng(s).integers(1, 7, n)
    return task("k_dice", "Roll a die", f"Make a generator with seed {s}, roll a six-sided die {n} times as `rolls`, and set `share_six` to the share of sixes, rounded to 3 decimals.",
                NP, "import numpy as np\n", [["int(rolls.min())", 1, "rolls should start at 1."], ["int(rolls.max())", 6, "rolls should go up to 6: integers excludes the high value."], ["share_six", round(float((x == 6).mean()), 3), "share_six is wrong: use the same seed and one call."]],
                f"rng = np.random.default_rng({s}); rolls = rng.integers(1, 7, {n})", f"import numpy as np\nrng = np.random.default_rng({s})\nrolls = rng.integers(1, 7, {n})\nshare_six = round(float((rolls == 6).mean()), 3)")
@code_t("rng")
def k_split(rng):
    n, s = rng.choice([10, 12]), rng.randint(0, 99); share = 0.75; cut = int(n * share); o = np.random.default_rng(s).permutation(n)
    return task("k_split", "A random train/test split", f"Using `rng`, make one shuffled order of the row numbers with `rng.permutation(len(X))`, apply it to both `X` and `y`, then set `X_train, y_train` to the first {cut} rows and `X_test, y_test` to the rest.",
                NP + f"X = np.arange({n * 2}).reshape({n}, 2)\ny = np.arange({n})\nrng = np.random.default_rng({s})", "", [["y_train.tolist()", o[:cut].tolist(), "y_train is wrong: one permutation, then cut."], ["X_test[:, 0].tolist()", (o[cut:] * 2).tolist(), "X_test does not match y_test."], ["len(X_train)", cut, "X_train has the wrong size."]],
                "o = rng.permutation(len(X)); X[o][:cut] ...", f"o = rng.permutation(len(X))\nX_s, y_s = X[o], y[o]\nX_train, X_test = X_s[:{cut}], X_s[{cut}:]\ny_train, y_test = y_s[:{cut}], y_s[{cut}:]")
@code_t("rng")
def k_sample(rng):
    s = rng.randint(0, 99); k = rng.randint(3, 6); x = np.random.default_rng(s).choice(np.arange(100, 130), size=k, replace=False)
    return task("k_sample", "Pick patients for an audit", f"Set `picked` to {k} different patient ids chosen from `ids` with `rng.choice(..., replace=False)`.",
                NP + f"ids = np.arange(100, 130)\nrng = np.random.default_rng({s})", "picked = ", [["sorted(picked.tolist())", sorted(x.tolist()), "picked is wrong."], ["len(set(picked.tolist()))", k, "the ids should all be different."]],
                f"rng.choice(ids, size={k}, replace=False)", f"picked = rng.choice(ids, size={k}, replace=False)")
@code_t("dists")
def k_normal(rng):
    s = rng.randint(0, 99); x = np.random.default_rng(s).normal(120, 15, 10_000)
    return task("k_normal", "Check the 68% rule", f"With `rng`, draw 10,000 blood pressures with mean 120 and sd 15 as `bp`, then set `within1` to the share between 105 and 135, rounded to 2 decimals.",
                NP + f"rng = np.random.default_rng({s})", "", [["round(float(bp.mean()))", 120, "bp should have mean about 120."], ["within1", round(float(((x > 105) & (x < 135)).mean()), 2), "within1 is wrong."]],
                "bp = rng.normal(120, 15, 10_000); ((bp > 105) & (bp < 135)).mean()", "bp = rng.normal(120, 15, 10_000)\nwithin1 = round(float(((bp > 105) & (bp < 135)).mean()), 2)")
@code_t("dists")
def k_pois(rng):
    s, lam = rng.randint(0, 99), rng.choice([3.5, 4.5, 6]); x = np.random.default_rng(s).poisson(lam, 24)
    return task("k_pois", "A day of admissions", f"With `rng`, simulate 24 hours of admissions with a Poisson average of {lam} as `adm`, then set `busiest` to the busiest hour's position and `total` to the day's total.",
                NP + f"rng = np.random.default_rng({s})", "", [["adm.tolist()", x.tolist(), "adm is wrong: one call to rng.poisson."], ["int(busiest)", int(x.argmax()), "busiest is wrong."], ["int(total)", int(x.sum()), "total is wrong."]],
                f"adm = rng.poisson({lam}, 24)", f"adm = rng.poisson({lam}, 24)\nbusiest = adm.argmax()\ntotal = adm.sum()")
@code_t("sim")
def k_wait(rng):
    s, lam, d = rng.randint(0, 99), rng.choice([4, 5, 6]), rng.choice([6, 7]); x = np.random.default_rng(s).poisson(lam, 100_000)
    return task("k_wait", "How often do patients wait?", f"With `rng`, simulate 100,000 hours of arrivals (Poisson, average {lam}). Set `p_wait` to the share of hours with more than {d} arrivals, rounded to 3 decimals.",
                NP + f"rng = np.random.default_rng({s})", "", [["p_wait", round(float((x > d).mean()), 3), "p_wait is wrong."]],
                f"a = rng.poisson({lam}, 100_000); (a > {d}).mean()", f"a = rng.poisson({lam}, 100_000)\np_wait = round(float((a > {d}).mean()), 3)")
@code_t("sim")
def k_boot(rng):
    s = rng.randint(0, 99); data = arr(rng, 5, 45, 10); g = np.random.default_rng(s); m = g.choice(data, size=(5000, 10), replace=True).mean(axis=1); lo, hi = np.percentile(m, [2.5, 97.5])
    return task("k_boot", "A bootstrap interval", "With `rng`, draw a (5000, 10) table of resamples from `wait` with replacement, set `means` to each row's mean, and `lo, hi` to the 2.5th and 97.5th percentiles of `means`, rounded to 2 decimals.",
                NP + f"wait = np.array({data})\nrng = np.random.default_rng({s})", "", [["means.shape", (5000,), "means should have one value per resample."], ["(lo, hi)", (round(float(lo), 2), round(float(hi), 2)), "lo, hi are wrong."]],
                "boot = rng.choice(wait, size=(5000, 10), replace=True); means = boot.mean(axis=1)", "boot = rng.choice(wait, size=(5000, 10), replace=True)\nmeans = boot.mean(axis=1)\nlo, hi = [round(float(v), 2) for v in np.percentile(means, [2.5, 97.5])]")
@code_t("vectors")
def k_score(rng):
    x, w = [rng.randint(0, 1) for _ in range(4)], [rng.choice([0.5, 1.0, 1.5, 2.0]) for _ in range(4)]
    return task("k_score", "A weighted score", "Set `score` to the dot product of the patient's risk factors `x` and the weights `w`, as a float.",
                NP + f"x = np.array({x})\nw = np.array({w})", "score = ", [["score", float(np.dot(x, w)), "score is wrong."]],
                "float(x @ w)", "score = float(x @ w)")
@code_t("vectors")
def k_dist(rng):
    p, q = arr(rng, 40, 90, 3), arr(rng, 40, 90, 3)
    return task("k_dist", "How far apart?", "Set `euclid` to the straight-line distance between patients `p` and `q`, and `manhattan` to the sum of absolute differences, both rounded to 2 decimals.",
                NP + f"p = np.array({p})\nq = np.array({q})", "", [["euclid", round(float(np.linalg.norm(np.array(p) - np.array(q))), 2), "euclid is wrong."], ["manhattan", float(sum(abs(a - b) for a, b in zip(p, q))), "manhattan is wrong."]],
                "np.linalg.norm(p - q); np.abs(p - q).sum()", "euclid = round(float(np.linalg.norm(p - q)), 2)\nmanhattan = round(float(np.abs(p - q).sum()), 2)")
@code_t("vectors")
def k_cos(rng):
    a, b = arr(rng, 0, 6, 4), arr(rng, 0, 6, 4)
    if not any(a): a[0] = 2
    if not any(b): b[1] = 3
    c = round(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))), 3)
    return task("k_cos", "Similar documents", "Write `cosine(a, b)`: the dot product divided by the product of the two lengths. Set `sim` to `cosine(d1, d2)` rounded to 3 decimals.",
                NP + f"d1 = np.array({a})\nd2 = np.array({b})", "def cosine(a, b):\n    pass\n", [["round(float(cosine(np.array([1, 0]), np.array([0, 1]))), 3)", 0.0, "perpendicular vectors should give 0."], ["sim", c, "sim is wrong."]],
                "a @ b / (np.linalg.norm(a) * np.linalg.norm(b))", "def cosine(a, b):\n    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))\nsim = round(float(cosine(d1, d2)), 3)")
@code_t("matrix")
def k_pred(rng):
    n = rng.randint(3, 5); X = [[1, rng.randint(50, 100)] for _ in range(n)]; w = [rng.choice([-10.0, 5.0, 20.0]), rng.choice([0.5, 0.8, 1.2])]
    return task("k_pred", "Predictions for every row", "`X` has a column of 1s and a weight column; `w` holds the intercept and slope. Set `pred` to every row's prediction with one matrix product.",
                NP + f"X = np.array({X})\nw = np.array({w})", "pred = ", [["np.round(pred, 4).tolist()", np.round(np.array(X) @ np.array(w), 4).tolist(), "pred is wrong."]],
                "X @ w", "pred = X @ w")
@code_t("matrix")
def k_solve(rng):
    a, b = rng.choice([(0.02, 0.05), (0.01, 0.06), (0.03, 0.08)]); total = rng.choice([10, 20]); target = round((a + b) / 2 * total, 3)
    A = np.array([[1, 1], [a, b]]); x = np.linalg.solve(A, [total, target])
    return task("k_solve", "Mix two solutions", f"Stock A is {a:.0%} drug and stock B is {b:.0%}. You need {total} litres with {target} litres of drug in total. Set `x` to the litres of A and B with `np.linalg.solve`, rounded to 3 decimals.",
                NP, "import numpy as np\n", [["x.tolist()", np.round(x, 3).tolist(), "x is wrong."]],
                f"np.linalg.solve(np.array([[1, 1], [{a}, {b}]]), np.array([{total}, {target}]))", f"import numpy as np\nx = np.round(np.linalg.solve(np.array([[1, 1], [{a}, {b}]]), np.array([{total}, {target}])), 3)")
@code_t("matrix")
def k_fit(rng):
    x = sorted(rng.sample(range(20, 80), 6)); y = [round(100 + 0.7 * v + rng.uniform(-4, 4), 1) for v in x]; X = np.column_stack([np.ones(6), x]); w = np.linalg.lstsq(X, y, rcond=None)[0]
    return task("k_fit", "Fit a line", "Set `X` to a column of 1s next to `age`, then `w` to the least-squares weights from `np.linalg.lstsq(X, bp, rcond=None)[0]`, rounded to 3 decimals.",
                NP + f"age = np.array({x})\nbp = np.array({y})", "", [["X.shape", (6, 2), "X should have a column of ones and the ages."], ["w.tolist()", np.round(w, 3).tolist(), "w is wrong."]],
                "X = np.column_stack([np.ones(len(age)), age])", "X = np.column_stack([np.ones(len(age)), age])\nw = np.round(np.linalg.lstsq(X, bp, rcond=None)[0], 3)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
