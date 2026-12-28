# Machine Learning lesson 12 (gradient boosting): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m

NP = "import numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
def after(setup, sol, expr): return eval(run(setup + "\n" + sol, expr))
def g3(v): return f"{v:.3g}"
def f1(v): return f"{v:.1f}"
def f2(v): return f"{v:.2f}"
def num(rng, right, cands, fmt=f2):
    """three wrong numbers, different after formatting, with a random number of them below the right one"""
    ok = []
    for c in cands:
        if fmt(c) != fmt(right) and fmt(c) not in [fmt(v) for v in ok]: ok.append(c)
    rng.shuffle(ok); lo, hi = [c for c in ok if c < right], [c for c in ok if c > right]
    k = rng.randint(max(0, 3 - len(hi)), min(3, len(lo))) if len(ok) >= 3 else len(lo); out = lo[:k] + hi[:3 - k]; s = 1
    while len(out) < 3:
        c = right + (abs(right) * .23 + .3) * s * (1 if s % 2 else -1); s += 1
        if fmt(c) not in [fmt(right)] + [fmt(v) for v in out]: out.append(c)
    return [fmt(c) for c in out]
def pick(rng, right, pool, n=3): return rng.sample([o for o in pool if o != right], n)
JOB = [("minutes of a delivery", "minutes"), ("heating cost of a home", "euros"), ("harvest of a field", "tonnes"), ("days in hospital", "days"), ("price of a used car", "euros"), ("electricity use of an office", "kWh"), ("runs of a cricket team", "runs")]

# ---------------- multiple choice ----------------
@mcq_t("errors")
def m_sum(rng):
    w, u = rng.choice(JOB); s = rng.randint(30, 90); t = [rng.choice([-1, 1]) * rng.randint(2, 14) for _ in range(3)]
    if sum(t) == 0: t[0] += 3
    r = s + sum(t); F = lambda v: f"{v:.4g}"
    return finish(rng, "m_sum", f"A boosted model predicts the {w}. The start value is {s}, and every correction is added in full. For one case the three trees give {t[0]:+d}, {t[1]:+d} and {t[2]:+d}. What is the prediction?", "", F(r),
                  num(rng, r, [s + sum(t) / 3, s + t[2], s + sum(map(abs, t)), s - sum(t), s + t[0], s], F), "The prediction is the sum of the start value and all corrections.")
@mcq_t("errors")
def m_round(rng):
    a = sorted(rng.sample(range(5, 30), 2)); b = sorted(rng.sample(range(32, 70), 2)); y = a + b; m = sum(y) / 4; side = rng.random() < .5; g = a if side else b; r = sum(g) / 2; F = lambda v: f"{v:g}"
    return finish(rng, "m_round", f"Four outcomes are {y[0]}, {y[1]}, {y[2]} and {y[3]}. The start value is their mean, {m:g}. The first stump separates the first two from the last two, and its correction is added in full. What does the model now predict for the {'first' if side else 'third'} case?", "", F(r),
                  num(rng, r, [r - m, m, g[0], g[1], 2 * m - r, sum(y[:3]) / 3 if side else m + r], F), f"The mean residual of this side is {r - m:g}, and {m:g} {'−' if r < m else '+'} {abs(r - m):g} = {r:g}.")
@mcq_t("errors")
def m_interact(rng):
    I = [("a discount raises sales, but only at weekends", 1), ("rain slows down bicycles, but not trains", 1), ("fertiliser helps on dry fields and harms wet ones", 1), ("a second driver saves time only on long trips", 1), ("heat is a problem only for old machines", 1),
         ("each floor adds the same rent in every district", 0), ("rain adds five minutes to every trip, long or short", 0), ("each year of age lowers the price by the same amount for all brands", 0), ("a sunny day adds the same sales in every shop", 0), ("each stop adds three minutes at any hour", 0), ("night work tires new staff, but not experienced staff", 1), ("salt lowers the harvest only on clay soil", 1), ("each extra passenger adds the same fuel on every route", 0), ("each kilometre adds two euros at any time of day", 0)]
    s, inter = rng.choice(I); yes, no = "No: the effect of one column depends on another", rng.choice(["Yes: the effects simply add up", "Yes: each column has its own separate effect"])
    return finish(rng, "m_interact", f"In the data, **{s}**. Can a boosted model that consists only of stumps describe this?", "", yes if inter else no, [no if inter else yes, "No: stumps can only be used for yes or no outcomes", rng.choice(["Yes, but only with a learning rate of 1", "Yes, if the columns are scaled first"])],
                  "A sum of stumps adds one separate effect for each column. An effect that depends on a second column needs at least two questions on a path.")
@mcq_t("errors")
def m_versus(rng):
    T = ["Each tree is trained on the errors left by the trees before it", "The trees must be trained one after another", "The outputs of the trees are added up", "Too many trees can make it overfit", "The single trees are usually small"]
    W = ["Each tree is trained on its own random sample, independently", "The trees vote, and the most common answer wins", "The trees can all be trained at the same time", "The single trees are usually grown to full depth", "The final prediction is the mean of the trees", "It mainly lowers the variance of deep trees"]
    a = rng.choice(T); return finish(rng, "m_versus", f"Which statement describes **{'gradient boosting' }** and not a random forest?", "", a, rng.sample(W, 3), "Boosting adds small trees one after another, each trained on what is still wrong. A forest averages deep trees that are trained independently.")
@mcq_t("errors")
def m_learn(rng):
    w, u = rng.choice(JOB); y, p = rng.randint(20, 90), 0
    while p in (0, y) or abs(p - y) < 3: p = y + rng.randint(-18, 18)
    r = y - p; F = lambda v: f"{v:+d}"
    return finish(rng, "m_learn", f"The outcome is the {w}. For one training row the real value is {y} {u}, and the model so far predicts {p}. With squared error, which value is the target for the next tree?", "", F(r), num(rng, r, [-r, y, 0, r - rng.randint(4, 9), 2 * r, -p, r // 2 - 1], F), f"The next tree is trained on the residual: {y} − {p}.")
@mcq_t("errors")
def m_bug(rng):
    n = rng.choice([50, 80, 100, 200, 300]); d = rng.choice([1, 2, 3]); L = ["pred = np.full(len(y), y.mean())", f"for k in range({n}):", "    r = y - pred", f"    tree = DecisionTreeRegressor(max_depth={d}).fit(X, r)", "    pred = pred + 0.1 * tree.predict(X)"]
    B = [(3, L[3].replace("X, r", "X, y"), "The trees are trained on the outcome, not on the residuals"), (2, "    r = pred - y", "The sign of the residuals is wrong"), (4, "    pred = 0.1 * tree.predict(X)", "The new tree replaces the model; it is not added to it"), (2, "    r = y - y.mean()", "The residuals never change, since they ignore the present model")]
    i, line, a = rng.choice(B); L[i] = line
    return finish(rng, "m_bug", "This program should do gradient boosting for squared error. What is wrong?", "\n".join(L), a, [b[2] for b in B if b[2] != a], "In each round: residual = y − present prediction, train a small tree on it, and add a part of its output to the present prediction.")

@mcq_t("rate")
def m_left(rng):
    r0 = rng.choice([20, 40, 50, 60, 80, 100]); v = rng.choice([.1, .2, .3, .5]); k = rng.randint(2, 3); r = r0 * (1 - v) ** k
    return finish(rng, "m_left", f"A row has a residual of {r0}. In each round, its leaf predicts exactly the present residual. The learning rate is {v}. What is the residual after {k} rounds?", "", g3(r), num(rng, r, [r0 * v ** k, r0 * (1 - v * k), r0 * (1 - v), r0 * (1 - v) ** (k + 1), r0 * v * k, r0 / (k + 1)], g3), f"Each round leaves the part 1 − {v}: {r0} × {1 - v:g}^{k}.")
@mcq_t("rate")
def m_rated(rng):
    w, u = rng.choice(JOB); s = rng.randint(30, 90); t = [rng.choice([-1, 1, 1]) * rng.randint(4, 30) for _ in range(3)]; v = rng.choice([.1, .2, .5]); t[2] += sum(t) == 0; r = s + v * sum(t)
    return finish(rng, "m_rated", f"A model for the {w} has the start value {s} and the learning rate {v}. For one case, its three trees give {t[0]}, {t[1]} and {t[2]}. What is the prediction?", "", f1(r), num(rng, r, [s + sum(t), v * (s + sum(t)), s + v * sum(t) / 3, s + v * t[2], s - v * sum(t), s + v * sum(map(abs, t)), s + sum(t) / 3], f1), f"{s} + {v} × ({' + '.join(map(str, t))}).")
@mcq_t("rate")
def m_patience(rng):
    while True:
        e = [round(9 - i * .9 + rng.uniform(-.5, 1.1), 1) if i < 5 else round(5.4 + rng.uniform(-.6, 1.3), 1) for i in range(10)]; p = rng.choice([2, 3]); b = 0; w = 0; stop = None
        for i in range(1, 10):
            if e[i] < e[b]: b, w = i, 0
            else:
                w += 1
                if w == p: stop = i; break
        if stop and len(set(e)) == 10 and b >= 1: break
    F = lambda v: f"{v:.0f}"
    return finish(rng, "m_patience", f"These are the validation errors after 1, 2, 3 ... trees. The patience is {p}. How many trees does early stopping keep?", "errors = " + str(e), F(b + 1), num(rng, b + 1, [stop + 1, 10, max(1, b), max(1, b - 1), b + 2, stop + 2], F), f"Tree {b + 1} is the lowest value ({e[b]}) before {p} rounds in a row without a new lowest value.")
@mcq_t("rate")
def m_choose(rng):
    R = rng.sample([(1.0, 20), (1.0, 300), (.3, 60), (.1, 150), (.05, 300), (.02, 700), (.02, 100)], 4); va = [round(v, 2) for v in sorted(rng.sample([4 + .13 * i for i in range(1, 16)], 4))]; tr = [round(v, 2) for v in sorted(rng.sample([1 + .17 * i for i in range(14)], 4))]
    o = list(range(4)); rng.shuffle(o); q = o[:]
    while q[o.index(0)] == 0: rng.shuffle(q)
    name = [f"rate {a:g} with {b} trees" for a, b in R]; t = "\n".join(f"{n:24} training {tr[q[i]]:.2f}   validation {va[o[i]]:.2f}" for i, n in enumerate(name)); a = name[o.index(0)]
    return finish(rng, "m_choose", "Four boosted models, average miss in minutes. Which one do you take to the final test?", t, a, [n for n in name if n != a], "The validation error decides. A low training error can simply mean that the model has learned noise.")
@mcq_t("rate")
def m_auto(rng):
    n = rng.choice([800, 2500, 4000, 7000, 9000]); it = rng.choice([300, 500, 800, 1200, 2000]); on = rng.random() < .5; F = lambda v: f"{v:,}"
    X = [f"All {F(it)}, since the table is too small for it to stop", "Fewer, if the validation score stops improving earlier"]; a = X[on]
    return finish(rng, "m_auto", f"You train `HistGradientBoostingRegressor(max_iter={it}{', early_stopping=True' if on else ''})` on {F(n)} rows. How many trees does it build?", "", a, [X[1 - on], "Always 100, because this is the default number of the class", f"{F(n)}, one tree for each training row"],
                  "The default, early_stopping='auto', is active only for more than 10,000 rows. With early_stopping=True it works for any size.")
@mcq_t("rate")
def m_diagnose(rng):
    k = rng.choice([100, 200, 400]); a, b, c = round(rng.uniform(5, 7), 1), round(rng.uniform(7.5, 9), 1), round(rng.uniform(1, 2.5), 1)
    few = rng.random() < .5; u = rng.choice(["minutes", "euros", "days", "kWh"])
    q = (f"After {k} trees the training error is {b - .3:.1f} {u} and the validation error is {b}. Both are still falling." if few else f"The validation error was lowest at tree {k // 4} ({a} {u}). At tree {k} it is {b}, while the training error has fallen to {c}.")
    r = "Allow more trees" if few else "Keep fewer trees"; return finish(rng, "m_diagnose", q + " What should you do?", "", r, ["Keep fewer trees" if few else "Allow more trees", "Scale the columns", "Remove the validation rows and train again"], "While both errors fall, the model is still learning. When only the training error falls, the later trees learn noise.")
@mcq_t("rate")
def m_valid(rng):
    S = [("sales of the last three years, to predict next month", "The latest months"), ("1,200 patients with several visits each, to predict for new patients", "Some patients, with all their visits"), ("80 machines with a reading every hour, to predict for new machines", "Some machines, with all their readings"), ("one row per customer, in random order, all from the same week", "A random part of the rows"),
         ("daily energy use since 2015, to predict next winter", "The latest months"), ("60 schools with many pupils each, to predict for new schools", "Some schools, with all their pupils"), ("one row per flat, collected in the same month", "A random part of the rows"), ("hourly calls at a help desk, to predict next week", "The latest weeks"), ("300 students with ten tests each, to predict for new students", "Some students, with all their tests"), ("hourly bike rentals of two years, to predict next month", "The latest months"), ("one row per order, mixed, all from the same day", "A random part of the rows")]
    s, a = rng.choice(S); pool = ["The latest months", "Some patients, with all their visits", "A random part of the rows", "The rows with the largest errors", "The same rows as in training", "The test rows, because they are new"]
    bad = [o for o in pool if o != a and not (a.startswith("Some") and o.startswith("Some")) and not (a.startswith("The latest") and o.startswith("The latest"))]
    if a == "A random part of the rows": bad = [o for o in bad if "latest" not in o and "patients" not in o] + ["The first rows that a user complains about"]
    elif not a.startswith("Some"): bad = [o for o in bad if "patients" not in o]
    return finish(rng, "m_valid", f"The data: **{s}**. Which rows should choose the number of trees?", "", a, rng.sample(bad, 3), "The validation rows should be as new to the model as the cases it will meet later: later in time, or from groups it has not seen.")

@mcq_t("gradient")
def m_push(rng):
    y, f = rng.sample(range(10, 60), 2); L = rng.choice(["squared", "absolute", "q"]); q = rng.choice([.7, .8, .9]); d = y - f
    if abs(d) < 2: d = 5; f = y - 5
    r = d if L == "squared" else (1 if d > 0 else -1) if L == "absolute" else (q if d > 0 else round(q - 1, 1)); name = {"squared": "½ × (y − F)²", "absolute": "the absolute error |y − F|".replace("|", ""), "q": f"the {q} quantile loss"}[L]; F = lambda v: f"{v:+g}"
    return finish(rng, "m_push", f"The real value is y = {y}, and the prediction is F = {f}. The loss is **{name}**. What is the pseudo-residual (minus the slope of the loss)?", "", F(r), num(rng, r, [d, -d, 1, -1, q, round(q - 1, 1), -q, d / 2], F), "Squared error: y − F. Absolute error: +1 or −1. Quantile loss: q if y is above F, otherwise q − 1.")
@mcq_t("gradient")
def m_leaf(rng):
    p = rng.choice([.2, .25, .4, .5, .6, .8]); n = rng.randint(4, 10); k = rng.randint(1, n - 1)
    if abs(k - n * p) < .05: k = k + 1 if k < n - 1 else k - 1
    r = (k - n * p) / (n * p * (1 - p))
    return finish(rng, "m_leaf", f"A leaf holds {n} customers. The present chance is {p} for each of them, and {k} of them have y = 1. What is the leaf value for log loss, in log odds, without a penalty?", "", f"{r:+.2f}", num(rng, r, [(k - n * p) / n, k / n, -r, k - n * p, (k - n * p) / (p * (1 - p)), _m.log(k / (n - k)), k / n - p + 1], lambda v: f"{v:+.2f}"), f"Σ(y − p) ÷ Σ p(1 − p) = {k - n * p:.2f} ÷ {n * p * (1 - p):.2f}.")
@mcq_t("gradient")
def m_loss(rng):
    S = [("A courier wants a time that is long enough in 90% of the trips", "Quantile loss"), ("A canteen loses four times as much with one meal too few as with one too many", "Quantile loss"), ("An energy company needs a reserve that is enough on 19 of 20 days", "Quantile loss"), ("A bank needs the chance that a customer leaves", "Log loss"), ("A clinic needs the chance that a patient misses the visit", "Log loss"), ("A factory needs the chance that a part is faulty", "Log loss"),
         ("Repair times have a few extreme values, and the typical time is wanted", "Absolute error"), ("House prices contain some typing errors, and the median is wanted", "Absolute error"), ("Trip times are recorded with a few absurd values, and a middle value is wanted", "Absolute error"), ("The monthly total is planned from the mean cost per home, and there are no extreme values", "Squared error"), ("The mean harvest per field is needed, and the errors are evenly spread", "Squared error"), ("The mean energy use per day is needed, and large misses are much worse than small ones", "Squared error")]
    s, a = rng.choice(S); lead = rng.choice(["Which loss fits best?", "Which loss should the trees reduce?"])
    return finish(rng, "m_loss", f"{s}. {lead}", "", a, ["Quantile loss with q = 0.9" if o == "Quantile loss" and a == "Absolute error" else o for o in ["Quantile loss", "Log loss", "Absolute error", "Squared error"] if o != a], "Squared error leads to the mean, absolute error to the median, quantile loss to a limit that is enough in a chosen share of cases, and log loss to chances.")
@mcq_t("gradient")
def m_cost(rng):
    few, many = rng.sample([1, 2, 3, 4, 5, 6, 8, 9], 2); w = rng.choice(["meal", "seat", "nurse shift", "loaf of bread", "rental car", "litre of milk"]); r = few / (few + many)
    return finish(rng, "m_cost", f"One {w} too few costs {few} euros, and one too many costs {many}. Which quantile of the demand should the model predict?", "", f2(r), num(rng, r, [many / (few + many), .5, .95, r / 2, (1 + r) / 2, min(few, many) / max(few, many)], f2), f"Cost of too few ÷ sum of both costs = {few} ÷ {few + many}.")
@mcq_t("gradient")
def m_odds(rng):
    f = rng.choice([-1.5, -1, -.5, 0, .5, 1]); s = rng.choice([-3, -2, 2, 3, 4]); v = rng.choice([.1, .2, .5]); r = 1 / (1 + _m.exp(-(f + v * s))); p = 1 / (1 + _m.exp(-f)); sg = lambda z: 1 / (1 + _m.exp(-z))
    return finish(rng, "m_odds", f"A classifier has F = {f:g} (log odds) for a customer. The next leaf gives {s:+d}, and the learning rate is {v}. What is the new chance?", "", f2(r), num(rng, r, [p, sg(f + s), sg(-(f + v * s)), min(.99, max(.01, p + v * s)), sg(v * s), sg(f - v * s)], f2), f"F = {f:g} + {v} × {s} = {f + v * s:g}. The sigmoid turns it into a chance.")
@mcq_t("gradient")
def m_cover(rng):
    q = rng.choice([80, 90, 95]); n = rng.choice([200, 400, 500, 1000]); d = rng.choice([-12, -9, 0, 0, 9] if q < 90 else [-12, -9, 0, 0]); h = round(n * (q + d) / 100); real = h / n
    C = ["The promise holds on these rows; keep checking it", "The promised times are longer than necessary", "The promise fails too often; adjust it with new rows"]; a = C[(d > 0) - (d < 0)]
    return finish(rng, "m_cover", f"A model predicts the {q / 100:g} quantile of the delivery time. Of {n} new deliveries, {h} arrived within the predicted time. What do you conclude?", "", a, [c for c in C if c != a] + [rng.choice([f"The model is wrong in {q}% of the cases", "A quantile model always keeps its promise, so the count is wrong"])], f"The share is {h} ÷ {n} = {real:.0%}, and the goal is {q}%. A quantile model does not guarantee its share on new data.")
@mcq_t("gradient")
def m_logbug(rng):
    v = rng.choice([.05, .1, .2]); n = rng.choice([50, 100, 200]); d = rng.choice([1, 2, 3]); L = ["F = np.full(len(y), np.log(y.mean() / (1 - y.mean())))", f"for k in range({n}):", "    p = 1 / (1 + np.exp(-F))", f"    tree = DecisionTreeRegressor(max_depth={d}).fit(X, y - p)", f"    F = F + {v} * leaf_steps(tree, y, p)", "chance = 1 / (1 + np.exp(-F))"]
    B = [(3, L[3].replace("y - p", "y - F"), "The trees compare y with log odds, not with a chance"), (5, "chance = F", "The result is in log odds, and the last sigmoid is missing"), (0, "F = np.full(len(y), y.mean())", "The start is a chance, but F must be in log odds"), (3, L[3].replace("y - p", "p - y"), "The trees push every chance in the wrong direction")]
    i, line, a = rng.choice(B); L[i] = line
    return finish(rng, "m_logbug", "This program should boost trees with log loss. `leaf_steps` is correct. What is wrong?", "\n".join(L), a, [b[2] for b in B if b[2] != a], "F is in log odds from start to end, p is the sigmoid of F, and each tree learns y − p.")

@mcq_t("modern")
def m_bins(rng):
    n = rng.choice([12, 24, 60, 100, 5000, 80000, 2000000]); b = rng.choice([16, 32, 64, 128, 255]); r = min(n, b) - 1; F = lambda v: f"{v:,.0f}"
    return finish(rng, "m_bins", f"A column has {F(n)} different values. The model uses at most {b} bins. How many limits can it test for this column in one node, at most?", "", F(r), num(rng, r, [max(n, b) - 1, max(n, b), b * 2, r // 2, r * 3 // 4, n * b], F), f"Only the borders between neighbouring groups are tested. There are at most {min(n, b)} groups here.")
@mcq_t("modern")
def m_lambda(rng):
    n, m, l = rng.choice([1, 2, 4, 5, 10, 20, 40]), rng.choice([-12, -8, 6, 10, 15, 18]), rng.choice([1, 5, 10]); r = n * m / (n + l)
    return finish(rng, "m_lambda", f"A leaf holds {n} row{'s' * (n > 1)} with a mean residual of {m}. The loss is squared error and lambda is {l}. What is the value of the leaf?", "", g3(r), num(rng, r, [m, m / l, m - l, n * m / l, m / (n + l), m * l / (n + l), n * m / (n + 2 * l)], g3), f"Sum of the residuals ÷ (rows + lambda) = {n * m} ÷ {n + l}.")
@mcq_t("modern")
def m_border(rng):
    ed = [5, 10, 15, 20]
    while True:
        G = [rng.randint(-20, 20) for _ in range(5)]; n = [rng.randint(2, 9) for _ in range(5)]; T, N = sum(G), sum(n); s = sorted(((sum(G[:i]) ** 2 / sum(n[:i]) + (T - sum(G[:i])) ** 2 / (N - sum(n[:i])), ed[i - 1]) for i in range(1, 5)), reverse=True)
        if s[0][0] > s[1][0] * 1.1 + 1: break
    t = "bin (km)     0-5  5-10 10-15 15-20 20-25\nR         " + "".join(f"{v:6d}" for v in G) + "\nn         " + "".join(f"{v:6d}" for v in n)
    return finish(rng, "m_border", "R is the sum of the residuals and n is the number of rows in each bin. Which border has the largest R² ÷ n on the left plus R² ÷ n on the right?", t, f"km ≤ {s[0][1]}", [f"km ≤ {v}" for v in ed if v != s[0][1]], f"The value is {s[0][0]:.1f} at {s[0][1]} km. The next best is {s[1][0]:.1f} at {s[1][1]} km.")
@mcq_t("modern")
def m_treat(rng):
    c, k = rng.choice([("district", 40), ("shop", 120), ("supplier", 60), ("product group", 25), ("hospital ward", 18)]); S = [(f"the column “{c}” with {k} codes (1 to {k}) and no natural order", "Declare it as a category"), (f"a column in which {k // 3 + 5}% of the values are missing", "Leave the gaps; the model chooses a side for them"), (f"income in euros next to age in years, for {k * 100:,} people", "Nothing; only the order of the values matters"), (f"a customer number that is different in each of the {k * 100:,} rows", "Remove it before training")]
    s, a = rng.choice(S); return finish(rng, "m_treat", f"You use `HistGradientBoosting`. What should you do with **{s}**?", "", a, [o for _, o in S if o != a], "Categories must be declared, missing values can stay, scaling is not needed, and an identifier says nothing about new cases.")
@mcq_t("modern")
def m_library(rng):
    S = [("replaces a category by a mean outcome taken only from earlier rows in a random order", "CatBoost"), ("asks the same question in all nodes of one level of a tree", "CatBoost"), ("was built to avoid that a row's own outcome leaks into its features", "CatBoost"), ("is part of scikit-learn, uses at most 255 bins and takes missing values", "HistGradientBoosting"), ("has the settings `max_iter` and `l2_regularization`", "HistGradientBoosting"), ("has the setting `num_leaves` and grows trees leaf by leaf", "LightGBM"), ("inspired the histogram classes of scikit-learn", "LightGBM"), ("charges a price gamma for each new leaf, next to the penalty lambda", "XGBoost")]
    s, a = rng.choice(S); lead = rng.choice(["Which library or class", "A colleague describes a tool that", "Which of these"]); q = f"{lead} **{s}**{'. What is it' if lead.startswith('A') else ''}?"
    return finish(rng, "m_library", q, "", a, [o for o in ["CatBoost", "HistGradientBoosting", "LightGBM", "XGBoost"] if o != a], "All four are gradient boosting with trees. They differ in how they treat categories, how they grow trees and what their settings are called.")
@mcq_t("modern")
def m_names(rng):
    R = [("the step size", "learning_rate", .05), ("the number of trees", "max_iter", 400), ("the size of each tree", "max_leaf_nodes", 15), ("the smallest number of rows in a leaf", "min_samples_leaf", 50), ("the penalty on leaf values", "l2_regularization", 5), ("the random part of the columns", "max_features", .5)]
    p, a, v = rng.choice(R); v = v * rng.choice([1, 2]); G = lambda x: f"{x:g}"
    return finish(rng, "m_names", f"In `HistGradientBoostingRegressor`, you want to set **{p}** to {G(v)}. What do you write?", "", f"{a}={G(v)}", [f"{o}={G(v)}" for o in pick(rng, a, [r[1] for r in R])], "The names of the settings say what they limit: rounds (max_iter), leaves (max_leaf_nodes), rows in a leaf (min_samples_leaf).")
@mcq_t("modern")
def m_leak(rng):
    c, o = rng.choice([("district", "rent"), ("shop", "sales"), ("driver", "minutes"), ("ward", "days"), ("supplier", "faults")]); L = [f"train['code'] = train.groupby('{c}')['{o}'].mean()[train['{c}']].to_numpy()", "model = HistGradientBoostingRegressor(random_state=0)", f"model.fit(train[['code', 'size']], train['{o}'])"]; two = rng.random() < .4
    if two: L[0] = f"every = pd.concat([train, test])\ntrain['code'] = every.groupby('{c}')['{o}'].mean()[train['{c}']].to_numpy()"
    a = "The outcomes of the test rows are used in training" if two else "Each row's own outcome is hidden in its feature"
    return finish(rng, "m_leak", f"Some values of `{c}` have only two or three rows. What is the main problem in this program?", "\n".join(L), a, [f"The column `{c}` must be scaled before training", "Boosting cannot use a mean as a feature", rng.choice(["The number of trees must match the number of groups in the column", "The groups should have been sorted by their names first"])],
                  "A mean outcome per category must be computed without the row itself, and never from test rows. CatBoost does this with a random order; out-of-fold means are another way (lesson 5).")

@mcq_t("work")
def m_next(rng):
    a, b = rng.choice([(.1, .05), (.1, .03), (.2, .1), (.05, .1), (.05, .025)]); n = rng.choice([120, 180, 240, 300]); r = n * a / b; F = lambda v: f"about {v:.0f}"
    return finish(rng, "m_next", f"With a learning rate of {a}, early stopping keeps {n} trees. You change the rate to {b} and keep everything else. What number of trees do you expect as a first guess?", "", F(r), num(rng, r, [n, n * b / a, n * (a / b) ** 2, r * 3, r / 4, n + 10], F), f"The product of rate and trees stays roughly the same: {n} × {a} ÷ {b}. Then let early stopping choose.")
@mcq_t("work")
def m_model(rng):
    n = rng.choice([60, 80, 90, 120]); N = rng.choice([20, 50, 80]); S = [(f"{n} rows, steady effects, and a doctor wants to see one number for each factor", "A linear model"), (f"{n} fields, and the harvest rises evenly with rainfall", "A linear model"), (f"{N},000 orders with many interactions, and time to tune with validation data", "Gradient boosting"), (f"{N},000 trips where the effect of rain depends on the hour, and a team that watches the validation error", "Gradient boosting"),
        (f"{N},000 X-ray images", "A neural network"), (f"{N},000 photos of leaves with a disease or without", "A neural network"), (f"{N // 10},000 rows, no steady pattern, and no time to tune anything", "A random forest"), (f"{N // 10},000 machines with jumps and limits, and a first result is needed today without tuning", "A random forest")]
    s, a = rng.choice(S); return finish(rng, "m_model", f"Which model would you try first? **{s[0].upper() + s[1:]}.**", "", a, [o for o in ["A linear model", "Gradient boosting", "A neural network", "A random forest"] if o != a], "Few rows and steady effects suit a line. A forest works well without tuning. Boosting is worth the care with many rows and interactions. Images suit neural networks.")
@mcq_t("work")
def m_mono(rng):
    T = ["The price of a home may only rise with its size", "Delivery time may only rise with the distance", "The price of a car may only fall with its kilometres", "The insurance price may only fall with a higher excess", "Heating use may only fall with thicker insulation", "The chance of a repaid loan may only fall with more debt", "The fuel used on a trip may only rise with the load", "The delivery price may only rise with the weight of the parcel"]
    W = ["Health risk may only rise with body temperature", "Harvest may only rise with the amount of water", "Comfort may only rise with the room temperature", "Sales may only rise with the month number", "Traffic may only rise with the hour of the day", "The effect of a medicine may only rise with its dose", "Rent may only rise with the district number", "Exam results may only rise with the hours of study per day, up to 24"]
    return finish(rng, "m_mono", "For which rule is a monotonic constraint sensible, if all other columns stay the same?", "", rng.choice(T), rng.sample(W, 3), "The rule must be true over the whole range. Many effects go up and then down, and codes or calendar numbers have no direction.")
@mcq_t("work")
def m_beyond(rng):
    hi = rng.choice([10, 20, 25, 40]); q = hi * rng.choice([2, 3, 4]); per = rng.choice([2, 3, 4]); s = rng.choice([5, 10, 15]); r = s + per * hi - per; F = lambda v: f"about {v:.0f} minutes"
    return finish(rng, "m_beyond", f"In the training data, trips are up to {hi} km long, and the time is close to {s} + {per} × km. A boosted model gets a trip of {q} km. What does it predict?", "", F(r), num(rng, r, [s + per * q, s, r / 2, r * 2.5, s + per * q / 2 if q > 2 * hi + 1 else per * q * 1.5, r * .3], F), f"All trees use their last leaf, so the answer is that of the longest training trips, near {hi} km.")
@mcq_t("work")
def m_honest(rng):
    tr, va, te, b = round(rng.uniform(1, 3), 1), round(rng.uniform(4, 5), 1), 0, round(rng.uniform(9, 14), 1); te = round(va + rng.choice([-.6, -.4, -.2, .3, .5, .8]), 1); u = rng.choice(["minutes", "days", "euros"]); k = rng.choice([20, 40, 60, 100]); F = lambda v: f"{v:.1f} {u}"
    L = [("training rows", tr), ("validation rows (chose the best of the settings)", va), ("test rows (used once, at the end)", te), ("test rows, always the mean", b)]
    return finish(rng, "m_honest", f"You tried {k} settings. Which number do you give the manager as the expected miss of the final model?", "\n".join(f"{n:50} {v:5.1f}" for n, v in L), F(te), [F(v) for v in (tr, va, b)], "Only the test rows made no choice and took no part in training. The mean is the baseline, not the model.")
@mcq_t("work")
def m_dirty(rng):
    p = rng.choice([1, 2, 3, 4]); w, bad = rng.choice([("delivery times", "ten times too long"), ("prices", "typed with one zero too many"), ("meter readings", "sent as 9999"), ("lengths of stay", "typed in hours, not days")]); s = rng.randint(4, 6); big = rng.randint(11, 19)
    ask, a = rng.choice([("What is the best plan?", "Repair the labels, and compare with absolute error"), ("The wrong rows cannot be found any more. What helps most?", "Absolute error, which gives every row the same push"), ("Why does the model suffer so much?", "Huge residuals of a few rows attract tree after tree")])
    if ask.startswith("Why"): return finish(rng, "m_dirty", f"About {p}% of the training {w} are {bad}. With squared error, the miss on clean test data rises from {s} to {big}. {ask}", "", a, rng.sample(["The start value is the median of the outcomes", "Wrong labels make the learning rate too small", "The trees skip every row that has a large residual", "The columns must be scaled again after each wrong label"], 3), "Squared error pushes in proportion to the residual, so a few absurd rows lead the next trees.")
    return finish(rng, "m_dirty", f"About {p}% of the training {w} are {bad}. With squared error, the miss on clean test data rises from {s} to {big}. {ask}", "", a, rng.sample(["Add more trees, so that the wrong rows are fitted better", "Raise the learning rate, so that the wrong rows are finished sooner", "Use deeper trees to separate the wrong rows", "Scale the outcome to the range from 0 to 1", "Give the wrong rows a larger weight"], 3), "Squared error runs after huge residuals tree by tree. Absolute error gives every row the same push, but correct labels are the real cure.")
@mcq_t("work")
def m_report(rng):
    k = rng.choice([15, 30, 50, 80]); m = round(rng.uniform(3, 6), 1); n = rng.choice([300, 500, 900]); S = [(f"We compared {k} settings on the test data, and the best one misses by {m}.", "The test data chose the setting"), (f"The model misses by {m} on the {n} rows that it was trained on.", "The error comes from the training rows"), (f"Each of our {n} patients has about ten rows. A random split of the rows gave a miss of {m}.", "The same patients are in training and test"), (f"The model misses by {m} on {n} new rows, so it is excellent.", "There is no comparison with a baseline")]
    s, a = rng.choice(S); return finish(rng, "m_report", f"A report says: “{s}” What is the main problem?", "", a, [o for _, o in S if o != a], "An honest report uses new rows that chose nothing, keeps groups on one side, and shows the baseline.")

# ---------------- coding ----------------
def toy(rng, n=None):
    n = n or rng.randint(8, 12); x = rng.sample(range(1, 40), n); c = sorted(x)[n // 2]; return x, [rng.randint(8, 18) + (rng.randint(12, 24) if v > c else 0) + v // 4 for v in x]
STUMP = "def stump(x, r):\n    v = np.unique(x); best = None\n    for t in (v[1:] + v[:-1]) / 2:\n        m = x <= t\n        s = round(((r[m] - r[m].mean()) ** 2).sum() + ((r[~m] - r[~m].mean()) ** 2).sum(), 6)\n        if best is None or s < best[0]: best = (s, t, r[m].mean(), r[~m].mean())\n    return best[1:]"
@code_t("errors")
def k_round(rng):
    x, y = toy(rng); s = sorted(x); i = rng.randint(2, len(s) - 3); t = (s[i] + s[i + 1]) / 2; setup = NP + f"x = np.array({x})\ny = np.array({y})\nlimit = {t}"
    sol = "r = y - y.mean()\nyes = x <= limit\npred = y.mean() + np.where(yes, r[yes].mean(), r[~yes].mean())\nsse = round(((y - pred) ** 2).sum(), 2)\npred = pred.round(2)"
    return task("k_round", "One round of boosting", "Start with the mean of `y`. A stump asks `x <= limit`, and each side predicts its mean residual. Add its output in full. Set `pred` to the new predictions, rounded to 2, and `sse` to the sum of squared residuals of the unrounded predictions, rounded to 2.", setup, "pred = \nsse = ",
                [["[float(v) for v in pred]", after(setup, sol, "[float(v) for v in pred]"), "pred is wrong."], ["float(sse)", after(setup, sol, "float(sse)"), "sse is wrong."]], "r = y - y.mean(); np.where(yes, r[yes].mean(), r[~yes].mean())", sol)
@code_t("errors")
def k_stump(rng):
    x, y = toy(rng); m = rng.choice([1, 2, 3]); p = [v + rng.randint(-9, 9) for v in y]; setup = NP + f"x = np.array({x})\ny = np.array({y})\npred = np.array({p})   # the model so far"
    sol = f"r = y - pred\nv = np.unique(x)\nbest = None\nfor t in (v[1:] + v[:-1]) / 2:\n    yes = x <= t\n    if min(yes.sum(), (~yes).sum()) < {m}: continue\n    s = round(((r[yes] - r[yes].mean()) ** 2).sum() + ((r[~yes] - r[~yes].mean()) ** 2).sum(), 6)\n    if best is None or s < best[0]: best = (s, t)\nlimit = best[1]\nsteps = [round(r[x <= limit].mean(), 3), round(r[x > limit].mean(), 3)]"
    return task("k_stump", "The best stump for the errors", f"Find the best question for the residuals `y - pred`. Test every limit halfway between neighbouring values of `x`; both sides keep at least {m} row{'s' * (m > 1)}. Set `limit` to the one with the smallest total SSE (rounded to 6 before you compare; ties: the smallest limit) and `steps` to the mean residuals of the yes side and the no side, rounded to 3.", setup, "limit = \nsteps = ",
                [["float(limit)", after(setup, sol, "float(limit)"), "limit is wrong: use the residuals, not y."], ["[float(v) for v in steps]", after(setup, sol, "[float(v) for v in steps]"), "steps is wrong."]], "v = np.unique(x); (v[1:] + v[:-1]) / 2", sol)
@code_t("errors")
def k_loop(rng):
    x, y = toy(rng); k = rng.randint(3, 6); setup = NP + f"x = np.array({x})\ny = np.array({y})\n" + STUMP; sol = f"pred = np.full(len(y), y.mean())\nsse = []\nfor _ in range({k}):\n    t, a, b = stump(x, y - pred)\n    pred = pred + np.where(x <= t, a, b)\n    sse.append(round(((y - pred) ** 2).sum(), 2))"
    return task("k_loop", "Several rounds", f"`stump(x, r)` is given and returns `(limit, value for x <= limit, value for the others)`. Start with the mean of `y`, do {k} rounds and add each stump in full. Set `sse` to the list of the sums of squared residuals after each round, rounded to 2.", setup, "sse = []",
                [["[float(v) for v in sse]", after(setup, sol, "[float(v) for v in sse]"), "sse is wrong: train each stump on the present residuals."]], "t, a, b = stump(x, y - pred)", sol)
@code_t("errors")
def k_fix1(rng):
    x, y = toy(rng); k = rng.randint(3, 5); setup = NP + f"x = np.array({x})\ny = np.array({y})\n" + STUMP; sol = f"pred = np.full(len(y), y.mean())\nfor _ in range({k}):\n    t, a, b = stump(x, y - pred)\n    pred = pred + np.where(x <= t, a, b)\npred = pred.round(3)"
    bad = rng.choice([sol.replace("stump(x, y - pred)", "stump(x, y)"), sol.replace("stump(x, y - pred)", "stump(x, pred - y)"), sol.replace("pred = pred + np.where", "pred = np.where")])
    return task("k_fix1", "Repair the boosting loop", f"This program should start with the mean and add {k} stumps, each trained on the errors that are left. One line is wrong. Repair it. `stump(x, r)` is correct and returns `(limit, value for x <= limit, value for the others)`.", setup, bad, [["[float(v) for v in pred]", after(setup, sol, "[float(v) for v in pred]"), "pred is still wrong."]], "What should each stump learn, and what happens to its output?", sol)

@code_t("rate")
def k_staged(rng):
    n, k = rng.randint(5, 7), rng.randint(4, 6); y = [rng.randint(20, 60) for _ in range(n)]; s = round(sum(y) / n); T = [[round((v - s) * rng.uniform(.3, 1.4)) for v in y] for _ in range(k)]; v = rng.choice([.1, .2, .3, .5]); setup = NP + f"y = np.array({y})\nstart = {s}\ntrees = np.array({T})   # one row per tree, one column per case\nrate = {v}"
    sol = "pred = start + rate * trees.cumsum(axis=0)\nmiss = [round(abs(y - p).mean(), 3) for p in pred]"
    return task("k_staged", "The error after every tree", "Set `miss` to a list with the mean absolute error after 1 tree, after 2 trees and so on. A prediction is `start` plus `rate` times the sum of the outputs of the trees so far. Round each value to 3.", setup, "miss = ", [["[float(v) for v in miss]", after(setup, sol, "[float(v) for v in miss]"), "miss is wrong."]], "trees.cumsum(axis=0) adds up the rows from top to bottom", sol)
@code_t("rate")
def k_stop(rng):
    def go(e, p):
        b = w = 0
        for i in range(1, len(e)):
            if e[i] < e[b]: b, w = i, 0
            else:
                w += 1
                if w == p: break
        return b + 1
    L = [[round(9 - .5 * min(i, 6) + rng.uniform(-1, 1), 1) for i in range(rng.randint(8, 13))] for _ in range(3)] + [[5, 4, 3], [3.0, 3.5, 3.0, 2.9]]; P = [1, 2, 3]; w = [[go(e, p) for p in P] for e in L]
    return task("k_stop", "Early stopping", "Write `keep(errors, patience)`. `errors[0]` is the validation error after 1 tree. Return the number of trees with the lowest error seen before the training stops. It stops when `patience` trees in a row have brought no new lowest error (an equal error is not a new lowest one), or when the list ends.", "", "def keep(errors, patience):\n    pass",
                [[f"[[keep(e, p) for p in {P}] for e in {L}]", w, "keep is wrong."]], "Keep two numbers: the position of the best error, and how long you have waited", "def keep(errors, patience):\n    best = waited = 0\n    for i in range(1, len(errors)):\n        if errors[i] < errors[best]:\n            best, waited = i, 0\n        else:\n            waited += 1\n            if waited == patience: break\n    return best + 1")
SK = NP + "from sklearn.ensemble import GradientBoostingRegressor\nfrom sklearn.linear_model import LinearRegression\n"
def table(rng, n=160):
    a, c = rng.randint(2, 5), rng.randint(8, 25); return SK + f"rng = np.random.default_rng({rng.randint(1, 9999)})\nX = rng.uniform(0, 10, ({n}, 2)).round(1)\ny = ({a} * X[:, 0] + {c} * (X[:, 1] > 6) + rng.normal(0, 4, {n})).round(1)\n"
@code_t("rate")
def k_best(rng):
    v = rng.choice([.1, .2, .3, .5]); n = rng.choice([60, 80, 100]); setup = table(rng) + "X_tr, y_tr, X_va, y_va = X[:100], y[:100], X[100:], y[100:]"
    sol = f"m = GradientBoostingRegressor(learning_rate={v}, n_estimators={n}, max_depth=2, random_state=0).fit(X_tr, y_tr)\nerr = [abs(y_va - p).mean() for p in m.staged_predict(X_va)]\ntrees = int(np.argmin(err)) + 1\nmiss = round(err[trees - 1], 3)"
    return task("k_best", "Choose the number of trees", f"Train `GradientBoostingRegressor(learning_rate={v}, n_estimators={n}, max_depth=2, random_state=0)` on the training rows. Use `staged_predict` on the validation rows. Set `trees` to the number of trees with the lowest mean absolute error, and `miss` to that error, rounded to 3.", setup, "trees = \nmiss = ",
                [["int(trees)", after(setup, sol, "trees"), "trees is wrong: the first prediction belongs to 1 tree."], ["float(miss)", after(setup, sol, "float(miss)"), "miss is wrong."]], "[abs(y_va - p).mean() for p in m.staged_predict(X_va)]", sol)
@code_t("rate")
def k_fix2(rng):
    s = rng.randint(20, 40); v = rng.choice([.1, .2, .4]); T = [(rng.randint(3, 15), rng.randint(-9, -2), rng.randint(3, 12)) for _ in range(4)]; q = rng.sample(range(1, 19), 5); setup = f"model = {{'start': {s}, 'rate': {v}, 'stumps': {T}}}   # each stump: limit, value if x <= limit, value otherwise"
    sol = "def predict(model, x):\n    total = model['start']\n    for limit, low, high in model['stumps']:\n        total += model['rate'] * (low if x <= limit else high)\n    return round(total, 3)"
    bad = rng.choice([sol.replace("model['rate'] * (low if x <= limit else high)", "(low if x <= limit else high)"), sol.replace("    return round(total, 3)", "    return round(total / len(model['stumps']), 3)"), sol.replace("total = model['start']", "total = 0"), sol.replace("        total += model['rate']", "        total = model['start'] + model['rate']")])
    e = [float(round(s + sum(v * (a if x <= l else b) for l, a, b in T), 3)) for x in q]
    return task("k_fix2", "Repair the prediction", "`predict(model, x)` should return the start value plus rate × output for every stump, rounded to 3. It has one mistake. Repair it.", setup, bad, [[f"[round(float(predict(model, x)), 3) for x in {q}]", e, "predict is still wrong."]], "Calculate one case with a pencil and compare", sol)

@code_t("gradient")
def k_push(rng):
    q = rng.choice([.7, .8, .9, .95]); n = 6; y = [rng.randint(10, 60) for _ in range(n)]; f = [v + rng.choice([-1, 1]) * rng.randint(1, 15) for v in y]; b = [rng.randint(0, 1) for _ in range(n)]; F = [round(rng.uniform(-2, 2), 1) for _ in range(n)]; setup = NP + f"y = np.array({y})\npred = np.array({f})\nclosed = np.array({b})       # yes or no\nF = np.array({F})   # log odds"
    sol = f"squared = y - pred\nquantile = np.where(y > pred, {q}, {q} - 1).round(3)\nlog = (closed - 1 / (1 + np.exp(-F))).round(3)"
    return task("k_push", "Three kinds of push", f"Work out what the next tree should learn (minus the slope of the loss). Set `squared` for the loss ½(y − pred)², `quantile` for the {q} quantile loss of `y` and `pred` ({q} if y is above the prediction, otherwise {q} − 1), and `log` for the log loss of `closed` with log odds `F`. Round the last two to 3.", setup, "squared = \nquantile = \nlog = ",
                [[f"[float(v) for v in {k}]", after(setup, sol, f"[float(v) for v in {k}]"), f"{k} is wrong."] for k in ("squared", "quantile", "log")], "The chance is 1 / (1 + np.exp(-F))", sol)
@code_t("gradient")
def k_leaf(rng):
    n = rng.randint(7, 11); x = rng.sample(range(0, 20), n); t = sorted(x)[n // 2] + .5; b = [int(rng.random() < (.7 if v > t else .3)) for v in x]; F = [round(rng.uniform(-1.5, 1.5), 1) for _ in range(n)]; v = rng.choice([.1, .3, .5]); setup = NP + f"x = np.array({x})\ny = np.array({b})\nF = np.array({F})   # present log odds"
    sol = f"p = 1 / (1 + np.exp(-F))\nyes = x <= {t}\nst = [(y - p)[m].sum() / (p * (1 - p))[m].sum() for m in (yes, ~yes)]\nsteps = [round(s, 3) for s in st]\nchance = (1 / (1 + np.exp(-(F + {v} * np.where(yes, st[0], st[1]))))).round(3)"
    return task("k_leaf", "One round for yes or no", f"A stump asks `x <= {t}`. The value of a side is Σ(y − p) ÷ Σ p(1 − p) over its rows, where p is the sigmoid of `F`. Set `steps` to the values of the yes side and the no side, rounded to 3. Then add {v} × value to `F` (unrounded) and set `chance` to the new chances, rounded to 3.", setup, "steps = \nchance = ",
                [["[float(v) for v in steps]", after(setup, sol, "[float(v) for v in steps]"), "steps is wrong."], ["[float(v) for v in chance]", after(setup, sol, "[float(v) for v in chance]"), "chance is wrong."]], "(y - p)[yes].sum() / (p * (1 - p))[yes].sum()", sol)
@code_t("gradient")
def k_pin(rng):
    q = rng.choice([.8, .9, .75]); n = rng.randint(8, 12); y = [rng.randint(20, 60) for _ in range(n)]; a = [v + rng.randint(-8, 8) for v in y]; b = [v + rng.randint(2, 14) for v in a]; setup = NP + f"y = np.array({y})\nmiddle = np.array({a})\nsafe = np.array({b})"
    sol = f"def loss(p): return round(np.where(y > p, {q} * (y - p), (1 - {q}) * (p - y)).mean(), 3)\nlosses = [loss(middle), loss(safe)]\nheld = [round((y <= p).mean(), 3) for p in (middle, safe)]"
    return task("k_pin", "Which promise is better?", f"The company wants promises that are enough in {q:.0%} of the cases. For the predictions `middle` and `safe` (in this order), set `losses` to the mean {q} quantile loss: {q} × (y − p) if y is above p, otherwise {1 - q:.2g} × (p − y). Set `held` to the share of cases with y ≤ p. Round all values to 3.", setup, "losses = \nheld = ",
                [["[float(v) for v in losses]", after(setup, sol, "[float(v) for v in losses]"), "losses is wrong."], ["[float(v) for v in held]", after(setup, sol, "[float(v) for v in held]"), "held is wrong."]], "np.where(y > p, q * (y - p), (1 - q) * (p - y)).mean()", sol)
@code_t("gradient")
def k_fix3(rng):
    n = rng.randint(9, 13); x = rng.sample(range(0, 30), n); c = sorted(x)[n // 2]; b = [int((v > c) != (rng.random() < .2)) for v in x]; k = rng.randint(2, 4)
    if sum(b) in (0, n): b[0] = 1 - b[0]
    if sum(b) * 2 == n: b[0] = 1 - b[0]
    setup = NP + f"x = np.array({x})\ny = np.array({b})\n" + STUMP + "\ndef sigmoid(f): return 1 / (1 + np.exp(-f))"
    sol = f"share = y.mean()\nF = np.full(len(y), np.log(share / (1 - share)))\nfor _ in range({k}):\n    p = sigmoid(F)\n    limit = stump(x, y - p)[0]\n    for side in (x <= limit, x > limit):\n        F[side] += 0.2 * (y - p)[side].sum() / (p * (1 - p))[side].sum()\nchance = sigmoid(F).round(3)"
    bad = rng.choice([sol.replace("np.log(share / (1 - share))", "share"), sol.replace("(y - p)[side].sum()", "(y - F)[side].sum()"), sol.replace("chance = sigmoid(F).round(3)", "chance = F.round(3)"), sol.replace("(y - p)[side].sum()", "(p - y)[side].sum()")])
    return task("k_fix3", "Repair the classifier", f"This program should boost {k} stumps with log loss and a rate of 0.2. `F` is in log odds, and `chance` should hold the final chances. One line is wrong. Repair it. `stump` and `sigmoid` are correct.", setup, bad, [["[float(v) for v in chance]", after(setup, sol, "[float(v) for v in chance]"), "chance is still wrong."]], "Which values are in log odds, and which are chances?", sol)

@code_t("modern")
def k_hist(rng):
    n = rng.randint(14, 20); x = [rng.randint(1, 40) for _ in range(n)]; r = [rng.randint(-9, 2) + v // 4 for v in x]; setup = NP + f"x = np.array({x})\nr = np.array({r})   # residuals\nedges = np.array([10, 20, 30])   # bins: x <= 10, 10 < x <= 20, 20 < x <= 30, x > 30"
    e = [sum(a <= v < b for v in x) for a, b in ((1, 11), (11, 21), (21, 31), (31, 41))]
    if 0 in e: return k_hist(rng)
    sol = "b = np.searchsorted(edges, x)\nR = [int(r[b == i].sum()) for i in range(4)]\nn = [int((b == i).sum()) for i in range(4)]\nT, N = sum(R), sum(n)\nvalue = [round(sum(R[:i]) ** 2 / sum(n[:i]) + (T - sum(R[:i])) ** 2 / (N - sum(n[:i])), 6) for i in (1, 2, 3)]\nborder = int(edges[int(np.argmax(value))])"
    return task("k_hist", "The best border from a histogram", "Set `R` to the list of the sums of `r` in the four bins and `n` to the list of the numbers of rows. Then set `border` to the edge with the largest R² ÷ n of the left side plus R² ÷ n of the right side (round to 6 before you compare; ties: the smallest edge).", setup, "R = \nn = \nborder = ",
                [["[[int(v) for v in R], [int(v) for v in n]]", after(setup, sol, "[R, n]"), "R or n is wrong: a value equal to an edge belongs to the lower bin."], ["int(border)", after(setup, sol, "border"), "border is wrong."]], "np.searchsorted(edges, x) gives the bin number", sol)
@code_t("modern")
def k_gain(rng):
    a = [rng.randint(-20, -2) for _ in range(rng.randint(1, 5))]; b = [rng.randint(-2, 12) for _ in range(rng.randint(4, 8))]; l, g = rng.choice([1, 2, 5]), rng.choice([5, 10, 20]); setup = NP + f"left = np.array({a})    # residuals\nright = np.array({b})\nlam, gamma = {l}, {g}"
    sol = "def score(r): return r.sum() ** 2 / (len(r) + lam)\nvalues = [round(r.sum() / (len(r) + lam), 3) for r in (left, right)]\ngain = round((score(left) + score(right) - score(np.concatenate([left, right]))) / 2 - gamma, 3)"
    return task("k_gain", "Leaf values with a penalty", "For squared error, set `values` to the values of the left and right leaf: sum of residuals ÷ (rows + `lam`). With score = (sum of residuals)² ÷ (rows + `lam`), set `gain` to ½ × (score left + score right − score of all rows together) − `gamma`. Round everything to 3.", setup, "values = \ngain = ",
                [["[float(v) for v in values]", after(setup, sol, "[float(v) for v in values]"), "values is wrong."], ["float(gain)", after(setup, sol, "float(gain)"), "gain is wrong."]], "np.concatenate([left, right]) puts all rows together", sol)
@code_t("modern")
def k_side(rng):
    n = rng.randint(6, 9); x = rng.sample(range(1, 30), n); t = sorted(x)[n // 2 - 1] + .5; r = [rng.randint(-9, -3) if v <= t else rng.randint(3, 9) for v in x]; k = rng.randint(2, 3); s = rng.choice([-1, 1]); r += [s * rng.randint(3, 9) for _ in range(k)]; o = list(range(n + k)); rng.shuffle(o); xs = (x + ["np.nan"] * k); setup = NP + f"x = np.array([{', '.join(str(xs[i]) for i in o)}])\nr = np.array({[r[i] for i in o]})   # residuals"
    sol = f"gone = np.isnan(x)\ndef sse(yes): return ((r[yes] - r[yes].mean()) ** 2).sum() + ((r[~yes] - r[~yes].mean()) ** 2).sum()\ntotals = [round(sse((x <= {t}) | gone), 2), round(sse((x <= {t}) & ~gone), 2)]\nside = 'yes' if totals[0] <= totals[1] else 'no'"
    return task("k_side", "Where do the missing rows go?", f"The question is `x <= {t}`. Set `totals` to two numbers, rounded to 2: the total SSE around the two means if all rows with a missing `x` go to the yes side, and the total if they go to the no side. Set `side` to `'yes'` or `'no'`, the side with the smaller total (for ties, `'yes'`).", setup, "totals = \nside = ",
                [["[float(v) for v in totals]", after(setup, sol, "[float(v) for v in totals]"), "totals is wrong."], ["side", after(setup, sol, "side"), "side is wrong."]], "np.isnan(x); a comparison with a missing value gives False", sol)
@code_t("modern")
def k_fix4(rng):
    names = rng.sample(["Harbour", "Centre", "Airport", "Lake", "Park"], 3); n = rng.randint(8, 12); c = names + [rng.choice(names) for _ in range(n - 3)]; rng.shuffle(c); y = [rng.randint(10, 60) for _ in range(n)]; m = rng.choice([25, 30, 40]); setup = f"shop = {c}\ny = {y}\nprior = {m}"
    sol = "code = []\ntotal, count = {}, {}\nfor s, v in zip(shop, y):\n    code.append(round((total.get(s, 0) + prior) / (count.get(s, 0) + 1), 3))\n    total[s] = total.get(s, 0) + v\n    count[s] = count.get(s, 0) + 1"
    L = sol.split("\n"); bad = "\n".join(L[:3] + L[4:] + [L[3]])
    return task("k_fix4", "Repair the leaking category", "Each shop is replaced by a number: (sum of `y` of the **earlier** rows of this shop + `prior`) ÷ (number of these earlier rows + 1), rounded to 3. The program below lets each row see its own outcome. Repair it, so that `code` uses only earlier rows.", setup, bad, [["[float(v) for v in code]", after(setup, sol, "[float(v) for v in code]"), "code is still wrong: when may a row's own outcome be added?"]], "The order of the lines in the loop matters", sol)

@code_t("work")
def k_compare(rng):
    n = rng.choice([40, 60, 80]); v = rng.choice([.05, .1, .2]); setup = table(rng) + "X_tr, y_tr, X_te, y_te = X[:100], y[:100], X[100:], y[100:]"
    sol = f"def miss(p): return round(abs(y_te - p).mean(), 3)\nresult = {{'mean': miss(y_tr.mean()), 'line': miss(LinearRegression().fit(X_tr, y_tr).predict(X_te)),\n          'boosting': miss(GradientBoostingRegressor(learning_rate={v}, n_estimators={n}, max_depth=2, random_state=0).fit(X_tr, y_tr).predict(X_te))}}\nwinner = min(result, key=result.get)"
    return task("k_compare", "Is boosting worth it?", f"Train on the training rows and measure the mean absolute error on the test rows. Set `result` to a dictionary with the keys `'mean'` (always the mean of `y_tr`), `'line'` (`LinearRegression`) and `'boosting'` (`GradientBoostingRegressor` with `learning_rate={v}`, `n_estimators={n}`, `max_depth=2`, `random_state=0`), rounded to 3. Set `winner` to the key with the smallest error.", setup, "result = {}\nwinner = ",
                [["{k: float(v) for k, v in result.items()}", after(setup, sol, "{k: float(v) for k, v in result.items()}"), "result is wrong."], ["winner", after(setup, sol, "winner"), "winner is wrong."]], "def miss(p): return round(abs(y_te - p).mean(), 3)", sol)
@code_t("work")
def k_mono(rng):
    n = rng.randint(8, 12); s = sorted(rng.sample(range(40, 160), n)); p = [round(60 + 2 * v + rng.randint(-25, 25)) for v in s]; o = list(range(n)); rng.shuffle(o); setup = NP + f"size = np.array({[s[i] for i in o]})\nprice = np.array({[p[i] for i in o]})   # predictions for homes that differ only in size"
    sol = "p = price[np.argsort(size)]\nd = np.diff(p)\nbroken = int((d < 0).sum())\nworst = int(max(0, -d.min()))"
    return task("k_mono", "Does a larger home ever cost less?", "Sort the homes by `size`. Set `broken` to the number of times that the predicted price falls from one home to the next larger one, and `worst` to the largest such fall (0 if there is none).", setup, "broken = \nworst = ", [["int(broken)", after(setup, sol, "broken"), "broken is wrong."], ["int(worst)", after(setup, sol, "worst"), "worst is wrong."]], "np.diff(price[np.argsort(size)])", sol)
@code_t("work")
def k_range(rng):
    c = rng.sample([("km", 1, 20), ("stops", 0, 8), ("weight", 2, 30), ("hour", 8, 19), ("floor", 0, 6)], 3); A = {k: [rng.randint(a, b) for _ in range(8)] for k, a, b in c}; B = {k: [rng.randint(a, b) for _ in range(5)] for k, a, b in c}
    for i in rng.sample(range(5), 2): k, a, b = rng.choice(c); B[k][i] = b + rng.randint(1, 30)
    setup = f"import pandas as pd\ntrain = pd.DataFrame({A})\nnew = pd.DataFrame({B})"
    sol = "out = (new < train.min()) | (new > train.max())\nflag = out.any(axis=1).tolist()\nshare = {k: float(v) for k, v in out.mean().items()}"
    return task("k_range", "Outside the training range", "A boosted model cannot extrapolate. Set `flag` to a list of True or False for the rows of `new`: True if at least one column lies below the smallest or above the largest training value. Set `share` to a dictionary from column name to the share of new rows outside the range in that column.", setup, "flag = \nshare = ",
                [["[bool(v) for v in flag]", after(setup, sol, "flag"), "flag is wrong."], ["{k: round(float(v), 3) for k, v in share.items()}", after(setup, sol, "{k: round(v, 3) for k, v in share.items()}"), "share is wrong."]], "(new < train.min()) | (new > train.max())", sol)
@code_t("work")
def k_fix5(rng):
    S = [f"leaves={a}, rate={b}" for a, b in rng.sample([(4, .1), (8, .1), (8, .05), (15, .1), (15, .05), (31, .1), (31, .05)], 5)]
    while True:
        va = [round(rng.uniform(4, 6), 2) for _ in S]; te = [round(v + rng.uniform(-.7, .9), 2) for v in va]
        if len(set(va)) == 5 and len(set(te)) == 5 and va.index(min(va)) != te.index(min(te)): break
    b = round(rng.uniform(5.5, 9), 2); setup = f"names = {S}\nvalidation = {va}   # average miss of each setting\ntest = {te}\nbaseline = {b}   # average miss of the mean, on the test rows"
    sol = "i = validation.index(min(validation))\nchosen = names[i]\nexpected = test[i]\nuseful = expected < 0.9 * baseline"; bad = rng.choice([sol.replace("validation.index(min(validation))", "test.index(min(test))"), sol.replace("expected = test[i]", "expected = min(test)")])
    return task("k_fix5", "Repair the final report", "`chosen` should be the setting that the **validation** rows prefer. `expected` should be the test miss of exactly this setting. `useful` should say whether `expected` is below 90% of the baseline. One line lets the test rows choose. Repair it.", setup, bad, [["chosen", after(setup, sol, "chosen"), "chosen is wrong."], ["float(expected)", after(setup, sol, "float(expected)"), "expected is wrong."], ["bool(useful)", after(setup, sol, "bool(useful)"), "useful is wrong."]], "The test rows may only be read for the setting that is already chosen", sol)

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
