# Machine Learning lesson 13 (tuning and model selection): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m

NP = "import numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
def after(setup, sol, expr): return ev(setup + "\n" + sol, expr)
def near(rng, right, wrong, fmt="{:g}"):
    """three wrong numbers, some below and some above the right one, so that its rank changes."""
    r = fmt.format(right); w = [x for x in dict.fromkeys(fmt.format(v) for v in wrong) if x != r]; num = lambda s: float(s.strip("%").replace(",", ""))
    lo, hi = [x for x in w if num(x) < num(r)], [x for x in w if num(x) > num(r)]; rng.shuffle(lo); rng.shuffle(hi); k = rng.randint(max(0, 3 - len(hi)), min(3, len(lo)))
    return r, lo[:k] + hi[:3 - k]
def pick(rng, right, wrong): return right, rng.sample([w for w in wrong if w != right], 3)
WHO = [("a bank", "late loans"), ("a farm", "milk per cow"), ("a clinic", "missed appointments"), ("a bus company", "arrival times"), ("a shop", "returned orders"), ("a factory", "broken parts"), ("a housing agency", "rents"), ("an energy company", "daily demand")]

# ---------------- multiple choice ----------------
P_ = ["The weight of a column in a regression", "The first split point of a trained tree", "The intercept of a fitted line", "The mean stored by a fitted scaler", "The class shares in a leaf", "The centre of a class in a fitted model"]
H_ = ["The number of neighbours k", "The penalty alpha of ridge regression", "The smallest allowed leaf size", "The learning rate of boosting", "The largest depth of a tree", "The kernel of an SVM", "The number of trees in a forest"]
@mcq_t("space")
def m_param(rng):
    h = rng.random() < .5; r, w = (rng.choice(H_), rng.sample(P_, 3)) if h else (rng.choice(P_), rng.sample(H_, 3))
    return finish(rng, "m_param", f"Which of these is a **{'hyperparameter' if h else 'parameter'}**?", "", r, w, "You set a hyperparameter before the training. A parameter is calculated from the training rows.")
@mcq_t("space")
def m_logchance(rng):
    a, n = rng.randint(-4, 0), rng.randint(3, 6); c = rng.randint(1, n - 1); b = a + n; F = lambda e: f"{10.0 ** e:,g}"
    r, w = near(rng, 100 * c / n, [100 * i / j for j in (3, 4, 5, 6) for i in range(1, j)] + [100 * 10.0 ** (c - n)], "{:.3g}%")
    return finish(rng, "m_logchance", f"A setting is drawn log-uniformly between {F(a)} and {F(b)}. What is the chance that it is below {F(a + c)}?", "", r, w, f"The range has {n} factors of ten, and {c} of them lie below {F(a + c)}: {c}/{n}.")
@mcq_t("space")
def m_edge(rng):
    s, vals = rng.choice([("alpha", [.1, 1, 10, 100, 1000]), ("C", [.01, .1, 1, 10, 100]), ("min_samples_leaf", [5, 10, 20, 40, 80]), ("n_neighbors", [3, 6, 12, 25, 50]), ("gamma", [.001, .01, .1, 1, 10])]); i = rng.choice([0, 4, rng.randint(1, 3)]); b = rng.uniform(4, 9)
    e = [b + abs(j - i) * rng.uniform(.4, .7) for j in range(5)]; o = [f"Search again with values below {vals[0]:g}", f"Search between {vals[max(i - 1, 0)]:g} and {vals[min(i + 1, 4)]:g}, or stop", f"Search again with values above {vals[-1]:g}", f"Take {vals[e.index(max(e))]:g}, which has the highest error"]; a = 0 if i == 0 else 2 if i == 4 else 1
    return finish(rng, "m_edge", f"CV errors for `{s}`: " + ", ".join(f"{v:g}: {x:.1f}" for v, x in zip(vals, e)) + ". What is the most sensible next step?", "", o[a], [x for j, x in enumerate(o) if j != a], f"The lowest error is at {vals[i]:g}. " + ("It lies at the edge, so better values may lie outside the range." if a != 1 else "It lies inside the range, with worse values on both sides."))
@mcq_t("space")
def m_scale(rng):
    s = rng.choice(["alpha", "C", "gamma", "learning_rate"]); lo = rng.choice([-4, -3, -2]) if s != "learning_rate" else -4; n = rng.choice([3, 4, 5]) if s != "learning_rate" else 3; hi = lo + n; G = lambda v: ", ".join(f"{x:.4g}" for x in v)
    t = 10.0 ** hi; good = G([10.0 ** (lo + i) for i in range(n + 1)]); bad = [G([t * i / (n + 1) for i in range(1, n + 2)]), G([t - t * i / 100 for i in range(n, -1, -1)]), G([10.0 ** lo * i for i in range(1, n + 2)]), G([t / 2 + t / 2 * i / n for i in range(n + 1)])]
    return finish(rng, "m_scale", f"You know only that a good `{s}` lies somewhere between {10.0 ** lo:g} and {t:g}. Which {n + 1} values make the best first search?", "", good, rng.sample(bad, 3), "Factors matter for this setting. One value for each power of ten covers the whole range.")
FL = ["The scaler has seen the validation folds", "The test rows are used to choose the setting", "The range is on a plain scale, so small values are missed", "The search looks for a lucky seed"]
@mcq_t("space")
def m_spacebug(rng):
    a = rng.randrange(4); M, s = rng.choice([("Ridge", "alpha"), ("SVC", "C"), ("Lasso", "alpha"), ("LogisticRegression", "C")]); n = rng.choice([5, 8, 10, 20]); cv = rng.choice([4, 5, 10]); T, S = ("DecisionTreeClassifier", "max_depth")
    c = [f"Z = StandardScaler().fit_transform(X_train)\nsearch = GridSearchCV({M}(), {{'{s}': [0.01, 0.1, 1, 10, 100]}}, cv={cv})\nsearch.fit(Z, y_train)",
         f"scores = {{}}\nfor v in [0.01, 0.1, 1, 10, 100]:\n    m = make_pipeline(StandardScaler(), {M}({s}=v)).fit(X_train, y_train)\n    scores[v] = m.score(X_test, y_test)\nbest = max(scores, key=scores.get)",
         f"# good values of {s} may lie between 0.001 and 1000\nmodel = make_pipeline(StandardScaler(), {M}())\ngrid = {{'{M.lower()}__{s}': np.linspace(0.001, 1000, {n})}}\nsearch = GridSearchCV(model, grid, cv={cv}).fit(X_train, y_train)",
         f"model = {T}({S}={rng.randint(3, 9)}, max_features=2)\ngrid = {{'random_state': range({n * 10})}}\nsearch = GridSearchCV(model, grid, cv={cv}).fit(X_train, y_train)"][a]
    return finish(rng, "m_spacebug", "What is the main problem in this program?", c, FL[a], [f for i, f in enumerate(FL) if i != a], ["Put the scaler into a pipeline, so that each fold fits its own.", "Choose with cross-validation on the training rows, and use the test rows once at the end.", "Equal steps put almost all values among the large ones. Use powers of ten.", "A seed says nothing about the problem. Its best score is only luck."][a])
@mcq_t("space")
def m_first(rng):
    who, what = rng.choice(WHO); m, g = rng.choice([("ridge regression", "The penalty alpha"), ("k-nearest neighbours", "The number of neighbours"), ("an SVM with an RBF kernel", "C and gamma"), ("a single decision tree", "The smallest leaf size"), ("gradient boosting", "The learning rate"), ("lasso", "The penalty alpha")])
    bad = ["The random seed", "The order of the columns", "The number of processors", "The names of the columns", "The unit of the outcome", "The amount of printed output"]
    return finish(rng, "m_first", f"For {who} you predict {what} with **{m}**. You can tune only for one hour. What do you tune first?", "", g, rng.sample(bad, 3), "Start with the setting that changes how freely the model can bend. The others do not change what the model can learn.")
@mcq_t("space")
def m_name(rng):
    st = rng.choice(["pick", "model", "clf", "reg", "tree", "svc", "ridge"]); s = rng.choice(["alpha", "C", "gamma", "max_depth", "n_neighbors", "min_samples_leaf"])
    return finish(rng, "m_name", f"A pipeline has a step called `{st}`. Which name reaches the setting `{s}` of this step in a search?", "", f"`{st}__{s}`", rng.sample([f"`{s}__{st}`", f"`{st}.{s}`", f"`{st}_{s}`", f"`{s}`", f"`{st}[{s}]`"], 3), "First the name of the step, then two underscores, then the setting.")

@mcq_t("search")
def m_fits(rng):
    v = [rng.randint(2, 6) for _ in range(rng.choice([2, 3]))]; k = rng.choice([3, 4, 5, 10]); p = _m.prod(v); r, w = near(rng, p * k + 1, [p + k, sum(v) * k + 1, p * k, p * k + k, p + 1, p * (k + 1) + 2, p * k * 2 + 1, sum(v) + k], "{:.0f}")
    return finish(rng, "m_fits", f"A grid has {', '.join(map(str, v))} values for its {len(v)} settings. You use {k} folds and then fit the winner on all training rows. How many fits is that?", "", r, w, f"{' × '.join(map(str, v))} = {p} combinations, × {k} folds = {p * k}, plus 1.")
@mcq_t("search")
def m_distinct(rng):
    g = rng.randint(3, 7); d = rng.choice([2, 2, 3]) if g < 6 else 2; n = g ** d; a = rng.random() < .5
    t = f"{n} random tries" if a else f"a full grid of {n} tries with the same number of values for each of {d} settings"
    r, w = near(rng, n if a else g, [n, g, d * g, n - g, max(n // 2, 2), n * d, 1, d], "{:.0f}")
    return finish(rng, "m_distinct", f"You tune {d} continuous settings with {t}. How many different values of the **first** setting do you test?", "", r, w, f"A grid of {n} = {g}^{d} tries repeats the same {g} values. Random search draws a new value in each try.")
@mcq_t("search")
def m_chance(rng):
    q, n = rng.choice([.02, .05, .1]), rng.choice([5, 8, 10, 15, 20, 25, 30, 40]); p = 1 - (1 - q) ** n; r, w = near(rng, 100 * p, [100 * (1 - p), 100 * min(q * n, .99), 100 * q, 100 * (1 - (1 - q) ** (n / 2)), 100 * (1 - (1 - q) ** (2 * n)), 100 * (1 - q)], "{:.0f}%")
    return finish(rng, "m_chance", f"You draw {n} random combinations. What is the chance that at least one belongs to the best {q:.0%} of the search space?", "", r, w, f"1 − {1 - q:g}^{n} = {p:.2f}.")
@mcq_t("search")
def m_ntries(rng):
    q, P = rng.choice([.01, .02, .04, .05, .1, .2]), rng.choice([.8, .9, .95, .99]); n = _m.ceil(_m.log(1 - P) / _m.log(1 - q)); r, w = near(rng, n, [round(1 / q), round(P / q), n * 2, max(n // 2, 1), n * 3, round(n * .7), round(n * 1.4)], "{:.0f}")
    return finish(rng, "m_ntries", f"How many random tries do you need for a chance of at least {P:.0%} to hit the best {q:.0%} of the search space?", "", r, w, f"The smallest n with 1 − {1 - q:g}^n ≥ {P:g} is {n}.")
@mcq_t("search")
def m_which(rng):
    who, what = rng.choice(WHO); k = rng.choice([4, 5, 6]); n = rng.choice([30, 40, 60]); c = rng.choice([8, 10, 12]); q, a = rng.choice([(f"a boosting model with {k} settings, time for {n} tries, and nobody knows which settings matter", 0), (f"a ridge model with one setting, time for {c} tries", 1), (f"two settings that are known to matter equally, time for {c // 2 * (c // 2)} quick tries", 1), (f"{k} settings, and {n} computers that work at the same time", 0)])
    o = ["Random search over wide ranges", "A grid with even steps on the right scale", "No search: take the setting with the lowest training error", "Tries on the test rows until the score is good"]
    return finish(rng, "m_which", f"For {who} you predict {what}: **{q}**. Which search fits best?", "", o[a], [x for i, x in enumerate(o) if i != a], "A grid covers one or two important settings evenly. With more settings, random search tests new values of each one in every try.")
@mcq_t("search")
def m_time(rng):
    mi, k, h = rng.choice([2, 3, 4, 6]), rng.choice([3, 4, 5]), rng.choice([2, 4, 6, 8, 12]); n = (h * 60 // mi - 1) // k; r, w = near(rng, n, [h * 60 // mi, h * 60 // k, n * 2, max(n // 2, 1), n + k, max(n - k, 1), h * 60 // (mi + k), n * k], "{:.0f}")
    return finish(rng, "m_time", f"One fit takes {mi} minutes. You have {h} hours, use {k} folds, and need one final fit. How many random combinations can you try at most?", "", r, w, f"{h * 60} / {mi} = {h * 60 // mi} fits. Take 1 away for the final fit and divide by {k} folds.")
@mcq_t("search")
def m_gain(rng):
    who, what = rng.choice(WHO); n = rng.choice([40, 60, 100, 200]); big = rng.random() < .5; e = round(rng.uniform(20, 40), 1); s = round(rng.uniform(.8, 1.5), 1); g = round(s * (rng.uniform(5, 7) if big else rng.uniform(.1, .5)), 1)
    o = ["A clear gain: confirm it on new rows", "The gain is within the noise: the default settings may do as well", "The default is clearly better", "The search was useless, because cross-validation cannot compare settings"]
    return finish(rng, "m_gain", f"For {who} you tune a model of {what}. How do you read this table?", f"settings            CV error   standard error of the difference\ndefault             {e:.1f}\nbest of {n:<3} tries   {e - g:.1f}       {s}", o[0 if big else 1], [o[i] for i in ([1, 2, 3] if big else [0, 2, 3])], f"The difference is {g}, which is {g / s:.1f} standard errors. The best of {n} is also selected for luck.")

@mcq_t("smart")
def m_round(rng):
    f = rng.choice([2, 3, 4]); i = rng.choice([1, 2, 3]) if f < 4 else rng.choice([1, 2]); n = f ** i * rng.choice([1, 2, 3, 4]) * (1 if i > 1 else f); r0 = rng.choice([50, 100, 200, 300]); T = lambda c, r: f"{c} candidates, {r:,} rows each".replace("1 candidates", "1 candidate") if c == 1 else f"{c} candidates, {r:,} rows each"
    c, r = n // f ** i, r0 * f ** i; w = [T(c, r0 * (i + 1) if r0 * (i + 1) != r else r0 * (i + 2)), T(max(n - f * i, 1) if max(n - f * i, 1) != c else n, r), T(c, r0), T(n, r)]
    return finish(rng, "m_round", f"Successive halving starts round 0 with {n} candidates and {r0} rows each. The factor is {f}. What does round {i} look like?", "", T(c, r), list(dict.fromkeys(w))[:3], f"Candidates: {n} // {f}^{i} = {c}. Rows: {r0} × {f}^{i} = {r:,}.")
@mcq_t("smart")
def m_work(rng):
    f, k = rng.choice([(2, 3), (2, 4), (3, 2), (3, 3), (4, 2)]); n = f ** k; r0 = rng.choice([20, 50, 100, 200, 300]); t = n * r0 * (k + 1); r, w = near(rng, t, [n * r0 * n, n * r0, n * r0 * k, n * r0 * (k + 2), n * r0 * f, n * r0 * n // 2], "{:,.0f}")
    return finish(rng, "m_work", f"Successive halving runs from {n} candidates with {r0} rows each down to 1 candidate, with factor {f}. How many rows are used in all fits together (one fit for each candidate and round)?", "", r, w, f"There are {k + 1} rounds, and each one uses {n} × {r0} = {n * r0:,} rows.")
@mcq_t("smart")
def m_lcb(rng):
    while True:
        g = [round(rng.uniform(4, 8), 1) for _ in range(4)]; s = [round(rng.uniform(.1, 1.2), 1) for _ in range(4)]; h = [round(a - 2 * b, 1) for a, b in zip(g, s)]; j = sorted(h)
        if j[1] - j[0] > .15 and h.index(j[0]) != g.index(min(g)) and g.count(min(g)) == 1: break
    N = ["A", "B", "C", "D"]; i = h.index(j[0])
    return finish(rng, "m_lcb", "A surrogate gives these predictions of the error (lower is better). The rule is: try the lowest value of guess − 2 × sd. Which setting comes next?", "setting   guess   sd\n" + "\n".join(f"{a}         {b:<5}   {c}" for a, b, c in zip(N, g, s)), N[i], [x for x in N if x != N[i]], "guess − 2 × sd: " + ", ".join(f"{a} {v}" for a, v in zip(N, h)) + ". A low guess alone is not enough.")
@mcq_t("smart")
def m_explore(rng):
    b = round(rng.uniform(5, 9), 1); ex = rng.random() < .5; g, s = (round(b + rng.uniform(.6, 1), 1), round(rng.uniform(1.2, 1.8), 1)) if ex else (round(b - rng.uniform(.2, .4), 1), .1); o = ["Exploration: the guess is poor, but very uncertain", "Exploitation: the guess is good and fairly sure", "Neither: the setting was already tried", "Early stopping: the setting needs no training, because the guess is enough"]
    return finish(rng, "m_explore", f"The best error so far is {b}. A Bayesian search now tries a setting with guess {g} and standard deviation {s}. What is it doing?", "", o[0 if ex else 1], [o[i] for i in ([1, 2, 3] if ex else [0, 2, 3])], "Exploration visits uncertain places. Exploitation stays where low errors are expected.")
@mcq_t("smart")
def m_trap(rng):
    q, g, bad = rng.choice([("boosting, where the resource is the number of trees", "A small learning rate", ["A large learning rate", "The largest learning rate in the search", "A model without any tree"]), ("k-nearest neighbours, where the resource is the number of rows", "A larger k", ["k = 1", "The smallest k in the search", "A k above the number of rows"]), ("decision trees, where the resource is the number of rows", "A tree with more questions", ["A tree with one question", "A tree with no question", "The tree with the fewest leaves"]), ("polynomial curves, where the resource is the number of rows", "A curve of higher degree", ["A straight line", "None: halving never removes a winner", "The curve that is best in round 0"])])
    n, r = rng.choice([27, 16, 32, 64, 81]), rng.choice([10, 20, 30, 40])
    return finish(rng, "m_trap", f"You use successive halving for {q}. Round 0 has {n} candidates and a resource of only {r}. Which candidate may be removed too early, although it could win at the end?", "", g, bad, "It needs many rows or rounds to show its strength. With a small resource, simple or fast candidates look better.")
@mcq_t("smart")
def m_method(rng):
    h, n, c = rng.choice([5, 8, 10, 20]), rng.choice([10, 12, 15]), rng.choice([200, 300, 500]); q, a = rng.choice([(f"each run takes {h} hours, there is time for {n} runs one after another, and two settings have a smooth effect", 0), (f"{c} candidates, and old projects show that a tenth of the rows already ranks them well", 1), (f"{rng.randint(5, 8)} settings, quick runs, and {c} processors that are free for one hour", 2), (f"one setting, a run takes {h} seconds, and you want to draw its whole curve", 3)])
    o = ["Bayesian optimisation", "Successive halving", "Random search", "A grid"]
    return finish(rng, "m_method", f"Which search fits best: **{q}**?", "", o[a], [x for i, x in enumerate(o) if i != a], ["When runs are expensive and few, use each result to choose the next try.", "If small samples rank the candidates well, weak ones can be stopped early.", "Random tries do not wait for each other, and they suit many settings.", "One cheap setting needs only even steps, and the full curve is useful."][a])
@mcq_t("smart")
def m_halfbug(rng):
    a = rng.randrange(4); f = rng.choice([2, 3, 4]); r = rng.choice([50, 100, 200]); n = rng.choice([16, 27, 64, 81]); L = [f"alive, rows = candidates, {r}      # {n} candidates, lower error is better", "while len(alive) > 1:", "    e = {c: error(c, X_train[:rows], y_train[:rows], X_val, y_val) for c in alive}", f"    alive = sorted(alive, key=e.get)[:max(len(alive) // {f}, 1)]", f"    rows = rows * {f}"]
    if a == 0: L[3] = f"    alive = sorted(alive, key=e.get, reverse=True)[:max(len(alive) // {f}, 1)]"
    if a == 1: L[4] = f"    print(len(alive), 'candidates left')"
    if a == 2: L[2] = L[2].replace("X_val, y_val", "X_test, y_test")
    if a == 3: L[3] = f"    alive = alive[:max(len(alive) // {f}, 1)]"
    o = ["It keeps the worst candidates", "The survivors never get more rows", "It chooses with the test rows", "It ignores the errors when it chooses"]
    return finish(rng, "m_halfbug", "This program should do successive halving. What is wrong?", "\n".join(L), o[a], [x for i, x in enumerate(o) if i != a], ["The errors are sorted from high to low, so the first ones are the worst.", "The resource must be multiplied by the factor in each round.", "The test rows may be used only once, for the final model.", "The list is cut without sorting it by the error."][a])

@mcq_t("nested")
def m_count(rng):
    o, i, s = rng.choice([3, 4, 5, 10]), rng.choice([3, 4, 5]), rng.choice([4, 6, 8, 10, 12, 20]); t = o * (i * s + 1); r, w = near(rng, t, [o * i * s, o + i * s, i * s + 1, o * i + s, o * (i + s), o * i * s + 1, t + i * s, 2 * t], "{:,.0f}")
    return finish(rng, "m_count", f"Nested cross-validation: {o} outer folds, {i} inner folds, {s} settings. How many fits are needed, without the final model?", "", r, w, f"Each outer fold needs {i} × {s} = {i * s} inner fits and 1 fit with the winner: {o} × {i * s + 1}.")
@mcq_t("nested")
def m_curse(rng):
    acc = round(rng.uniform(.7, .9), 2); T = rng.sample(["Red", "Blue", "Green", "North", "South", "West"], 2); same = rng.random() < .5; v = rng.choice([100, 150, 200]); n = rng.choice([200, 300, 500])
    a, b = (f"{rng.randint(2, 6)} settings on {v} rows", f"{n} settings on {v} rows") if same else (f"{n} settings on {v * 50:,} rows", f"{n} settings on {v} rows"); q = [f"Team {T[0]} tried {a}", f"Team {T[1]} tried {b}"]; rng.shuffle(q)
    return finish(rng, "m_curse", f"{q[0]}. {q[1]}. Both report {acc} as their best validation accuracy, on similar data. Whose number is more likely to be close to the accuracy on new data?", "", f"Team {T[0]}", [f"Team {T[1]}", "Both are equally reliable", "Neither can be too high, because no training rows were used"], "The best of many noisy scores is too good. Fewer tries or more validation rows make the effect smaller.")
@mcq_t("nested")
def m_se(rng):
    p, n = rng.choice([.6, .7, .75, .8, .9]), rng.choice([50, 100, 200, 400, 900]); s = _m.sqrt(p * (1 - p) / n); r, w = near(rng, s, [p * (1 - p) / n * 10, _m.sqrt(p / n), s * 2, s / 2, _m.sqrt(p * (1 - p)) / 10 * 1.3, 1 / n, s * 3], "{:.3f}")
    return finish(rng, "m_se", f"A setting has a true accuracy of {p}. You measure it on {n} validation rows. What is the standard error of this score?", "", r, w, f"√({p} × {1 - p:.2g} / {n}) = {s:.3f}. The larger it is, the stronger the winner's curse.")
@mcq_t("nested")
def m_report(rng):
    k = rng.choice([3, 4, 5]); I = [round(rng.uniform(.74, .86), 2) for _ in range(k)]; O = [round(v - rng.uniform(-.03, .11), 2) for v in I]; r, w = near(rng, sum(O) / k, [sum(I) / k, max(O), min(O), max(I), sum(I + O) / (2 * k)], "{:.3f}")
    return finish(rng, "m_report", "This is the result of a nested cross-validation. Which accuracy do you report?", "outer fold   best inner score   outer score\n" + "\n".join(f"{i + 1}            {a:.2f}               {b:.2f}" for i, (a, b) in enumerate(zip(I, O))), r, w, "Report the mean of the outer scores. The inner scores chose the settings, so they are too good.")
@mcq_t("nested")
def m_final(rng):
    s, v = rng.choice([("k", [3, 5, 9, 15, 25]), ("alpha", [.1, 1, 10, 100]), ("the depth", [2, 3, 4, 6, 8]), ("C", [.01, .1, 1, 10])]); k = rng.choice([4, 5]); c = [rng.choice(v) for _ in range(k)]; c[0], c[1] = rng.sample(v, 2)
    if rng.random() < .5: return finish(rng, "m_final", f"In the {k} outer folds, the inner loop chose these values for {s}: {', '.join(f'{x:g}' for x in c)}. What does the mean outer score describe?", "", "The whole procedure of searching and fitting", [f"The final model with {s} = {c[0]:g}, the first choice", "The best single setting of the search", "The training error of the final model"], "Each outer fold tests a complete search. The score belongs to this way of working, not to one value.")
    return finish(rng, "m_final", f"In the {k} outer folds, the inner loop chose these values for {s}: {', '.join(f'{x:g}' for x in c)}. How do you get the final model?", "", "Run the inner search again on all training rows", ["Use the value from the outer fold with the best score", "Use the mean of these values, because it is the fairest", f"Keep the {k} models and choose one with the test rows"], "The outer folds only measured the way of working. The final model comes from the same search on all training rows.")
@mcq_t("nested")
def m_flow(rng):
    n, p, m = rng.choice([80, 120, 150]), rng.choice([500, 900, 2000]), rng.choice([30, 60, 100]); a = rng.randrange(4); q = [f"Choose the best 20 of {p:,} columns with all {n} rows. Then run nested cross-validation with these 20 columns.", f"Compare {m} settings with 5-fold cross-validation on {n} rows. Report the highest mean score as the accuracy on new patients.", f"Hold back {n // 4} of {n} rows. Try {m} settings, look at the score on the held-back rows each time, and report the best one as a test score.", f"The {n} rows are visits of {n // 5} patients. Run nested cross-validation with random rows in both loops, for a model that will meet new patients."][a]
    o = ["The columns were chosen with rows from the outer folds", "The winner's cross-validation score is reported as the final accuracy", "The test rows took part in the choice", "One patient can be on both sides of a split"]
    return finish(rng, "m_flow", f"What is the main mistake? **{q}**", "", o[a], [x for i, x in enumerate(o) if i != a], "Every choice must happen on rows that the final score does not use, and the split must copy the real use.")
@mcq_t("nested")
def m_shuffle(rng):
    n, m = rng.choice([60, 80, 100, 150]), rng.choice([50, 100, 200, 400]); s = round(.5 + 2.4 * _m.sqrt(.25 / n) + rng.uniform(-.01, .01), 2); q = f"You put the yes/no labels of {n} patients (half yes) in random order, so there is nothing to learn. The best of {m} settings still has a CV accuracy of {s}. "
    if rng.random() < .5: return finish(rng, "m_shuffle", q + "What does this show?", "", "How much luck the choice of the best score adds", ["The model has found a pattern that the doctors missed", "Cross-validation reported the training error", f"The model will be right for {s:.0%} of new patients"], "The true accuracy is 0.5. The rest comes from taking the best of many noisy scores.")
    r, w = near(rng, .5, [s, .02, 1 - s, .25, .33, round(s + .12, 2)], "{:.2f}")
    return finish(rng, "m_shuffle", q + "What do you expect from **nested** cross-validation, about?", "", r, w, "The outer folds take no part in the choice. With random labels the true accuracy is 0.5.")

@mcq_t("compare")
def m_corrse(rng):
    k, r_ = rng.choice([4, 5, 10]), rng.choice([1, 2, 3, 5]); J = k * r_; v = rng.choice([4, 9, 16, 25, 36]); c = 1 / (k - 1); s = _m.sqrt((1 / J + c) * v); r, w = near(rng, s, [_m.sqrt(v / J), _m.sqrt(v), _m.sqrt(v * c), (1 / J + c) * v, s * 1.5, s * .7, _m.sqrt((1 / J + 1) * v)], "{:.2f}")
    return finish(rng, "m_corrse", f"{k}-fold cross-validation, repeated {r_} time{'s' * (r_ > 1)}, gives paired differences with variance {v}. What is the **corrected** standard error of their mean?", "", r, w, f"√((1/{J} + 1/{k - 1}) × {v}) = {s:.2f}. Here n_test / n_train is 1/{k - 1}.")
@mcq_t("compare")
def m_interval(rng):
    m = rng.choice([4, 5, 6, 8]); a = rng.randrange(4); u = rng.choice(["euros", "minutes", "litres"]); lo, hi = [(-m * 3 - rng.randint(0, 5), -m - rng.randint(1, 3)), (-round(m * rng.uniform(.3, .8), 1), round(m * rng.uniform(.1, .8), 1)), (-m * 2 - rng.randint(1, 5), m + rng.randint(1, 5)), (m + rng.randint(1, 3), m * 3 + rng.randint(0, 5))][a]
    o = ["The new model is better by a useful amount", "The two are equal for practical purposes", "The data cannot decide yet", "The new model is worse by an amount that matters"]
    return finish(rng, "m_interval", f"Errors are in {u}, and lower is better. A difference below {m} {u} does not matter. The corrected 95% interval for new − old is {lo} to {hi}. What do you conclude?", "", o[a], [x for i, x in enumerate(o) if i != a], f"Compare the whole interval with −{m}, 0 and +{m}.")
@mcq_t("compare")
def m_pair(rng):
    k = rng.choice([4, 5]); b = [rng.randint(20, 60) for _ in range(k)]; d = [rng.randint(-6, 3) for _ in range(k)]
    if sum(d) == 0: d[0] -= 2
    n = [x + y for x, y in zip(b, d)]; t = sum(d) / k; r, w = near(rng, t, [-t, sum(d), min(d), max(d) + .5, t + 1, t - 1, t / 2], "{:+.2f}")
    return finish(rng, "m_pair", "What is the mean paired difference new − old?", "fold  " + "".join(f"{i + 1:>5}" for i in range(k)) + "\nold   " + "".join(f"{v:>5}" for v in b) + "\nnew   " + "".join(f"{v:>5}" for v in n), r, w, f"The differences are {', '.join(f'{x:+d}' for x in d)}. Their mean is {t:+.2f}.")
@mcq_t("compare")
def m_fair(rng):
    n, k = rng.choice([100, 200, 300]), rng.choice([5, 10]); a = rng.randrange(4); g = rng.choice([1, 2, 3]); q = [f"The old model was scored with KFold({k}, shuffle=True, random_state=1), the new one with random_state=2. The new one is {g}% better.", f"The new model is the best of {n} settings. The old one runs with its default settings. The new one is {g}% better.", f"Both models used the same {k} folds, repeated 10 times. A normal t interval on the {k * 10} differences leaves out 0.", f"The new model was trained with {n} seeds, and the seed with the best score is reported. The new one is {g}% better."][a]
    o = ["The models did not meet the same folds", "The models did not get the same tuning effort", "The interval treats scores as independent", "A lucky start was selected"]
    return finish(rng, "m_fair", f"What is the main weakness of this comparison? **{q}**", "", o[a], [x for i, x in enumerate(o) if i != a], ["Use one fixed set of folds, then subtract fold by fold.", "Give both models the same number of tries.", "Training sets overlap, so use the corrected interval.", "Report the mean and the spread over the seeds."][a])
@mcq_t("compare")
def m_floor(rng):
    k = rng.choice([3, 4, 5, 6, 8, 10, 11, 21]); n = rng.choice([200, 500, 1000]); r, w = near(rng, 1 / (k - 1), [1 / k, 1 / (k * n), (k - 1) / k, 1 / (k + 1), 2 / k, 1 / (2 * k), 0], "{:.3f}")
    return finish(rng, "m_floor", f"You repeat {k}-fold cross-validation {n} times. In the corrected interval the variance is multiplied by 1/J + n_test / n_train. Near which value does this factor stop?", "", r, w, f"1/J is almost 0 now. One fold against {k - 1} folds gives 1/{k - 1}, and repeating does not change it.")
@mcq_t("compare")
def m_choose(rng):
    who, what = rng.choice(WHO); N = ["Line", "Small tree", "Large forest", "Boosting"]; b = rng.randint(40, 90); m = rng.choice([3, 4, 5]); a = rng.randrange(4); e = [b + m + rng.randint(2, 4) + 3 * (a - i) if i < a else b + rng.randint(1, m - 1) if i == a else b + rng.randint(0, 2) for i in range(4)]
    if a < 3: e[rng.randint(a + 1, 3)] = b
    else: e[3] = b
    return finish(rng, "m_choose", f"For {who} you predict {what}. The list goes from the simplest to the most complex model. The team decided before: a difference of up to {m} from the lowest error does not matter. Which model do you take?", "model          CV error\n" + "\n".join(f"{x:<14} {y}" for x, y in zip(N, e)), N[a], [x for x in N if x != N[a]], f"The lowest error is {b}, so errors up to {b + m} are good enough. Take the simplest model among these.")
@mcq_t("compare")
def m_seed(rng):
    big = rng.random() < .5; b = rng.uniform(.66, .78); sp = rng.uniform(.01, .025); s = [round(b + v * sp, 3) for v in rng.sample([-1, -.6, -.2, .3, .7, 1], 4)]; d = max(s) - min(s); g = d * rng.uniform(.1, .4); lo = min(s) + (d * rng.uniform(2, 3) if big else g); t = [round(lo + v * d, 3) for v in rng.sample([0, .2, .5, .7, 1], 4)]
    o = ["The new setting is better by more than the seeds explain", "The seeds alone can explain the difference", "The new setting is clearly worse, and this holds with every seed", "The highest single score decides the question"]
    return finish(rng, "m_seed", "Two settings were run with the same folds and the same four seeds. What do you conclude about the accuracy?", "seed          1       2       3       4\nold       " + "   ".join(f"{v:.3f}" for v in s) + "\nnew       " + "   ".join(f"{v:.3f}" for v in t), o[0 if big else 1], [o[i] for i in ([1, 2, 3] if big else [0, 2, 3])], "Compare the two groups of scores: " + ("they do not overlap, and the gap is large." if big else "they overlap, and the means are close."))

# ---------------- coding ----------------
@code_t("space")
def k_loggrid(rng):
    a, n = rng.randint(-4, -1), rng.choice([3, 4, 5, 6]); b = a + rng.randint(3, 6); lo, hi = 10.0 ** a, 10.0 ** b; setup = NP + f"low, high, n = {lo:g}, {hi:g}, {n}"
    sol = "u = np.linspace(np.log10(low), np.log10(high), n)\nvalues = [float(f'{v:.4g}') for v in 10 ** u]"
    return task("k_loggrid", "Even steps on a log scale", "Set `values` to a list of `n` numbers from `low` to `high`, both included, so that each is the one before multiplied by the same factor. Round each value to 4 significant digits with `float(f'{v:.4g}')`.", setup, "values = ", [["[float(v) for v in values]", after(setup, sol, "values"), "values is wrong: take equal steps for the exponent."]], "10 ** np.linspace(np.log10(low), np.log10(high), n)", sol)
@code_t("space")
def k_logdraw(rng):
    u = [round(rng.random(), 3) for _ in range(rng.randint(5, 8))]; a = rng.randint(-4, 0); lo, hi = 10.0 ** a, 10.0 ** (a + rng.randint(2, 6)); c = 10.0 ** (a + 1); setup = NP + f"u = np.array({u})      # uniform draws between 0 and 1\nlow, high = {lo:g}, {hi:g}"
    sol = f"v = 10 ** (np.log10(low) + u * (np.log10(high) - np.log10(low)))\ndraws = [float(f'{{x:.4g}}') for x in v]\nsmall = float(np.mean(v < {c:g}))"
    return task("k_logdraw", "Turn uniform numbers into log-uniform ones", "Each `u` says how far to go from log10(low) to log10(high): 0 is the start and 1 the end. Set `draws` to the list of values 10^exponent, each as `float(f'{x:.4g}')`. Set `small` to the share of draws below " + f"{c:g} (not rounded).", setup, "draws = \nsmall = ",
                [["[float(x) for x in draws]", after(setup, sol, "draws"), "draws is wrong."], ["round(float(small), 6)", after(setup, sol, "round(small, 6)"), "small is wrong."]], "exponent = np.log10(low) + u * (np.log10(high) - np.log10(low))", sol)
@code_t("space")
def k_edge(rng):
    def one(i):
        n = rng.randint(4, 6); v = sorted(rng.sample([.001, .01, .1, 1, 10, 100, 1000, 10000], n)); i = 0 if i == 0 else n - 1 if i == 1 else rng.randint(1, n - 2); it = [(x, round(5 + abs(j - i) * rng.uniform(.3, .9), 2)) for j, x in enumerate(v)]; rng.shuffle(it); return dict(it), v, i, n
    Q = [one(j) for j in (0, 1, 2, rng.randrange(3))]; rng.shuffle(Q); want = ["lower" if i == 0 else "higher" if i == n - 1 else "inside" for _, v, i, n in Q]
    return task("k_edge", "Is the winner at the edge?", "`errors` is a dictionary from a setting's value to its CV error, in any order. Write `advice(errors)`: find the value with the lowest error. Return `'lower'` if it is the smallest value that was tried, `'higher'` if it is the largest, and `'inside'` otherwise.", f"example = {Q[0][0]}", "def advice(errors):\n    pass", [[f"[advice(e) for e in {[q[0] for q in Q]}]", want, "advice is wrong."]], "best = min(errors, key=errors.get)", "def advice(errors):\n    best = min(errors, key=errors.get)\n    if best == min(errors):\n        return 'lower'\n    if best == max(errors):\n        return 'higher'\n    return 'inside'")
@code_t("space")
def k_fixspace(rng):
    sd, n = rng.randint(1, 9999), rng.choice([200, 300, 400]); a = rng.choice([-4, -3, -2]); b = a + rng.choice([4, 6]); K = rng.randint(5, 12); setup = NP + f"rng = np.random.default_rng({sd})\nu = rng.random({n})\nw = rng.random({n})"
    bad = f"alpha = {10.0 ** a:g} + u * ({10.0 ** b:g} - {10.0 ** a:g})\nk = 1 + (w * {K - 1}).astype(int)"; good = f"alpha = 10 ** ({a} + u * {b - a})\nk = 1 + (w * {K}).astype(int)"
    return task("k_fixspace", "Repair the random draws", f"The program should turn the uniform numbers `u` and `w` into random settings: `alpha` log-uniform between {10.0 ** a:g} and {10.0 ** b:g} (a larger `u` gives a larger alpha), and `k` a whole number from 1 to {K}, **both included** and equally likely. It has two mistakes. Correct both lines.", setup, bad,
                [["[float(f'{v:.4g}') for v in alpha[:5]]", after(setup, good, "[float(f'{v:.4g}') for v in alpha[:5]]"), "alpha is not log-uniform: draw the exponent."], ["[int(k.min()), int(k.max()), int(k[:20].sum())]", after(setup, good, "[int(k.min()), int(k.max()), int(k[:20].sum())]"), f"k must reach {K} with equal chances."]], f"The exponent runs from {a} to {b}. (w * m).astype(int) gives 0 to m − 1.", good)

@code_t("search")
def k_grid(rng):
    A, B = sorted(rng.sample([.01, .1, 1, 10, 100], 3)), sorted(rng.sample([2, 3, 4, 6, 8, 12], 3)); c, d = rng.choice([-1.5, -.5, .4, 1.3]), rng.choice([3.4, 5.3, 7.2]); setup = f"import math\nfrom itertools import product\ndef error(alpha, depth):\n    return round(5 + abs(math.log10(alpha) - ({c})) + 0.3 * abs(depth - {d}), 3)\nalphas = {A}\ndepths = {B}"
    sol = "table = {(a, d): error(a, d) for a, d in product(alphas, depths)}\nbest = min(table, key=table.get)\nlowest = table[best]\ntries = len(table)"
    return task("k_grid", "Grid search by hand", "Call `error(alpha, depth)` for every combination. Set `best` to the tuple `(alpha, depth)` with the lowest error, `lowest` to that error and `tries` to the number of combinations.", setup, "best = \nlowest = \ntries = ", [["list(best)", after(setup, sol, "list(best)"), "best is wrong."], ["lowest", after(setup, sol, "lowest"), "lowest is wrong."], ["tries", 9, "tries is wrong."]], "for a, d in product(alphas, depths)", sol)
@code_t("search")
def k_tries(rng):
    q = [(rng.choice([.01, .02, .05, .08, .1, .2]), rng.choice([.5, .8, .9, .95, .99])) for _ in range(4)]
    return task("k_tries", "How many random tries?", "Write `tries(q, p)`: the smallest whole number n for which the chance of at least one good try, 1 − (1 − q)ⁿ, is at least p. Here q is the share of good combinations.", "import math", "def tries(q, p):\n    pass", [[f"[tries(q, p) for q, p in {q}]", [next(n for n in range(1, 2000) if 1 - (1 - a) ** n >= b) for a, b in q], "tries is wrong."]], "Start with n = 1 and count up in a while loop", "def tries(q, p):\n    n = 1\n    while 1 - (1 - q) ** n < p:\n        n += 1\n    return n")
@code_t("search")
def k_fixrandom(rng):
    n = rng.randint(6, 9); C = [{"alpha": float(f"{10 ** rng.uniform(-3, 3):.3g}"), "depth": rng.randint(1, 12)} for _ in range(n)]; b = [rng.randint(8, 30) for _ in range(n)]; F = [[v + rng.randint(-5, 5) for _ in range(4)] for v in b]; m = [sum(f) for f in F]
    if m.count(min(m)) > 1: i = m.index(min(m)); F[i][0] -= 1
    setup = f"candidates = {C}\nfold_errors = {F}      # one list of 4 errors for each candidate"
    bad = "best, best_error = None, 0\nfor c, e in zip(candidates, fold_errors):\n    mean = sum(e) / len(candidates)\n    if mean > best_error:\n        best, best_error = c, mean"; good = "best, best_error = None, float('inf')\nfor c, e in zip(candidates, fold_errors):\n    mean = sum(e) / len(e)\n    if mean < best_error:\n        best, best_error = c, mean"
    return task("k_fixrandom", "Repair the search loop", "The loop should find the candidate with the **lowest** mean error over its folds and store it in `best`, with its mean error in `best_error`. It has three mistakes: the start value, the mean and the comparison. Correct them.", setup, bad, [["best", after(setup, good, "best"), "best is wrong."], ["round(float(best_error), 6)", after(setup, good, "round(best_error, 6)"), "best_error is wrong."]], "Start with float('inf') and keep a candidate only if its mean is lower", good)
@code_t("search")
def k_gs(rng):
    sd = rng.randint(1, 9999); al = sorted(rng.sample([.01, .1, 1, 10, 100, 1000], 4)); k = rng.choice([3, 4, 5]); setup = f"import numpy as np\nfrom sklearn.linear_model import Ridge\nfrom sklearn.model_selection import GridSearchCV, KFold\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\nrng = np.random.default_rng({sd})\nX = rng.normal(size=(60, 8)) * 20\ny = 30 + X @ rng.normal(0, 0.1, 8) + rng.normal(0, 3, 60)\nmodel = make_pipeline(StandardScaler(), Ridge())"
    sol = f"s = GridSearchCV(model, {{'ridge__alpha': {al}}}, cv=KFold({k}), scoring='neg_root_mean_squared_error').fit(X, y)\nbest = s.best_params_['ridge__alpha']\nerror = round(-s.best_score_, 3)"
    return task("k_gs", "Search inside a pipeline", f"Tune the setting `alpha` of the step `ridge` with `GridSearchCV` over {al}, with `cv=KFold({k})` and `scoring='neg_root_mean_squared_error'`. Set `best` to the best alpha and `error` to its CV error as a **positive** number, rounded to 3.", setup, "best = \nerror = ", [["float(best)", after(setup, sol, "float(best)"), "best is wrong."], ["float(error)", after(setup, sol, "float(error)"), "error is wrong."]], "The name is 'ridge__alpha'; use best_params_ and -best_score_", sol)
@code_t("search")
def k_first(rng):
    n = rng.randint(9, 14); e = [round(rng.uniform(4, 9), 2) for _ in range(n)]; t = [rng.randint(1, 6) for _ in range(n)]; B = rng.randint(sum(t) // 2, sum(t) - 2); setup = f"errors = {e}      # result of random try 0, 1, 2, ...\nminutes = {t}      # time of each try\nbudget = {B}"
    sol = "used, done = 0, 0\nfor m in minutes:\n    if used + m > budget:\n        break\n    used += m\n    done += 1\nbest = min(errors[:done])"
    return task("k_first", "Stop when the budget is used", "The tries run one after another, in the given order. Stop before the first try that would bring the total time **above** `budget`; later tries do not run. Set `done` to the number of finished tries and `best` to the lowest error among them.", setup, "done = \nbest = ", [["done", after(setup, sol, "done"), "done is wrong."], ["best", after(setup, sol, "best"), "best is wrong: use only the finished tries."]], "Add the minutes in a loop and break before the budget is passed", sol)

@code_t("smart")
def k_schedule(rng):
    q = [(rng.randint(8, 90), rng.choice([20, 50, 100, 150]), rng.choice([2, 3, 4])) for _ in range(3)]
    def s(n, r, f):
        o = []
        while n >= 1: o.append([n, r]); n, r = n // f, r * f
        return o
    return task("k_schedule", "Plan the rounds", "Write `rounds(n, r, f)`: a list of `[candidates, rows]` for successive halving. Start with n candidates and r rows each. In each next round, divide the candidates by f without a remainder and multiply the rows by f. Stop when no candidate would be left.", "", "def rounds(n, r, f):\n    pass", [[f"[[list(x) for x in rounds(*q)] for q in {q}]", [s(*x) for x in q], "rounds is wrong."]], "while n >= 1: append, then n, r = n // f, r * f", "def rounds(n, r, f):\n    out = []\n    while n >= 1:\n        out.append([n, r])\n        n, r = n // f, r * f\n    return out")
def halving(rng):
    f = rng.choice([2, 3]); n = 8 if f == 2 else 9; N = rng.sample("ABCDEFGHJKLM", n); R = [100 * f ** i for i in range(4 if f == 2 else 3)]; E = {c: dict(zip(R, sorted([round(rng.uniform(5, 20), 2) for _ in R], reverse=True))) for c in N}
    return f, f"error = {E}      # error[candidate][rows]\nalive = {N}"
@code_t("smart")
def k_halve(rng):
    f, setup = halving(rng); sol = f"rows, work = 100, 0\nwhile True:\n    work += rows * len(alive)\n    alive = sorted(alive, key=lambda c: error[c][rows])\n    if len(alive) == 1:\n        break\n    alive = alive[:len(alive) // {f}]\n    rows *= {f}\nwinner = alive[0]"
    return task("k_halve", "Run a tournament", f"`error[c][r]` is the error of candidate `c` with `r` rows. Do successive halving with factor {f}: start with all candidates and 100 rows, keep the best 1/{f}, multiply the rows by {f}, and go on until one candidate is left. This last one is also run once with the larger number of rows. Set `winner` to it and `work` to the sum of candidates × rows over all rounds.", setup, "winner = \nwork = ", [["winner", after(setup, sol, "winner"), "winner is wrong."], ["int(work)", after(setup, sol, "work"), "work is wrong: count the last round too."]], "sorted(alive, key=lambda c: error[c][rows])", sol)
@code_t("smart")
def k_fixhalf(rng):
    f, setup = halving(rng); good = f"rows = 100\nwhile len(alive) > 1:\n    order = sorted(alive, key=lambda c: error[c][rows])\n    alive = order[:len(alive) // {f}]\n    rows = rows * {f}\nwinner = alive[0]"; bad = f"rows = 100\nwhile len(alive) > 1:\n    order = sorted(alive, key=lambda c: error[c][100])\n    alive = order[-(len(alive) // {f}):]\n    rows = rows + {f}\nwinner = alive[0]"
    return task("k_fixhalf", "Repair the tournament", f"The program should do successive halving with factor {f}: in each round, sort the candidates by their error with the **present** number of rows, keep the best 1/{f}, and multiply the rows by {f}. Three lines inside the loop are wrong. Correct them.", setup, bad, [["winner", after(setup, good, "winner"), "winner is wrong."], ["int(rows)", after(setup, good, "rows"), "rows is wrong at the end."]], "error[c][rows], order[:m], rows * factor", good)
@code_t("smart")
def k_next(rng):
    while True:
        n = rng.randint(5, 7); a = sorted(rng.sample([.001, .01, .1, 1, 10, 100, 1000, 10000], n)); m = [round(rng.uniform(4, 8), 2) for _ in a]; s = [round(rng.uniform(.05, 1), 2) for _ in a]; k = rng.choice([1, 1.5, 2, 3]); T = rng.sample(range(n), 2); h = sorted(round(m[i] - k * s[i], 4) for i in range(n) if i not in T)
        if h[1] - h[0] > .01: break
    setup = NP + f"alphas = {a}\nguess = np.array({m})\nsd = np.array({s})\ntried = {sorted(a[i] for i in T)}"; sol = f"hope = guess - {k:g} * sd\nleft = [i for i in range(len(alphas)) if alphas[i] not in tried]\ni = min(left, key=lambda i: hope[i])\nnext_alpha = alphas[i]\nvalue = round(float(hope[i]), 3)"
    return task("k_next", "Choose the next try", f"A surrogate gives a guess and a standard deviation for each alpha. Set `next_alpha` to the alpha with the lowest guess − {k:g} × sd among those that are **not** in `tried`, and `value` to that lowest number, rounded to 3.", setup, "next_alpha = \nvalue = ", [["float(next_alpha)", after(setup, sol, "float(next_alpha)"), "next_alpha is wrong."], ["float(value)", after(setup, sol, "value"), "value is wrong."]], "Skip the settings that were already tried", sol)

@code_t("nested")
def k_curse(rng):
    p, n, t = rng.choice([.6, .7, .8]), rng.choice([100, 200]), rng.choice([10, 20, 50]); setup = NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\nscores = rng.binomial({n}, {p}, (300, {t})) / {n}      # 300 searches, {t} settings each, true accuracy {p}"
    sol = f"b = scores.max(axis=1)\nwinner = round(float(b.mean()), 4)\ntoo_good = round(float(b.mean() - {p}), 4)\nshare = round(float((b > {p}).mean()), 4)"
    return task("k_curse", "Measure the winner's curse", f"Every setting has a true accuracy of {p}. Each row of `scores` is one search. Set `winner` to the mean, over the searches, of the best score. Set `too_good` to this mean minus {p}, and `share` to the share of searches whose best score is above {p}. Round all to 4.", setup, "winner = \ntoo_good = \nshare = ", [["float(winner)", after(setup, sol, "winner"), "winner is wrong: take the best score of each row first."], ["float(too_good)", after(setup, sol, "too_good"), "too_good is wrong."], ["float(share)", after(setup, sol, "share"), "share is wrong."]], "scores.max(axis=1)", sol)
@code_t("nested")
def k_outer(rng):
    o, i, s = rng.choice([3, 4]), rng.choice([2, 3]), rng.choice([3, 4]); setup = NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\ninner = rng.uniform(0.6, 0.9, ({o}, {s}, {i})).round(3)      # [outer fold, setting, inner fold]\nouter = rng.uniform(0.6, 0.8, ({o}, {s})).round(3)      # [outer fold, setting]: score on the outer fold"
    sol = "m = inner.mean(axis=2)\nchosen = [int(v) for v in m.argmax(axis=1)]\nnested = round(float(np.mean([outer[f, c] for f, c in enumerate(chosen)])), 4)\npromise = round(float(m.max(axis=1).mean()), 4)"
    return task("k_outer", "From scores to a nested result", "Accuracies: higher is better. For each outer fold, choose the setting with the highest **mean inner** score. Set `chosen` to the list of these setting numbers, `nested` to the mean of their scores on the outer folds, and `promise` to the mean of their inner scores. Round the last two to 4.", setup, "chosen = \nnested = \npromise = ", [["[int(v) for v in chosen]", after(setup, sol, "chosen"), "chosen is wrong: use only the inner scores."], ["float(nested)", after(setup, sol, "nested"), "nested is wrong."], ["float(promise)", after(setup, sol, "promise"), "promise is wrong."]], "inner.mean(axis=2).argmax(axis=1)", sol)
@code_t("nested")
def k_fixnested(rng):
    D = rng.choice([[1, 2, 3, 5], [1, 2, 4], [1, 3, 6]]); k = rng.choice([4, 5]); setup = NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\nx = rng.uniform(-1, 1, 60)\ny = 10 * x ** 2 + 3 * x + rng.normal(0, 3, 60)\nfold = np.arange(60) % {k}\ndegrees = {D}\ndef rmse(d, train, test):\n    c = np.polyfit(x[train], y[train], d)\n    return np.sqrt(np.mean((y[test] - np.polyval(c, x[test])) ** 2))"
    T = "scores = []\nfor f in range(%d):\n    inside = [g for g in range(%d)%s]\n    table = {d: np.mean([rmse(d, %s, fold == g) for g in inside]) for d in degrees}\n    best = min(table, key=table.get)\n    scores.append(rmse(best, %s, fold == f))\nresult = round(float(np.mean(scores)), 4)"
    good = T % (k, k, " if g != f", "(fold != f) & (fold != g)", "fold != f"); bad = T % (k, k, "", "fold != g", "fold >= 0")
    return task("k_fixnested", "Repair a leaking nested cross-validation", "For each outer fold f, the inner loop should use only the other folds: test on each fold g ≠ f and train on the rows that are in neither f nor g. The best degree is then trained on all rows outside f and scored on f. The program lets fold f leak in at three places. Repair it. `result` is the mean outer RMSE.", setup, bad, [["float(result)", after(setup, good, "result"), "result is wrong: fold f must stay hidden until the last step."]], "inside needs 'if g != f'; the inner training rows are (fold != f) & (fold != g)", good)
@code_t("nested")
def k_threeway(rng):
    n = rng.randint(6, 9); N = rng.sample("ABCDEFGHJKLM", n); V = [round(rng.uniform(.65, .85), 3) for _ in N]
    while V.count(max(V)) > 1: V[0] = round(V[0] + .001, 3)
    T = [round(v - rng.uniform(-.02, .09), 3) for v in V]; setup = f"import pandas as pd\ndf = pd.DataFrame({{'validation': {V}, 'test': {T}}}, index={N})"; sol = "winner = df['validation'].idxmax()\nreport = float(df.loc[winner, 'test'])\nfall = round(float(df.loc[winner, 'validation']) - report, 3)"
    return task("k_threeway", "Choose first, then open the test set", "The table holds the accuracy of several settings. Set `winner` to the setting that you may choose honestly, `report` to the accuracy that you may report for it, and `fall` to how much the validation score promised too much (validation − test, rounded to 3).", setup, "winner = \nreport = \nfall = ", [["winner", after(setup, sol, "winner"), "winner is wrong: the test column must not choose."], ["float(report)", after(setup, sol, "report"), "report is wrong."], ["float(fall)", after(setup, sol, "fall"), "fall is wrong."]], "idxmax on one column, then .loc for the other", sol)

def pairs(rng):
    k = rng.choice([4, 5]); r = rng.choice([1, 2, 3]); J = k * r; o = [rng.randint(40, 80) for _ in range(J)]; g = rng.choice([-6, -4, -3, 0, 2]); n = [v + g + rng.randint(-4, 4) for v in o]; nt = rng.choice([20, 30, 50])
    return NP + f"from scipy import stats\nold = np.array({o})\nnew = np.array({n})      # errors on the same {J} test folds\nn_test, n_train = {nt}, {nt * (k - 1)}"
IV = "d = new - old\nJ = len(d)\nhalf = stats.t.ppf(0.975, J - 1) * np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))\n"
@code_t("compare")
def k_corr(rng):
    setup = pairs(rng); sol = IV + "mean = round(float(d.mean()), 3)\ninterval = [round(float(d.mean() - half), 3), round(float(d.mean() + half), 3)]"
    return task("k_corr", "The corrected interval", "Work with d = new − old. Set `mean` to the mean difference and `interval` to `[low, high]`: mean ± t × √((1/J + n_test / n_train) × s²), where J is the number of differences, s² their variance with `ddof=1`, and t is `stats.t.ppf(0.975, J - 1)`. Round to 3 at the end.", setup, "mean = \ninterval = ", [["float(mean)", after(setup, sol, "mean"), "mean is wrong."], ["[float(v) for v in interval]", after(setup, sol, "interval"), "interval is wrong."]], "half = t * np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))", sol)
@code_t("compare")
def k_fixpair(rng):
    setup = pairs(rng); bad = "J = len(old)\nvariance = old.var(ddof=1) + new.var(ddof=1)\nse = round(float(np.sqrt(variance / J)), 4)"; good = "J = len(old)\nvariance = (new - old).var(ddof=1)\nse = round(float(np.sqrt((1 / J + n_test / n_train) * variance)), 4)"
    return task("k_fixpair", "Repair the standard error", "Both models were tested on the same folds in a cross-validation. The program treats them as two separate groups and forgets that training sets overlap. Repair it, so that `se` is the **corrected** standard error of the mean **paired** difference, rounded to 4.", setup, bad, [["float(se)", after(setup, good, "se"), "se is wrong: subtract first, then use 1/J + n_test / n_train."]], "The variance of (new - old), times (1 / J + n_test / n_train)", good)
@code_t("compare")
def k_simple(rng):
    n = rng.randint(4, 6); N = rng.sample(["line", "small tree", "neighbours", "forest", "boosting", "SVM", "large tree"], n); b = rng.randint(30, 60); m = rng.choice([2, 3, 4]); e = [b + v for v in rng.sample([0, 1, 2, 3, 5, 7, 9], n)]; c = rng.sample(range(1, 200), n); setup = f"import pandas as pd\ndf = pd.DataFrame({{'error': {e}, 'cost': {c}}}, index={N})\nmargin = {m}"
    sol = "ok = df[df['error'] <= df['error'].min() + margin]\ngood_enough = sorted(ok.index)\nchoice = ok['cost'].idxmin()"
    return task("k_simple", "The cheapest model that is good enough", "A model is good enough if its error is at most the lowest error plus `margin`. Set `good_enough` to the sorted list of the names of these models, and `choice` to the one of them with the lowest cost.", setup, "good_enough = \nchoice = ", [["list(good_enough)", after(setup, sol, "good_enough"), "good_enough is wrong."], ["choice", after(setup, sol, "choice"), "choice is wrong."]], "ok = df[df['error'] <= df['error'].min() + margin]", sol)
@code_t("compare")
def k_log(rng):
    S = rng.sample(["depth 2", "depth 3", "depth 5", "depth 8", "depth 12"], 3); rows = [(s, sd, round(b + rng.uniform(-.03, .03), 3)) for s in S for b in [rng.uniform(.7, .8)] for sd in range(1, rng.randint(4, 6))]; rng.shuffle(rows); setup = f"import pandas as pd\nlog = pd.DataFrame({rows}, columns=['settings', 'seed', 'score'])"
    sol = "g = log.groupby('settings')['score']\nm = g.mean()\nmeans = m.round(4).to_dict()\nbest = m.idxmax()\nwidest = (g.max() - g.min()).round(6).idxmax()"
    return task("k_log", "Read the experiment log", "Each settings text was run with several seeds. Set `means` to a dictionary from settings to its mean score, rounded to 4. Set `best` to the settings with the highest mean (not the highest single score), and `widest` to the settings whose scores have the largest range, highest − lowest.", setup, "means = \nbest = \nwidest = ", [["{k: float(v) for k, v in means.items()}", after(setup, sol, "{k: float(v) for k, v in means.items()}"), "means is wrong."], ["best", after(setup, sol, "best"), "best is wrong: compare the means."], ["widest", after(setup, sol, "widest"), "widest is wrong."]], "log.groupby('settings')['score']", sol)

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
