# Data Science lesson 10 (feature analysis and selection): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m
PD = "import numpy as np\nimport pandas as pd\n"
def ev(setup, expr): return eval(run(setup, expr))
FE = ["age", "visits", "calls", "minutes", "orders", "distance", "weight"]

# ---------------- multiple choice ----------------
@mcq_t("signal")
def m_smd(rng):
    d = rng.choice([2, 3, 6]); s = rng.choice([4, 5, 8, 10]); a = rng.randint(40, 60)
    return finish(rng, "m_smd", f"Mean age is {a} in one group and {a + d} in the other. Both standard deviations are {s}. What is the standardised mean difference?", "", f"{d / s:g}", [f"{d}", f"{d / s ** 2:.3g}", f"{d * s}"], "Divide the difference of the means by the typical standard deviation.")
@mcq_t("signal")
def m_small(rng):
    n = rng.choice([2, 3, 4]); w = rng.choice(["ward", "city", "shop", "product"])
    return finish(rng, "m_small", f"One {w} has the highest rate of all, from only {n} records. What is the best first reaction?", "", "Treat it as noise until there is more data", [f"Report it as the most important {w}", f"Remove every {w} with a high rate", "Multiply the rate by the number of records"], "Tiny groups jump to the top and bottom of any ranking. Show counts and shrink the rates.")
@mcq_t("signal")
def m_shrink(rng):
    n = rng.choice([5, 10, 50]); r = rng.randint(1, n); k = rng.choice([10, 50]); a = rng.choice([0.1, 0.2]); f = lambda v: f"{v:.3f}"; w = [f(r / n), f(a), f((r + a) / (n + k)), f((r + k * a) / n)]; t = f((r + k * a) / (n + k))
    return finish(rng, "m_shrink", f"A group has {r} successes in {n} records. The overall rate is {a}. Shrink its rate with {k} imaginary average records. What do you get?", "", t, [x for x in w if x != t], f"({r} + {k} × {a}) / ({n} + {k}).")
@mcq_t("signal")
def m_ushape(rng):
    c = rng.choice([0.0, 0.01, 0.02, -0.01]); f = rng.choice(["Room temperature and comfort", "Dose and well-being", "Sleep hours and illness"])
    return finish(rng, "m_ushape", f"{f} have correlation {c}, but the outcome differs a lot between bands. What explains this?", "", "The relation is curved", ["The correlation was computed on too few rows", "The two columns are unrelated", "The bands always create a difference"], "Correlation sees only straight lines. A U-shape can have a correlation near 0.")
@mcq_t("overlap")
def m_vif(rng):
    r = rng.choice([0.5, 0.75, 0.8, 0.9, 0.95, 0.98]); v = 1 / (1 - r)
    return finish(rng, "m_vif", f"The other features predict a feature with R² = {r}. What is its VIF?", "", f"{v:g}" if abs(v - round(v)) > 1e-9 else f"{round(v)}", [f"{r}", f"{1 / r:.3g}", f"{1 - r:.2g}"], "VIF = 1 / (1 − R²).")
@mcq_t("overlap")
def m_vifmany(rng):
    k = rng.choice([3, 4, 5])
    return finish(rng, "m_vifmany", f"{k} features have a VIF above 10. What should you do?", "", "Remove the worst one, then compute again", [f"Remove all {k} at once", "Keep them all and raise the limit", "Standardise them, then compute again"], "Removing one often repairs the others. Standardising does not change a VIF.")
@mcq_t("overlap")
def m_unstable(rng):
    a, b = rng.choice([("weight in kg", "weight in pounds, rounded"), ("orders", "invoices"), ("age", "years since birth, estimated")])
    return finish(rng, "m_unstable", f"A linear regression uses both **{a}** and **{b}**. What suffers most?", "", "The meaning of each single weight", ["The predictions on similar data", "The number of rows that can be used", "The size of the outcome's variance"], "The model cannot divide the credit between near-copies. Their combined effect is still right.")
@mcq_t("overlap")
def m_twins(rng):
    r = rng.choice([0.95, 0.97, 0.99])
    return finish(rng, "m_twins", f"Two features correlate at {r}. What should decide which one to keep?", "", "Cost, timing and how easy it is to explain", ["Which one has the larger mean", "Which one comes first in the file", "Which one has the larger variance"], "They carry nearly the same information, so practical reasons decide.")
@mcq_t("filters")
def m_false(rng):
    n = rng.choice([200, 400, 1000, 3000]); a = rng.choice([0.05, 0.01])
    return finish(rng, "m_false", f"You test {n:,} useless features at the {a:.0%} level. About how many look significant?", "", f"{n * a:g}", ["0", f"{n * a * 10:g}", f"{n:,}"], "Each has that chance of a false positive, so multiply.")
@mcq_t("filters")
def m_filterkind(rng):
    d, a = rng.choice([("Every row has its own value, like a patient number", "Identifier"), ("All rows hold the same value", "Constant"), ("92% of the values are empty", "Mostly missing"), ("Two columns agree in every row", "Duplicate")])
    return finish(rng, "m_filterkind", f"{d}. Which reason for dropping a column is this?", "", a, [x for x in ["Identifier", "Constant", "Mostly missing", "Duplicate"] if x != a], "These quick checks need no model at all.")
@mcq_t("filters")
def m_inter(rng):
    a, b = rng.choice([("drug A", "drug B"), ("age", "dose"), ("discount", "season")])
    return finish(rng, "m_inter", f"Alone, neither {a} nor {b} relates to the outcome. Together they decide it. What is this called?", "", "An interaction", ["Leakage", "Redundancy", "Shrinkage"], "Methods that judge one column at a time miss it.")
@mcq_t("filters")
def m_bonf(rng):
    n = rng.choice([10, 20, 50, 100, 500])
    return finish(rng, "m_bonf", f"You screen {n} features and want an overall α of 0.05. What is the Bonferroni limit for each p-value?", "", f"{0.05 / n:g}", ["0.05", f"{0.05 * n:g}", f"{1 / n:g}"], "Divide α by the number of tests.")
@mcq_t("models")
def m_forward(rng):
    s = rng.sample(range(40, 80), 3); n = rng.sample(FE, 3); b = max(range(3), key=lambda i: s[i])
    return finish(rng, "m_forward", f"One feature is already chosen, with R² 0.38. Adding a second gives: {', '.join(f'{n[i]} 0.{s[i]}' for i in range(3))}. What does forward selection do next?", "", f"Add {n[b]}", [f"Add {n[i]}" for i in range(3) if i != b] + ["Stop, because one feature is enough"], "It adds the feature that improves the score most.")
@mcq_t("models")
def m_lasso(rng):
    w = [rng.choice([1.2, -0.8, 2.1]), 0.0, rng.choice([0.4, -0.3]), 0.0]; n = rng.sample(FE, 4); rng.shuffle(w); keep = [a for a, b in zip(n, w) if b != 0]; drop = [a for a, b in zip(n, w) if b == 0]
    return finish(rng, "m_lasso", "Which features did lasso select?", f"features: {n}\ncoef_   : {w}", " and ".join(keep), [" and ".join(drop), "all four", next(a for a, b in zip(n, w) if b == max(w, key=abs)) + " only"], "Lasso sets weak weights to exactly 0. A negative weight is still selected.")
@mcq_t("models")
def m_alpha(rng):
    up = rng.random() < 0.5
    return finish(rng, "m_alpha", f"You make lasso's `alpha` much {'larger' if up else 'smaller'}. What happens?", "", "Fewer features are kept" if up else "More features are kept", ["More features are kept" if up else "Fewer features are kept", "The same features are kept with larger weights", "The features are standardised"], "A stronger penalty pushes more weights to exactly zero.")
@mcq_t("models")
def m_perm(rng):
    a = rng.choice([0.8, 0.7, 0.75]); d = rng.sample([0.0, 0.05, 0.12, 0.2, 0.31], 3); n = rng.sample(FE, 3); b = max(range(3), key=lambda i: d[i])
    return finish(rng, "m_perm", f"A model scores {a} on unseen data. After shuffling one column at a time the scores are: {', '.join(f'{n[i]} {a - d[i]:.2f}' for i in range(3))}. Which feature does the model need most?", "", n[b], [n[i] for i in range(3) if i != b] + ["It cannot be known"], "The largest drop after shuffling marks the most important feature.")
@mcq_t("honest")
def m_leak(rng):
    goal, a, w = rng.choice([("readmission within 30 days, on the day of discharge", "the result of a call one week later", ["age", "number of earlier visits", "blood pressure at admission"]), ("whether an order will be returned, when it is placed", "the refund amount", ["the item's price", "the customer's past orders", "the delivery city"]), ("which customers will leave next month", "the reason given when closing the account", ["months as a customer", "support calls last month", "the current plan"])])
    return finish(rng, "m_leak", f"You predict **{goal}**. Which feature leaks the answer?", "", a, w, "Ask whether the value is known at the moment of prediction.")
@mcq_t("honest")
def m_inside(rng):
    k = rng.choice([5, 10])
    return finish(rng, "m_inside", f"You use {k}-fold cross-validation. Where must feature selection happen?", "", "Inside each fold, on the training part only", ["Once, on all rows, before the folds are made", "Once, on the test parts joined together", "After cross-validation, using its best fold"], "Selection is part of training. Otherwise test rows help to choose and the score is too optimistic.")
@mcq_t("honest")
def m_toogood(rng):
    r = rng.choice([0.97, 0.98, 0.99])
    return finish(rng, "m_toogood", f"One feature correlates with the outcome at {r}. What do you check first?", "", "When and how the value is recorded", ["Whether more features of that kind exist", "Whether the model trains fast enough", "Whether its units should be changed"], "Too good usually means that it is recorded after the outcome.")
@mcq_t("honest")
def m_stable(rng):
    p = rng.choice([40, 50, 55])
    return finish(rng, "m_stable", f"In 200 resamples a feature is selected {p}% of the time. What should the report say?", "", "The data cannot settle whether it matters", ["It is one of the main drivers", f"It explains {p}% of the outcome", "It is certainly noise"], "The choice depends on which rows are in the sample. Say so.")

# ---------------- coding ----------------
def groups(rng, k=3, n=5):
    cols = rng.sample(FE, k); y = [0] * n + [1] * n; d = {}
    for i, c in enumerate(cols): b = rng.randint(20, 60); s = [0, 4, 9][i % 3] * rng.choice([1, -1]); d[c] = [b + rng.randint(-6, 6) + (s if v else 0) for v in y]
    return d, y
@code_t("signal")
def k_smd(rng):
    d, y = groups(rng); s = PD + f"df = pd.DataFrame({d})\ny = np.array({y})"; f = "abs(df[y == 1].mean() - df[y == 0].mean()) / ((df[y == 1].var() + df[y == 0].var()) / 2) ** 0.5"
    return task("k_smd", "Which feature separates the groups?", "Set `smd` to a Series with each column's absolute standardised mean difference between the rows with y = 1 and y = 0 (pandas `var()`, average the two variances), rounded to 3, and `best` to the name of the largest.", s, "smd = \nbest = ", [["{k: float(v) for k, v in smd.items()}", ev(s, f"{{k: float(v) for k, v in ({f}).round(3).items()}}"), "smd is wrong."], ["best", ev(s, f"({f}).idxmax()"), "best is wrong."]],
                "a, b = df[y == 1], df[y == 0]; abs(a.mean() - b.mean()) / ((a.var() + b.var()) / 2) ** 0.5", f"smd = ({f}).round(3)\nbest = ({f}).idxmax()")
@code_t("signal")
def k_rate(rng):
    c = rng.sample(["heart", "lung", "skin", "eye", "bone"], 3); w = [c[0]] * rng.randint(8, 12) + [c[1]] * rng.randint(6, 9) + [c[2]] * 2; v = [int(rng.random() < 0.4) for _ in w]; v[0], v[-1], v[1] = 1, 1, 0; k = rng.choice([5, 10, 20])
    s = PD + f"df = pd.DataFrame({{'ward': {w}, 'readmitted': {v}}})"; e = f"(lambda g: ((g['sum'] + {k} * df.readmitted.mean()) / (g['count'] + {k})).round(3))(df.groupby('ward').readmitted.agg(['sum', 'count']))"
    return task("k_rate", "Shrink the small groups", f"Set `rate` to a Series with each ward's readmission rate, shrunk towards the overall rate with **{k} imaginary average patients**: (readmitted + {k} × overall) ÷ (patients + {k}), rounded to 3.", s, "rate = ", [["{k: float(v) for k, v in rate.items()}", ev(s, f"{{k: float(v) for k, v in {e}.items()}}"), "rate is wrong."]],
                "g = df.groupby('ward').readmitted.agg(['sum', 'count'])", f"g = df.groupby('ward').readmitted.agg(['sum', 'count'])\nrate = ((g['sum'] + {k} * df.readmitted.mean()) / (g['count'] + {k})).round(3)")
@code_t("signal")
def k_bands(rng):
    x = [rng.randint(15, 45) for _ in range(12)] + [16, 24, 40]; y = [int(rng.random() < (0.75 if v < 20 or v > 34 else 0.2)) for v in x]; s = PD + f"df = pd.DataFrame({{'bmi': {x}, 'ill': {y}}})"
    e = "df.groupby(pd.cut(df.bmi, [0, 20, 30, 60], labels=['low', 'middle', 'high']), observed=True).ill.mean().round(3)"
    return task("k_bands", "The rate per band", "Cut `bmi` into the bands (0, 20], (20, 30] and (30, 60] with the labels `low`, `middle` and `high`. Set `rate` to the mean of `ill` per band, rounded to 3.", s, "rate = ", [["{str(k): float(v) for k, v in rate.items()}", ev(s, f"{{str(k): float(v) for k, v in {e}.items()}}"), "rate is wrong."]],
                "pd.cut(df.bmi, [0, 20, 30, 60], labels=[...]), then groupby", f"rate = {e}")
@code_t("overlap")
def k_pairs(rng):
    c = rng.sample(FE, 4); a = [rng.randint(10, 60) for _ in range(9)]; b = [rng.randint(10, 60) for _ in range(9)]; d = {c[0]: a, c[1]: b, c[2]: [2 * v + rng.randint(-2, 2) for v in a], c[3]: [100 - v + rng.randint(-2, 2) for v in b]}; s = PD + f"df = pd.DataFrame({d})"
    e = "sorted(sorted([a, b]) for i, a in enumerate(df.columns) for b in df.columns[i + 1:] if abs(df[a].corr(df[b])) > 0.9)"
    return task("k_pairs", "Find the twins", "Set `pairs` to a sorted list of the column pairs whose **absolute** correlation is above 0.9. Write each pair as an alphabetically sorted list of two names, and include it once.", s, "pairs = ", [["[list(p) for p in pairs]", ev(s, e), "pairs is wrong. A strong negative correlation counts too."]],
                "Loop over i < j and test abs(df[a].corr(df[b])) > 0.9", f"pairs = {e}")
@code_t("overlap")
def k_vif(rng):
    c = rng.sample(FE, 3); a = [rng.randint(10, 60) for _ in range(12)]; b = [rng.randint(10, 60) for _ in range(12)]; d = {c[0]: a, c[1]: b, c[2]: [x + y + rng.randint(-6, 6) for x, y in zip(a, b)]}; s = PD + f"from sklearn.linear_model import LinearRegression\ndf = pd.DataFrame({d})"
    e = "{c: float(round(1 / (1 - LinearRegression().fit(df.drop(columns=c), df[c]).score(df.drop(columns=c), df[c])), 2)) for c in df.columns}"
    return task("k_vif", "Compute the VIFs", "Set `vif` to a dictionary from each column to its variance inflation factor, 1 / (1 − R²), where R² comes from a `LinearRegression` that predicts the column from all the others. Round to 2.", s, "vif = ", [["{k: float(v) for k, v in vif.items()}", ev(s, e), "vif is wrong."]],
                "X = df.drop(columns=c); r2 = LinearRegression().fit(X, df[c]).score(X, df[c])", f"vif = {e}")
@code_t("filters")
def k_clean(rng):
    n = 8; d = {"patient_id": [f"P{rng.randint(100, 999)}{i}" for i in range(n)], "country": ["PK"] * n, "age": [rng.randint(20, 80) for _ in range(n - 1)] + [None], "fax": [None] * (n - 1) + [1.0], "ward": [rng.choice(["heart", "lung"]) for _ in range(n - 2)] + ["heart", "lung"]}; ks = list(d); rng.shuffle(ks)
    s = PD + f"df = pd.DataFrame({ {k: d[k] for k in ks} })"
    return task("k_clean", "Throw out the rubbish", "Set `drop` to the sorted list of columns that are constant (one different value), or have more than half of their values missing, or are text with a different value in every row.", s, "drop = ", [["list(drop)", ["country", "fax", "patient_id"], "drop is wrong."]],
                "df[c].nunique() == 1, df[c].isna().mean() > 0.5, df[c].dtype == object and df[c].nunique() == len(df)", "drop = sorted(c for c in df if df[c].nunique() == 1 or df[c].isna().mean() > 0.5\n              or (df[c].map(type).eq(str).all() and df[c].nunique() == len(df)))")
@code_t("filters")
def k_topk(rng):
    d, y = groups(rng, 5, 6); k = rng.choice([2, 3]); s = PD + f"df = pd.DataFrame({d})\ny = pd.Series({y})"; f = "sorted(df.columns, key=lambda c: (-abs(df[c].corr(y)), c))"
    return task("k_topk", "Keep the best k", f"Set `top` to the names of the {k} columns with the largest **absolute** correlation with `y`, strongest first.", s, "top = ", [["list(top)", ev(s, f"{f}[:{k}]"), "top is wrong."]], "df.corrwith(y).abs().sort_values(ascending=False)", f"top = {f}[:{k}]")
@code_t("filters")
def k_pair(rng):
    flip = rng.random() < 0.5; a = [0, 0, 1, 1] * 4; b = [0, 1, 0, 1] * 4; y = [int((p == q) != flip) for p, q in zip(a, b)]; i = rng.randrange(16); y[i] = 1 - y[i]
    s = PD + f"df = pd.DataFrame({{'a': {a}, 'b': {b}, 'y': {y}}})"
    return task("k_pair", "Look at the pair", "Set `alone` to the difference between the mean of y with a = 1 and with a = 0, and `together` to the difference between the mean of y when a **equals** b and when it does not. Round both to 3.", s, "alone = \ntogether = ", [["float(alone)", ev(s, "float(round(df[df.a == 1].y.mean() - df[df.a == 0].y.mean(), 3))"), "alone is wrong."], ["float(together)", ev(s, "float(round(df[df.a == df.b].y.mean() - df[df.a != df.b].y.mean(), 3))"), "together is wrong."]],
                "df[df.a == df.b].y.mean()", "alone = round(df[df.a == 1].y.mean() - df[df.a == 0].y.mean(), 3)\ntogether = round(df[df.a == df.b].y.mean() - df[df.a != df.b].y.mean(), 3)")
SY = "import numpy as np\nrng = np.random.default_rng({seed})\nX = rng.normal(size=(60, 4))\ny = {a} * X[:, {i}] + {b} * X[:, {j}] + rng.normal(0, 0.5, 60)\n"
def synth(rng): i, j = rng.sample(range(4), 2); return SY.format(seed=rng.randint(1, 9999), a=rng.choice([2, 3, -2]), b=rng.choice([1, 1.5, -1]), i=i, j=j)
@code_t("models")
def k_forward(rng):
    s = synth(rng) + "from sklearn.linear_model import LinearRegression\nfrom sklearn.model_selection import cross_val_score\ndef score(cols):\n    return cross_val_score(LinearRegression(), X[:, cols], y, cv=3).mean()"
    sol = "chosen = []\nfor _ in range(2):\n    best = max((j for j in range(4) if j not in chosen), key=lambda j: score(chosen + [j]))\n    chosen.append(best)"
    return task("k_forward", "Two steps of forward selection", "`score(cols)` returns the cross-validated R² for a list of column numbers. Start with no columns and do **two steps** of forward selection. Set `chosen` to the list of the two column numbers, in the order they were added.", s, "chosen = ", [["[int(j) for j in chosen]", ev(s + "\n" + sol, "[int(j) for j in chosen]"), "chosen is wrong."]], "max(candidates, key=lambda j: score(chosen + [j]))", sol)
@code_t("models")
def k_lasso(rng):
    s = synth(rng) + "from sklearn.linear_model import Lasso\nfrom sklearn.preprocessing import StandardScaler"; al = rng.choice([0.2, 0.3, 0.4]); sol = f"Z = StandardScaler().fit_transform(X)\ncoef = Lasso(alpha={al}).fit(Z, y).coef_\nkept = [j for j in range(4) if coef[j] != 0]"
    return task("k_lasso", "Select with lasso", f"Standardise X with `StandardScaler`, fit `Lasso(alpha={al})`, and set `coef` to the weights and `kept` to the list of column numbers whose weight is not zero.", s, "coef = \nkept = ", [["[float(round(c, 4)) for c in coef]", ev(s + "\n" + sol, "[float(round(c, 4)) for c in coef]"), "coef is wrong."], ["[int(j) for j in kept]", ev(s + "\n" + sol, "[int(j) for j in kept]"), "kept is wrong."]], "Lasso(alpha=...).fit(Z, y).coef_", sol)
@code_t("models")
def k_perm(rng):
    s = synth(rng) + "from sklearn.linear_model import LinearRegression\nmodel = LinearRegression().fit(X[:40], y[:40])\nXt, yt = X[40:], y[40:]\norder = rng.permutation(20)"
    sol = "drops = []\nfor j in range(4):\n    S = Xt.copy()\n    S[:, j] = Xt[order, j]\n    drops.append(round(model.score(Xt, yt) - model.score(S, yt), 4))\nbest = int(np.argmax(drops))"
    return task("k_perm", "Permutation importance by hand", "For each column of the unseen data `Xt`, copy `Xt`, replace that column by `Xt[order, j]`, and measure how much `model.score(..., yt)` drops. Set `drops` to the list of four drops (original minus shuffled), rounded to 4, and `best` to the column number with the largest.", s, "drops = \nbest = ", [["[float(d) for d in drops]", ev(s + "\n" + sol, "[float(d) for d in drops]"), "drops is wrong."], ["int(best)", ev(s + "\n" + sol, "best"), "best is wrong."]], "S = Xt.copy(); S[:, j] = Xt[order, j]", sol)
@code_t("honest")
def k_leak(rng):
    ev_ = [("age", "admission"), ("earlier_visits", "admission"), ("blood_pressure", "admission"), ("ward", "admission"), ("discharge_letter", "discharge"), ("days_in_ward", "discharge"), ("followup_call", "after"), ("second_bill", "after"), ("survey_score", "after")]
    d = dict(rng.sample(ev_[:4], 2) + rng.sample(ev_[4:6], 1) + rng.sample(ev_[6:], 2)); ks = list(d); rng.shuffle(ks); d = {k: d[k] for k in ks}; at = rng.choice(["admission", "discharge"]); ok = ["admission"] + (["discharge"] if at == "discharge" else [])
    return task("k_leak", "What is known in time?", f"`known_at` says when each feature is recorded: at `admission`, at `discharge` or `after`, in that order. The prediction is made at **{at}**. Set `usable` and `leaking` to the sorted lists of features that are, and are not, known by then.", f"known_at = {d}", "usable = \nleaking = ", [["list(usable)", sorted(k for k, v in d.items() if v in ok), "usable is wrong."], ["list(leaking)", sorted(k for k, v in d.items() if v not in ok), "leaking is wrong."]], "Give the three moments the numbers 0, 1 and 2 and compare", f"when = {{'admission': 0, 'discharge': 1, 'after': 2}}\nnow = when[{at!r}]\nusable = sorted(k for k, v in known_at.items() if when[v] <= now)\nleaking = sorted(k for k, v in known_at.items() if when[v] > now)")
@code_t("honest")
def k_split(rng):
    s = f"import numpy as np\nrng = np.random.default_rng({rng.randint(1, 9999)})\nX = rng.normal(size=(30, 8))\ny = rng.normal(size=30) + X[:, {rng.randrange(8)}]\ntrain, test = np.arange(20), np.arange(20, 30)"
    sol = "r = [abs(np.corrcoef(X[train, j], y[train])[0, 1]) for j in range(8)]\nbest = int(np.argmax(r))\ncheck = round(abs(np.corrcoef(X[test, best], y[test])[0, 1]), 4)"
    return task("k_split", "Choose on training rows only", "Set `best` to the column of X with the largest absolute correlation with y, using **only the training rows**, and `check` to that column's absolute correlation with y in the **test rows**, rounded to 4.", s, "best = \ncheck = ", [["int(best)", ev(s + "\n" + sol, "best"), "best is wrong. Use only the training rows."], ["float(check)", ev(s + "\n" + sol, "float(check)"), "check is wrong."]], "np.corrcoef(X[train, j], y[train])[0, 1]", sol)
@code_t("honest")
def k_stable(rng):
    n = rng.sample(FE, 5); runs = [sorted(rng.sample(n[:3], rng.randint(2, 3)) + rng.sample(n[3:], rng.randint(0, 1))) for _ in range(10)]; lim = rng.choice([0.7, 0.8])
    c = {k: sum(k in r for r in runs) for k in n}
    return task("k_stable", "Count the votes", f"`runs` holds the features chosen in 10 resamples. Set `share` to a dictionary from each feature that was ever chosen to the share of runs that chose it, and `stable` to the sorted list of features chosen in at least {lim:.0%} of the runs.", f"runs = {runs}", "share = \nstable = ", [["{k: float(v) for k, v in share.items()}", {k: v / 10 for k, v in c.items() if v}, "share is wrong."], ["list(stable)", sorted(k for k, v in c.items() if v / 10 >= lim), "stable is wrong."]], "Count with a loop over runs, then divide by len(runs)", f"share = {{}}\nfor r in runs:\n    for f in r:\n        share[f] = share.get(f, 0) + 1\nshare = {{k: v / len(runs) for k, v in share.items()}}\nstable = sorted(k for k, v in share.items() if v >= {lim})")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
