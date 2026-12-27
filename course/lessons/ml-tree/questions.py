# Machine Learning lesson 10 (decision trees): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

NP = "import numpy as np\n"
GI = "def gini(y): return 1 - y.mean() ** 2 - (1 - y.mean()) ** 2\n"
def ev(setup, expr): return eval(run(setup, expr))
def g2(a, b): return 1 - (a / (a + b)) ** 2 - (b / (a + b)) ** 2
def f3(v): return f"{v:.3f}"
def near(rng, right, cands, fmt=f3):
    """three wrong numbers that differ from the right one and from each other after formatting"""
    out = []; k = 1
    for c in cands:
        if fmt(c) != fmt(right) and fmt(c) not in out: out.append(fmt(c))
    while len(out) < 3:
        c = fmt(right * (1 + .17 * k) + .011 * k); k += 1
        if c != fmt(right) and c not in out: out.append(c)
    return out[:3]
FEAT = [("days of waiting", "missed", "appointments"), ("age of the pump", "failed", "pumps"), ("distance in km", "late", "deliveries"), ("speed of the machine", "broken", "parts"), ("price", "returned", "orders")]
def data(rng, n=None, noise=.15):
    """one feature with different values and 0/1 labels that mostly follow a limit; both classes are present"""
    n = n or rng.randint(9, 14); x = rng.sample(range(2, 60), n); c = sorted(x)[rng.randint(3, n - 4)]
    y = [int((v > c) != (rng.random() < noise)) for v in x]
    if len(set(y)) < 2: y[0] = 1 - y[0]
    return x, y

# ---------------- multiple choice ----------------
@mcq_t("split")
def m_gini(rng):
    a, b = rng.randint(2, 9), rng.randint(2, 9); b += (a == b); n = a + b; w = rng.choice(["repaid and {} late loans", "healthy and {} sick plants", "on-time and {} late buses", "paid and {} unpaid bills"])
    return finish(rng, "m_gini", f"A group holds {a} {w.format(b)}. What is its Gini impurity?", "", f3(g2(a, b)), near(rng, g2(a, b), [(a / n) ** 2 + (b / n) ** 2, min(a, b) / n, a * b / n ** 2]), f"1 − ({a}/{n})² − ({b}/{n})².")
@mcq_t("split")
def m_after(rng):
    n1, n2 = rng.choice([(90, 10), (80, 20), (30, 70), (60, 40), (25, 75)]); a, b = rng.sample([0, .1, .18, .32, .42, .48], 2); r = (n1 * a + n2 * b) / 100
    return finish(rng, "m_after", f"A question makes two groups: {n1} cases with Gini {a} and {n2} cases with Gini {b}. What is the impurity after the question?", "", f3(r), near(rng, r, [(a + b) / 2, a + b, (n2 * a + n1 * b) / 100]), f"Weight by size: {n1 / 100:g} × {a} + {n2 / 100:g} × {b}.")
@mcq_t("split")
def m_scale(rng):
    what, a = rng.choice([("all incomes are multiplied by 1,000", "The groups stay the same; only the limits change"), ("a feature is replaced by its logarithm (all values are positive)", "The training groups stay the same; only the limits change"), ("the largest income is changed from 90 to 9,000", "The training groups stay the same"), ("each feature is standardised", "The groups stay the same; only the limits change")])
    return finish(rng, "m_scale", f"Before a tree is trained again, {what}. What happens?", "", a, ["Features with large values now win more questions", "The tree has to be trained for more rounds until it is stable", "The Gini values of the leaves become larger"], "A tree uses only the order of the values, and the order is the same.")
@mcq_t("split")
def m_pure(rng):
    n = rng.choice([200, 300, 400]); big = rng.choice([50, 60, 80])
    return finish(rng, "m_pure", f"Questions A and B both leave {n // 4} errors in {n} cases. B creates a pure group of {big} cases, A does not. Why can Gini prefer B?", "", "Gini rewards pure groups more than the error count does", ["Gini counts only the cases in the largest group of each question", "Gini always prefers sides of unequal size", "Gini adds a price for each leaf that is not pure"], "The Gini curve bends, so moving a group all the way to pure lowers the average more.")
@mcq_t("grow")
def m_leaf(rng):
    n = rng.randint(8, 30); k = rng.randint(n // 2 + 1, n - 1); w = rng.choice(["late", "sold", "sick", "broken"])
    return finish(rng, "m_leaf", f"A new case lands in a leaf with {n} training cases, of which {k} are “{w}”. What does the tree say?", "", f"“{w}”, with a chance of {k / n:.2f}", [f"“{w}”, with a chance of 1.00", f"“not {w}”, with a chance of {k / n:.2f}", f"No answer, because the leaf also holds {n - k} other cases"], f"The largest class wins, and its share is {k} / {n}.")
@mcq_t("grow")
def m_path(rng):
    a, b, c = rng.randint(30, 60), rng.randint(5, 15), rng.randint(16, 25); names = rng.sample(["low", "medium", "high", "very high"], 4)
    x, y = rng.choice([a - 7, a, a + 9]), rng.choice([b - 2, b, b + 3, c + 4]); e = f"'{names[0]}' if {x} <= {a} and {y} <= {b} else '{names[1]}' if {x} <= {a} else '{names[2]}' if {y} <= {c} else '{names[3]}'"; r = ev("", e)
    return finish(rng, "m_path", f"What does this tree predict for age {x} and visits {y}?", f"if age <= {a}:\n    if visits <= {b}: risk = '{names[0]}'\n    else:            risk = '{names[1]}'\nelse:\n    if visits <= {c}: risk = '{names[2]}'\n    else:            risk = '{names[3]}'", r, [v for v in names if v != r], "Follow one path from the top. A value equal to the limit goes to the yes side.")
@mcq_t("grow")
def m_greedy(rng):
    a, b = rng.choice([("window open", "heating on"), ("soil wet", "field watered"), ("door locked", "alarm on")])
    return finish(rng, "m_greedy", f"The outcome depends only on whether exactly one of **{a}** and **{b}** is true. All four combinations are equally common. What is the gain of the first question?", "", "Zero, although two questions together are perfect", ["The largest possible gain, because the outcome is exact", "Half of the gain of the second question", "Zero, and no tree can learn this rule"], "Each feature alone leaves both sides half and half. Together they separate the classes.")
@mcq_t("grow")
def m_border(rng):
    r, a = rng.choice([("x + y > 10, a sloped line", "It approximates the border with many small steps"), ("x > 4 and y > 3", "It describes the border exactly with two questions"), ("x > 7", "It describes the border exactly with one question"), ("y > 2x, a sloped line", "It approximates the border with many small steps")])
    o = ["It approximates the border with many small steps", "It describes the border exactly with two questions", "It describes the border exactly with one question", "It cannot be trained on this kind of data"]
    return finish(rng, "m_border", f"The true rule is **{r}**. What can a tree on x and y do?", "", a, [v for v in o if v != a], "Each question uses one feature, so every piece of the border is horizontal or vertical.")
@mcq_t("prune")
def m_price(rng):
    l = rng.randint(3, 6); s = rng.choice([.004, .006, .01, .012]); lo = rng.choice([.02, .03, .045]); hi = lo + s * (l - 1); F = lambda v: f"{v:.4f}"
    return finish(rng, "m_price", f"As one leaf, a branch has impurity {hi:.3f}. With its {l} leaves the sum is {lo:.3f}. At which alpha does the branch stop being worth it?", "", F(s), near(rng, s, [(hi - lo) / l, hi - lo, hi / l], F), f"({hi:.3f} − {lo:.3f}) ÷ ({l} − 1).")
@mcq_t("prune")
def m_overfit(rng):
    tr, te, b = rng.choice([100, 99]), rng.randint(62, 70), rng.randint(71, 78)
    return finish(rng, "m_overfit", f"A tree has {tr}% accuracy on training data and {te}% on test data. Always choosing the larger class gives {b}%. What is the best next step?", "", "Limit or prune the tree, chosen by cross-validation", ["Remove the depth limit, so that the tree can learn more", "Use the tree, because its training accuracy is high", "Choose the alpha with the best score on this test data"], "The tree has learned noise. It needs fewer leaves, and the test data must not choose the setting.")
@mcq_t("prune")
def m_setting(rng):
    k = rng.choice([20, 40, 100]); w, a = rng.choice([(f"each prediction rests on at least {k} training cases", f"min_samples_leaf={k}"), (f"nobody has to answer more than {k // 10} questions", f"max_depth={k // 10}"), (f"the tree gives at most {k // 4} different rules", f"max_leaf_nodes={k // 4}")])
    o = [f"min_samples_leaf={k}", f"max_depth={k // 10}", f"max_leaf_nodes={k // 4}", f"random_state={k}"]
    return finish(rng, "m_setting", f"Which setting makes sure that **{w}**?", "", a, [v for v in o if v != a], "min_samples_leaf limits the size of leaves, max_depth the length of a path, and max_leaf_nodes the number of rules.")
@mcq_t("prune")
def m_onese(rng):
    b = rng.choice([.81, .83, .86]); se = .012; al = [0, .004, .01, .03]; lv = [rng.randint(90, 140), rng.randint(16, 24), rng.randint(7, 10), rng.randint(3, 5)]; m = [b - .06, b, b - rng.choice([.004, .008]), b - rng.choice([.006, .03])]
    r = max(i for i in range(4) if m[i] >= b - se); t = "\n".join(f"alpha {x:<6} leaves {l:<4} score {s:.3f}" for x, l, s in zip(al, lv, m))
    return finish(rng, "m_onese", f"The best score has a standard error of {se}. Which alpha does the one-standard-error rule choose?", t, f"{al[r]:g}", [f"{v:g}" for i, v in enumerate(al) if i != r], f"Take the simplest tree with a score of at least {b} − {se} = {b - se:.3f}.")
@mcq_t("regress")
def m_mean(rng):
    v = [rng.randint(10, 30) for _ in range(3)] + [rng.randint(80, 140)]; s = sorted(v); med, mean = (s[1] + s[2]) / 2, sum(v) / 4; ab = rng.random() < .5; F = lambda q: f"{q:g}"
    r, o = (med, mean) if ab else (mean, med)
    return finish(rng, "m_mean", f"A leaf holds the outcomes {', '.join(map(str, v))}. The tree was trained with **{'absolute' if ab else 'squared'} error**. What does the leaf predict?", "", F(r), near(rng, r, [o, max(v), (max(v) + min(v)) / 2], F), "Squared error leads to the mean, absolute error to the median.")
@mcq_t("regress")
def m_outside(rng):
    lo, hi = rng.randint(2, 9) * 10, rng.randint(20, 40) * 10; w = rng.choice([("price", "size"), ("energy use", "temperature"), ("yield", "rainfall")])
    return finish(rng, "m_outside", f"In the training data, {w[0]} runs from {lo} to {hi}. A new case has a much higher {w[1]} than any training case. What can a regression tree predict?", "", f"A value somewhere between {lo} and {hi}", [f"A value above {hi}, along the trend", "No value, because the tree refuses such cases", f"Exactly {(lo + hi) // 2}, the middle of the range"], "Each leaf is a mean of training outcomes, so predictions stay inside their range.")
@mcq_t("regress")
def m_sse(rng):
    a, b = [rng.randint(10, 20) for _ in range(3)], [rng.randint(30, 50) for _ in range(3)]; a[0] = a[1] + 1; s = lambda v: sum((q - sum(v) / len(v)) ** 2 for q in v); F = lambda q: f"{q:.1f}"; r = s(a) + s(b)
    return finish(rng, "m_sse", f"A question puts the outcomes {a} on one side and {b} on the other. What is the SSE after the question?", "", F(r), near(rng, r, [r / 2, s(a + b), r / 6], F), f"Around the two means: {s(a):.1f} + {s(b):.1f}.")
@mcq_t("regress")
def m_model(rng):
    c, a = rng.choice([("the outcome rises steadily with the feature, and new cases go beyond the old range", "Linear model"), ("the outcome jumps at a few limits and is flat between them", "Regression tree"), ("the plain mean of the training data has the smallest error on new cases", "No model: use the mean"), ("the effect of one feature appears only when another is above a limit", "Regression tree")])
    return finish(rng, "m_model", f"Which choice fits best when **{c}**?", "", a, [v for v in ["Linear model", "Regression tree", "No model: use the mean", "A tree without any limits"] if v != a], "Trees suit limits and combinations. Lines suit steady trends. A model that does not beat the mean is not worth using.")
@mcq_t("read")
def m_import(rng):
    c = rng.choice(["invoice number", "customer number", "parcel number", "exact time stamp"])
    return finish(rng, "m_import", f"In a deep tree, the **{c}** has the highest impurity importance. What should you do first?", "", "Check it with permutation importance on test data", ["Keep only this column, because it is the strongest", "Scale the column and train the tree again", "Report it as the main cause of the outcome"], "Columns with many different values offer many limits, and some of them fit noise.")
@mcq_t("read")
def m_rule(rng):
    n = rng.randint(80, 200); k = round(n * rng.uniform(.6, .85)); f, o = rng.choice([("income is below 39", "paid late"), ("the wait is above 14 days", "missed the visit"), ("the pump is hot and shakes", "failed")])
    return finish(rng, "m_rule", f"A leaf says: {f}, {k} of {n} {o}. Which sentence is fair?", "", f"Of {n} past cases with this answer, about {k / n:.0%} {o}", [f"New cases with this answer will certainly have {o}", f"The outcome is caused by the fact that {f}", f"About {1 - k / n:.0%} of past cases with this answer {o}"], "A leaf describes past cases. It shows neither certainty nor a cause.")
@mcq_t("read")
def m_stable(rng):
    d = rng.randint(22, 35)
    return finish(rng, "m_stable", f"Two deep trees from two samples of the same data disagree on {d}% of new cases. What is the best conclusion?", "", "Single deep trees are unstable; prune or combine them", ["One of the two samples must contain wrong labels", "The features need the same scale before training", "The deeper of the two trees is the one to trust for new cases"], "Lower questions rest on few cases, so they move with the sample.")
@mcq_t("read")
def m_cats(rng):
    k, g = rng.choice([(12, 5), (20, 6), (15, 4)]); w = rng.choice(["districts", "shops", "suppliers"])
    return finish(rng, "m_cats", f"A yes/no outcome is common in {g} of {k} {w}. The {w} are one-hot columns. How many questions can a path need to separate all {g} from the rest?", "", f"{g}, one for each of them", ["1, because one question can test a whole group", f"{k * g}, one for each pair", f"{k + 1}, one more than the number of {w}"], f"Each one-hot column separates just one of the {w}. Ordering them by their average outcome would need one question.")

# ---------------- coding ----------------
@code_t("split")
def k_gini(rng):
    k = rng.choice([2, 3, 4]); names = rng.sample(["red", "green", "blue", "white"], k); L = names + [rng.choice(names) for _ in range(rng.randint(4, 9))]; rng.shuffle(L); setup = NP + f"labels = np.array({L})"
    return task("k_gini", "How mixed is the group?", "Set `gini` to 1 minus the sum of the squared class shares, rounded to 4. The group can have more than two classes.", setup, "gini = ", [["float(gini)", ev(setup, "float(round(1 - ((np.unique(labels, return_counts=True)[1] / len(labels)) ** 2).sum(), 4))"), "gini is wrong."]],
                "counts = np.unique(labels, return_counts=True)[1]", "share = np.unique(labels, return_counts=True)[1] / len(labels)\ngini = round(1 - (share ** 2).sum(), 4)")
@code_t("split")
def k_gain(rng):
    f, o, w = rng.choice(FEAT); x, y = data(rng); s = sorted(x); t = s[rng.randint(2, len(s) - 4)]; setup = NP + f"x = np.array({x})   # {f}\ny = np.array({y})   # 1 = {o}"
    e = f"(lambda g, m: float(round(g(y) - m.mean() * g(y[m]) - (~m).mean() * g(y[~m]), 4)))(lambda v: 1 - v.mean() ** 2 - (1 - v.mean()) ** 2, x <= {t})"
    return task("k_gain", "The gain of one question", f"Set `gain` to the Gini impurity of all {w}, minus the weighted Gini after the question `x <= {t}`. Round only the result, to 4.", setup, "gain = ", [["float(gain)", ev(setup, e), "gain is wrong: weight each side by its share of the cases."]],
                "yes = x <= limit; yes.mean() is the share of cases on the yes side", f"def g(v): return 1 - v.mean() ** 2 - (1 - v.mean()) ** 2\nyes = x <= {t}\ngain = round(g(y) - yes.mean() * g(y[yes]) - (~yes).mean() * g(y[~yes]), 4)")
@code_t("split")
def k_best(rng):
    f, o, w = rng.choice(FEAT); x, y = data(rng); setup = NP + f"x = np.array({x})   # {f}\ny = np.array({y})   # 1 = {o}"
    sol = "def g(v): return 1 - v.mean() ** 2 - (1 - v.mean()) ** 2\ns = np.unique(x)\nbest = None\nfor t in (s[1:] + s[:-1]) / 2:\n    m = x <= t\n    a = round(m.mean() * g(y[m]) + (~m).mean() * g(y[~m]), 6)\n    if best is None or a < best[0]:\n        best = (a, t)\nlimit, after = best[1], round(best[0], 4)"
    return task("k_best", "Find the best limit", "Test each limit halfway between neighbouring values of `x`. Set `limit` to the one with the smallest weighted Gini after the question (round it to 6 before you compare; for ties, the smallest limit), and `after` to that impurity, rounded to 4.", setup, "limit = \nafter = ",
                [["float(limit)", ev(setup + "\n" + sol, "float(limit)"), "limit is wrong."], ["float(after)", ev(setup + "\n" + sol, "float(after)"), "after is wrong."]], "s = np.unique(x); (s[1:] + s[:-1]) / 2", sol)
@code_t("grow")
def k_feature(rng):
    n = rng.randint(9, 13); names = rng.sample(["age", "income", "debt", "visits", "speed"], 3); cols = {k: rng.sample(range(1, 50), n) for k in names}; key = rng.choice(names); y = [int(v > sorted(cols[key])[n // 2]) for v in cols[key]]; j = rng.randrange(n); y[j] = 1 - y[j]
    if len(set(y)) < 2: y[0] = 1 - y[0]
    setup = NP + f"X = {{{', '.join(f'{k!r}: np.array({v})' for k, v in cols.items())}}}\ny = np.array({y})\ndef gini(v): return 2 * v.mean() * (1 - v.mean())"
    sol = "best = None\nfor name, x in X.items():\n    s = np.unique(x)\n    for t in (s[1:] + s[:-1]) / 2:\n        m = x <= t\n        a = round(m.mean() * gini(y[m]) + (~m).mean() * gini(y[~m]), 6)\n        if best is None or a < best[0]:\n            best = (a, name, t)\nfeature, limit = best[1], best[2]"
    return task("k_feature", "Which feature comes first?", "Search all features and all limits halfway between neighbouring values. Set `feature` and `limit` to the question with the smallest weighted Gini (rounded to 6 before you compare). For ties, keep the first one in the order of `X`, then the smallest limit. `gini` is given.", setup, "feature = \nlimit = ",
                [["feature", ev(setup + "\n" + sol, "feature"), "feature is wrong."], ["float(limit)", ev(setup + "\n" + sol, "float(limit)"), "limit is wrong."]], "for name, x in X.items(): test every limit and keep the best", sol)
@code_t("grow")
def k_predict(rng):
    a, b, c = rng.randint(20, 40), rng.randint(5, 20), rng.randint(5, 20); v = [round(rng.uniform(.02, .98), 2) for _ in range(4)]; one = rng.random() < .4
    tree = (0, a, (1, b, v[0], v[1]), v[2] if one else (1, c, v[2], v[3])); rows = [[rng.choice([a - 5, a, a + 6]), rng.choice([b, b + 1, c, c - 1, c + 2])] for _ in range(6)]
    def go(t, r):
        while isinstance(t, tuple): t = t[2] if r[t[0]] <= t[1] else t[3]
        return t
    return task("k_predict", "Walk down the tree", "A node is a tuple `(feature number, limit, yes side, no side)`, and a leaf is a number. Write `predict(tree, row)`, which returns the leaf that the row reaches. A value equal to the limit goes to the yes side.", f"tree = {tree}", "def predict(tree, row):\n    pass",
                [[f"[predict(tree, r) for r in {rows}]", [go(tree, r) for r in rows], "predict is wrong."], ["predict(0.3, [1, 2])", .3, "a tree can be a single leaf."]], "while isinstance(tree, tuple):", "def predict(tree, row):\n    while isinstance(tree, tuple):\n        j, limit, yes, no = tree\n        tree = yes if row[j] <= limit else no\n    return tree")
@code_t("grow")
def k_shape(rng):
    def mk(d): return round(rng.uniform(0, 1), 2) if d == 0 or rng.random() < .25 else (rng.randint(0, 3), rng.randint(5, 50), mk(d - 1), mk(d - 1))
    tree = (rng.randint(0, 3), rng.randint(5, 50), mk(2), mk(3)); L = lambda t: L(t[2]) + L(t[3]) if isinstance(t, tuple) else 1; D = lambda t: 1 + max(D(t[2]), D(t[3])) if isinstance(t, tuple) else 0
    return task("k_shape", "Leaves and depth", "A node is a tuple `(feature number, limit, yes side, no side)`, and a leaf is a number. Write `leaves(tree)`, the number of leaves, and `depth(tree)`, the largest number of questions on a path. A single leaf has depth 0.", f"tree = {tree}", "def leaves(tree):\n    pass\ndef depth(tree):\n    pass",
                [["[leaves(tree), leaves(0.5)]", [L(tree), 1], "leaves is wrong."], ["[depth(tree), depth(0.5)]", [D(tree), 0], "depth is wrong."]], "Let each function call itself for tree[2] and tree[3]", "def leaves(tree):\n    return leaves(tree[2]) + leaves(tree[3]) if isinstance(tree, tuple) else 1\ndef depth(tree):\n    return 1 + max(depth(tree[2]), depth(tree[3])) if isinstance(tree, tuple) else 0")
@code_t("prune")
def k_price(rng):
    a = [[rng.randint(5, 15), rng.randint(0, 3)], [rng.randint(0, 4), rng.randint(5, 12)]] + ([[rng.randint(1, 6), rng.randint(1, 6)]] if rng.random() < .5 else []); n = rng.choice([100, 200, 400]); setup = NP + f"leaves = np.array({a})   # each row: cases of class 0 and class 1 in a leaf\nn_all = {n}                  # cases in the whole tree"
    e = "(lambda R: float(round((R(leaves.sum(axis=0)) - sum(R(v) for v in leaves)) / (len(leaves) - 1), 6)))(lambda c: (1 - ((c / c.sum()) ** 2).sum()) * c.sum() / n_all)"
    return task("k_price", "The breaking price of a branch", "The impurity of a leaf counts as Gini × its cases ÷ `n_all`. Set `price` to (impurity of the branch as one leaf − sum over its leaves) ÷ (number of leaves − 1), rounded to 6.", setup, "price = ", [["float(price)", ev(setup, e), "price is wrong."]], "leaves.sum(axis=0) gives the counts of the branch as one leaf",
                "def R(c): return (1 - ((c / c.sum()) ** 2).sum()) * c.sum() / n_all\nprice = round((R(leaves.sum(axis=0)) - sum(R(v) for v in leaves)) / (len(leaves) - 1), 6)")
@code_t("prune")
def k_onese(rng):
    al = [0, .002, .005, .01, .02, .05]; base = rng.uniform(.74, .84); s = [[round(min(.99, base + d + rng.uniform(-.03, .03)), 3) for _ in range(5)] for d in [-.05, -.02, .005, .01, .005, -.08]]; setup = NP + f"alphas = {al}\nscores = np.array({s})   # one row per alpha, five folds"
    sol = "mean = scores.mean(axis=1)\nse = scores.std(axis=1, ddof=1) / 5 ** 0.5\ni = int(mean.argmax())\nbest = alphas[i]\nchosen = max(a for a, m in zip(alphas, mean) if m >= mean[i] - se[i])"
    return task("k_onese", "The simplest tree that is good enough", "Set `best` to the alpha with the highest mean score. Set `chosen` to the **largest** alpha whose mean is at least the best mean minus one standard error, where the standard error is that of the best alpha: std with `ddof=1` ÷ √5.", setup, "best = \nchosen = ",
                [["float(best)", ev(setup + "\n" + sol, "float(best)"), "best is wrong."], ["float(chosen)", ev(setup + "\n" + sol, "float(chosen)"), "chosen is wrong."]], "scores.mean(axis=1) and scores.std(axis=1, ddof=1) / 5 ** 0.5", sol)
SK = NP + "from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor\n"
@code_t("prune")
def k_limit(rng):
    sd = rng.randint(1, 9999); m = rng.choice([10, 15, 20, 25]); setup = SK + f"rng = np.random.default_rng({sd})\nX = rng.uniform(0, 10, (200, 2))\ny = ((X[:, 0] > 5) != (rng.random(200) < 0.2)).astype(int)\nX_tr, y_tr, X_te, y_te = X[:140], y[:140], X[140:], y[140:]"
    F = "DecisionTreeClassifier({}random_state=0).fit(X_tr, y_tr)"; a, b = F.format(""), F.format(f"min_samples_leaf={m}, ")
    return task("k_limit", "A full tree and a limited one", f"Train two classifiers on the training part, both with `random_state=0`: one without limits and one with `min_samples_leaf={m}`. Set `leaves` to the list of their numbers of leaves and `gap` to the list of training accuracy minus test accuracy, rounded to 3. The full tree comes first.", setup, "leaves = \ngap = ",
                [["[int(v) for v in leaves]", ev(setup, f"[int(m.get_n_leaves()) for m in ({a}, {b})]"), "leaves is wrong."], ["[float(v) for v in gap]", ev(setup, f"[float(round(m.score(X_tr, y_tr) - m.score(X_te, y_te), 3)) for m in ({a}, {b})]"), "gap is wrong."]], "model.get_n_leaves() and model.score(X, y)",
                f"models = [DecisionTreeClassifier(random_state=0), DecisionTreeClassifier(min_samples_leaf={m}, random_state=0)]\nfor t in models: t.fit(X_tr, y_tr)\nleaves = [t.get_n_leaves() for t in models]\ngap = [round(t.score(X_tr, y_tr) - t.score(X_te, y_te), 3) for t in models]")
@code_t("regress")
def k_sse(rng):
    n = rng.randint(8, 12); x = rng.sample(range(20, 120), n); c = sorted(x)[n // 2]; y = [rng.randint(10, 20) + (rng.randint(12, 25) if v > c else 0) for v in x]; w = rng.choice(["heating cost of homes by size", "repair time of buses by age", "harvest of fields by rainfall"]); setup = NP + f"x = np.array({x})\ny = np.array({y})   # {w}"
    sol = "def sse(v): return ((v - v.mean()) ** 2).sum()\ns = np.unique(x)\nbest = None\nfor t in (s[1:] + s[:-1]) / 2:\n    a = round(sse(y[x <= t]) + sse(y[x > t]), 6)\n    if best is None or a < best[0]:\n        best = (a, t)\nlimit = best[1]\nmeans = [round(y[x <= limit].mean(), 2), round(y[x > limit].mean(), 2)]"
    return task("k_sse", "The best question for a number", "Test each limit halfway between neighbouring values of `x`. Set `limit` to the one with the smallest total SSE (rounded to 6 before you compare; for ties, the smallest limit). Set `means` to the predictions of the yes side and the no side, rounded to 2.", setup, "limit = \nmeans = ",
                [["float(limit)", ev(setup + "\n" + sol, "float(limit)"), "limit is wrong."], ["[float(v) for v in means]", ev(setup + "\n" + sol, "[float(v) for v in means]"), "means is wrong."]], "def sse(v): return ((v - v.mean()) ** 2).sum()", sol)
@code_t("regress")
def k_compare(rng):
    sd = rng.randint(1, 9999); c = rng.randint(3, 7); lf = rng.choice([5, 8, 10]); setup = SK + f"rng = np.random.default_rng({sd})\nx = rng.uniform(0, 10, 150).round(2)\ny = np.where(x > {c}, 40, 15) + rng.normal(0, 3, 150)\nX = x.reshape(-1, 1)\nX_tr, y_tr, X_te, y_te = X[:100], y[:100], X[100:], y[100:]"
    e = lambda p: f"float(round(np.abs(y_te - {p}).mean(), 3))"
    return task("k_compare", "Does the tree beat the mean?", f"Set `base` to the mean absolute error on the test part when you always predict the mean of `y_tr`. Set `tree` to that of a `DecisionTreeRegressor` with `min_samples_leaf={lf}` and `random_state=0`, trained on the training part. Round both to 3.", setup, "base = \ntree = ",
                [["float(base)", ev(setup, e("y_tr.mean()")), "base is wrong: use the training mean."], ["float(tree)", ev(setup, e(f"DecisionTreeRegressor(min_samples_leaf={lf}, random_state=0).fit(X_tr, y_tr).predict(X_te)")), "tree is wrong."]], "np.abs(y_te - prediction).mean()",
                f"m = DecisionTreeRegressor(min_samples_leaf={lf}, random_state=0).fit(X_tr, y_tr)\nbase = round(np.abs(y_te - y_tr.mean()).mean(), 3)\ntree = round(np.abs(y_te - m.predict(X_te)).mean(), 3)")
@code_t("regress")
def k_flag(rng):
    x = [round(rng.uniform(0, 28), 1) for _ in range(10)]; lim = sorted(rng.sample(range(5, 25), 2)); v = [rng.randint(40, 70), rng.randint(25, 39), rng.randint(10, 24)]; lo, hi = min(x), max(x); q = [round(rng.uniform(lo, hi), 1) for _ in range(3)] + [lo, hi, float(lim[0]), -rng.randint(3, 15), rng.randint(31, 45)]
    p = lambda z: v[0] if z <= lim[0] else v[1] if z <= lim[1] else v[2]
    return task("k_flag", "Steps with a warning", f"Write `predict(t)`, which returns a list `[value, inside]`. The value is {v[0]} if t ≤ {lim[0]}, {v[1]} if t is above {lim[0]} but at most {lim[1]}, and {v[2]} above that. `inside` is True if t lies between the smallest and the largest training temperature, both included.", f"train = {x}", "def predict(t):\n    pass",
                [[f"[list(predict(t)) for t in {q}]", [[p(z), lo <= z <= hi] for z in q], "predict is wrong."]], "inside = min(train) <= t <= max(train)", f"def predict(t):\n    value = {v[0]} if t <= {lim[0]} else {v[1]} if t <= {lim[1]} else {v[2]}\n    return [value, min(train) <= t <= max(train)]")
@code_t("read")
def k_import(rng):
    f = rng.sample(["income", "debt", "age", "years"], 3); rows = [(f[0], 1.0, round(rng.uniform(.05, .12), 3)), (f[1], round(rng.uniform(.4, .6), 2), round(rng.uniform(.06, .2), 3)), (rng.choice(f), .3, round(rng.uniform(.05, .2), 3)), (f[2], .2, round(rng.uniform(.05, .3), 3)), (f[1], .1, round(rng.uniform(.05, .3), 3))]
    setup = f"nodes = {rows}   # feature, share of cases, gain"; sol = "total = {}\nfor name, share, gain in nodes:\n    total[name] = total.get(name, 0) + share * gain\nall_ = sum(total.values())\nimportance = {k: round(v / all_, 3) for k, v in total.items()}"
    return task("k_import", "Importance by hand", "Each question of a tree is given as (feature, share of all cases that reach it, gain). Add up share × gain for each feature and divide by the total of all features. Set `importance` to a dictionary from feature to this value, rounded to 3.", setup, "importance = ",
                [["{k: float(v) for k, v in importance.items()}", ev(setup + "\n" + sol, "{k: float(v) for k, v in importance.items()}"), "importance is wrong."]], "total[name] = total.get(name, 0) + share * gain", sol)
@code_t("read")
def k_order(rng):
    n = rng.randint(4, 6); names = rng.sample(["Centre", "Harbour", "Airport", "Mall", "Station", "Park", "Lake"], n); rows = []
    for k in names: rows += [(k, int(rng.random() < rng.choice([.2, .8]))) for _ in range(rng.randint(3, 6))]
    rng.shuffle(rows); setup = f"import pandas as pd\ntrain = pd.DataFrame({rows}, columns=['shop', 'sold'])"; e = "train.groupby('shop')['sold'].mean()"
    return task("k_order", "Turn categories into one number", "Set `rate` to a dictionary from shop to its average of `sold`, rounded to 3. Set `yes_side` to the sorted list of shops that go to the yes side of the question `average <= 0.5` (use the unrounded averages).", setup, "rate = \nyes_side = ",
                [["{k: float(v) for k, v in rate.items()}", ev(setup, f"{{k: float(round(v, 3)) for k, v in {e}.items()}}"), "rate is wrong."], ["list(yes_side)", ev(setup, f"sorted(k for k, v in {e}.items() if v <= 0.5)"), "yes_side is wrong."]], "train.groupby('shop')['sold'].mean()",
                "m = train.groupby('shop')['sold'].mean()\nrate = m.round(3).to_dict()\nyes_side = sorted(m[m <= 0.5].index)")
@code_t("read")
def k_disagree(rng):
    k, n = rng.randint(3, 5), rng.randint(8, 12); base = [rng.randint(0, 1) for _ in range(n)]; V = [[b if rng.random() < .75 else 1 - b for b in base] for _ in range(k)]; setup = NP + f"votes = np.array({V})   # one row per tree, one column per case"
    sol = "k = len(votes)\ndiffer = round(np.mean([(votes[i] != votes[j]).mean() for i in range(k) for j in range(i)]), 4)\nstable = [int(c) for c in range(votes.shape[1]) if len(set(votes[:, c])) == 1]"
    return task("k_disagree", "How much do the trees disagree?", "For each pair of different trees, work out the share of cases with different predictions. Set `differ` to the mean over all pairs, rounded to 4. Set `stable` to the list of case numbers (from 0) on which all trees agree.", setup, "differ = \nstable = ",
                [["float(differ)", ev(setup + "\n" + sol, "float(differ)"), "differ is wrong."], ["[int(c) for c in stable]", ev(setup + "\n" + sol, "stable"), "stable is wrong."]], "for i in range(k): for j in range(i): (votes[i] != votes[j]).mean()", sol)

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
