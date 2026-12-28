# Machine Learning lesson 11 (random forests): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

NP = "import numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
def f2(v): return f"{v:.2f}"
def f1(v): return f"{v:.1f}"
def whole(v): return f"{v:,.0f}"
def num(rng, right, pool, fmt=f2, top=None):
    """three wrong numbers from typical mistakes; the right value gets a random rank among the four"""
    r = fmt(right); val = lambda s: float(s.replace(",", "")); low, high = [], []
    for c in rng.sample(pool, len(pool)):
        s = fmt(c)
        if s != r and val(s) >= 0 and (top is None or val(s) <= top) and s not in low + high: (low if val(s) < val(r) else high).append(s)
    n = rng.randint(0, 3)
    for side, need, sign in ((low, n, -1), (high, 3 - n, 1)):
        k = 1
        while len(side) < need and k < 40:
            s = fmt(right * (1 + sign * .13 * k)); k += 1
            if s != r and val(s) > 0 and (top is None or val(s) <= top) and s not in side: side.append(s)
    out = low[:n] + high[:3 - n]
    for s in low[n:] + high[3 - n:]:
        if len(out) < 3: out.append(s)
    return out[:3]
THINGS = [("buses", "break down"), ("loans", "are paid late"), ("pumps", "fail"), ("parcels", "arrive late"), ("patients", "miss the visit"), ("orders", "are sent back"), ("fields", "get a plant disease"), ("members", "leave the club")]
def names_of(L): return "Tree " + str(L[0]) if len(L) == 1 else "Trees " + ", ".join(map(str, L[:-1])) + f" and {L[-1]}"

# ---------------- multiple choice ----------------
@mcq_t("bag")
def m_left(rng):
    n = rng.choice([400, 700, 1000, 1500, 2000, 3000, 5000, 8000, 20000]); w = rng.choice(THINGS)[0]; miss = rng.random() < .5; r = n * (.368 if miss else .632); F = lambda v: f"{round(v / 10) * 10:,}"
    return finish(rng, "m_left", f"You draw one bootstrap sample from {n:,} {w}. About how many of the {w} {'do **not** appear in it' if miss else 'appear in it **at least once**'}?", "", F(r), num(rng, r, [n * .632, n * .368, n / 2, n * .9, n * .1, n], F, n), "A row is missed with a chance of about 0.368, so about 63.2% of the different rows are in the sample.")
@mcq_t("bag")
def m_var(rng):
    B, r, s = rng.choice([4, 5, 10, 20, 25]), rng.choice([.1, .2, .3, .5, .6]), rng.choice([20, 40, 50, 80, 100]); a = r * s + (1 - r) * s / B
    return finish(rng, "m_var", f"One tree has variance {s}, and the correlation between two trees is {r}. What is the variance of the average of {B} trees?", "", f1(a), num(rng, a, [s / B, r * s, (1 - r) * s, r * s / B, s * (r + 1) / B, r * s + (1 - r) * s], f1), f"{r} × {s} + {1 - r:g} × {s} / {B} = {r * s:g} + {(1 - r) * s / B:.1f}.")
@mcq_t("bag")
def m_floor(rng):
    r, s, B = rng.choice([.1, .15, .2, .25, .4, .6]), rng.choice([12, 30, 40, 60, 90]), rng.choice([10, 20]); now = r * s + (1 - r) * s / B
    return finish(rng, "m_floor", f"One tree has variance {s}. With {B} trees and a correlation of {r}, the average has variance {now:.1f}. Which value does it approach when you add thousands of trees?", "", f1(r * s), num(rng, r * s, [0, s / B, now, now / 2, (1 - r) * s, s * r * r], f1), f"Only the shared part stays: {r} × {s}. More trees cannot remove it.")
@mcq_t("bag")
def m_bias(rng):
    base = rng.randint(30, 60); hv = rng.random() < .5; t, v = (rng.randint(0, 3), base - rng.randint(5, 14)) if hv else (base - rng.randint(6, 9), base - rng.randint(4, 5)); m = "A deep tree" if hv else "A tree with one question"
    A, B = rng.choice([("Bag it: its main problem is variance", "Use a more flexible model: its main problem is bias"), ("Average many such trees, because its main problem is variance", "Allow more questions: its main problem is bias")])
    return finish(rng, "m_bias", f"{m} has a training error of {t} and an error of {v} on new rows. The baseline error is {base}. Which step fits best?", "", A if hv else B, [B if hv else A, "Collect fewer rows", rng.choice(["Stop here: no model can beat this baseline", "Stop here, because no model of any kind can beat this baseline on new rows"])], "Averaging many trees lowers variance. It cannot repair a model that is too simple on average.")
@mcq_t("bag")
def m_vote(rng):
    while True:
        c = [rng.randint(1, 19) / 20 for _ in range(5)]; m = sum(c) / 5
        if abs(m - .5) > .03: break
    k = sum(v > .5 for v in c); cl = int(m > .5)
    return finish(rng, "m_vote", f"Five trees give one case these chances for class 1: {', '.join(f2(v) for v in c)}. What does a forest that averages the chances say, at a limit of 0.5?", "", f"Class {cl}, with a chance of {m:.2f}", [f"Class {1 - cl}, with a chance of {m:.2f}", f"Class {int(max(c) > .5)}, with a chance of {max(c) if max(c) != m else .99:.2f}", f"Class {int(k > 2)}, with a chance of {k / 5 + (.01 if abs(k / 5 - m) < .005 else 0):.2f}", f"Class {cl}, with a chance of {m + .11 if m < .5 else m - .11:.2f}"], f"Add the five chances and divide by 5: {m:.2f}.")
@mcq_t("bag")
def m_bugbag(rng):
    n, B, sd = rng.choice([200, 500, 800]), rng.choice([50, 100, 300]), rng.randint(0, 9); L = [f"rng = np.random.default_rng({sd})", "chances = []", f"for b in range({B}):", f"    rows = rng.integers(0, {n}, {n})", "    tree = DecisionTreeClassifier(random_state=b).fit(X[rows], y[rows])", "    chances.append(tree.predict_proba(X_new)[:, 1])", "answer = np.mean(chances, axis=0)"]
    o = ["Every tree is trained on the same rows, only in another order", "Every tree gets the same bootstrap sample", "The final answer comes from one tree only", "The trees are too simple, so bias stays high"]; k = rng.randrange(4)
    if k == 0: L[3] = f"    rows = rng.permutation({n})"
    if k == 1: L[0], L[3] = "", f"    rows = np.random.default_rng({sd}).integers(0, {n}, {n})"
    if k == 2: L[6] = "answer = chances[-1]"
    if k == 3: L[4] = "    tree = DecisionTreeClassifier(max_depth=1, random_state=b).fit(X[rows], y[rows])"
    return finish(rng, "m_bugbag", f"This program should bag deep trees on a table of {n} rows. What is wrong with it?", "\n".join(l for l in L if l), o[k], [v for i, v in enumerate(o) if i != k], ["permutation draws without replacement, so nothing is left out and nothing is repeated.", "The generator starts again with the same seed in each round, so each round draws the same rows.", "The last line must average all chances over the trees.", "Averaging lowers variance, not bias. The trees must be deep."][k])
@mcq_t("bag")
def m_sample(rng):
    n = rng.choice([5, 6, 7]); R = list(range(1, n + 1))
    while True:
        good = [rng.choice(R) for _ in range(n)]
        if 2 <= len(set(good)) < n: break
    short = rng.sample(R, n - 2); far = [rng.choice(R) for _ in range(n - 1)] + [n + rng.randint(1, 3)]; rng.shuffle(far); long = [rng.choice(R) for _ in range(n + 2)]; S = lambda v: ", ".join(map(str, v))
    return finish(rng, "m_sample", f"A table has the rows 1 to {n}. Which list can be a bootstrap sample of it?", "", S(good), [S(short), S(far), S(long)], f"A bootstrap sample has {n} draws from the rows 1 to {n}, and repeats are allowed.")
@mcq_t("random")
def m_sqrt(rng):
    p = rng.choice([9, 16, 25, 36, 49, 64, 81, 100, 144]); q = p ** .5; w = rng.choice(["a bank", "a hospital", "a farm", "a shop"])
    return finish(rng, "m_sqrt", f"For {w}, `RandomForestClassifier(max_features=\"sqrt\")` is trained on a table with {p} features. How many features are compared at one node?", "", whole(q), num(rng, q, [p, p / 3, p / 2, 1, 2 * q, q - 1, q + 2], whole), f"The square root of {p} is {q:g}. Each node draws again.")
@mcq_t("random")
def m_node(rng):
    n = rng.sample(["age", "income", "distance", "speed", "price", "weight", "visits"], 5); g = sorted(rng.sample(range(10, 95), 5), reverse=True); d = rng.sample(range(5), 3); w = min(d); order = rng.sample(range(5), 5); t = "\n".join(f"{n[i]:10} gain 0.0{g[i]}" for i in order)
    return finish(rng, "m_node", f"The table shows the best gain of each feature at one node. The forest has drawn **{', '.join(n[i] for i in d)}** for this node. Which feature does the tree ask about?", t, n[w], [n[i] for i in rng.sample([i for i in range(5) if i != w], 3)] if w == 0 else [n[0]] + [n[i] for i in rng.sample([i for i in range(1, 5) if i != w], 2)], f"Only the drawn features count. Among them {n[w]} has the largest gain.")
@mcq_t("random")
def m_bestm(rng):
    want = rng.randrange(4)
    while True:
        e = sorted(rng.randint(60, 150) / 10 for _ in range(4)); c = sorted((rng.randint(12, 60) / 100 for _ in range(4)), reverse=True); v = [a * b for a, b in zip(e, c)]; i = v.index(min(v))
        if i == want and sorted(v)[1] > 1.12 * min(v) and len(set(e)) == 4 and len(set(c)) == 4: break
    ms = [12, 6, 3, 1]; t = "max_features  error of one tree  correlation of the misses\n" + "\n".join(f"{m:12} {a:18.1f} {b:26.2f}" for m, a, b in zip(ms, e, c))
    return finish(rng, "m_bestm", "Each row describes a forest with very many trees. Which `max_features` gives the forest with the smallest error?", t, str(ms[i]), [str(m) for m in ms if m != ms[i]], f"With many trees the error of the forest is about correlation × error of one tree: {', '.join(f2(x) for x in v)}.")
@mcq_t("random")
def m_effect(rng):
    p = rng.choice([12, 20, 30, 40, 60]); a, b = rng.choice([(p, p // 4), (p // 2, 2), (p // 4, p), (2, p // 2), (p, p // 3)]); down = b < a
    o = ["Single trees get weaker and less alike", "Single trees get stronger and more alike", "Single trees get weaker and more alike", "Single trees stay the same"]
    return finish(rng, "m_effect", f"A table has {p} features. You change `max_features` from {a} to {b}. What do you expect?", "", o[0 if down else 1], [o[1 if down else 0]] + o[2:], "Fewer features at each node mean less choice: weaker trees, but more variety. More features do the opposite.")
@mcq_t("random")
def m_bugrf(rng):
    p, m, B = rng.choice([(9, 3), (16, 4), (20, 5), (30, 6)]) + (rng.choice([50, 100, 200]),); k = rng.randrange(3)
    v = [(f"columns = rng.permutation({p})[:{m}]            # once, at the start\nfor b in range({B}):\n    rows = rng.integers(0, n, n)\n    trees.append(grow(X[rows][:, columns], y[rows]))", f"Most of the {p} features are never used by any tree"),
         (f"for b in range({B}):\n    rows = rng.integers(0, n, n)\n    trees.append(grow(X[rows], y[rows], m={p}))   # {p} features in all", rng.choice(["This is only bagging: each node can use every feature", "This is only bagging, because every node may choose from all of the features"])),
         (f"def grow(X, y):\n    gains = [best_gain(X[:, j], y) for j in range({p})]\n    columns = np.argsort(gains)[-{m}:]       # the {m} best features\n    j = best_feature(X, y, columns)\n    ...", "Only the features with the best gains are offered, so the trees stay alike")]
    return finish(rng, "m_bugrf", f"A student writes a random forest for {p} features, with {m} features at each node. What is wrong with this part?", v[k][0], v[k][1], [x[1] for i, x in enumerate(v) if i != k] + ["The sample must be drawn without replacement"], "At every node of every tree, a new random set of features must be drawn.")
@mcq_t("random")
def m_mean(rng):
    while True:
        hi, lo = [rng.randint(17, 19) / 20 for _ in range(2)], [rng.randint(6, 9) / 20 for _ in range(3)]; c = hi + lo; flip = rng.random() < .5
        if flip: c = [round(1 - v, 2) for v in c]
        if abs(sum(c) / 5 - .5) > .02: break
    rng.shuffle(c); m = int(sum(c) / 5 > .5); k = int(sum(v > .5 for v in c) > 2)
    return finish(rng, "m_mean", f"Five trees give the chances {', '.join(f2(v) for v in c)} for class 1. Forest A averages the chances. Forest B counts votes. Both use the limit 0.5. What do they predict?", "", f"A says class {m}, B says class {k}", [f"A says class {k}, B says class {m}", f"Both say class {m}", f"Both say class {k}"], f"The mean is {sum(c) / 5:.2f}. {sum(v > .5 for v in c)} of 5 trees vote for class 1.")
@mcq_t("random")
def m_chance(rng):
    p, m = rng.choice([(10, 3), (12, 4), (20, 4), (25, 5), (8, 2), (30, 5), (16, 4), (40, 8), (9, 3), (50, 7)]); f = rng.choice(["age", "price", "temperature"])
    return finish(rng, "m_chance", f"One feature, {f}, is much stronger than the others. A forest with {p} features draws {m} at each node. In about what share of the nodes may the tree ask about {f}?", "", f2(m / p), num(rng, m / p, [1 / p, 1 / m, 1 - m / p, (m / p) ** 2, m / p / 2, (m + 1) / p], f2, 1), f"Each feature is drawn with the same chance: {m} of {p}.")
@mcq_t("oob")
def m_whichtree(rng):
    while True:
        S = [[rng.randint(1, 6) for _ in range(6)] for _ in range(5)]; r = rng.randint(1, 6); out = [i + 1 for i, s in enumerate(S) if r not in s]; ins = [i + 1 for i, s in enumerate(S) if r in s]
        if 1 <= len(out) <= 3 and len(ins) >= 2: break
    other = next((x for x in ([i + 1 for i, s in enumerate(S) if q not in s] for q in range(1, 7) if q != r) if x and x != out and x != ins), ins[:1])
    return finish(rng, "m_whichtree", f"The table shows the rows that trained five trees. Which trees give the out-of-bag prediction for row {r}?", "\n".join(f"tree {i + 1}: rows {', '.join(map(str, sorted(s)))}" for i, s in enumerate(S)), names_of(out), [names_of(ins), names_of(other), "All five trees"], f"Use only the trees whose sample does not contain row {r}.")
@mcq_t("oob")
def m_oobcalc(rng):
    while True:
        c = [rng.randint(1, 19) / 20 for _ in range(6)]; b = [rng.random() < .6 for _ in range(6)]; o = [v for v, i in zip(c, b) if not i]
        if 2 <= len(o) <= 4: break
    r = sum(o) / len(o); i = [v for v, q in zip(c, b) if q]
    return finish(rng, "m_oobcalc", "Six trees give one training row these chances. “yes” means that the tree was trained on this row. What is its out-of-bag chance?", "chance:       " + "  ".join(f2(v) for v in c) + "\ntrained on:   " + "  ".join(f"{'yes' if q else 'no':4}" for q in b), f2(r), num(rng, r, [sum(c) / 6, sum(i) / len(i), max(o), min(o), sum(o) / 6], f2, 1), f"Average only the trees with “no”: {' + '.join(f2(v) for v in o)}, divided by {len(o)}.")
@mcq_t("oob")
def m_judges(rng):
    B = rng.choice([10, 20, 30, 50, 100, 200, 300, 500, 1000]); r = .368 * B; w = rng.choice(THINGS)[0]
    return finish(rng, "m_judges", f"A forest has {B:,} trees, each trained on a bootstrap sample of 5,000 {w}. About how many trees give the out-of-bag prediction for one row?", "", whole(r), num(rng, r, [.632 * B, B / 2, B, B / 10, B / 5], whole, B), f"A row is missing from about 36.8% of the samples: 0.368 × {B:,}.")
@mcq_t("oob")
def m_trust(rng):
    k = rng.randrange(3); n, g = rng.choice([4, 6, 10, 12]), rng.choice([30, 50, 80])
    q = [f"{n} {rng.choice(['scans of each of', 'visits from each of', 'blood tests of each of'])} {g} patients, for a model used on **new** patients", f"{g * n} {rng.choice(['days of sales in one shop', 'hours of power use in one town', 'days of visitors in one museum'])}, to forecast the days after them", f"{g * n * 10:,} {rng.choice(['parcels from different senders', 'loans of different customers', 'fields of different farms'])}, each in the table once, for similar new ones"][k]
    o = ["Leave out whole patients, not single rows", "Train on the past and test on later rows", "The out-of-bag score is fine here", "The training score is fine here"]
    return finish(rng, "m_trust", f"Your data: {q}. How do you test a random forest?", "", o[k], [v for i, v in enumerate(o) if i != k], "Out-of-bag rows are new only if rows are independent. Groups and time order need their own split.")
@mcq_t("oob")
def m_leak(rng):
    o, g, b = rng.randint(90, 98) / 100, rng.randint(50, 58) / 100, rng.randint(50, 55) / 100; w, n = rng.choice([("turbine", 40), ("patient", 60), ("engine", 25), ("cow", 50)]), rng.choice([5, 8, 12]); w, G = w
    return finish(rng, "m_leak", f"A forest is trained on {n} rows from each of {G} different {w}s. Look at the results. What is the best explanation?", f"baseline                    {b:.2f}\nout-of-bag accuracy         {o:.2f}\nwhole {w + 's':9} left out    {g:.2f}", f"The forest recognises each {w}, not the outcome", rng.choice([[f"The {G} {w}s had wrong labels", "The forest has too few trees for a score that can be trusted", "The baseline is too high"], [f"The {G} {w}s that were left out had wrong labels", "The forest has too few trees for a good out-of-bag score", "Leaving out whole groups always gives a score near the baseline"]]), f"Rows of one {w} look alike. An out-of-bag row still has sister rows in the sample.")
@mcq_t("oob")
def m_cost(rng):
    s, k, B = rng.choice([3, 4, 6, 8]), rng.choice([5, 10]), rng.choice([100, 200, 300]); oob = rng.random() < .5; r = s * B * (1 if oob else k)
    return finish(rng, "m_cost", f"You compare {s} settings of a forest with {B} trees, using {'the out-of-bag score' if oob else f'{k}-fold cross-validation'}. How many trees are trained for this comparison?", "", whole(r), num(rng, r, [s * k * B, s * B, k * B, B, s * k, (s + k) * B], whole), f"{'One forest' if oob else f'{k} forests'} for each setting: {s} × {'' if oob else f'{k} × '}{B}.")
@mcq_t("oob")
def m_report(rng):
    b, o = rng.randint(55, 70) / 100, rng.randint(76, 88) / 100; w, e = rng.choice(THINGS); B = rng.choice([200, 300, 500])
    return finish(rng, "m_report", f"A forest with {B} trees predicts which {w} {e}. The rows are independent, and only one setting was tried. What accuracy do you expect on new {w}?", f"baseline: {b:.2f}\ntraining rows: 1.00\nout-of-bag: {o:.2f}", f"About {o:.2f}", ["About 1.00", f"About {((1 if rng.random() < .5 else b) + o) / 2 + .001:.2f}", f"About {b:.2f}"], "Trees know their training rows. The out-of-bag rows were new to the trees that judged them.")
@mcq_t("settings")
def m_trees(rng):
    e = rng.randint(78, 88) / 100; B = rng.choice([[10, 50, 200, 1000], [10, 40, 150, 800], [20, 60, 250, 1000]]); j = rng.choice([1, 2]); s = [e - .06, e - .03, e, e]
    if j == 1: s = [e - .05, e, e, e]
    return finish(rng, "m_trees", "Out-of-bag accuracy for different numbers of trees. Which number is the most sensible choice?", "\n".join(f"{b:5} trees   {v:.3f}" for b, v in zip(B, s)), f"{B[j]:,} trees", [f"{b:,} trees" for i, b in enumerate(B) if i != j], "Take enough trees for the score to settle. More trees after that cost time and memory and bring nothing.")
@mcq_t("settings")
def m_extrap(rng):
    lo, hi = rng.randint(10, 40) * 10, rng.randint(50, 90) * 10; new = hi + rng.randint(15, 40) * 10; w = rng.choice(["visitors a day", "kWh a day", "euros of rent", "tonnes of harvest", "orders a week"])
    return finish(rng, "m_extrap", f"In the training data the outcome runs from {lo} to {hi} {w}. The trend goes on, and the true value of a new case is {new}. What is the largest value that a random forest can predict?", "", str(hi), [str(new), str(hi + (new - hi) // 2), "There is no limit"], "Every tree predicts a mean of training outcomes, and the forest averages these means.")
@mcq_t("settings")
def m_limit(rng):
    a, m = rng.choice([(5, 50), (4, 80), (10, 40), (6, 30), (20, 80), (3, 60), (15, 60), (8, 160), (30, 100), (12, 40), (9, 60), (25, 200), (7, 35), (18, 60), (2, 50), (16, 50)]); w, e = rng.choice(THINGS)
    return finish(rng, "m_limit", f"A forest gives honest chances that {w} {e}. A check costs {a} euros every time. A missed case costs {m} euros, and a check prevents it. From which chance on should you check?", "", f2(a / m), num(rng, a / m, [.5, a / (a + m), 1 - a / m, a / m / 2, m / (a + m)], f2, 1), f"Every check costs money, so the limit is a / m = {a} / {m}.")
@mcq_t("settings")
def m_weights(rng):
    s = rng.randint(2, 8); c = rng.choice([.4, .45, .55, .6]); w, e = rng.choice(THINGS); bal = rng.random() < .6; m = rng.randint(18, 30) if bal else s
    o = ["No: the weights push the chances of the rare class up", "Yes, as far as we see: mean chance and real share agree"]
    return finish(rng, "m_weights", f"In the data, {s}% of the {w} {e}. A forest with large leaves was trained {'with `class_weight=\"balanced\"`' if bal else 'without class weights'}, and its mean chance is {m}%. One new case gets the chance {c}. Is it fair to say “the risk is about {c:.0%}”?", "", o[0 if bal else 1],
                  [o[1 if bal else 0], rng.choice(["No: a forest gives no chance for a single case", "No: a forest cannot give any chance for a single case, only for groups"]), f"No: every case has a risk of {s}%"], "Balanced weights act as if the classes were equally common. Compare the mean chance with the real share: " + (f"{m}% against {s}%." if bal else f"both are {s}%."))
@mcq_t("settings")
def m_setting(rng):
    k = rng.choice([5, 10, 20, 30]); B = rng.choice([300, 500]); m = rng.choice([2, 3, 4])
    o = [(["the stored model must become clearly smaller", "leaves with one single row must disappear"], f"min_samples_leaf={k}"), (["the trees are too much alike", "one strong feature is the first question in all trees"], f"max_features={m}"), (["the score still jumps with another random_state", "the score with 10 trees has not settled"], f"n_estimators={B}"), (["you need a free estimate from the left-out rows", "you want to test the forest without a second data set"], "oob_score=True")]
    i = rng.randrange(4)
    return finish(rng, "m_setting", f"A random forest is trained on {rng.choice([800, 2000, 5000]):,} {rng.choice(THINGS)[0]}, and {rng.choice(o[i][0])}. Which setting do you change first?", "", o[i][1], [v[1] for j, v in enumerate(o) if j != i], "Leaf size controls the size of trees, max_features their variety, n_estimators the steadiness of the average, and oob_score the free test.")
@mcq_t("settings")
def m_nodes(rng):
    n, L, B = rng.choice([1000, 2000, 6000, 10000]), rng.choice([5, 10, 20]), rng.choice([100, 200]); r = B * 2 * n / L
    return finish(rng, "m_nodes", f"A forest has {B} trees, each trained on {n:,} rows with `min_samples_leaf={L}`. A tree with k leaves has 2k − 1 nodes. About how many nodes does the forest have **at most**?", "", whole(r), num(rng, r, [B * n / L, 2 * B * n, B * n, 2 * n / L, B * L, r * 2, r / 2], whole), f"At most {n:,} / {L} = {n // L:,} leaves in a tree, so about {2 * n // L:,} nodes, times {B} trees.")
@mcq_t("settings")
def m_grid(rng):
    err = rng.random() < .5; ms, ls = [2, 5, 10], [1, 10]; v = rng.sample(range(60, 95), 6); g = {(m, l): v[i] for i, (m, l) in enumerate((m, l) for m in ms for l in ls)}; b = (min if err else max)(g, key=g.get); anti = (max if err else min)(g, key=g.get); S = lambda q: f"max_features={q[0]}, leaf {q[1]}"
    rest = [q for q in g if q not in (b, anti)]
    return finish(rng, "m_grid", f"The table shows the out-of-bag {'RMSE in euros' if err else 'R²'} of six forests. Which one do you choose?", "max_features   leaf 1   leaf 10\n" + "\n".join(f"{m:12} " + " ".join(f"{(g[m, l] if err else g[m, l] / 100):8}" for l in ls) for m in ms), S(b), [S(anti)] + [S(q) for q in rng.sample(rest, 2)], "RMSE is an error, so lower is better." if err else "R² is a score, so higher is better.")
@mcq_t("read")
def m_perm(rng):
    s = rng.randint(70, 95) / 100; d = [rng.randint(3, 30) / 100 for _ in range(3)]; v = [round(s - x, 2) for x in d]; r = s - sum(v) / 3; c = rng.choice(["age", "temperature", "distance", "price"])
    return finish(rng, "m_perm", f"On new data a forest has R² {s:.2f}. After three shuffles of the column {c}, R² is {v[0]:.2f}, {v[1]:.2f} and {v[2]:.2f}. What is the permutation importance of {c}?", "", f"{r:.3f}", num(rng, r, [sum(v) / 3, max(d), min(d), 1 - s, sum(d)], lambda x: f"{x:.3f}", 1), f"Score before minus the mean score after: {s:.2f} − {sum(v) / 3:.3f}.")
@mcq_t("read")
def m_id(rng):
    i = rng.choice(["customer_id", "parcel_no", "row_number", "ticket_no"]); a, b = rng.sample(["age", "weekend", "distance", "member", "rain"], 2); x = rng.randint(20, 34) / 100; y = rng.randint(4, 12) / 100; t = pd_table([(i, x, -.002), (a, 1 - x - y, rng.randint(12, 30) / 100), (b, y, rng.randint(3, 8) / 100)])
    return finish(rng, "m_id", "The table shows two measures of importance; the permutation was done on new data. What do you conclude?", t, rng.choice([f"{i} fits noise in the training rows", f"{i} only fits noise in the training rows and does not help with new cases"]), [f"{b} is the weakest column and should go", f"{i} is the most useful column for new cases, because its impurity importance is so high", "The two measures must agree, so the code has a bug"], f"Impurity importance favours columns with many values. Shuffling {i} in new data changes nothing.")
def pd_table(rows): return "column        impurity  permutation\n" + "\n".join(f"{n:12} {a:9.3f} {b:12.3f}" for n, a, b in rows)
@mcq_t("read")
def m_twins(rng):
    a, b = rng.choice([("size in m²", "number of rooms"), ("sensor A", "sensor B"), ("height", "leg length"), ("income", "tax paid")]); big = rng.random() < .6; x, y = rng.randint(1, 3) / 100, rng.randint(1, 3) / 100; z = rng.randint(25, 60) / 100
    if not big: x, y, z = rng.choice([0, .001, .002]), rng.choice([0, .001, .002]), rng.choice([.001, .002, .003])
    o = ["Together they matter: try to drop one of them, but not both", "Together they are weak: try a forest without both of them"]
    return finish(rng, "m_twins", f"Two related columns, {a} and {b}, are tested by shuffling on {rng.choice([400, 700, 1500]):,} new rows. What follows from the result?", f"{a} shuffled alone:  score falls by {x:.3f}\n{b} shuffled alone:  score falls by {y:.3f}\nboth shuffled together:  score falls by {z:.3f}", o[0 if big else 1], [o[1 if big else 0], "The third test must be wrong", f"{a[0].upper() + a[1:]} causes {b}, so only {a} has to stay in the table"], "Related columns cover for each other. The joint shuffle shows what their shared information is worth to the forest.")
@mcq_t("read")
def m_pdp(rng):
    R = [[rng.randint(20, 60) for _ in range(3)] for _ in range(4)]; g = rng.sample([0, 5, 10, 15, 20, 25], 3); g.sort(); j = rng.randrange(3); col = [r[j] for r in R]; r = sum(col) / 4
    return finish(rng, "m_pdp", f"A forest predicts the energy use of four homes when the temperature is set to three values. What is the partial dependence at {g[j]} °C?", "         " + "".join(f"{str(v) + ' °C':>8}" for v in g) + "\n" + "\n".join(f"home {i + 1}   " + "".join(f"{v:8}" for v in q) for i, q in enumerate(R)), f2(r), num(rng, r, [sum(sum(q) for q in R) / 12, sum(R[0]) / 3, max(col), min(col), sum(r2[(j + 1) % 3] for r2 in R) / 4], f2), f"Average the four predictions in the column for {g[j]} °C.")
@mcq_t("read")
def m_model(rng):
    n = rng.choice([90, 120, 150]); N = rng.choice(["8,000", "15,000", "30,000"]); i = rng.randrange(4)
    q = [(f"{n} rows, steady effects, and each effect must be explained", f"{n} rows, and future values will go beyond the old range along a trend"), (f"nurses must follow the rule on paper, and there are {N} old cases", f"workers must check each decision by hand from a printed card, with {N} old cases"), (f"{N} rows, many combinations of features, little time for tuning, and nobody needs to read the rules", f"{N} rows with limits and combinations, and a quick, strong result is needed without much tuning"), (f"{N} rows, where the plain mean is as good as every model on new data", f"{N} rows, and no model beats “always the larger class” on new data")][i]
    o = ["A linear model", "One small tree", "A random forest", "The simple baseline"]
    return finish(rng, "m_model", f"Which model fits best: **{rng.choice(q)}**?", "", o[i], [v for j, v in enumerate(o) if j != i], "Lines suit steady effects and trends, small trees suit rules for people, and forests suit complex tables. A model that does not beat the baseline is not worth using.")
@mcq_t("read")
def m_claim(rng):
    f, o, a, b = rng.choice([("a new kitchen", "sale price of homes", 210, 235), ("a second driver", "delivery time in minutes", 48, 39), ("drip watering", "harvest in tonnes", 31, 36), ("a coach", "running time in minutes", 52, 47), ("night heating", "energy use in kWh", 18, 24)]); a, b = a + rng.randint(-5, 5), b + rng.randint(-1, 1) + (0 if b > a else -5)
    return finish(rng, "m_claim", f"Partial dependence of the {o}: {a} without {f}, {b} with {f}. Which sentence is fair?", "", rng.choice([f"The model's mean prediction changes from {a} to {b}", f"On average over these cases, the model predicts {b} and not {a} with {f}"]), [f"With {f}, every single case changes from {a} to {b}", f"If you add {f} to any of these cases, the outcome will change by {abs(b - a)}", f"The feature “{f}” is the most important one in the data"], "The curve describes the model on average. It proves no cause and says nothing about a single case.")
@mcq_t("read")
def m_bugperm(rng):
    c, n = rng.choice(["age", "price", "load", "speed"]), rng.choice([5, 10, 20]); k = rng.randrange(4); L = ["before = forest.score(X_test, y_test)", "falls = []", f"for i in range({n}):", "    mixed = X_test.copy()", f"    mixed['{c}'] = rng.permutation(mixed['{c}'])", "    falls.append(before - forest.score(mixed, y_test))", "print(np.mean(falls))"]
    o = ["It measures the training rows, which the forest knows", "It trains again, so other columns can replace the lost one", "It shuffles all columns, not only the one in question", "It reports the smallest fall, not the mean of all falls"]
    if k == 0: L = [l.replace("X_test", "X_train").replace("y_test", "y_train") for l in L]
    if k == 1: L[3:3] = ["    again = X_train.copy()", f"    again['{c}'] = rng.permutation(again['{c}'])", "    forest.fit(again, y_train)"]
    if k == 2: L[4] = "    mixed = mixed.apply(rng.permutation)          # column by column"
    if k == 3: L[6] = "print(min(falls))"
    return finish(rng, "m_bugperm", f"This code should measure how much a trained forest needs the column {c} for **new** cases. What is wrong?", "\n".join(L), o[k], [v for i, v in enumerate(o) if i != k], "Keep the trained forest, use unseen rows, shuffle one column (or one related group), and average over the shuffles.")

# ---------------- coding ----------------
@code_t("bag")
def k_boot(rng):
    n = rng.randint(8, 14); rows = [rng.randrange(n) for _ in range(n)]; setup = NP + f"rows = np.array({rows})   # row numbers drawn from a table with rows 0 to {n - 1}"
    return task("k_boot", "Which rows were left out?", f"`rows` is a bootstrap sample from a table with {n} rows. Set `out` to the sorted list of row numbers that were not drawn. Set `most` to the row number that was drawn most often (for ties, the smallest number).", setup, "out = \nmost = ",
                [["[int(v) for v in out]", ev(setup, f"[i for i in range({n}) if i not in rows.tolist()]"), "out is wrong."], ["int(most)", ev(setup, f"max(range({n}), key=lambda i: (rows.tolist().count(i), -i))"), "most is wrong."]], "np.unique(rows, return_counts=True)", f"out = [i for i in range({n}) if i not in rows]\nvalues, counts = np.unique(rows, return_counts=True)\nmost = values[counts.argmax()]")
@code_t("bag")
def k_bagmean(rng):
    n = rng.randint(9, 13); x = rng.sample(range(1, 40), n); a, b = rng.randint(5, 20), rng.choice([2, 3, -2]); y = [a + b * v + rng.randint(-6, 6) for v in x]; B = rng.choice([4, 5, 6]); d = [[rng.randrange(n) for _ in range(n)] for _ in range(B)]; at = rng.randint(10, 30)
    d = [q if len(set(q)) > 2 else list(range(n)) for q in d]; setup = NP + f"x = np.array({x})\ny = np.array({y})\ndraws = {d}   # row numbers of {B} bootstrap samples"
    e = f"[float(np.polyval(np.polyfit(x[d], y[d], 1), {at})) for d in draws]"
    return task("k_bagmean", "Bag a simple model", f"For each list of row numbers in `draws`, fit a straight line with `np.polyfit(..., 1)` on these rows and predict at x = {at}. Set `single` to the list of predictions, rounded to 2. Set `bagged` to the mean of the unrounded predictions, rounded to 2.", setup, "single = \nbagged = ",
                [["[float(round(v, 2)) for v in single]", ev(setup, f"[float(round(v, 2)) for v in {e}]"), "single is wrong."], ["float(bagged)", ev(setup, f"float(np.mean({e}).round(2))"), "bagged is wrong."]], "x[d] and y[d] give the rows of one sample", f"p = [np.polyval(np.polyfit(x[d], y[d], 1), {at}) for d in draws]\nsingle = [round(v, 2) for v in p]\nbagged = round(np.mean(p), 2)")
@code_t("bag")
def k_need(rng):
    s, r = rng.choice([20, 50, 80]), rng.choice([.1, .2, .3]); goal = round(r * s + (1 - r) * s / rng.choice([7, 12, 18, 30]) + .01, 2); setup = f"sigma2 = {s}       # variance of one tree\nrho = {r}         # correlation between trees\ngoal = {goal}"
    sol = "def variance(B):\n    return rho * sigma2 + (1 - rho) * sigma2 / B\nB = 1\nwhile variance(B) > goal:\n    B += 1\nenough = B"
    return task("k_need", "How many trees are enough?", "Write `variance(B)`: the variance of the average of B trees, from `rho` and `sigma2`. Set `enough` to the smallest number of trees whose variance is not above `goal`.", setup, "def variance(B):\n    pass\n\nenough = ",
                [["[round(variance(b), 4) for b in (1, 5, 50)]", ev(setup + "\n" + sol, "[round(variance(b), 4) for b in (1, 5, 50)]"), "variance is wrong."], ["int(enough)", ev(setup + "\n" + sol, "enough"), "enough is wrong."]], "rho * sigma2 + (1 - rho) * sigma2 / B", sol)
@code_t("bag")
def k_fixbag(rng):
    n = rng.randint(8, 12); y = [rng.randint(5, 60) for _ in range(n)]; sd, B = rng.randint(1, 999), rng.choice([20, 40, 60]); setup = NP + f"y = np.array({y})   # minutes"
    good = f"def bagged_mean(y, B, seed):\n    rng = np.random.default_rng(seed)\n    n = len(y)\n    answers = []\n    for b in range(B):\n        rows = rng.integers(0, n, n)\n        answers.append(y[rows].mean())\n    return round(float(np.mean(answers)), 3)"
    bad = rng.choice([good.replace("rows = rng.integers(0, n, n)", "rows = rng.permutation(n)"), good.replace("    answers = []\n    for b in range(B):\n", "    for b in range(B):\n        answers = []\n"), good.replace("rng.integers(0, n, n)", "rng.integers(0, n - 1, n)"), good.replace("rng.integers(0, n, n)", "rng.integers(0, n, n // 2)")])
    e = f"[bagged_mean(y, {B}, {sd}), bagged_mean(y, 3, {sd + 1}), bagged_mean(y[:5], 7, 1)]"
    return task("k_fixbag", "Repair the bagging program", "This program should draw B bootstrap samples with `rng.integers`, take the mean of each, and return the average of the B means, rounded to 3. It has one mistake. Find it and repair it.", setup, bad, [[e, ev(setup + "\n" + good, e), "The result is still wrong. Each sample needs n draws from all n rows, and all B answers count."]], "Check three things: what is drawn, how many rows, and where the list starts", good)
def rtree(rng, p, d): return rng.randint(1, 19) / 20 if d == 0 else (rng.randrange(p), rng.randint(3, 17), rtree(rng, p, d - 1 if rng.random() < .8 else 0), rtree(rng, p, d - 1))
WALK = "def walk(tree, row):\n    while isinstance(tree, tuple):\n        j, limit, yes, no = tree\n        tree = yes if row[j] <= limit else no\n    return tree\n"
@code_t("random")
def k_forest(rng):
    T = [rtree(rng, 3, 2) for _ in range(rng.choice([3, 4, 5]))]; R = [[rng.randint(1, 20) for _ in range(3)] for _ in range(4)]; L = rng.choice([.3, .4, .5]); setup = NP + f"forest = {T}\nrows = {R}\n" + WALK
    sol = f"chance = [round(sum(walk(t, r) for t in forest) / len(forest), 4) for r in rows]\nclasses = [int(sum(walk(t, r) for t in forest) / len(forest) >= {L}) for r in rows]"
    return task("k_forest", "Ask the whole forest", f"Each tree in `forest` is a nested tuple `(feature number, limit, yes side, no side)`, and `walk(tree, row)` gives one tree's chance. Set `chance` to the list with the mean chance of the forest for each row, rounded to 4. Set `classes` to 1 where the unrounded mean is at least {L}, otherwise 0.", setup, "chance = \nclasses = ",
                [["[float(round(v, 4)) for v in chance]", ev(setup + sol, "[float(v) for v in chance]"), "chance is wrong."], ["[int(v) for v in classes]", ev(setup + sol, "classes"), "classes is wrong."]], "sum(walk(t, row) for t in forest) / len(forest)", sol)
@code_t("random")
def k_choose(rng):
    n = rng.sample(["age", "income", "distance", "speed", "price", "weight"], 5); nodes = [{k: rng.randint(0, 60) / 1000 for k in n} for _ in range(3)]
    for q in nodes:
        for i, k in enumerate(n): q[k] = round(q[k] + i / 10000, 4)
    dr = [rng.sample(n, 2) for _ in range(3)]; dr[2] = n[:2]; nodes[2][n[0]] = nodes[2][n[1]] = 0.0; setup = f"nodes = {nodes}   # gain of each feature at three nodes\ndrawn = {dr}   # features drawn at each node"
    sol = "asked = []\nfor gains, names in zip(nodes, drawn):\n    best = max(names, key=lambda k: gains[k])\n    asked.append(best if gains[best] > 0 else None)\nmissed = sum(max(g, key=g.get) not in d for g, d in zip(nodes, drawn))"
    return task("k_choose", "Two random features at each node", "For each node, set the entry of the list `asked` to the drawn feature with the largest gain, or `None` if no drawn feature has a gain above 0. Set `missed` to the number of nodes at which the feature with the largest gain of **all** features was not drawn.", setup, "asked = []\nmissed = ",
                [["list(asked)", ev(setup + "\n" + sol, "asked"), "asked is wrong."], ["int(missed)", ev(setup + "\n" + sol, "missed"), "missed is wrong."]], "for gains, names in zip(nodes, drawn): max(names, key=lambda k: gains[k])", sol)
@code_t("random")
def k_corr(rng):
    B, n, sd = rng.choice([4, 5, 6]), rng.choice([20, 30]), rng.randint(1, 9999); s = rng.choice([1, 2]); setup = NP + f"rng = np.random.default_rng({sd})\ntruth = rng.uniform(10, 30, {n}).round(1)\nshared = rng.normal(0, {s}, {n})\npreds = (truth + shared + rng.normal(0, 2, ({B}, {n}))).round(2)   # one row per tree"
    sol = "miss = preds - truth\nk = len(preds)\ntree_error = round((miss ** 2).mean(), 3)\nforest_error = round((miss.mean(axis=0) ** 2).mean(), 3)\nc = np.corrcoef(miss)\nrho = round(np.mean([c[i, j] for i in range(k) for j in range(i)]), 3)"
    return task("k_corr", "Good and different?", "The miss of a tree is its prediction minus `truth`. Set `tree_error` to the mean squared miss over all trees and cases. Set `forest_error` to the mean squared miss of the averaged prediction. Set `rho` to the mean correlation of the misses over all pairs of different trees. Round all three to 3.", setup, "tree_error = \nforest_error = \nrho = ",
                [[f"float({v})", ev(setup + "\n" + sol, f"float({v})"), f"{v} is wrong."] for v in ("tree_error", "forest_error", "rho")], "np.corrcoef(miss) gives the correlations between the rows", sol)
@code_t("random")
def k_fixrf(rng):
    p = rng.choice([6, 8, 9]); m = rng.choice([2, 3]); sd = rng.randint(1, 999); k = rng.choice([4, 5, 6]); setup = NP
    good = "def features(p, m, nodes, seed):\n    rng = np.random.default_rng(seed)\n    result = []\n    for node in range(nodes):\n        columns = rng.permutation(p)[:m]\n        result.append(sorted(columns.tolist()))\n    return result"
    bad = rng.choice([good.replace("    result = []\n    for node in range(nodes):\n        columns = rng.permutation(p)[:m]\n", "    result = []\n    columns = rng.permutation(p)[:m]\n    for node in range(nodes):\n"), good.replace("    rng = np.random.default_rng(seed)\n    result = []\n    for node in range(nodes):\n", "    result = []\n    for node in range(nodes):\n        rng = np.random.default_rng(seed)\n"), good.replace("rng.permutation(p)[:m]", "rng.permutation(m)"), good.replace("rng.permutation(p)[:m]", "rng.integers(0, p, m)")])
    e = f"[features({p}, {m}, {k}, {sd}), features({p + 3}, {m}, 5, {sd + 1})]"
    return task("k_fixrf", "Repair the random features", "`features(p, m, nodes, seed)` should return a list with one entry for each node: the sorted numbers of m **different** features, drawn anew at every node with `rng.permutation(p)[:m]` from one generator. It has one mistake. Repair it. " + f"It will be tested with `features({p}, {m}, {k}, {sd})` and a second call.", setup, bad, [[e, ev(setup + good, e), "Still wrong. Draw m different features out of all p, anew at each node, and create the generator once."]], "Make the generator before the loop and draw inside the loop", good)
@code_t("oob")
def k_oob(rng):
    B, n = rng.choice([5, 6, 7]), rng.choice([6, 7, 8]); P = [[rng.randint(1, 19) / 20 for _ in range(n)] for _ in range(B)]; I = [[int(rng.random() < .62) for _ in range(n)] for _ in range(B)]
    for j in range(n): I[rng.randrange(B)][j] = 0
    y = [rng.randint(0, 1) for _ in range(n)]; setup = NP + f"chance = np.array({P})   # one row per tree, one column per case\ntrained = np.array({I}) == 1   # True: the tree was trained on this case\ny = np.array({y})"
    sol = "out = ~trained\noob = (chance * out).sum(axis=0) / out.sum(axis=0)\naccuracy = round(((oob > 0.5) == y).mean(), 4)\noob = oob.round(4).tolist()"
    return task("k_oob", "Out-of-bag by hand", "Set `oob` to the list of out-of-bag chances, one for each case: the mean over the trees that were **not** trained on it, rounded to 4. Set `accuracy` to the share of cases where (unrounded chance > 0.5) agrees with `y`, rounded to 4.", setup, "oob = \naccuracy = ",
                [["[float(round(v, 4)) for v in oob]", ev(setup + "\n" + sol, "oob"), "oob is wrong."], ["float(accuracy)", ev(setup + "\n" + sol, "float(accuracy)"), "accuracy is wrong."]], "out = ~trained; (chance * out).sum(axis=0) / out.sum(axis=0)", sol)
SK = NP + "from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor\n"
@code_t("oob")
def k_oobsk(rng):
    sd, B, L = rng.randint(1, 9999), rng.choice([25, 30, 35]), rng.choice([1, 3, 5]); setup = SK + f"rng = np.random.default_rng({sd})\nX = rng.uniform(0, 10, (120, 3))\ny = ((X[:, 0] > 4) & (X[:, 1] > 3) | (rng.random(120) < 0.15)).astype(int)"
    f = f"RandomForestClassifier({B}, min_samples_leaf={L}, oob_score=True, random_state=0).fit(X, y)"
    return task("k_oobsk", "Three numbers for one forest", f"Train a `RandomForestClassifier` with {B} trees, `min_samples_leaf={L}`, `oob_score=True` and `random_state=0`. Set `scores` to a list with the baseline accuracy (always the larger class), the training accuracy and the out-of-bag accuracy, rounded to 3.", setup, "scores = ",
                [["[float(round(v, 3)) for v in scores]", ev(setup, f"(lambda m: [float(round(v, 3)) for v in (max(y.mean(), 1 - y.mean()), m.score(X, y), m.oob_score_)])({f})"), "scores is wrong."]], "model.score(X, y) and model.oob_score_", f"m = {f}\nscores = [round(v, 3) for v in (max(y.mean(), 1 - y.mean()), m.score(X, y), m.oob_score_)]")
@code_t("oob")
def k_sisters(rng):
    g = [k for k in rng.sample(["A", "B", "C", "D", "E", "F"], 5) for _ in range(rng.randint(1, 4))]; rng.shuffle(g); n = len(g); rows = [rng.randrange(n) for _ in range(n)]
    if len(set(rows)) == n: rows[0] = rows[1]
    w = rng.choice(["patient", "machine", "turbine", "customer"]); setup = f"{w} = {g}   # the {w} of each row\nrows = {rows}   # row numbers in one bootstrap sample"
    sol = f"out = [i for i in range(len({w})) if i not in rows]\nseen = {{{w}[i] for i in rows}}\nknown = sum({w}[i] in seen for i in out)\nshare = round(known / len(out), 3)"
    return task("k_sisters", "Are the left-out rows really new?", f"Find the rows that are not in the sample. Set `known` to the number of these left-out rows whose {w} **does** appear in the sample with another row. Set `share` to `known` divided by the number of left-out rows, rounded to 3.", setup, "known = \nshare = ",
                [["int(known)", ev(setup + "\n" + sol, "known"), "known is wrong."], ["float(share)", ev(setup + "\n" + sol, "float(share)"), "share is wrong."]], f"seen = the set of {w}s in the sample", sol)
@code_t("oob")
def k_fixoob(rng):
    n, B = rng.randint(5, 7), rng.choice([3, 4]); A = [[rng.randint(1, 9) for _ in range(n)] for _ in range(B)]; S = [[rng.randrange(n) for _ in range(n)] for _ in range(B)]; setup = f"answers = {A}   # answers[b][i]: prediction of tree b for row i\nsamples = {S}   # samples[b]: the rows that trained tree b"
    good = "def oob(answers, samples, i):\n    values = []\n    for answer, rows in zip(answers, samples):\n        if i not in rows:\n            values.append(answer[i])\n    if not values:\n        return None\n    return round(sum(values) / len(values), 3)"
    bad = rng.choice([good.replace("if i not in rows", "if i in rows"), good.replace("len(values), 3", "len(answers), 3"), good.replace("    if not values:\n        return None\n", "    if not values:\n        return 0\n")])
    e = f"[oob(answers, samples, i) for i in range({n})] + [oob([[4, 8], [6, 2], [1, 1]], [[0, 0], [1, 1], [0, 1]], i) for i in (0, 1)] + [oob([[5, 7]], [[0, 1]], 0)]"
    return task("k_fixoob", "Repair the out-of-bag prediction", "`oob(answers, samples, i)` should return the mean answer for row i over the trees that were not trained on row i, rounded to 3, or `None` if there is no such tree. It has one mistake. Repair it.", setup, bad, [[e, ev(setup + "\n" + good, e), "Still wrong. Use only trees that did not see the row, divide by their number, and return None if there are none."]], "Which trees may answer? By which number do you divide?", good)
@code_t("settings")
def k_settle(rng):
    B = [10, 25, 50, 100, 200, 400]; e = rng.randint(78, 90) / 100; j = rng.randint(1, 4); s = [round(e - (.05 - .008 * i if i < j else rng.choice([0, .001, .002])), 3) for i in range(6)]; s[-1] = e; setup = f"scores = {dict(zip(B, s))}   # trees: out-of-bag accuracy"
    sol = "best = max(scores.values())\nenough = min(b for b in scores if all(scores[c] >= best - 0.0025 for c in scores if c >= b))\nwasted = max(scores) - enough"
    return task("k_settle", "When has the score settled?", "Set `enough` to the smallest number of trees from which on **all** scores (this one and those of larger forests) are at least the best score minus 0.0025. Set `wasted` to the largest number of trees in the table minus `enough`.", setup, "enough = \nwasted = ",
                [["int(enough)", ev(setup + "\n" + sol, "enough"), "enough is wrong."], ["int(wasted)", ev(setup + "\n" + sol, "wasted"), "wasted is wrong."]], "all(scores[c] >= best - 0.0025 for c in scores if c >= b)", sol)
@code_t("settings")
def k_cost(rng):
    a, m = rng.choice([(5, 50), (4, 40), (10, 50), (6, 60), (8, 32)]); n = rng.randint(9, 13); y = [int(rng.random() < .3) for _ in range(n)]; y[0] = 1; p = [min(.98, max(.01, round((.35 if v else .1) + rng.uniform(-.1, .35), 2))) for v in y]; setup = NP + f"y = np.array({y})\nchance = np.array({p})   # from a forest, without class weights"
    sol = f"limit = {a} / {m}\ndef cost(t):\n    check = chance >= t\n    return int(check.sum() * {a} + y[~check].sum() * {m})\ncosts = [cost(0.5), cost(limit), int(min(y.sum() * {m}, n_all * {a}))]".replace("n_all", "len(y)")
    return task("k_cost", "Let the costs set the limit", f"Each check costs {a} and prevents the damage. A bad case without a check costs {m}. Check a case if its chance is at least the limit. Set `limit` to the best limit for honest chances. Set `costs` to a list of three whole numbers: the total cost with the limit 0.5, the cost with your limit, and the cost of the cheaper simple rule (check nobody or check everybody).", setup, "limit = \ncosts = ",
                [["round(float(limit), 4)", round(a / m, 4), "limit is wrong: use a / m."], ["[int(v) for v in costs]", ev(setup + "\n" + sol, "costs"), "costs is wrong."]], "check = chance >= t; the damage comes from y[~check]", sol)
@code_t("settings")
def k_leaf(rng):
    sd = rng.randint(1, 9999); L = rng.choice([[1, 10], [1, 20], [2, 15], [3, 25]]); setup = SK + f"rng = np.random.default_rng({sd})\nX = rng.uniform(0, 10, (150, 4))\ny = 5 * X[:, 0] + 10 * (X[:, 1] > 5) + rng.normal(0, 6, 150)"
    f = "RandomForestRegressor(35, min_samples_leaf={}, max_features=2, oob_score=True, random_state=0).fit(X, y)"
    sol = f"scores, nodes = {{}}, {{}}\nfor leaf in {L}:\n    m = {f.format('leaf')}\n    scores[leaf] = m.oob_score_\n    nodes[leaf] = sum(t.tree_.node_count for t in m.estimators_)\nbest = max(scores, key=scores.get)\nsaved = nodes[{L[0]}] - nodes[{L[1]}]"
    return task("k_leaf", "Leaf size, quality and memory", f"Train two forests: `RandomForestRegressor(35, min_samples_leaf=leaf, max_features=2, oob_score=True, random_state=0)` for leaf in {L}. Set `best` to the leaf size with the highest `oob_score_`. Set `saved` to the number of nodes of the forest with leaf {L[0]} minus that with leaf {L[1]}. The nodes of one tree are `tree.tree_.node_count`, and the trees are in `estimators_`.", setup, "best = \nsaved = ",
                [["int(best)", ev(setup + "\n" + sol, "int(best)"), "best is wrong."], ["int(saved)", ev(setup + "\n" + sol, "int(saved)"), "saved is wrong."]], "sum(t.tree_.node_count for t in model.estimators_)", sol)
@code_t("settings")
def k_fixtrend(rng):
    sd, up = rng.randint(1, 9999), rng.choice([2, 3, 4]); setup = SK + f"rng = np.random.default_rng({sd})\nweek = np.arange(120)\nsale = rng.integers(0, 2, 120)\nX = np.column_stack([week, sale])\norders = 200 + {up} * week + 40 * sale + rng.normal(0, 8, 120)\nX_old, y_old, X_new, y_new = X[:90], orders[:90], X[90:], orders[90:]\ndef forest(): return RandomForestRegressor(20, min_samples_leaf=5, random_state=0)"
    good = "line = np.polyfit(X_old[:, 0], y_old, 1)\nrest = y_old - np.polyval(line, X_old[:, 0])\nmodel = forest().fit(X_old, rest)\nforecast = np.polyval(line, X_new[:, 0]) + model.predict(X_new)\nerror = round(float(np.abs(y_new - forecast).mean()), 2)"
    bad = rng.choice([good.replace("forest().fit(X_old, rest)", "forest().fit(X_old, y_old)"), good.replace("np.polyval(line, X_new[:, 0]) + model.predict(X_new)", "model.predict(X_new)"), good.replace("+ model.predict(X_new)", "- model.predict(X_new)")])
    return task("k_fixtrend", "Repair the forecast", "The orders grow every week. The program should let a line take the trend, train a forest on what the line leaves over, and add both forecasts. It has one mistake, so the error is far too large. Repair it and keep the names.", setup, bad, [["float(error)", ev(setup + "\n" + good, "error"), "error is still wrong. The forest learns the rest, and the forecast is line + forest."]], "What must the forest learn, and what must be added at the end?", good)
@code_t("read")
def k_perm(rng):
    n = rng.randint(8, 11); a, b, c = [[rng.randint(1, 20) for _ in range(n)] for _ in range(3)]; w = rng.choice([2, 3]); y = [w * u + v + rng.randint(-2, 2) for u, v in zip(a, b)]; O = [rng.sample(range(n), n) for _ in range(3)]; setup = NP + f"X = np.array({[list(r) for r in zip(a, b, c)]})\ny = np.array({y})\norders = {O}   # three shuffles of the row numbers\ndef model(X): return {w} * X[:, 0] + X[:, 1]"
    sol = "def miss(X): return np.abs(y - model(X)).mean()\nimportance = []\nfor j in range(3):\n    after = []\n    for order in orders:\n        mixed = X.copy()\n        mixed[:, j] = X[order, j]\n        after.append(miss(mixed))\n    importance.append(round(np.mean(after) - miss(X), 3))"
    return task("k_perm", "Permutation importance by hand", "The measure is the mean absolute error, so importance is the mean error **after** the shuffles minus the error before. For each of the three columns, replace the column by `X[order, j]` for each `order` in `orders`, predict with `model`, and average the errors. Set `importance` to the list of three values, rounded to 3.", setup, "importance = []",
                [["[float(v) + 0.0 for v in importance]", ev(setup + "\n" + sol, "[float(v) + 0.0 for v in importance]"), "importance is wrong."]], "mixed = X.copy(); mixed[:, j] = X[order, j]", sol)
@code_t("read")
def k_joint(rng):
    n = rng.randint(8, 12); a = rng.sample(range(5, 40), n); b = [v + rng.randint(-1, 1) for v in a]; c = [rng.randint(1, 20) for _ in range(n)]; y = [2 * v + w + rng.randint(-2, 2) for v, w in zip(a, c)]; o = rng.sample(range(n), n)
    if o == sorted(o): o = o[1:] + o[:1]
    setup = NP + f"X = np.array({[list(r) for r in zip(a, b, c)]})   # columns 0 and 1 are two sensors for the same thing\ny = np.array({y})\norder = {o}\ndef model(X): return X[:, 0] + X[:, 1] + X[:, 2]"
    sol = "def rise(columns):\n    mixed = X.copy()\n    mixed[:, columns] = X[order][:, columns]\n    before = np.abs(y - model(X)).mean()\n    return round(float(np.abs(y - model(mixed)).mean() - before), 3)"
    return task("k_joint", "Shuffle related columns together", "Write `rise(columns)`. It replaces all columns in the list `columns` by the same columns in the row order `order`, and returns the mean absolute error after this minus the error before, rounded to 3. `X` must not change.", setup, "def rise(columns):\n    pass",
                [["[rise([0]), rise([1]), rise([0, 1]), rise([2])]", ev(setup + "\n" + sol, "[rise([0]), rise([1]), rise([0, 1]), rise([2])]"), "rise is wrong."], ["X.tolist()", [list(r) for r in zip(a, b, c)], "X must not change: work on a copy."]], "mixed[:, columns] = X[order][:, columns]", sol)
@code_t("read")
def k_pdp(rng):
    n = rng.randint(6, 9); X = [[rng.randint(0, 30), rng.randint(1, 5), rng.randint(40, 200)] for _ in range(n)]; j = rng.choice([0, 1]); V = [0, 10, 20] if j == 0 else [1, 3, 5]; w = rng.choice(["temperature", "people"][j:j + 1]); q = rng.choice([.05, .08, .1]); setup = NP + f"X = np.array({X})   # temperature, people, area\ndef model(X): return 5 + {q} * X[:, 2] * (X[:, 0] < 15) + 2 * X[:, 1]"
    sol = f"curve = []\nfor v in {V}:\n    copy = X.copy()\n    copy[:, {j}] = v\n    curve.append(round(model(copy).mean(), 3))"
    return task("k_pdp", "A partial dependence curve", f"For each value in {V}, set column {j} ({w}) to this value in **all** rows of a copy of `X`, predict with `model`, and take the mean. Set `curve` to the list of the three means, rounded to 3.", setup, "curve = []",
                [["[float(round(v, 3)) for v in curve]", ev(setup + "\n" + sol, "[float(v) for v in curve]"), "curve is wrong."]], f"copy = X.copy(); copy[:, {j}] = value", sol)
@code_t("read")
def k_fixperm(rng):
    n = rng.randint(7, 10); a, b = [rng.randint(1, 20) for _ in range(n)], [rng.randint(1, 20) for _ in range(n)]; y = [int(u > 10) if rng.random() < .85 else int(v > 10) for u, v in zip(a, b)]; o = list(range(1, n)) + [0]; setup = NP + f"X = np.array({[list(r) for r in zip(a, b)]})\ny = np.array({y})\norder = {o}\ndef accuracy(X): return ((X[:, 0] + 0.6 * X[:, 1] > 16) == y).mean()"
    good = "def importance(X):\n    before = accuracy(X)\n    result = []\n    for j in range(X.shape[1]):\n        mixed = X.copy()\n        mixed[:, j] = X[order, j]\n        result.append(round(float(before - accuracy(mixed)), 3) + 0.0)\n    return result"
    bad = rng.choice([good.replace("        mixed = X.copy()\n", "").replace("    result = []\n", "    result = []\n    mixed = X.copy()\n"), good.replace("before - accuracy(mixed)", "before + accuracy(mixed)"), good.replace("mixed[:, j] = X[order, j]", "mixed = X[order]")])
    Z = [[3, 9], [15, 2], [18, 14], [6, 20], [12, 7], [1, 1], [19, 3]]; e = f"[importance(X), importance(np.array({(Z * 2)[:n]})), importance(np.column_stack([X[:, 1], X[:, 0]])), importance(np.column_stack([y * 20, X[:, 1]]))]"
    return task("k_fixperm", "Repair the importance program", "`importance(X)` should return a list with the fall in accuracy (before minus after) for each column, when **only this column** is put into the row order `order`. The model is inside `accuracy`. The program has one mistake. Repair it.", setup, bad, [[e, ev(setup + "\n" + good, e), "Still wrong. Start from a fresh copy for each column, change one column only, and take before minus after."]], "Is the copy new for each column? Which columns change?", good)

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
