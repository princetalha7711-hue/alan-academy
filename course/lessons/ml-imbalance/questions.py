# Machine Learning lesson 14 (imbalanced data): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

NP = "import numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
def f3(v): return f"{v:.3f}"
def f2(v): return f"{v:.2f}"
def g(v): return f"{v:g}"
def near(rng, right, cands, fmt=f3):
    """three wrong numbers, in random order, that differ from the right one and from each other after formatting"""
    cands = list(cands); rng.shuffle(cands); out = []; k = 1
    for c in cands:
        if fmt(c) != fmt(right) and fmt(c) not in out: out.append(fmt(c))
    while len(out) < 3:
        c = fmt(right * (1 + .19 * k) + .013 * k); k += 1
        if c != fmt(right) and c not in out: out.append(c)
    return out[:3]
def pick(rng, right, options): return [v for v in rng.sample(options, len(options)) if v != right][:3]
def labels(rng, n, k):
    y = [1] * k + [0] * (n - k); rng.shuffle(y); return y
def wil(h, n, z=1.96):
    p = h / n; m = p + z * z / (2 * n); w = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** .5; d = 1 + z * z / n
    return (m - w) / d, (m + w) / d
EVENTS = [("payments", "fraud", "honest"), ("pumps", "failures", "healthy pumps"), ("patients", "falls", "patients who do not fall"), ("parcels", "lost parcels", "delivered parcels"), ("meters", "faulty meters", "good meters"), ("cows", "sick cows", "healthy cows")]

# ---------------- multiple choice ----------------
@mcq_t("rare")
def m_prec(rng):
    s, r, f = rng.choice([.001, .002, .005, .01, .02, .05]), rng.choice([.6, .7, .8, .9]), rng.choice([.01, .02, .05, .1]); p = r * s / (r * s + f * (1 - s))
    return finish(rng, "m_prec", f"{s:.1%} of all cases are positive. An alarm has recall {r} and a false positive rate of {f}. What is its precision?", "", f3(p), near(rng, p, [r, 1 - f, s / (s + f) if abs(s / (s + f) - p) > .004 else s, r * s, r / (r + f), min(.99, p * 2.2)]), f"In 100,000 cases: {1e5 * s * r:,.0f} right alarms and {1e5 * (1 - s) * f:,.0f} false ones.")
@mcq_t("rare")
def m_false(rng):
    n, s, f = rng.choice([2000, 5000, 10000, 40000]), rng.choice([.01, .02, .05]), rng.choice([.01, .03, .04]); c, e, o = rng.choice(EVENTS); F = lambda v: f"{v:,.0f}"; r = n * (1 - s) * f
    return finish(rng, "m_false", f"There are {n:,} {c}, and {s:.0%} are positive ({e}). The false positive rate is {f:.0%}. How many false alarms do you expect?", "", F(r), near(rng, r, [n * s * f, n * s, n * s * (1 - f), n * f * s * 10 + 7, r * .5], F), f"Only the negatives can give false alarms: {n * (1 - s):,.0f} × {f}.")
@mcq_t("rare")
def m_shift(rng):
    c, e, o = rng.choice(EVENTS); up = rng.random() < .5; m, k = rng.choice([("precision", 1), ("share of alarms that are right", 1)] if rng.random() < .6 else [("recall", 0), ("false positive rate", 0), ("ROC AUC", 0), ("specificity", 0)])
    a, b = rng.choice([("0.5%", "2%"), ("1%", "4%"), ("2%", "6%")]); a, b = (a, b) if up else (b, a); r = "It stays about the same" if not k else "It rises" if up else "It falls"
    return finish(rng, "m_shift", f"The share of positives ({e} among {c}) goes from {a} to {b}. The cases inside each class look the same as before, and the threshold does not move. What happens to the **{m}**?", "", r, [v for v in ["It rises", "It falls", "It stays about the same", "It becomes exactly 0.5"] if v != r], "Recall, specificity and AUC look inside each class. Precision mixes both classes, so it follows the share.")
@mcq_t("rare")
def m_diag(rng):
    c, e, o = rng.choice(EVENTS); s = rng.choice([.8, 1.2, 1.5, 2.0]); good = rng.random() < .52; top = s * rng.uniform(9, 16) if good else s * rng.uniform(.8, 1.15); mx = rng.randint(24, 43) if good else round(s * 1.4 + .3, 1)
    r = "The order is good: choose a lower threshold" if good else "The columns do not separate the classes"
    return finish(rng, "m_diag", f"A model for rare {e} gives this result on new data. What is the best conclusion?", f"share of positives:          {s:.1f}%\nmean probability:            {s + .1:.1f}%\nhighest probability:         {mx}%\nalarms at threshold 0.5:     0\npositives in the top 1%:     {top:.1f}%", r,
                  pick(rng, r, ["The order is good: choose a lower threshold", "The columns do not separate the classes", "The probabilities are far too high", "Zero alarms means that there is no risk in any of these new cases"]), "Compare the top of the list with the share of positives. Many more positives there means that the order is useful.")
@mcq_t("rare")
def m_bal(rng):
    P, N = rng.choice([20, 40, 50]), rng.choice([400, 1000, 2000]); tp, fp = round(P * rng.choice([.3, .5, .6, .8])), round(N * rng.choice([.05, .1, .2])); r = (tp / P + 1 - fp / N) / 2
    return finish(rng, "m_bal", f"There are {P} positives and {N:,} negatives. A model finds {tp} positives and raises {fp} false alarms. What is its balanced accuracy?", "", f3(r), near(rng, r, [(tp + N - fp) / (P + N), tp / (tp + fp), tp / P, 1 - fp / N, (tp / P + fp / N) / 2]), f"({tp}/{P} + {N - fp}/{N}) / 2.")
@mcq_t("rare")
def m_most(rng):
    ks = sorted(rng.sample([12, 25, 50, 100, 200, 400, 800], 4)); sh = [rng.choice([.5, .25, .1, .01, .001, .0005]) for _ in range(3)] + [rng.choice([.01, .02, .05, .1])]; L = [f"{k} positives in {round(k / s):,} rows" for k, s in zip(ks, sh)]; w = rng.choice(EVENTS)[1]
    return finish(rng, "m_most", f"You want a model for rare {w}. All rows are labelled with the same care. Which data set will usually teach it most about the rare class?", "", L[3], L[:3], "The number of positives counts. Extra negatives do not hide them.")

@mcq_t("weights")
def m_const(rng):
    a, b, w = rng.randint(1, 5), rng.randint(8, 30), rng.choice([2, 3, 4, 5, 8, 10]); r = w * a / (w * a + b)
    return finish(rng, "m_const", f"A training set has {a} positive and {b} negative rows. Each positive gets weight {w}. Which constant probability has the lowest weighted log loss?", "", f3(r), near(rng, r, [a / (a + b), w * a / (a + b) if w * a < a + b else .5, 1 / (1 + w), w / (w + b), a / (a + w * b)]), f"{w} × {a} / ({w} × {a} + {b}).")
@mcq_t("weights")
def m_balw(rng):
    a = rng.choice([10, 20, 25, 40, 50]); n = a * rng.choice([10, 16, 20, 40, 50]); rare = rng.random() < .6; c = a if rare else n - a; r = n / (2 * c); F = lambda v: f"{v:.4g}"
    return finish(rng, "m_balw", f"The data has {n} rows and {a} positives. Which weight does `class_weight=\"balanced\"` give to the **{'positive' if rare else 'negative'}** class?", "", F(r), near(rng, r, [n / c, c / n, n / (2 * (n - c)), (n - a) / a, 2 * c / n], F), f"n / (2 × n_c) = {n} / (2 × {c}).")
@mcq_t("weights")
def m_undo(rng):
    w, q = rng.choice([4, 5, 9, 10, 19, 20, 50]), rng.choice([.3, .4, .5, .6, .7, .8, .9]); r = q / (q + w * (1 - q))
    return finish(rng, "m_undo", f"The positives had weight {w} in training and the negatives weight 1. The model gives a case {q}. What is the corrected probability?", "", f3(r), near(rng, r, [q / w, w * q / (w * q + 1 - q), q, 1 / (1 + w), 1 - q]), f"The odds {q / (1 - q):.3g} are divided by {w}, then turned back into a probability.")
@mcq_t("weights")
def m_same(rng):
    w = rng.choice([3, 4, 7, 9, 12, 15, 19, 24, 30, 49, 99]); r = 1 / (1 + w); c = rng.choice(EVENTS)[1]
    return finish(rng, "m_same", f"A well-fitting logistic regression for {c} gives the positives weight {w} and uses the threshold 0.5. Which threshold on the model **without** weights gives nearly the same alarms?", "", f3(r), near(rng, r, [.5, .5 / w, w / (1 + w), 2 / (1 + w), 1 / (2 + w) if w < 9 else .1]), f"Odds of 1 with the weight are odds of 1 / {w} without it: 1 / (1 + {w}).")
@mcq_t("weights")
def m_sum(rng):
    n = rng.choice([1000, 2000, 5000]); k = round(n * rng.choice([.01, .02, .03])); e = round(n * rng.uniform(.27, .42)); c, ev_, o = rng.choice(EVENTS); T = rng.choice(["beds", "visits", "spare parts", "staff hours"])
    bad = rng.random() < .55; e = e if bad else round(k * rng.uniform(.93, 1.08)); S = 'class_weight="balanced"' if bad else ""; O = ["The weighted scores are too high to add up as chances", "Nothing is wrong: the sum fits the known share"]
    return finish(rng, "m_sum", f"The program below is used to plan {T}. What is true?", f"m = LogisticRegression({S}).fit(X, y)\np = m.predict_proba(X_new)[:, 1]      # {n} new {c}\nprint(\"expected cases:\", p.sum())     # expected cases: {e}\n# last month: {k} cases among {n} {c}", O[0] if bad else O[1],
                  [O[1] if bad else O[0], "The sum must first be divided by the threshold of 0.5, because only alarms count", "A logistic regression cannot give probabilities"], "Balanced weights multiply the odds, so their scores cannot be added. The probabilities of a plain model can, if it fits well.")
@mcq_t("weights")
def m_effect(rng):
    m, r = rng.choice([("mean predicted probability", 1), ("number of alarms at 0.5", 1), ("recall at the threshold 0.5", 1), ("AUC on new data", 0), ("precision among the 100 highest scores", 0), ("order of the cases", 0)]); w = rng.choice([5, 10, 20, 40]); c = rng.choice(EVENTS)[1]
    a = "It rises" if r else "It stays nearly the same"
    return finish(rng, "m_effect", f"A logistic regression for {c} fits the data well. You give the rare class weight {w} instead of 1. What happens to the **{m}**?", "", a, [v for v in ["It rises", "It stays nearly the same", "It falls", "It becomes random, whatever the data"] if v != a], "The weight mainly raises the intercept. All scores go up, and the order hardly moves.")

@mcq_t("sample")
def m_smote(rng):
    a, b = [rng.randint(0, 20), rng.randint(0, 20)], [rng.randint(0, 20), rng.randint(0, 20)]; b[0] += 4 * (abs(a[0] - b[0]) < 3); b[1] += 5 * (abs(a[1] - b[1]) < 3); u = rng.choice([.2, .25, .4, .75, .8]); F = lambda x, y: f"({x:g}, {y:g})"
    P = lambda t: F(round(a[0] + t * (b[0] - a[0]), 2), round(a[1] + t * (b[1] - a[1]), 2)); r = P(u); o = []
    for v in [P(1 - u), P(.5), F(round(u * (b[0] - a[0]), 2), round(u * (b[1] - a[1]), 2)), P(1 + u), F(round(a[0] + u * b[0], 2), round(a[1] + u * b[1], 2))]:
        if v != r and v not in o: o.append(v)
    return finish(rng, "m_smote", f"SMOTE starts at the rare row {F(*a)} and chooses the neighbour {F(*b)}. The random step is {u}. What is the new row?", "", r, rng.sample(o, 3), f"Start + {u} × (neighbour − start), for each column.")
@mcq_t("sample")
def m_order(rng):
    f = rng.choice(["copy_rare_rows", "smote", "undersample"]); t = rng.choice([.2, .25, .3]); m = rng.choice(["LogisticRegression()", "DecisionTreeClassifier(max_depth=4)", "KNeighborsClassifier(5)"]); k = rng.randrange(3)
    O = ["The rows are resampled before the split", "The test data is resampled", "Nothing: only the training rows are resampled", "The test data is used for fitting"]
    code = [f"X2, y2 = {f}(X, y)\nA, B, a, b = train_test_split(X2, y2, test_size={t})\nm = {m}.fit(A, a)\nprint(average_precision_score(b, m.predict_proba(B)[:, 1]))",
            f"A, B, a, b = train_test_split(X, y, test_size={t}, stratify=y)\nA, a = {f}(A, a)\nB, b = {f}(B, b)\nm = {m}.fit(A, a)\nprint(average_precision_score(b, m.predict_proba(B)[:, 1]))",
            f"A, B, a, b = train_test_split(X, y, test_size={t}, stratify=y)\nA, a = {f}(A, a)\nm = {m}.fit(A, a)\nprint(average_precision_score(b, m.predict_proba(B)[:, 1]))"][k]
    return finish(rng, "m_order", "What is the main problem in this test of a model for rare events?", code, O[k], [v for i, v in enumerate(O) if i != k], "Split first. Resample only what the model is trained on, and score on untouched rows.")
@mcq_t("sample")
def m_rows(rng):
    k, n = rng.choice([40, 80, 120, 150]), rng.choice([6000, 9000, 20000]); q = rng.choice([1, 3, 5, 10]); over = rng.random() < .5; F = lambda v: f"{v:,}"
    r = n - k if over else k * (q + 1); c = [n, n + k, (n - k) // 2, n - 2 * k] if over else [k * q, n - k * q, n // (q + 1), 2 * k * (q + 1)]
    s = f"You repeat rare rows until both classes have the same size. How many **new** rows do you add?" if over else f"You undersample and keep all rare rows and {q} common row{'s' * (q > 1)} for each of them. How many rows remain?"
    return finish(rng, "m_rows", f"A table has {k} rare rows and {n:,} common rows. {s}", "", F(r), near(rng, r, c, F), f"{n:,} − {k}." if over else f"{k} + {q} × {k}.")
@mcq_t("sample")
def m_cols(rng):
    good = rng.choice(["temperature and pressure", "weight and blood pressure", "voltage and current", "distance and speed", "rainfall and soil moisture", "income and age in years", "noise level and vibration", "heart rate and temperature", "fuel use and engine load", "tree height and trunk width"])
    bad = rng.sample(["payment type and country", "customer number and shop number", "colour and brand", "blood group and hospital ward", "day of the week and city", "number of children and marital status", "product code and warehouse", "job title and postcode"], 3)
    return finish(rng, "m_cols", "You want to try plain SMOTE. For which two columns do its new values make sense, after scaling?", "", good, bad, "SMOTE takes a point between two rows. This needs measured numbers, not codes, names or categories.")
@mcq_t("sample")
def m_table(rng):
    b = rng.randrange(30, 60) * 1000; w = rng.random() < .55; A = ["class weights", "undersampling", "oversampling", "SMOTE"]; m = rng.sample(A, 2); rows = [("plain", round(b * rng.uniform(1.4, 1.6), -2), b)]
    rows += [(v, round(b * rng.uniform(1.25, 1.38), -2), round(b * (rng.uniform(.995, 1.02) if w or i else .7), -2)) for i, v in enumerate(m)]; t = "method           cost at 0.5   cost at own threshold\n" + "\n".join(f"{x:15} {y:12,.0f} {z:20,.0f}" for x, y, z in rows)
    r = "Plain training is as good once it has its own threshold" if w else f"Here {m[0]} improved the model, not only the threshold"
    return finish(rng, "m_table", "The thresholds were chosen on validation data. The table shows costs on a large test set, where repeated tests differ by about 3%. What follows?", t, r, ["Plain training is as good once it has its own threshold" if not w else f"Here {m[0]} improved the model, not only the threshold", "Plain training failed: its cost at 0.5 is highest", "The threshold does not matter for the cost, because every method keeps its place in the table"], "Compare the last column. At 0.5 the methods differ mainly because their scores have different levels.")
@mcq_t("sample")
def m_copies(rng):
    c = rng.randint(2, 24); e = rng.choice(EVENTS)[1]
    return finish(rng, "m_copies", f"You add {c} exact copies of every rare row ({e}) to the training data and fit a model without a penalty. Which class weight for the rare class gives the same fit on the original table?", "", str(c + 1), near(rng, c + 1, [c, 2 * c, round(1 / c, 3), c - 1, c + 2], g), f"Each rare row is now in the table {c + 1} times: the original and {c} copies.")

@mcq_t("decide")
def m_cost(rng):
    a, m = rng.choice([(2, 40), (5, 60), (10, 90), (12, 100), (20, 160), (25, 400), (30, 270), (50, 450)]); every = rng.random() < .5; r = a / m if every else a / (a + m)
    s, b = rng.choice([("inspection", "missed fault"), ("phone call", "missed appointment"), ("site visit", "missed leak")]) if every else rng.choice([("wrongly blocked payment", "missed fraud"), ("wrongly rejected part", "missed fault"), ("needless evacuation of a tunnel", "missed fire signal")])
    q = f"Every {s} costs {a} euros, whether it finds something or not. A {b} costs {m} euros. An {s} always prevents it." if every else f"A {s} costs {a} euros, and a correct alarm costs nothing. A {b} costs {m} euros."; q = q.replace("An phone", "A phone").replace("An site", "A site")
    return finish(rng, "m_cost", q + " From which probability should you act?", "", f3(r), near(rng, r, [a / (a + m), a / m, 1 - r, .5, m / a / 100, 2 * a / m]), f"{a} / {m}: every action costs." if every else f"{a} / ({a} + {m}): only false alarms cost.")
@mcq_t("decide")
def m_worth(rng):
    c = rng.choice([8, 10, 12, 15, 20]); L = [(rng.choice([.01, .02, .04]), 0), (rng.choice([.7, .8, .9]), 0), (rng.choice([.3, .4, .5]), 0), (rng.choice([.1, .15]), 0)]; k = rng.randrange(4)
    o = [(p, max(3, round(c / p * (rng.uniform(1.25, 1.8) if i == k else rng.uniform(.45, .85))))) for i, (p, _) in enumerate(L)]; S = [f"probability {p:g}, amount {v}" for p, v in o]
    return finish(rng, "m_worth", f"A check costs {c} euros and saves the amount if the payment is fraud. Which payment is worth a check?", "", S[k], [v for i, v in enumerate(S) if i != k], f"{o[k][0]:g} × {o[k][1]} = {o[k][0] * o[k][1]:.1f}, more than {c}. The other expected losses are smaller than {c}.")
@mcq_t("decide")
def m_lift(rng):
    k, s, p = rng.choice([20, 40, 50, 100, 200]), rng.choice([.01, .02, .04, .05]), rng.choice([.15, .25, .3, .4, .55]); h = round(k * p); r = h / k / s; F = lambda v: f"{v:.3g}"
    return finish(rng, "m_lift", f"{s:.0%} of all cases are positive. Among the {k} highest scores, {h} are positive. What is the lift at {k}?", "", F(r), near(rng, r, [h / k, h / k * 100, r / 2, h * s, h / s / 100, k * s], F), f"Precision {h / k:g} divided by the share {s}.")
@mcq_t("decide")
def m_wait(rng):
    c = rng.randint(8, 20); a = [max(0, c + rng.randint(-7, 9)) for _ in range(6)]; a[rng.choice([0, 1])] = max(0, c - 6); a[4] = c + rng.randint(3, 8); setup = f"waiting = 0\nfor new in {a}:       # alarms on six days\n    waiting = max(0, waiting + new - {c})\n"; r = ev(setup, "waiting"); F = lambda v: str(int(v))
    return finish(rng, "m_wait", f"A team handles {c} alarms a day. How many cases are waiting at the end?", setup + "print(waiting)", F(r), near(rng, r, [sum(a) - 6 * c if sum(a) > 6 * c else r + 3, max(0, a[-1] - c), sum(max(0, v - c) for v in a), r + 2, abs(r - 4)], F), "Spare time on a quiet day is lost. Only waiting cases carry over.")
@mcq_t("decide")
def m_load(rng):
    c = rng.randint(20, 40); t = [.02, .05, .1, .2]; k = rng.randrange(4); mx = [0] * 4
    for i in range(4): mx[i] = c - rng.randint(0, 4) - 7 * (i - k) if i >= k else c + 4 + 9 * (k - i) + rng.randint(0, 5)
    mx = [max(2, v) for v in mx]
    for i in range(3, 0, -1):
        if mx[i - 1] <= mx[i]: mx[i - 1] = mx[i] + 1
    mean = [max(1, round(v * .62)) for v in mx]; k = min(i for i in range(4) if mx[i] <= c) if min(mx) <= c else 3
    return finish(rng, "m_load", f"The team can check {c} cases a day. **No day** may bring more alarms than that. You want to find as many cases as possible. Which threshold fits?", "threshold   mean alarms a day   busiest day\n" + "\n".join(f"{a:<11} {b:<19} {d}" for a, b, d in zip(t, mean, mx)), g(t[k]), [g(v) for i, v in enumerate(t) if i != k], "A lower threshold finds more cases. Take the lowest one whose busiest day still fits.")
@mcq_t("decide")
def m_best(rng):
    a = rng.choice([20, 25, 30, 40]); m = a * rng.choice([8, 10, 12, 15]); K = [50, 100, 200, 400]
    while True:
        r = [rng.uniform(.4, .6)] + [0] * 3; r[1:] = [r[0] * x for x in (rng.uniform(.3, .8), rng.uniform(.1, .5), rng.uniform(.03, .25))]; f = [round(r[0] * 50)]; f += [f[0] + round(r[1] * 50)]; f += [f[1] + round(r[2] * 100)]; f += [f[2] + round(r[3] * 200)]
        net = [m * h - a * k for h, k in zip(f, K)]
        if sorted(net)[-1] - sorted(net)[-2] > a * 5: break
    i = net.index(max(net))
    return finish(rng, "m_best", f"Each check costs {a} euros, and each case that is found saves {m} euros. Which list length gives the most money?", "checks   cases found\n" + "\n".join(f"{k:<8} {h}" for k, h in zip(K, f)), str(K[i]), [str(k) for j, k in enumerate(K) if j != i], f"Cases × {m} − checks × {a} gives {', '.join(f'{v:,}' for v in net)}. Extra checks must find enough further cases.")

@mcq_t("honest")
def m_n(rng):
    tp, fn, fp = rng.randint(12, 40), rng.randint(5, 30), rng.randint(41, 200); tn = rng.choice([5000, 8000, 20000]); m, r = rng.choice([("recall", tp + fn), ("precision", tp + fp), ("specificity", fp + tn)]); F = lambda v: f"{v:,}"; n = tp + fn + fp + tn
    return finish(rng, "m_n", f"A test gives {tp} true positives, {fn} false negatives, {fp} false positives and {tn:,} true negatives. Which number of cases n belongs in the interval for the **{m}**?", "", F(r), near(rng, r, [n, tp + fn, tp + fp, fp + tn, tp], F), "Recall is a share of the real positives, precision of the alarms, and specificity of the real negatives.")
@mcq_t("honest")
def m_move(rng):
    s1, s2, p = rng.choice([.2, .25, .5]), rng.choice([.01, .02, .05]), rng.choice([.3, .4, .6, .75, .8, .9]); o = p / (1 - p) * (s2 / (1 - s2)) / (s1 / (1 - s1)); r = o / (1 + o)
    return finish(rng, "m_move", f"A model learned from a sample with {s1:.0%} positives. In real use, {s2:.0%} are positive, and the cases inside each class look the same. The model says {p}. What is the corrected probability?", "", f3(r), near(rng, r, [p, p * s2, s2, min(.99, o * 3), p * s1, (p + s2) / 2]), f"Odds {p / (1 - p):.3g} × ({s2} / {1 - s2:g}) / ({s1} / {1 - s1:g}) = {o:.3g}. Then odds / (1 + odds).")
@mcq_t("honest")
def m_folds(rng):
    u, e = rng.choice([("patient", "scans"), ("farm", "samples"), ("machine", "photos"), ("shop", "receipts"), ("bus", "trips")]); s = rng.choice(["1%", "2%", "3%"]); k = rng.randrange(3)
    q = [f"There are 5,000 independent {e}, one from each {u}, in random order.", f"There are 40 {e} from each {u}, and the model will be used for new {u}s.", f"The {e} come from three years, one from each {u}, and the model will be used next year."][k]
    O = ["StratifiedKFold with shuffling", "StratifiedGroupKFold", "Training on early data, testing on later data", "KFold without shuffling"]
    return finish(rng, "m_folds", f"{s} of the rows are positive. {q} Which test fits best?", "", O[k], [v for i, v in enumerate(O) if i != k and not (k == 0 and i == 1)] + (["LeaveOneOut, with one row in each fold"] if k == 0 else []), "Copy the real use: keep groups whole for new groups, keep the order of time, and spread rare positives evenly.")
@mcq_t("honest")
def m_wide(rng):
    n = rng.choice([10, 20, 25, 40, 50]); h = round(n * rng.choice([.6, .7, .8, .9])); F = lambda v: f"{v[0]:.2f} to {v[1]:.2f}"; r = F(wil(h, n)); p = h / n; o = []
    for v in [wil(h * 100, n * 100), (max(0, p - .5), min(1, p - .1)), (p, 1.0), wil(h * 10, n * 10), (0.0, p)]:
        if F(v) != r and F(v) not in o: o.append(F(v))
    return finish(rng, "m_wide", f"A test set has {rng.choice([20000, 50000, 80000]):,} rows and {n} positives. The model finds {h} of them. Which 95% interval for the recall is right?", "", r, rng.sample(o, 3), f"Only the {n} positives count. The interval lies around {p:.2f} and is wide.")
@mcq_t("honest")
def m_method(rng):
    w = rng.choice(["payments", "network traffic", "engine sounds", "insurance claims", "water pressure data"]); k = rng.randrange(2); n = rng.choice([400, 700, 1500])
    q = [rng.choice([f"There are {n} labelled bad cases, and the same kinds come back every month", f"Experts have labelled {n} bad cases, and new ones look like the old ones"]), rng.choice(["There are 4 labelled bad cases, and each new one looks different", "There are no labelled bad cases, and nobody knows what the next one looks like", "There are 6 labelled bad cases, and the kinds change every few weeks"])][k]
    O = ["A classifier trained on the labels", "Anomaly scores that people then check", "SMOTE until classes are equal", "The plain rule that nothing is bad, because bad cases are so rare"]
    return finish(rng, "m_method", f"You look for bad cases in {w}. {q}. What should you try first?", "", O[k], [v for i, v in enumerate(O) if i != k], "A classifier needs enough labelled cases that resemble the future. Otherwise look for unusual cases.")
@mcq_t("honest")
def m_flaw(rng):
    k = rng.randrange(3); P = rng.choice([6, 8, 9]) if k == 0 else rng.choice([300, 420, 600]); c = rng.choice(["patients", "farms", "drivers"]); real = rng.choice([1, 2, 3]); n = P * 2 if k == 1 else round(P * 100 / real); h = P - 1 if k == 0 else round(P * .85); both = rng.randint(80, 95) if k == 2 else 0
    O = ["The recall rests on too few positives", "The test share differs from real use", f"The same {c} are in training and test", "The recall is below the base rate"]
    return finish(rng, "m_flaw", f"The report says that the model is ready for **new** {c}. What is the main problem?", f"test rows:                    {n:,}\npositives in the test:        {P}\nshare in real use:            {real}%\nfound:                        {h} of {P}\nprecision:                    {rng.randint(88, 94) if k == 1 else rng.randint(20, 40)}%\n{c + ' also in training:':29} {both}%", O[k], [v for i, v in enumerate(O) if i != k], "Check three things: the number of positives, the share of positives in the test, and groups on both sides of the split.")

# ---------------- coding ----------------
@code_t("rare")
def k_prec(rng):
    c = [(rng.choice([.5, .6, .8, .9]), rng.choice([.01, .02, .05]), rng.choice([.001, .01, .05, .2])) for _ in range(3)]
    F = "(lambda r, f, s: round(r * s / (r * s + f * (1 - s)), 4) if r * s + f * (1 - s) else 0.0)"
    return task("k_prec", "Precision from the share", "Write `precision(r, f, s)`: the precision of an alarm with recall `r` and false positive rate `f`, when a share `s` of all cases is positive. Round to 4. If there are no alarms at all, return 0.0.", "", "def precision(r, f, s):\n    pass",
                [[f"[float(precision(*c)) for c in {c}]", ev("", f"[{F}(*c) for c in {c}]"), "precision is wrong."], ["float(precision(0, 0, 0.1))", 0.0, "With no alarms the result is 0.0."]], "right alarms: r * s; false alarms: f * (1 - s)", "def precision(r, f, s):\n    right, false = r * s, f * (1 - s)\n    return round(right / (right + false), 4) if right + false else 0.0")
@code_t("rare")
def k_bal(rng):
    n, k = rng.randint(14, 20), rng.randint(3, 5); y = labels(rng, n, k); a = [int(rng.random() < (.65 if v else .25)) for v in y]; c, e, o = rng.choice(EVENTS); setup = NP + f"y = np.array({y})       # 1 = {e}\nalarm = np.array({a})"
    s = "recall = alarm[y == 1].mean()\nspecificity = 1 - alarm[y == 0].mean()\nbalanced = round((recall + specificity) / 2, 4)\ngain = round((alarm == y).mean() - (y == 0).mean(), 4)"
    return task("k_bal", "Two honest comparisons", "Set `balanced` to the balanced accuracy of the alarms. Set `gain` to their accuracy minus the accuracy of a model that never raises an alarm (it can be negative). Round both to 4.", setup, "balanced = \ngain = ", [["float(balanced)", ev(setup + "\n" + s, "float(balanced)"), "balanced is wrong."], ["float(gain)", ev(setup + "\n" + s, "float(gain)"), "gain is wrong."]], "alarm[y == 1].mean() is the recall", s)
@code_t("rare")
def k_groups(rng):
    names = rng.sample(["North", "South", "East", "West", "Centre", "Port"], 4); L = rng.choice([2, 3]); rows = []
    for j, v in enumerate(names): m = rng.randint(5, 9); rows += [(v, w) for w in labels(rng, m, [L, L - 1, rng.randint(0, 4), L + 1][j])]
    rng.shuffle(rows); setup = f"import pandas as pd\ndf = pd.DataFrame({rows}, columns=['region', 'fault'])"; s = f"t = df.groupby('region')['fault'].agg(['sum', 'mean'])\nenough = t[t['sum'] >= {L}]\nrates = enough['mean'].round(3).to_dict()\ntoo_few = sorted(t[t['sum'] < {L}].index)"
    return task("k_groups", "Count the positives first", f"`fault` is 1 for a fault. Set `rates` to a dictionary from region to its share of faults, rounded to 3, but only for regions with **at least {L}** faults. Set `too_few` to the sorted list of the other regions.", setup, "rates = \ntoo_few = ",
                [["{k: float(v) for k, v in rates.items()}", ev(setup + "\n" + s, "{k: float(v) for k, v in rates.items()}"), "rates is wrong."], ["list(too_few)", ev(setup + "\n" + s, "list(too_few)"), "too_few is wrong."]], "df.groupby('region')['fault'].agg(['sum', 'mean'])", s)
@code_t("rare")
def k_fixrate(rng):
    P, N = rng.choice([20, 40, 50]), rng.choice([980, 1960, 4950]); tp = round(P * rng.choice([.5, .6, .8])); fp = round(N * rng.choice([.02, .04, .1])); setup = f"tp, fn, fp, tn = {tp}, {P - tp}, {fp}, {N - fp}"
    bad = "recall = tp / (tp + fp)\nfalse_rate = fp / (tp + fp)\nprecision = tp / (tp + fn)\n"; s = "recall = tp / (tp + fn)\nfalse_rate = fp / (fp + tn)\nprecision = tp / (tp + fp)"
    return task("k_fixrate", "Repair the report", "This program mixes up what each measure is divided by. Repair it, so that `recall`, `false_rate` (the false positive rate) and `precision` are right. Do not round.", setup, bad, [[f"round(float({v}), 6)", ev(setup + "\n" + s, f"round(float({v}), 6)"), f"{v} is wrong."] for v in ("recall", "false_rate", "precision")], "Recall: all real positives. False positive rate: all real negatives. Precision: all alarms.", s)

@code_t("weights")
def k_weights(rng):
    k = rng.choice([2, 3]); names = rng.sample(["ok", "late", "lost", "damaged"], k); L = [v for j, v in enumerate(names) for _ in range([rng.randint(9, 14), rng.randint(2, 4), rng.randint(1, 3)][j])]; rng.shuffle(L); setup = NP + f"labels = np.array({L})"; s = "names, counts = np.unique(labels, return_counts=True)\nweights = {str(n): round(float(len(labels) / (len(names) * c)), 4) for n, c in zip(names, counts)}"
    return task("k_weights", "Balanced weights by hand", "Set `weights` to a dictionary from each class to its balanced weight n / (k × n_c), rounded to 4. The number of classes k is not always 2.", setup, "weights = ", [["{str(k): float(v) for k, v in weights.items()}", ev(setup + "\n" + s, "weights"), "weights is wrong."]], "names, counts = np.unique(labels, return_counts=True)", s)
@code_t("weights")
def k_loss(rng):
    n = rng.randint(8, 12); y = labels(rng, n, rng.randint(2, 3)); p = [round(min(.95, max(.05, rng.uniform(.05, .5) + .35 * v)), 2) for v in y]; w = rng.choice([3, 5, 8, 10]); setup = NP + f"y = np.array({y})\np = np.array({p})   # predicted probabilities"; s = f"w = np.where(y == 1, {w}, 1)\nerror = -(y * np.log(p) + (1 - y) * np.log(1 - p))\nplain = round(error.mean(), 4)\nweighted = round((w * error).sum() / w.sum(), 4)"
    return task("k_loss", "Weighted log loss", f"Set `plain` to the log loss of the predictions, and `weighted` to the log loss when each positive row has weight {w} and each negative row weight 1 (divide by the sum of the weights). Round both to 4.", setup, "plain = \nweighted = ", [["float(plain)", ev(setup + "\n" + s, "float(plain)"), "plain is wrong."], ["float(weighted)", ev(setup + "\n" + s, "float(weighted)"), "weighted is wrong."]], "w = np.where(y == 1, weight, 1)", s)
@code_t("weights")
def k_undo(rng):
    q = [round(rng.uniform(.03, .97), 2) for _ in range(rng.randint(7, 10))]; a, b = rng.choice([(10, 1), (20, 1), (15, .5), (25, .5), (8, 2)]); t = rng.choice([.05, .1, .2]); setup = NP + f"q = np.array({q})   # scores of the weighted model\nw_pos, w_neg = {a}, {b}"; s = f"w = w_pos / w_neg\np = q / (q + w * (1 - q))\nfixed = [round(float(v), 4) for v in p]\nalarms = int((p >= {t}).sum())"
    return task("k_undo", "Undo the weights", f"Set `fixed` to the list of corrected probabilities, rounded to 4. Set `alarms` to the number of cases whose **unrounded** corrected probability is at least {t}.", setup, "fixed = \nalarms = ", [["[float(v) for v in fixed]", ev(setup + "\n" + s, "fixed"), "fixed is wrong: use the ratio of the two weights."], ["int(alarms)", ev(setup + "\n" + s, "alarms"), "alarms is wrong."]], "w = w_pos / w_neg", s)
@code_t("weights")
def k_fixweight(rng):
    a, n = rng.randint(2, 4), rng.randint(10, 14); y = labels(rng, n, a); x = [rng.randint(20, 60) + 25 * v for v in y]; setup = NP + f"y = np.array({y})\ndays = np.array({x})"
    bad = "n1, n0 = (y == 1).sum(), (y == 0).sum()\nweight = np.where(y == 1, n1 / len(y), n0 / len(y))\ntotal_pos = round(weight[y == 1].sum(), 4)\ntotal_neg = round(weight[y == 0].sum(), 4)\nmean_days = round((weight * days).mean(), 4)"
    s = "n1, n0 = (y == 1).sum(), (y == 0).sum()\nweight = np.where(y == 1, len(y) / (2 * n1), len(y) / (2 * n0))\ntotal_pos = round(weight[y == 1].sum(), 4)\ntotal_neg = round(weight[y == 0].sum(), 4)\nmean_days = round((weight * days).sum() / weight.sum(), 4)"
    return task("k_fixweight", "Repair the balanced weights", "This program should give each class its balanced weight n / (2 × n_c) and then calculate the weighted mean of `days`: the sum of weight × days, divided by the sum of the weights. The formula of the weights is wrong. Repair it, and make the last line right for **any** weights.", setup, bad,
                [["[float(total_pos), float(total_neg)]", ev(setup + "\n" + s, "[float(total_pos), float(total_neg)]"), "Both classes must have the same total weight, n / 2."], ["float(mean_days)", ev(setup + "\n" + s, "float(mean_days)"), "mean_days is wrong."]], "The rare class needs the larger weight", s)

@code_t("sample")
def k_under(rng):
    n, k = rng.randint(16, 24), rng.randint(2, 4); y = labels(rng, n, k); m = rng.choice([2, 3, 4]); setup = NP + f"y = np.array({y})"; s = f"pos = np.flatnonzero(y == 1)\nneg = np.flatnonzero(y == 0)[::{m}]\nrows = sorted(np.r_[pos, neg].tolist())\nkept = round(len(neg) / (y == 0).sum(), 4)"
    return task("k_under", "Undersample without chance", f"Keep all positive rows, and of the negative rows only the first, then every {m}th after it (in the order of the table). Set `rows` to the sorted list of the row numbers that you keep, and `kept` to the share of negative rows that you kept, rounded to 4.", setup, "rows = \nkept = ", [["[int(v) for v in rows]", ev(setup + "\n" + s, "[int(v) for v in rows]"), "rows is wrong."], ["float(kept)", ev(setup + "\n" + s, "float(kept)"), "kept is wrong."]], "np.flatnonzero(y == 0)[::step]", s)
@code_t("sample")
def k_smote(rng):
    n = rng.randint(5, 7); P = []
    while len(P) < n:
        q = [rng.randint(0, 30), rng.randint(0, 30)]
        if q not in P: P.append(q)
    for i in rng.sample(range(n), n):
        d = [sum((a - b) ** 2 for a, b in zip(P[i], r)) for r in P]
        if sorted(d)[1] != sorted(d)[2]: break
    u = rng.choice([.1, .2, .3, .6, .7]); setup = NP + f"P = np.array({P})   # the rare rows, already scaled\ni, u = {i}, {u}"; s = "d = ((P - P[i]) ** 2).sum(axis=1).astype(float)\nd[i] = np.inf\nj = int(d.argmin())\nnew = [round(float(v), 4) for v in P[i] + u * (P[j] - P[i])]"
    return task("k_smote", "One synthetic row", "Find the nearest **other** rare row to row `i` and set `j` to its number. Set `new` to the SMOTE row between them with the step `u`, as a list rounded to 4.", setup, "j = \nnew = ", [["int(j)", ev(setup + "\n" + s, "j"), "j is wrong: a row is not its own neighbour."], ["[float(v) for v in new]", ev(setup + "\n" + s, "new"), "new is wrong."]], "d = ((P - P[i]) ** 2).sum(axis=1), then set d[i] to infinity", s)
@code_t("sample")
def k_inside(rng):
    n = rng.randint(12, 18); y = labels(rng, n, rng.randint(4, 6)); k = 3; y[0], y[1], y[2] = 1, 1, 0; f = rng.randrange(k); c = rng.choice([1, 2, 3]); setup = NP + f"y = np.array({y})\nfold = np.arange({n}) % {k}"; s = f"def training_rows(y, fold, test, copies):\n    rows = np.flatnonzero(fold != test)\n    rare = rows[y[rows] == 1]\n    return sorted(rows.tolist() + rare.tolist() * copies)"
    return task("k_inside", "Copies inside the folds", "Write `training_rows(y, fold, test, copies)`: the sorted list of row numbers used for training when fold `test` is hidden. It holds every row of the other folds once, and each **positive** row among them `copies` more times.", setup, "def training_rows(y, fold, test, copies):\n    pass",
                [[f"[int(v) for v in training_rows(y, fold, {f}, {c})]", ev(setup + "\n" + s, f"training_rows(y, fold, {f}, {c})"), "The list is wrong: no row of the hidden fold may be in it."], [f"[int(v) for v in training_rows(y, fold, {(f + 1) % k}, 0)]", ev(setup + "\n" + s, f"training_rows(y, fold, {(f + 1) % k}, 0)"), "With 0 copies, every training row appears once."]], "rows = np.flatnonzero(fold != test)", s)
@code_t("sample")
def k_fixleak(rng):
    n = rng.randint(14, 20); cut = n - rng.randint(4, 6); y = labels(rng, n, 5); y[1], y[cut + 1], y[0], y[cut] = 1, 1, 0, 0; c = rng.choice([2, 3, 4]); setup = NP + f"y = np.array({y})\nrows = np.arange({n})\nis_test = rows >= {cut}      # the last rows are the test data"
    bad = f"rare = rows[y == 1]\nall_rows = np.r_[rows, np.repeat(rare, {c})]          # copies of rare rows\ntest_part = np.r_[is_test, np.zeros(len(rare) * {c}, bool)]\ntrain = all_rows[~test_part]\ntest = all_rows[test_part]\nleaked = len(np.intersect1d(train, test))"
    s = f"train = rows[~is_test]\nrare = train[y[train] == 1]\ntrain = np.r_[train, np.repeat(rare, {c})]\ntest = rows[is_test]\nleaked = len(np.intersect1d(train, test))"
    return task("k_fixleak", "Repair the leak", f"The program copies every rare row {c} times, but copies of test rows land in the training data. Repair it: copy only rare **training** rows, {c} times each. `train` and `test` hold row numbers, and `leaked` counts the rows that are in both.", setup, bad, [["int(leaked)", 0, "Rows are still in both parts."], ["sorted(int(v) for v in train)", ev(setup + "\n" + s, "sorted(int(v) for v in train)"), "train is wrong."], ["sorted(int(v) for v in test)", ev(setup + "\n" + s, "sorted(int(v) for v in test)"), "test is wrong: every test row once."]], "Split first, then look for rare rows in train", s)

@code_t("decide")
def k_topk(rng):
    n = rng.randint(16, 22); y = labels(rng, n, rng.randint(3, 5)); p = [v / 1000 for v in rng.sample(range(5, 900), n)]; top = sorted(range(n), key=lambda i: -p[i]); y[top[0]] = 1; k = rng.randint(4, 6); setup = NP + f"y = np.array({y})\np = np.array({p})"; s = f"top = np.argsort(-p)[:{k}]\nprecision = round(y[top].mean(), 4)\nrecall = round(y[top].sum() / y.sum(), 4)\nlift = round(y[top].mean() / y.mean(), 4)"
    return task("k_topk", f"The {k} highest scores", f"The team checks the {k} cases with the highest `p`. Set `precision`, `recall` and `lift` for this list, each rounded to 4. Calculate the lift from unrounded values.", setup, "precision = \nrecall = \nlift = ", [[f"float({v})", ev(setup + "\n" + s, f"float({v})"), f"{v} is wrong."] for v in ("precision", "recall", "lift")], "top = np.argsort(-p)[:k]", s)
@code_t("decide")
def k_cheap(rng):
    n = rng.randint(12, 18); y = labels(rng, n, rng.randint(3, 5)); p = [round(min(.95, max(.01, rng.uniform(.01, .35) + v * rng.uniform(0, .4))), 2) for v in y]; a, m = rng.choice([(5, 60), (10, 90), (20, 150), (8, 40)]); setup = NP + f"y = np.array({y})\np = np.array({p})   # validation data"
    s = f"best = None\nfor t in sorted(set(p.tolist())) + [1.01]:\n    alarm = p >= t\n    c = {a} * alarm.sum() + {m} * ((y == 1) & ~alarm).sum()\n    if best is None or c <= best[1]:\n        best = (t, c)\nthreshold, cost = best"
    return task("k_cheap", "The cheapest threshold", f"**Every** alarm costs {a} euros, also a right one, and every missed positive costs {m}. An alarm starts at `p >= t`. Try each different value of `p`, and also 1.01, which gives no alarm. Set `threshold` to the one with the lowest total cost (for ties the **highest** threshold) and `cost` to that cost.", setup, "threshold = \ncost = ",
                [["float(threshold)", ev(setup + "\n" + s, "float(threshold)"), "threshold is wrong."], ["float(cost)", ev(setup + "\n" + s, "float(cost)"), "cost is wrong."]], "for t in sorted(set(p.tolist())) + [1.01]:", s)
@code_t("decide")
def k_backlog(rng):
    c = rng.randint(10, 20); a = [max(0, c + rng.randint(-8, 10)) for _ in range(rng.randint(8, 12))]; a[0] = c - 5; setup = f"alarms = {a}   # new cases per day"; s = "def waiting(alarms, team):\n    left, out = 0, []\n    for a in alarms:\n        left = max(0, left + a - team)\n        out.append(left)\n    return out"
    return task("k_backlog", "How long is the queue?", "Write `waiting(alarms, team)`: a list with the number of cases still waiting at the end of each day. The team handles up to `team` cases a day, old and new. Unused time cannot be saved for later.", setup, "def waiting(alarms, team):\n    pass", [[f"[int(v) for v in waiting(alarms, {c})]", ev(setup + "\n" + s, f"waiting(alarms, {c})"), "waiting is wrong."], [f"[int(v) for v in waiting(alarms, {c - 3})]", ev(setup + "\n" + s, f"waiting(alarms, {c - 3})"), "waiting is wrong for a smaller team."], ["list(waiting([], 5))", [], "No days: an empty list."]], "left = max(0, left + new - team)", s)
@code_t("decide")
def k_fixqueue(rng):
    c, k = rng.choice([10, 15, 20]), 3; s = "gain = p * amount - cost\norder = np.argsort(-gain)\ntoday = [int(i) for i in order if gain[i] > 0][:k]"; bad = "order = np.argsort(-p)                 # most likely first\ntoday = [int(i) for i in order][:k]"
    while True:
        n = rng.randint(8, 11); p = [v / 100 for v in rng.sample(range(1, 80), n)]; v = [rng.choice([20, 35, 60, 120, 300, 900, 1500]) + rng.randint(0, 9) for _ in range(n)]; setup = NP + f"p = np.array({p})\namount = np.array({v})\ncost, k = {c}, {k}"; e = [round(a * b - c, 6) for a, b in zip(p, v)]
        if len(set(e)) == n and ev(setup + "\n" + bad, "today") != ev(setup + "\n" + s, "today"): break
    return task("k_fixqueue", "Repair the work list", "The list should hold the row numbers of at most `k` payments, with the largest **expected gain** (p × amount − cost) first, and only rows with a gain above 0. The program sorts by probability alone. Repair it, so that `today` is right.", setup, bad, [["[int(i) for i in today]", ev(setup + "\n" + s, "today"), "today is wrong."], ["len(today) <= k", True, "The list is too long."]], "gain = p * amount - cost", s)

@code_t("honest")
def k_wilson(rng):
    c = [(rng.randint(3, 9), 10), (rng.randint(20, 45), 50), (rng.choice([12, 15]),) * 2]; s = "def wilson(hits, n):\n    if n == 0: return [0.0, 1.0]\n    z, p = 1.96, hits / n\n    middle = p + z ** 2 / (2 * n)\n    half = z * (p * (1 - p) / n + z ** 2 / (4 * n ** 2)) ** 0.5\n    d = 1 + z ** 2 / n\n    return [round((middle - half) / d, 3), round((middle + half) / d, 3)]"
    return task("k_wilson", "An interval for small numbers", "Write `wilson(hits, n)`: the 95% Wilson interval for a share as a list `[low, high]`, with z = 1.96, rounded to 3:\n\n(p + z²/(2n) ± z × √(p(1 − p)/n + z²/(4n²))) / (1 + z²/n), with p = hits / n.\n\nIf `n` is 0, return `[0.0, 1.0]`.", "", "def wilson(hits, n):\n    pass", [[f"[[float(v) for v in wilson(*c)] for c in {[list(v) for v in c]}]", ev(s, f"[wilson(*c) for c in {[list(v) for v in c]}]"), "wilson is wrong."], ["[float(v) for v in wilson(0, 0)]", [0.0, 1.0], "With no cases nothing is known."]], "Calculate the middle, the half width and the divisor on separate lines", s)
@code_t("honest")
def k_move(rng):
    p = [round(rng.uniform(.05, .95), 2) for _ in range(6)]; a, b = rng.choice([(.5, .02), (.25, .01), (.2, .05), (.01, .03), (.02, .06)]); s = "def move(p, old, new):\n    odds = p / (1 - p) * (new / (1 - new)) / (old / (1 - old))\n    return odds / (1 + odds)"; setup = NP + f"p = np.array({p})"
    return task("k_move", "A new share of positives", "Write `move(p, old, new)`. It turns an array of probabilities from a sample with the share `old` of positives into probabilities for a place with the share `new`. The cases inside each class are the same. Do not round.", setup, "def move(p, old, new):\n    pass", [[f"[round(float(v), 5) for v in move(p, {a}, {b})]", ev(setup + "\n" + s, f"[round(float(v), 5) for v in move(p, {a}, {b})]"), "move is wrong: multiply the odds."], [f"[round(float(v), 5) for v in move(p, {b}, {b})]", ev(setup, "[round(float(v), 5) for v in p]"), "With the same share nothing may change."]], "odds = p / (1 - p)", s)
@code_t("honest")
def k_foldcount(rng):
    G = rng.randint(6, 9); k = 3; rows = [(gr, int(rng.random() < rng.choice([.1, .5]))) for gr in range(G) for _ in range(rng.randint(2, 4))]; rng.shuffle(rows); farm, y = [r[0] for r in rows], [r[1] for r in rows]; setup = NP + f"farm = np.array({farm})\nsick = np.array({y})"; s = f"fold = farm % {k}\npositives = [int(sick[fold == f].sum()) for f in range({k})]\nempty = [f for f in range({k}) if positives[f] == 0]\nfarms = [len(np.unique(farm[fold == f])) for f in range({k})]"
    return task("k_foldcount", "Look into the folds", f"Whole farms go into folds: farm number f belongs to fold f % {k}. For folds 0 to {k - 1}, set `positives` to the list of the numbers of sick animals and `farms` to the list of the numbers of different farms. Set `empty` to the list of folds without any sick animal.", setup, "positives = \nfarms = \nempty = ", [["[int(v) for v in positives]", ev(setup + "\n" + s, "positives"), "positives is wrong."], ["[int(v) for v in farms]", ev(setup + "\n" + s, "farms"), "farms is wrong."], ["[int(v) for v in empty]", ev(setup + "\n" + s, "empty"), "empty is wrong."]], f"fold = farm % {k}", s)
@code_t("honest")
def k_fixn(rng):
    P = rng.choice([12, 20, 25, 30]); h = round(P * rng.choice([.6, .7, .8])); N = rng.choice([2000, 5000, 9000]); fp = rng.randint(60, 150); setup = f"tp, fn, fp, tn = {h}, {P - h}, {fp}, {N - fp}\ndef wilson(hits, n, z=1.96):\n    p = hits / n\n    m, h = p + z * z / (2 * n), z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5\n    return [round((m - h) / (1 + z * z / n), 3), round((m + h) / (1 + z * z / n), 3)]"
    bad = "rows = tp + fn + fp + tn\nrecall = tp / (tp + fn)\nrecall_range = wilson(recall * rows, rows)\nprecision_range = wilson(tp, tp + fn)"; s = "recall = tp / (tp + fn)\nrecall_range = wilson(tp, tp + fn)\nprecision_range = wilson(tp, tp + fp)"
    return task("k_fixn", "Repair the intervals", "`wilson(hits, n)` is right, but the report below uses the wrong numbers of cases, so its interval for the recall is far too narrow. Repair `recall_range` and `precision_range`.", setup, bad, [["[float(v) for v in recall_range]", ev(setup + "\n" + s, "recall_range"), "recall_range is wrong: which cases does recall look at?"], ["[float(v) for v in precision_range]", ev(setup + "\n" + s, "precision_range"), "precision_range is wrong: which cases does precision look at?"]], "Recall is a share of the real positives, precision a share of the alarms", s)

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
