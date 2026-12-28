# Machine Learning lesson 25 (capstone): question templates. Answers are computed by running Python.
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
    r = fmt.format(right); num = lambda s: float(s.strip("%").replace(",", "")); gap = max(abs(num(r)) * .04, 1e-9); w = []
    for x in dict.fromkeys(fmt.format(v) for v in list(wrong) + [right * f for f in (.4, .6, .75, 1.3, 1.6, 2.2)]):
        if x != r and abs(num(x) - num(r)) > gap and all(abs(num(x) - num(y)) > gap for y in w): w.append(x)
    lo, hi = [x for x in w if num(x) < num(r)][:3], [x for x in w if num(x) > num(r)][:3]; rng.shuffle(lo); rng.shuffle(hi); k = rng.randint(max(0, 3 - len(hi)), min(3, len(lo)))
    return r, lo[:k] + hi[:3 - k]
def safe(v, d):
    """False if v lies on a rounding tie at d decimals"""
    t = abs(v) * 10 ** d; return abs(t - _m.floor(t) - .5) > 1e-4
WORK = [("a hospital", "cell samples", "an urgent second reading", "a missed serious case"), ("a bank", "card payments", "a phone check", "a missed fraud"), ("a factory", "pumps", "an inspection", "a missed failure"), ("a farm", "cows", "a visit by the vet", "a missed infection"), ("a bus company", "buses", "a workshop check", "a breakdown on the road"), ("an energy company", "transformers", "a field check", "a missed fault"), ("a shop", "parcels", "a second address check", "a lost parcel")]

# ---------------- multiple choice ----------------
@mcq_t("question")
def m_thr(rng):
    who, th, act, miss = rng.choice(WORK); a = rng.choice([5, 10, 20, 25, 40, 50, 60]); m = a * rng.choice([4, 5, 8, 10, 20]); every = rng.random() < .5
    t = a / m if every else a / (a + m); o = [a / m, a / (a + m), .5, 1 - t, m / a / 100, a / 100]
    r, w = near(rng, t, [x for x in o if x < 1], "{:.3f}")
    s = f"{act} costs {a} euros for **every** alarm, right or wrong" if every else f"only a **false** alarm costs money: {a} euros. A right alarm costs nothing extra"
    return finish(rng, "m_thr", f"For {who}, {s}. {miss[0].upper() + miss[1:]} costs {m} euros. From which probability should the alarm start?", "", r, w, (f"The action pays when p × {m} is above {a}: {a} / {m}." if every else f"The expected cost p × {m} must be above (1 − p) × {a}: {a} / ({a} + {m}).") + f" That is {t:.3f}.")
@mcq_t("question")
def m_policy(rng):
    who, th, act, miss = rng.choice(WORK); n = rng.choice([200, 400, 500, 800]); pos = rng.randint(10, 60); fn = rng.randint(1, 6); al = pos - fn + rng.randint(10, 80); a = rng.choice([5, 10, 20, 40]); m = a * rng.choice([5, 10, 20]); c = al * a + fn * m
    r, w = near(rng, c, [(al + fn) * a, fn * m, al * a, (al - pos + fn) * a + fn * m, pos * m, n * a, al * m + fn * a], "{:,.0f}")
    return finish(rng, "m_policy", f"A model of {who} judges {n} {th}. {al} get {act}, which costs {a} euros each. {fn} serious cases are missed, at {m} euros each. What is the total cost?", "", r, w, f"{al} × {a} + {fn} × {m} = {c:,}. Right alarms also cost {a} euros.")
@mcq_t("question")
def m_simple(rng):
    who, th, act, miss = rng.choice(WORK); n = rng.choice([100, 200, 500, 1000]); a = rng.choice([10, 20, 30, 50]); m = a * rng.choice([5, 10, 20, 25]); s = rng.choice([.02, .03, .05, .08, .15, .25, .3])
    if abs(s - a / m) < .012: s = .4
    e, z = n * a, n * s * m; r, w = near(rng, min(e, z), [max(e, z), n * s * a, (e + z) / 2, abs(e - z), e + z], "{:,.0f}")
    return finish(rng, "m_simple", f"{n} {th}, of which {s:.0%} are serious. {act[0].upper() + act[1:]} costs {a} euros, {miss} costs {m} euros. A study compares the model with two rules: act on everyone, or act on no one. What does the **cheaper** of these two rules cost?", "", r, w, f"Everyone: {n} × {a} = {e:,}. No one: {n * s:g} × {m} = {z:,.0f}. The model must beat the smaller number.")
PLAN = ["The costs of a miss and of a false alarm", "The measure that decides between the models", "The margin below which a gain does not matter", "The baseline that the model must beat", "The rule for when the test rows are opened", "The groups for which the errors will be reported", "The list of models that will be compared"]
LATE = ["The number of rows with a missing value", "Which columns are strongly related", "The value of the final test score", "The size of the weights in the fitted model", "Which samples the model gets wrong", "The setting with the lowest validation loss"]
@mcq_t("question")
def m_plan(rng):
    who, th, act, miss = rng.choice(WORK); b = rng.random() < .5; r, w = (rng.choice(PLAN), rng.sample(LATE, 3)) if b else (rng.choice(LATE), rng.sample(PLAN, 3))
    return finish(rng, "m_plan", f"You write the plan of a study for {who}, before you open the table of {th}. " + ("Which of these must already stand in the plan?" if b else "Which of these can **not** stand in the plan yet?"), "", r, w, "Choices belong in the plan, so that the results cannot influence them. Facts about the data and the results come later.")
@mcq_t("question")
def m_ask(rng):
    who, th, act, miss = rng.choice(WORK); k = rng.choice([5, 10, 15, 20, 30]); right = f"Which {th} should get {act} today, if there is time for {k}?"
    w = [f"Can artificial intelligence help {who} with its {th} in the future?", f"Which algorithm has the highest accuracy on the {th} of the last year?", f"What are the {k} most interesting patterns in the table of {th}?", f"How many of the {k} columns in the table about the {th} are strongly related to each other?", f"Is a neural network better than a forest for {th}?"]
    return finish(rng, "m_ask", f"{who[0].upper() + who[1:]} asks: \"Can you do something with our data?\" Which question can a study answer so that somebody **acts** differently?", "", right, rng.sample(w, 3), "It names the cases, the action, the moment and the limit. The other questions do not lead to a decision.")
@mcq_t("question")
def m_card(rng):
    who, th, act, miss = rng.choice(WORK); y0 = rng.randint(2015, 2021); L = [("origin", f"measured by {who}, {y0} to {y0 + 2}", "From where and when the rows come"), ("rows", f"{rng.randint(300, 900)} {th}, one row for each", "What one row stands for"), ("licence", "CC BY 4.0, credit needed", "If you may publish results made with it"), ("selection", f"every {rng.choice(['third', 'fifth', 'tenth'])} case, chosen by a list", "How the cases got into the table"), ("units", "length in mm, mass in g", "What the numbers measure")]
    miss_ = rng.choice(L); rest = [x for x in L if x is not miss_]; r = miss_[2]; w = rng.sample([x[2] for x in rest], 3)
    return finish(rng, "m_card", "This data card has a gap. What can a reader **not** find out?", "\n".join(f"{x[0]:<10} {x[1]}" for x in rest), r, w, f"There is no line about \"{miss_[0]}\".")
@mcq_t("question")
def m_success(rng):
    who, th, act, miss = rng.choice(WORK); g = rng.choice([2, 3, 5, 8]); a = rng.randrange(3); q = [f"{act} costs money and {miss} costs much more", f"staff must read a probability for each case and combine it with other facts", f"there are {g * 5} places a day for {act}, and the highest scores get them"][a]
    o = ["The mean cost per case at the threshold from the costs", "The log loss or the Brier score of the probabilities", f"The share of serious cases among the {g * 5} highest scores", "The accuracy on the rows that trained the model", "The accuracy on all rows together, at the usual threshold of 0.5, for every model"]
    return finish(rng, "m_success", f"A study for {who} about {th}: **{q}**. Which main measure fits best?", "", o[a], rng.sample([x for i, x in enumerate(o) if i != a and i > 2], 1) + [x for i, x in enumerate(o[:3]) if i != a], "The measure must follow the use: costs for a yes/no action, a proper score for probabilities, the top of the list for a fixed number of places.")

GAP = [("the date of each row", "Whether the model still works on later cases"), ("a number for each patient", "Whether two rows belong to one person"), ("the age of the patients", "Whether old and young patients get equal quality"), ("the hospital of each row", "Whether the model works in another hospital"), ("how the cases were chosen", "Whether the share of positives is true for all visitors"), ("the machine that took each picture", "Whether the errors depend on the machine")]
@mcq_t("data")
def m_gap(rng):
    g = rng.choice(GAP); n = rng.randint(3, 9) * 100; back = rng.random() < .4; o = [x for x in GAP if x is not g]
    if back: return finish(rng, "m_gap", f"A table of {n} rows was split at random. You want to know this: **{g[1][0].lower() + g[1][1:]}**. What must the documentation or the table contain?", "", g[0][0].upper() + g[0][1:], [x[0][0].upper() + x[0][1:] for x in rng.sample(o, 3)], "Without this information the question stays open, and the report must say so.")
    return finish(rng, "m_gap", f"The documentation of a table with {n} rows does not contain **{g[0]}**. What can you therefore not check?", "", g[1], [x[1] for x in rng.sample(o, 3)], "A test can only follow a column that exists. Write the gap into the limits of the report.")
@mcq_t("data")
def m_pairs(rng):
    k = rng.randint(6, 50); n = k * (k - 1) // 2; r, w = near(rng, n, [k * k, k * (k - 1), k * (k + 1) // 2 + k, 2 * k, k * k // 4, k * 3], "{:,.0f}")
    return finish(rng, "m_pairs", f"A table has {k} columns. How many different pairs of columns does a check of all correlations contain?", "", r, w, f"{k} × {k - 1} / 2 = {n:,}. Each pair counts once, and no column is paired with itself.")
@mcq_t("data")
def m_physical(rng):
    c, bad, good = rng.choice([("mass empty (kg), mass full (kg)", (48, 41), (39, 52)), ("lowest pulse, highest pulse", (88, 71), (62, 95)), ("arrival (hour), departure (hour of the same day)", (17, 14), (9, 15)), ("radius (mm), diameter (mm)", (12, 12), (11, 22)), ("price without tax, price with tax", (119, 100), (100, 119)), ("mean size, largest size", (15.2, 13.9), (14.1, 17.0))]); a, b = c.split(", "); i = rng.randrange(4); rows = []
    for j in range(4):
        f = rng.randint(1, 5); u, v = bad if j == i else good; d = 0 if a.startswith("radius") else f
        rows.append((round(u + (f if d else 0), 1), round(v + (f if d else 0), 1)) if d else (u + f, 2 * (u + f) if j != i else u + f))
    ids = rng.sample(range(100, 999), 4)
    return finish(rng, "m_physical", "All values are numbers inside a normal range. Which row is still impossible?", f"row   {a}   {b}\n" + "\n".join(f"{q}   {u:<{len(a)}}   {v}" for q, (u, v) in zip(ids, rows)), f"Row {ids[i]}", [f"Row {q}" for j, q in enumerate(ids) if j != i], "Compare the two columns inside each row. A check of single columns cannot see this mistake.")
@mcq_t("data")
def m_weights(rng):
    x, y = rng.choice([("mean radius", "mean perimeter"), ("floor area", "number of rooms"), ("trip distance", "trip time"), ("body mass", "waist"), ("engine hours", "kilometres"), ("rain", "soil water")]); s = [round(rng.uniform(4, 15), 1) for _ in range(4)]; r = round(rng.uniform(.95, .998), 3)
    right = "The two weights share one effect, so neither has a meaning alone"; w = [f"A larger value of {x} protects from the outcome", f"The column {x} is wrong and must be measured again", "The model cannot predict, because its weights change with the sample", f"The column {y} is {rng.randint(2, 5)} times as important as all the others", f"The outcome was coded the wrong way round in two of the samples, so the signs change"]
    return finish(rng, "m_weights", f"The columns **{x}** and **{y}** have a correlation of {r}. Two bootstrap samples give these weights. What do you conclude?", f"weight of          sample 1   sample 2\n{x:<18} {-s[0]:>8}   {s[1]:>8}\n{y:<18} {s[2]:>8}   {-s[3] / 3:>8.1f}", right, rng.sample(w, 3), "With nearly equal columns, a minus in one weight can be balanced by a plus in the other. The predictions stay almost the same.")
@mcq_t("data")
def m_datacode(rng):
    a = rng.randrange(4); k = rng.choice([5, 8, 10]); cv = rng.choice([4, 5, 10]); s = rng.choice([.2, .25, .3])
    c = [f"best = SelectKBest(k={k}).fit(X, y)\nX_train, X_test, y_train, y_test = train_test_split(best.transform(X), y, test_size={s})\nmodel = LogisticRegression().fit(X_train, y_train)\nprint(model.score(X_test, y_test))",
         f"X_train, X_test, y_train, y_test = train_test_split(X, y, test_size={s}, stratify=y)\nmodel = make_pipeline(StandardScaler(), LogisticRegression())\nprint(cross_val_score(model, X_train, y_train, cv={cv}).mean())      # test rows stay closed",
         f"X_train, X_test, y_train, y_test = train_test_split(X, y, test_size={s}, stratify=y)\nfor C in [0.01, 0.1, 1, 10]:\n    model = make_pipeline(StandardScaler(), LogisticRegression(C=C)).fit(X_train, y_train)\n    print(C, model.score(X_test, y_test))      # take the best C",
         f"# several rows for each patient\nmodel = make_pipeline(StandardScaler(), LogisticRegression())\nfolds = KFold({cv}, shuffle=True, random_state=0)\nprint(cross_val_score(model, X, y, cv=folds).mean())      # for new patients"][a]
    o = ["The columns were chosen with the test rows", "Nothing: this is a sound first step", "A setting is chosen with the test rows", "One patient can be in training and test rows"]
    return finish(rng, "m_datacode", "What is wrong with this program?", c, o[a], [x for i, x in enumerate(o) if i != a], ["Split first, then choose the columns inside the training rows.", "The scaler is refitted in each fold, and the test rows are not used.", "Choose C with cross-validation on the training rows.", "Use grouped folds, so that all rows of a patient stay together."][a])
@mcq_t("data")
def m_share(rng):
    s = rng.randint(4, 42) / 100; L = -(s * _m.log(s) + (1 - s) * _m.log(1 - s)); r, w = near(rng, L, [-_m.log(s), -_m.log(1 - s), .693, s * (1 - s), s, 1 - s], "{:.3f}")
    return finish(rng, "m_share", f"In a table, {s:.0%} of the cases are positive. A rule says {s:g} for every case. What is its log loss (natural logarithm)?", "", r, w, f"−({s:g} × ln {s:g} + {1 - s:g} × ln {1 - s:g}) = {L:.3f}. A model must be clearly below this number.")
@mcq_t("data")
def m_zeros(rng):
    n, z = rng.randint(3, 9) * 100, rng.randint(8, 30); c, ok = rng.choice([("depth of dents on a smooth cell", 1), ("number of earlier visits", 1), ("rain on one day", 1), ("minutes of delay", 1), ("cigarettes a day", 1), ("kilometres to the next bus stop, rounded", 1), ("number of children", 1), ("heart rate of a patient who is awake", 0), ("floor area of a flat", 0), ("price of a car", 0), ("blood pressure", 0), ("body mass", 0), ("room temperature in kelvin", 0), ("length of a parcel", 0), ("age of an adult", 0)]); o = ["Zero is possible here: keep it, and note it", "Zero is impossible here: treat it as missing", rng.choice(["Delete the column, because it contains zeros", "Delete all rows with a zero, whatever the column means, before you go on"]), "Replace every zero with the largest value"]
    return finish(rng, "m_zeros", f"The column **{c}** has {z} zeros in {n} rows. What is the best first conclusion?", "", o[1 - ok], [x for i, x in enumerate(o) if i != 1 - ok], "Ask what the number measures. A zero can be a real value or a hidden code for \"not measured\".")

MOD = ["one column", "line", "neighbours", "forest", "boosting"]
@mcq_t("models")
def m_within(rng):
    while True:
        b = rng.uniform(.1, .4); v = [round(b + x, 3) for x in rng.sample([0, .008, .015, .03, .05, .07, .1], 5)]; g = rng.choice([.01, .02, .04]); L = min(v) + g
        if all(abs(x - L) > .0015 for x in v): break
    i = next(j for j, x in enumerate(v) if x <= L); return finish(rng, "m_within", f"The plan says: take the **simplest** model whose log loss is at most {g} above the best. The models are listed from simple to complex. Which one do you take?", "\n".join(f"{n:<12} {x:.3f}" for n, x in zip(MOD, v)), MOD[i], rng.sample([x for x in MOD if x != MOD[i]], 3), f"The best loss is {min(v):.3f}, so the limit is {L:.3f}. The first model at or below it is \"{MOD[i]}\".")
@mcq_t("models")
def m_fits(rng):
    o, i = rng.choice([3, 4, 5, 10]), rng.choice([3, 4, 5]); s = [rng.randint(2, 8) for _ in range(3)]; t = sum(o * (i * x + 1) for x in s); r, w = near(rng, t, [o * i * sum(s), o * (i * sum(s) + 1), sum(s) * i, (o + i) * sum(s), t + 3 * o, t * 2], "{:,.0f}")
    return finish(rng, "m_fits", f"Nested cross-validation with {o} outer and {i} inner folds compares three models with {s[0]}, {s[1]} and {s[2]} settings. How many fits are needed in all? (After each inner search, the winner is fitted once.)", "", r, w, f"Each model needs {o} × ({i} × settings + 1) fits. Together that is {t:,}.")
@mcq_t("models")
def m_oof(rng):
    k = rng.choice([4, 5, 6]); f = rng.randint(1, k); b = rng.choice(["forest", "neighbours model", "line", "boosting model"]); r = f"From a {b} trained on all folds except {f}"; w = [f"From a {b} trained on fold {f} only", f"From a {b} trained on all {k} folds, including fold {f}", f"From the top model, after it was trained on the outcomes of fold {f}", f"From the mean outcome of fold {f}"]
    return finish(rng, "m_oof", f"You prepare the training table for a stack with {k} folds. Row {rng.randint(10, 400)} lies in fold {f}. Where does its value in the column \"{b}\" come from?", "", r, rng.sample(w, 3), "The value must look like a prediction for a new case, so the model that makes it may not have seen the row.")
@mcq_t("models")
def m_stackbug(rng):
    a = rng.randrange(4); n = rng.choice([100, 200, 300]); cv = rng.choice([3, 5]); L = [f"base = [LogisticRegression(), RandomForestClassifier({n}, random_state=0)]", f"Q = np.column_stack([cross_val_predict(m, X_train, y_train, cv={cv}, method='predict_proba')[:, 1] for m in base])", "top = LogisticRegression().fit(Q, y_train)", "new = np.column_stack([m.fit(X_train, y_train).predict_proba(X_test)[:, 1] for m in base])", "p = top.predict_proba(new)[:, 1]"]
    if a == 0: L[1] = "Q = np.column_stack([m.fit(X_train, y_train).predict_proba(X_train)[:, 1] for m in base])"
    if a == 1: L[2] = "top = LogisticRegression().fit(new, y_test)"; L[2], L[3] = L[3], L[2]
    if a == 2: L[3] = "new = np.column_stack([m.fit(X_test, y_test).predict_proba(X_test)[:, 1] for m in base])"
    o = ["The top model learns from predictions for rows that the base models saw", "The top model is trained with the test outcomes", "The base models are trained on the test rows", "Nothing is wrong"]
    return finish(rng, "m_stackbug", "This program builds a stack. What is wrong?", "\n".join(L), o[a], [x for i, x in enumerate(o) if i != a], ["Q must hold out-of-fold predictions, for example from cross_val_predict.", "The test outcomes may only judge the finished stack.", "The base models are fitted again on all training rows, never on test rows.", "Out-of-fold predictions train the top model, and the refitted base models predict the new rows."][a])
@mcq_t("models")
def m_diverse(rng):
    P = [("line", "forest"), ("line", "neighbours"), ("forest", "boosting"), ("line", "boosting"), ("neighbours", "forest")]; c = rng.sample([round(.3 + .08 * i + rng.uniform(0, .05), 2) for i in range(8)], 4); q = rng.sample(P, 4); T = [f"{a} and {b}" for a, b in q]; i = c.index(min(c)); L = round(rng.uniform(.2, .4), 2)
    return finish(rng, "m_diverse", f"All these models have the same loss of {L} alone. The table shows the correlation between the errors of two models. Which pair promises the largest gain from combining?", "\n".join(f"{t:<24} {x}" for t, x in zip(T, c)), T[i], [t for t in T if t != T[i]], "Models that fail on different cases can correct each other. The lower the correlation of the errors, the more a combination can help.")
@mcq_t("models")
def m_read(rng):
    g = rng.choice([.01, .02, .03]); a = rng.randrange(3); x = rng.choice(["forest", "boosting model", "stack", "neighbours model"]); lo, hi = [(-g * rng.uniform(4, 6), -g * rng.uniform(1.5, 2.5)), (-g * rng.uniform(3, 5), g * rng.uniform(2, 4)), (g * rng.uniform(1.5, 2.5), g * rng.uniform(4, 6))][a]
    o = [f"Take the {x}: its gain is clear and useful", "Keep the line: the folds cannot show a gain", f"Keep the line: the {x} is clearly worse", rng.choice([f"Take the {x}, because it is the newer method", f"Take the {x}, because more complex models are always better on new data"])]
    return finish(rng, "m_read", f"The line is the simple model. For the difference {x} − line in log loss (lower is better), the corrected 95% interval is {lo:.3f} to {hi:.3f}. The margin of the plan is {g}. What do you do?", "", o[a], [v for i, v in enumerate(o) if i != a], "A complex model must earn its place: the whole interval should lie below minus the margin.")
@mcq_t("models")
def m_combine(rng):
    w1, w2 = rng.choice([.5, .6, .8, 1.0]), rng.choice([.2, .3, .4, .5]); u, v = rng.choice([-3, -2, -1, 1, 2, 3]), rng.choice([-2, -1, 1, 2, 4]); b = rng.choice([-.5, 0, .5]); s = b + w1 * u + w2 * v; f = lambda t: 1 / (1 + _m.exp(-t)); r, w = near(rng, f(s), [f(u), f(v), f((u + v) / 2), f(-s), (f(u) + f(v)) / 2, f(s + 1), f(s - 1)], "{:.2f}")
    return finish(rng, "m_combine", f"The top model of a stack is a logistic regression on log odds: intercept {b}, weight {w1} for the line and {w2} for the forest. For a new case the line gives log odds {u} and the forest {v}. Which probability does the stack give?", "", r, w, f"The sum is {b} + {w1} × ({u}) + {w2} × ({v}) = {s:.2f}, and the sigmoid gives {f(s):.2f}.")

@mcq_t("decision")
def m_cheapest(rng):
    while True:
        a = rng.choice([10, 20, 50]); m = a * rng.choice([5, 10, 20]); T = [.02, .05, .1, .3]; al = sorted(rng.sample(range(60, 200), 4), reverse=True); fn = sorted(rng.sample(range(0, 12), 4)); c = [x * a + y * m for x, y in zip(al, fn)]; s = sorted(c)
        if s[1] - s[0] > a and rng.random() < [.3, 1, 1, .5][c.index(s[0])]: break
    i = c.index(s[0]); return finish(rng, "m_cheapest", f"Each urgent case costs {a} euros, each missed case {m} euros. Validation gives this table. Which threshold is the cheapest?", "threshold   urgent   missed\n" + "\n".join(f"{t:<9}   {x:>6}   {y:>6}" for t, x, y in zip(T, al, fn)), f"{T[i]}", [f"{t}" for t in T if t != T[i]], "urgent × " + f"{a} + missed × {m}: " + ", ".join(f"{t}: {x:,}" for t, x in zip(T, c)) + ".")
@mcq_t("decision")
def m_three(rng):
    n = rng.choice([20, 25, 30, 40, 50, 60, 75, 100, 120, 150, 200, 300]); th = rng.choice(["serious cases", "frauds", "broken pumps", "sick cows", "faults"]); r, w = near(rng, 300 / n, [100 / n, 0.5, 600 / n, 30 / n, 1, 900 / n, 5], "{:.1f}%")
    return finish(rng, "m_three", f"A model found all {n} {th} in the final test and missed none. Up to about which share of {th} could it still miss in the long run (95%, rule of three)?", "", r, w, f"3 / {n} = {3 / n:.3f}. No miss in {n} cases does not prove that the share is zero.")
@mcq_t("decision")
def m_after(rng):
    s = rng.choice(["two misses", "a cost that is higher than hoped", "a group with many false alarms", "a rival model that would have done better", "one miss with a very low probability"]); n = rng.randint(120, 400); r = rng.choice(["Report it, and test any change on new rows", "Write it into the report as it is, and collect new rows before you change the model", "Follow the plan, report the result, and keep the idea for a next study with new rows"]); w = ["Move the threshold until the test result is good", "Remove these test rows, because they are unusual", "Repeat the split with another seed and report the better test", f"Train again with the {n} test rows and report the new score on them", "Leave it out of the report and explain to the team that one single test is only luck"]
    return finish(rng, "m_after", f"You open the {n} test rows once, as planned. The result shows {s}. What is the honest next step?", "", r, rng.sample(w, 3), "After the test rows have influenced a choice, they are validation rows. Their score is then too good.")
@mcq_t("decision")
def m_bin(rng):
    while True:
        P = [round(x + rng.uniform(-.04, .04), 2) for x in (.1, .3, .55, .8)]; N = [rng.choice([25, 40, 80, 120, 200]) for _ in P]; i = rng.randrange(4); R = []
        for j, (p, n) in enumerate(zip(P, N)):
            L = 2 * _m.sqrt(p * (1 - p) / n); g = L * (rng.uniform(1.6, 2.2) if j == i else rng.uniform(0, .6)) * rng.choice([-1, 1]); R.append(round((p + g) * n) / n)
        z = [abs(r - p) / (2 * _m.sqrt(p * (1 - p) / n)) for r, p, n in zip(R, P, N)]
        if 0 <= min(R) and max(R) <= 1 and z[i] > 1.35 and max(z[:i] + z[i + 1:]) < .75: break
    return finish(rng, "m_bin", "In which bin is the gap between the promise and reality **too large for luck**? (Room for luck: 2 × √(p(1 − p) ÷ n), lesson 15.)", "bin   cases   mean said   real share\n" + "\n".join(f"{'ABCD'[j]}     {n:<5}   {p:<9.2f}   {r:.2f}" for j, (p, n, r) in enumerate(zip(P, N, R))), f"Bin {'ABCD'[i]}", [f"Bin {'ABCD'[j]}" for j in range(4) if j != i], f"In bin {'ABCD'[i]} the gap is {abs(R[i] - P[i]):.2f}, and the room for luck is only {2 * _m.sqrt(P[i] * (1 - P[i]) / N[i]):.2f}.")
@mcq_t("decision")
def m_slice(rng):
    A = rng.choice(["ward", "region", "machine", "shop"]); N = [rng.randint(80, 150), rng.randint(80, 150), rng.randint(3, 6)]; F = [rng.randint(3, 6), rng.randint(20, 32), 1]; T = f"{A}   serious cases   missed\n" + "\n".join(f"{'ABC'[j]:<{len(A)}}   {n:<13}   {f}" for j, (n, f) in enumerate(zip(N, F)))
    if rng.random() < .5: return finish(rng, "m_slice", f"Which sentence about {A} C is right?", T, "Too few cases: report the count, and draw no conclusion", [f"The model is worse in {A} C than in {A} A, and this is proved", f"The model works in {A} C, because only one case was missed", rng.choice([f"Leave {A} C out of the report, so that no reader is confused", f"Leave {A} C out of the report and publish only the total, so that nobody is confused"])], f"One of {N[2]} cases can easily be luck. Show the numbers and collect more cases.")
    return finish(rng, "m_slice", "Where is the strongest evidence of a problem in one group?", T, f"In {A} B", [f"In {A} A", f"In {A} C", "Nowhere, because the total is good"], f"{F[1]} of {N[1]} missed is a high share and rests on many cases. {A[0].upper() + A[1:]} C has only {N[2]} cases.")
@mcq_t("decision")
def m_family(rng):
    f, c, k = rng.choice([("size", "mean radius", 9), ("weather", "rain today", 4), ("engine", "oil temperature", 5), ("income", "salary", 3), ("traffic", "cars per hour", 6), ("diet", "sugar per day", 7)]); a, b = round(rng.uniform(0, .02), 2), round(rng.uniform(.6, 1.6), 2); r = f"The model needs the family, but one column can replace another"
    w = [f"The column {c} has no relation to the outcome at all", f"The {k} columns of the family cause the outcome", f"The family should be deleted, because its columns are related", f"The column {c} was measured wrongly, so the family is useful only without it"]
    return finish(rng, "m_family", f"Shuffling the column **{c}** alone raises the log loss by {a:.2f}. Shuffling all {k} related columns of the family **{f}** together raises it by {b:.2f}. What does this show?", "", r, rng.sample(w, 3), "When one column is shuffled, its relatives still carry the same information. Importance describes the model, not a cause.")
@mcq_t("decision")
def m_save(rng):
    x = rng.choice(["the present rule", "the one-column rule", "the points table", "the list of the staff"]); s = round(rng.uniform(2, 6), 1); a = rng.randrange(3); lo, hi = [(s * .4, s * 1.6), (-s * rng.uniform(1, 3), s * rng.uniform(2, 4)), (-s * 1.6, -s * .4)][a]; s = s if a < 2 else -s
    o = ["The model saves money, and the data supports it", "The test cannot tell which of the two is cheaper", f"The model is more expensive than {x}", rng.choice(["Both cost exactly the same", "The bootstrap has failed, because an interval must be the same on both sides of 0"])]
    return finish(rng, "m_save", f"In the final test, the saving of the model against {x} is {s:.1f} euros per case (95% bootstrap interval {lo:.1f} to {hi:.1f}; a positive number is a saving). What may you write?", "", o[a], [v for i, v in enumerate(o) if i != a], "Look where the whole interval lies: above 0, below 0, or on both sides of it.")

@mcq_t("deliver")
def m_prior(rng):
    s1, s2 = rng.choice([.3, .4, .5]), rng.choice([.02, .05, .1]); p = rng.choice([.2, .3, .5, .7, .8, .9]); od = p / (1 - p) * (s2 / (1 - s2)) / (s1 / (1 - s1)); q = od / (1 + od); r, w = near(rng, q, [p, p * s2 / s1, s2, p * s2, od, 1 - q], "{:.3f}")
    return finish(rng, "m_prior", f"In the training table {s1:.0%} of the cases were positive. In the clinic it is {s2:.0%}. The model says {p}. What is the corrected probability, if the cases inside each class are alike?", "", r, w, f"Odds {p / (1 - p):.3f}, times ({s2:g} / {1 - s2:g}) / ({s1:g} / {1 - s1:g}), give {od:.4f}. As a probability: {q:.3f}.")
@mcq_t("deliver")
def m_limit(rng):
    p, n = rng.choice([.1, .2, .3, .4, .5]), rng.choice([50, 100, 200, 400]); h = 3 * _m.sqrt(p * (1 - p) / n); r, w = near(rng, p + h, [p + h / 3, p + 2 * h / 3 / 2, p + 3 * p * (1 - p), p + h * 2, p * 1.1, p + 3 / n], "{:.3f}")
    return finish(rng, "m_limit", f"Usually a share of {p} of the cases is marked urgent. A week has {n} cases. What is the **upper** alarm limit at three standard errors?", "", r, w, f"{p} + 3 × √({p} × {1 - p:g} / {n}) = {p + h:.3f}.")
CB = [("intended use", "all patients in every hospital", "it promises more than the data can support"), ("not for", "nothing known", "every model has uses that were not tested"), ("test result", "accuracy 0.98", "it gives no number of cases and no interval"), ("groups", "works for everyone", "it does not say which groups were checked"), ("contact", "the project has ended", "nobody can report a problem")]
CG = [("version", ["1.0", "1.2", "2.1"]), ("data", ["569 samples, UCI, CC BY 4.0", "442 patients, public table", "300 visits, own clinic, 2025"]), ("threshold", ["0.05, from costs 50 and 1000", "0.10, from costs 20 and 200", "0.04, from costs 10 and 250"]), ("limits", ["age is not in the table", "one laboratory only", "no dates in the table"])]
@mcq_t("deliver")
def m_badcard(rng):
    b = rng.choice(CB); g = [(k, rng.choice(v)) for k, v in rng.sample(CG, 3)]; L = g + [b[:2]]; rng.shuffle(L)
    return finish(rng, "m_badcard", "Which line of this model card must be written again?", "\n".join(f"{x[0]:<13} {x[1]}" for x in L), f"The line \"{b[0]}\"", [f"The line \"{x[0]}\"" for x in g], f"In this line, {b[2]}.")
@mcq_t("deliver")
def m_repo(rng):
    G = ["A README with the question, the result and the limits", "A file with the exact versions of the packages", "The licence and the credit for the data", "The plan with the date on which it was written", "The program that makes every number of the report", "The model card with its limits"]; B = ["A table with the names of real patients", "The password of the database, in a settings file", "The company's customer list, as a test file", "The key of a paid web service, in the notebook", "Patient letters, scanned for later use"]
    if rng.random() < .5: return finish(rng, "m_repo", f"You put a study on GitHub. {rng.choice(['Your repository is public.', 'Everyone can read it.', 'An employer will look at it.'])} Which of these must **not** be in it?", "", rng.choice(B), rng.sample(G, 3), "Personal data, passwords and keys never go into a repository. Deleting the file later does not remove it from the history.")
    f = rng.choice([("run the study again and get the same numbers", 1), ("understand in one minute what was found", 0), ("know if they may use the data", 2), ("check that the margin was not chosen afterwards", 3)]); return finish(rng, "m_repo", f"A reader of your repository wants to **{f[0]}**. Which file helps most?", "", G[f[1]], rng.sample([x for i, x in enumerate(G[:4]) if i != f[1]], 3), "Each file answers one question of a reader.")
@mcq_t("deliver")
def m_stop(rng):
    k, n = rng.choice([2, 3, 4, 5]), rng.choice([50, 100, 200]); who, th, act, miss = rng.choice(WORK); r = f"Stop if {k} or more of {n} checked {th} were missed"; w = ["Stop if the model does not feel right any more", "Stop when a better algorithm has been published", f"Stop if the accuracy on the old training rows falls below {rng.choice([90, 95])}%", "Never stop, because the final test was good", f"Stop as soon as one of the {n} staff members asks for it in a meeting of the whole team"]
    return finish(rng, "m_stop", f"Which stop rule for a model of {who} can be checked and leads to an action?", "", r, rng.sample(w, 3), "A useful rule names a number, a period or sample size, and data from the present use. Old training rows never change, so they show no problem.")
@mcq_t("deliver")
def m_manager(rng):
    n, t = rng.choice([120, 171, 200, 250]), rng.choice([40, 60, 64, 80]); f = t - rng.randint(1, 3); s = rng.randint(15, 45); r = f"In a test on {n} samples it found {f} of {t} serious cases with {s} fewer urgent readings; test it in our own laboratory first"
    w = [f"The model is {f / t:.0%} correct, so the laboratory can stop its second readings from next Monday and save the full cost", f"With 30 standardised inputs and an L2 penalty of C = 1, the log loss of the penalised logistic regression was {rng.uniform(.07, .1):.3f} in nested cross-validation with five outer folds", "The model works very well and nobody needs to be worried about any kind of mistake that it could make in the future", f"It found {f} of {t} cases"]
    return finish(rng, "m_manager", "Which sentence should open the report to the head of a laboratory?", "", r, rng.sample(w, 3), "It gives the result in counts, the saving, the size of the test and the next step, without a promise that the data cannot support.")
@mcq_t("deliver")
def m_watch(rng):
    a = rng.randrange(4); z = rng.randint(4, 9); q = [f"the mean of the main input is {z}% higher since Monday, and the staff installed a new scanner", f"the share of urgent cases is the same as always, but the checked outcomes show {z} missed cases instead of 1", f"one week has {z}% more urgent cases, inside the alarm limits", f"the program stops for {z} cases, because a column is empty"][a]
    o = ["The inputs have changed: compare the two machines", "The relation to the outcome has changed: pause and investigate", "Normal luck: note it and go on", "A technical fault: repair the data delivery"]
    return finish(rng, "m_watch", f"After the start you see this: **{q}**. What is the best reading?", "", o[a], [x for i, x in enumerate(o) if i != a], "Inputs, outputs, outcomes and technical errors are four different checks. Each one points to a different cause.")

# ---------------- coding ----------------
def cases(rng, n=None):
    n = n or rng.randint(9, 13); y = [1 if rng.random() < .4 else 0 for _ in range(n)]; y[0], y[1] = 1, 0
    p = [round(min(max(.35 * v + rng.uniform(.01, .62), .01), .99), 2) for v in y]; z = list(zip(y, p)); rng.shuffle(z); return [a for a, _ in z], [b for _, b in z]
@code_t("question")
def k_cost(rng):
    y, p = cases(rng); a = rng.choice([5, 10, 20, 50]); m = a * rng.choice([5, 10, 20]); T = sorted(rng.sample([.05, .1, .2, .3, .4, .5], 2) + [rng.choice(p)]); setup = NP + f"y = np.array({y})      # 1 = serious\np = np.array({p})\nexample = (y, p, 0.2, {a}, {m})"
    sol = "def total(y, p, t, a, m):\n    act = p >= t\n    return a * act.sum() + m * y[~act].sum()"
    return task("k_cost", "The cost of a threshold", "Write `total(y, p, t, a, m)`. Cases with a probability of at least `t` get the action. The action costs `a` for **each** case that gets it, and every serious case without the action costs `m`. Return the total cost of all cases.", setup, "def total(y, p, t, a, m):\n    pass", [[f"[int(total(y, p, t, {a}, {m})) for t in {T}]", after(setup, sol, f"[int(total(y, p, t, {a}, {m})) for t in {T}]"), "total is wrong."]], "act = p >= t; count the actions and the serious cases without one", sol)
@code_t("question")
def k_start(rng):
    q = [(rng.choice([5, 10, 20, 40]), rng.choice([100, 200, 400, 900]), rng.random() < .5) for _ in range(4)]; q[0], q[1] = q[0][:2] + (True,), q[1][:2] + (False,)
    return task("k_start", "Where should the alarm start?", "Write `start(a, m, every)`: the probability from which an action has the lower expected cost. A missed case costs `m`. If `every` is `True`, the action costs `a` for each case that gets it. If it is `False`, only a false alarm costs `a`. Do not round.", "", "def start(a, m, every):\n    pass", [[f"[round(float(start(*q)), 6) for q in {q}]", [round(a / m if e else a / (a + m), 6) for a, m, e in q], "start is wrong."]], "Compare the expected cost of acting with p × m, once for each kind of cost", "def start(a, m, every):\n    return a / m if every else a / (a + m)")
@code_t("question")
def k_rules(rng):
    a = rng.choice([10, 20, 50]); m = a * rng.choice([5, 10, 20]); S = rng.sample([.01, .02, .03, .08, .15, .25, .4], 4); S = [s for s in S if abs(s - a / m) > .005]; n = rng.choice([100, 200, 1000]); sol = "def simple(n, share, a, m):\n    everyone, nobody = n * a, n * share * m\n    return ['everyone', everyone] if everyone < nobody else ['nobody', nobody]"
    return task("k_rules", "The rule that the model must beat", "Without a model there are two rules: act on everyone, or act on nobody. An action costs `a` for each case, a missed serious case costs `m`, and `share` is the share of serious cases. Write `simple(n, share, a, m)`: return the list `['everyone', cost]` or `['nobody', cost]` for the cheaper rule with its cost for `n` cases.", "", "def simple(n, share, a, m):\n    pass", [[f"[[w, round(float(c), 4)] for w, c in [simple({n}, s, {a}, {m}) for s in {S}]]", after("", sol, f"[[w, round(float(c), 4)] for w, c in [simple({n}, s, {a}, {m}) for s in {S}]]"), "simple is wrong."]], "Nobody gets an action: then all serious cases are missed", sol)
@code_t("question")
def k_fixcost(rng):
    while True:
        y, p = cases(rng, rng.randint(10, 14)); a = rng.choice([10, 20, 50]); m = a * rng.choice([5, 10]); p[rng.randrange(len(p))] = round((a / m + a / (a + m)) / 2, 3); setup = NP + f"y = np.array({y})      # 1 = serious\np = np.array({p})"
        good = f"t = {a} / {m}\nurgent = p >= t\ncost = {a} * urgent.sum() + {m} * (y[~urgent] == 1).sum()\nper_case = cost / len(y)"; bad = f"t = 0.5\nurgent = p >= t\ncost = {a} * (y[urgent] == 0).sum() + {m} * (y[~urgent] == 1).sum()\nper_case = cost / y.sum()"
        if after(setup, good, "bool(urgent.sum() != (p >= .5).sum())"): break
    return task("k_fixcost", "Repair the cost report", f"Each urgent reading costs {a} euros, also when it finds a serious case. A missed serious case costs {m} euros. The program should use the threshold that these costs give, and store the total cost in `cost` and the mean cost for one case in `per_case`. It has three mistakes. Repair it.", setup, bad, [["int(urgent.sum())", after(setup, good, "int(urgent.sum())"), "The number of urgent cases is wrong."], ["int(cost)", after(setup, good, "int(cost)"), "cost is wrong."], ["round(float(per_case), 6)", after(setup, good, "round(float(per_case), 6)"), "per_case is wrong."]], "Look at the threshold, at who pays for a reading, and at the divisor", good)

def frame(rng):
    n = rng.randint(8, 11); a = [round(rng.uniform(5, 20), 1) for _ in range(n)]; b = [round(2 * v + rng.uniform(-.8, .8), 1) for v in a]; c = [round(rng.uniform(1, 9), 1) for _ in range(n)]; d = [round(-v + 40 + rng.uniform(-3, 3), 1) for v in a]; N = rng.choice([["radius", "width", "colour", "depth"], ["area", "rooms", "age", "noise"], ["load", "fuel", "wind", "speed"]]); return dict(zip(N, [a, b, c, d])), N
@code_t("data")
def k_audit(rng):
    d, N = frame(rng); n = len(d[N[0]]); i, j = rng.sample(range(n - 1), 2)
    for k in N: d[k][n - 1] = d[k][i]
    d[N[2]][j] = d[N[3]][j] = None; d["site"] = [rng.randint(1, 9)] * n; setup = f"import pandas as pd\ndf = pd.DataFrame({d})"
    sol = "missing = int(df.isna().sum().sum())\nrepeated = int(df.duplicated().sum())\nconstant = [c for c in df.columns if df[c].nunique() <= 1]"
    return task("k_audit", "The first three checks", "Set `missing` to the number of empty cells in the whole table, `repeated` to the number of rows that repeat an earlier row, and `constant` to the list of columns that have only one value.", setup, "missing = \nrepeated = \nconstant = ", [["int(missing)", after(setup, sol, "missing"), "missing is wrong."], ["int(repeated)", after(setup, sol, "repeated"), "repeated is wrong."], ["list(constant)", after(setup, sol, "constant"), "constant is wrong."]], "isna, duplicated and nunique", sol)
@code_t("data")
def k_related(rng):
    while True:
        d, N = frame(rng); setup = f"import numpy as np\nimport pandas as pd\ndf = pd.DataFrame({d})"; L = rng.choice([.8, .9]); r = ev(setup, "df.corr().abs().values.tolist()")
        if all(abs(r[i][j] - L) > .01 for i in range(4) for j in range(i)): break
    sol = f"r = df.corr().abs()\npairs = [[a, b] for i, a in enumerate(df.columns) for b in df.columns[i + 1:] if r.loc[a, b] > {L}]"
    return task("k_related", "Find the related columns", f"Set `pairs` to the list of pairs `[first, second]` of column names whose correlation is above {L} **or below −{L}**. Each pair appears once, in the order of the columns in the table.", setup, "pairs = ", [["[list(p) for p in pairs]", after(setup, sol, "pairs"), "pairs is wrong."]], "Take the absolute value of df.corr() and look only at later columns", sol)
@code_t("data")
def k_possible(rng):
    n = rng.randint(7, 10); r = [round(rng.uniform(5, 20), 1) for _ in range(n)]; per = [round(6.2832 * v * rng.uniform(1.02, 1.15), 1) for v in r]; w = [round(v * rng.uniform(1.05, 1.4), 1) for v in r]; i, j = rng.sample(range(n), 2); w[i] = round(r[i] * .8, 1); per[j] = round(2.5 * r[j], 1); setup = f"import pandas as pd\ndf = pd.DataFrame({{'mean_radius': {r},\n                   'largest_radius': {w},\n                   'perimeter': {per}}})"
    sol = "bad = df.index[(df['largest_radius'] < df['mean_radius']) | (df['perimeter'] < 4 * df['mean_radius'])].tolist()"
    return task("k_possible", "Rows that cannot be real", "The table describes cells. Set `bad` to the sorted list of index numbers of the impossible rows. A row is impossible if the largest radius is below the mean radius, or if the perimeter is shorter than 4 times the mean radius.", setup, "bad = ", [["[int(i) for i in bad]", after(setup, sol, "bad"), "bad is wrong."]], "Combine two conditions with | and put each one in brackets", sol)
@code_t("data")
def k_fixsplit(rng):
    while True:      # until the typical mistake gives another result
        sd = rng.randint(1, 9999); c = rng.choice([.2, .25, .3]); setup = f"import numpy as np\nfrom sklearn.model_selection import train_test_split\nrng = np.random.default_rng({sd})\nX = rng.normal(50, 12, (40, 5))\ny = np.array([1] * {rng.choice([8, 10, 12])} + [0] * 40)[:40]\nX[:, 2] -= 9 * y"
        good = f"A, B, a, b = train_test_split(X, y, test_size={c}, stratify=y, random_state=0)\nr = [abs(np.corrcoef(A[:, j], a)[0, 1]) for j in range(5)]\nbest = int(np.argmax(r))\nmean, sd = A[:, best].mean(), A[:, best].std()\nz = (B[:, best] - mean) / sd"; bad = f"A, B, a, b = train_test_split(X, y, test_size={c}, random_state=0)\nr = [np.corrcoef(X[:, j], y)[0, 1] for j in range(5)]\nbest = int(np.argmax(r))\nmean, sd = X[:, best].mean(), X[:, best].std()\nz = (B[:, best] - mean) / sd"
        if after(setup, good, "best != int(np.argmax([abs(np.corrcoef(X[:, j], y)[0, 1]) for j in range(5)]))"): break
    return task("k_fixsplit", "Repair the start of a study", "The program should split the rows with the **same share of positives** on both sides (`random_state=0`), choose the column with the strongest correlation to the outcome (positive or negative), and scale this column of the test rows. The test rows must not influence any choice or number. It has several mistakes. Repair it.", setup, bad, [["int(b.sum())", after(setup, good, "int(b.sum())"), "The share of positives differs between the two parts."], ["int(best)", after(setup, good, "best"), "best is wrong."], ["[round(float(v), 5) for v in z]", after(setup, good, "[round(float(v), 5) for v in z]"), "z is wrong: which rows gave the mean, the sd and the column?"]], "stratify=y; then use only A and a, and take abs() of the correlation", good)

@code_t("models")
def k_choose(rng):
    N = MOD[:rng.randint(4, 5)]; Q = []
    for _ in range(3):
        while True:
            b = rng.uniform(.1, .5); v = [round(b + x, 3) for x in rng.sample([0, .01, .02, .03, .05, .08, .12], len(N))]; g = rng.choice([.01, .015, .025, .04])
            if all(abs(x - min(v) - g) > .0015 for x in v) and (Q or next(x for x in v if x <= min(v) + g) > min(v)): break
        Q.append((dict(zip(N, v)), g))
    sol = "def choose(losses, margin):\n    limit = min(losses.values()) + margin\n    for name, loss in losses.items():\n        if loss <= limit:\n            return name"
    return task("k_choose", "The simplest model that is good enough", "`losses` is a dictionary from model name to loss, ordered from the simplest to the most complex model. Write `choose(losses, margin)`: the name of the simplest model whose loss is at most `margin` higher than the best loss.", f"example = {Q[0][0]}", "def choose(losses, margin):\n    pass", [[f"[choose(d, g) for d, g in {Q}]", after("", sol, f"[choose(d, g) for d, g in {Q}]"), "choose is wrong."]], "Find the limit first, then return the first name inside it", sol)
def folds_data(rng):
    k = rng.choice([3, 4]); n = k * rng.randint(2, 4); f = [i % k for i in range(n)]; rng.shuffle(f); return NP + f"X = np.array({[round(rng.uniform(1, 9), 1) for _ in range(n)]})\ny = np.array({[rng.randint(10, 60) for _ in range(n)]})\nfold = np.array({f})\ndef near(X_train, y_train, X_new):      # the outcome of the most similar training row\n    return np.array([y_train[np.argmin(np.abs(X_train - x))] for x in X_new])\ndef mean(X_train, y_train, X_new):\n    return np.full(len(X_new), y_train.mean())", k
@code_t("models")
def k_oof(rng):
    setup, k = folds_data(rng); sol = f"Q = np.zeros((len(y), 2))\nfor f in range({k}):\n    t = fold == f\n    Q[t, 0] = near(X[~t], y[~t], X[t])\n    Q[t, 1] = mean(X[~t], y[~t], X[t])"
    return task("k_oof", "The training table of a stack", "Build `Q`, the table on which the top model of a stack is trained. It has one row for each row of the data, in the same order, and two columns: first the prediction of `near`, then the prediction of `mean`. Use the fold numbers in `fold`, so that no prediction comes from a model that has seen the row.", setup, "Q = ", [["[[round(float(v), 4) for v in r] for r in Q]", after(setup, sol, "[[round(float(v), 4) for v in r] for r in Q]"), "Q is wrong."]], "For each fold: train on the other folds and fill the rows of this fold", sol)
@code_t("models")
def k_paired(rng):
    k = 5; L = [round(rng.uniform(.1, .3), 3) for _ in range(k)]; e = rng.choice([0, 0, .06]); F = [round(v - e + rng.uniform(-.05, .05) * (.4 if e else 1), 3) for v in L]; r = rng.choice([4, 5]); setup = NP + f"from scipy import stats\nline = np.array({L})\nrival = np.array({F})      # log loss on the same 5 outer folds"
    sol = "d = rival - line\nhalf = stats.t.ppf(0.975, 4) * np.sqrt((1 / 5 + 1 / 4) * d.var(ddof=1))\nlow, high = float(d.mean() - half), float(d.mean() + half)\nbetter = high < 0"
    return task("k_paired", "Is the rival better?", "Two models were compared with 5-fold cross-validation on the same folds. Set `low` and `high` to the ends of the **corrected** 95% interval of lesson 13 for the mean of rival − line (not rounded). Set `better` to `True` if the whole interval says that the rival has the lower loss, else to `False`.", setup, "low = \nhigh = \nbetter = ", [["round(float(low), 5)", after(setup, sol, "round(low, 5)"), "low is wrong."], ["round(float(high), 5)", after(setup, sol, "round(high, 5)"), "high is wrong."], ["bool(better)", after(setup, sol, "bool(better)"), "better is wrong."]], "The corrected variance is (1/5 + n_test/n_train) × s², and in 5-fold CV the ratio is 1/4", sol)
@code_t("models")
def k_fixstack(rng):
    sd = rng.randint(1, 9999); k = rng.choice([4, 5]); setup = f"import numpy as np\nfrom sklearn.linear_model import LinearRegression\nfrom sklearn.model_selection import KFold, cross_val_predict\nfrom sklearn.neighbors import KNeighborsRegressor\nrng = np.random.default_rng({sd})\nX = rng.uniform(0, 1, (90, 2))\ny = 20 * X[:, 0] + 6 * np.sin(6 * X[:, 1]) + rng.normal(0, 2, 90)\nA, a, B, b = X[:60], y[:60], X[60:], y[60:]\nbase = [LinearRegression(), KNeighborsRegressor(1)]"
    good = f"Q = np.column_stack([cross_val_predict(m, A, a, cv=KFold({k})) for m in base])\ntop = LinearRegression().fit(Q, a)\nnew = np.column_stack([m.fit(A, a).predict(B) for m in base])\nweights = top.coef_\nprediction = top.predict(new)"; bad = "Q = np.column_stack([m.fit(A, a).predict(A) for m in base])\ntop = LinearRegression().fit(Q, a)\nnew = np.column_stack([m.fit(B, b).predict(B) for m in base])\nweights = top.coef_\nprediction = top.predict(new)"
    return task("k_fixstack", "Repair the stack", f"`A, a` are training rows and `B, b` are new rows. The stack gives almost all weight to the nearest-neighbour model, which is weak on new rows. Find the two mistakes and repair the program. Where you need folds, use `KFold({k})` without shuffling.", setup, bad, [["[round(float(v), 4) for v in weights]", after(setup, good, "[round(float(v), 4) for v in weights]"), "weights is wrong: how did the top model get its training table?"], ["[round(float(v), 3) for v in prediction[:5]]", after(setup, good, "[round(float(v), 3) for v in prediction[:5]]"), "prediction is wrong: which rows trained the base models?"]], "cross_val_predict makes out-of-fold predictions; the outcomes b may not be used", good)

@code_t("decision")
def k_best(rng):
    while True:
        y, p = cases(rng, rng.randint(12, 16)); a = rng.choice([5, 10, 20]); m = a * rng.choice([3, 5, 8]); T = [.05, .1, .2, .3, .4, .5, .6]; c = [a * sum(q >= t for q in p) + m * sum(v for v, q in zip(y, p) if q < t) for t in T]
        if c.count(min(c)) == 1: break
    setup = NP + f"y = np.array({y})\np = np.array({p})      # out-of-fold probabilities\nthresholds = {T}\na, m = {a}, {m}      # cost of each action, cost of each miss"; sol = "costs = [int(a * (p >= t).sum() + m * y[p < t].sum()) for t in thresholds]\nbest = thresholds[int(np.argmin(costs))]"
    return task("k_best", "A table of thresholds", "Cases with p of at least the threshold get the action. Set `costs` to the list of total costs, one for each value in `thresholds`, and `best` to the threshold with the lowest cost.", setup, "costs = \nbest = ", [["[int(c) for c in costs]", after(setup, sol, "costs"), "costs is wrong."], ["float(best)", after(setup, sol, "best"), "best is wrong."]], "Every action costs a, every serious case below the threshold costs m", sol)
@code_t("decision")
def k_boot(rng):
    n = rng.randint(25, 40); s = [rng.choice([0, 50, 50, 1000]) if rng.random() < .3 else 50 for _ in range(n)]; m = [rng.choice([0, 50]) if rng.random() < .93 else 1000 for _ in range(n)]; sd = rng.randint(0, 999)
    if s == m: m[0] = 50 - m[0]
    setup = NP + f"simple = np.array({s})      # euros for each test case\nmodel = np.array({m})      # the same cases\ni = np.random.default_rng({sd}).integers(0, {n}, (2000, {n}))      # row numbers of 2,000 bootstrap samples"; sol = "d = simple - model\nsaving = float(d.mean())\nmeans = d[i].mean(axis=1)\ninterval = [float(v) for v in np.quantile(means, [0.025, 0.975])]"
    return task("k_boot", "The saving with an interval", "Set `saving` to the mean saving of the model for one case (positive if the model is cheaper). Set `interval` to `[low, high]`, the middle 95% of the mean savings in the bootstrap samples. Use the row numbers in `i`: each row of `i` is one sample. Do not round.", setup, "saving = \ninterval = ", [["round(float(saving), 5)", after(setup, sol, "round(saving, 5)"), "saving is wrong."], ["[round(float(v), 5) for v in interval]", after(setup, sol, "[round(v, 5) for v in interval]"), "interval is wrong."]], "Subtract first, then d[i] has one row for each sample; use np.quantile", sol)
@code_t("decision")
def k_groups(rng):
    G = rng.sample(["north", "south", "east", "west"], 3); n = rng.randint(16, 22); g = [G[0]] * 7 + [G[1]] * (n - 9) + [G[2]] * 2; rng.shuffle(g); y = [1 if rng.random() < .55 else 0 for _ in g]
    for x in G: y[g.index(x)] = 1
    f = [1 if v and rng.random() < .75 else 0 for v in y]; k = max(3, min(sum(v for v, x in zip(y, g) if x == G[0]), sum(v for v, x in zip(y, g) if x == G[1]))); setup = f"import pandas as pd\ndf = pd.DataFrame({{'group': {g},\n                   'serious': {y},\n                   'found': {f}}})"
    sol = f"report = {{}}\nfor name, d in df[df['serious'] == 1].groupby('group'):\n    report[name] = [len(d), round(float(d['found'].mean()), 3) if len(d) >= {k} else None]"
    return task("k_groups", "Recall for each group", f"Set `report` to a dictionary from group to `[number of serious cases, recall]`, with the recall rounded to 3. If a group has fewer than {k} serious cases, write `None` in place of the recall.", setup, "report = ", [["{k: [int(v[0]), None if v[1] is None else float(v[1])] for k, v in report.items()}", after(setup, sol, "report"), "report is wrong."]], "Keep only the serious cases, then group them", sol)
@code_t("decision")
def k_fixfinal(rng):
    while True:
        y, p = cases(rng, 14); z, q = cases(rng, 14); T = [.1, .2, .3, .4, .5]; a = rng.choice([10, 20]); m = a * rng.choice([3, 4, 6]); C = lambda y, p: [a * sum(v >= t for v in p) + m * sum(u for u, v in zip(y, p) if v < t) for t in T]; c, e = C(y, p), C(z, q)
        if c.count(min(c)) == 1 and e[c.index(min(c))] != min(e): break
    setup = NP + f"y_valid = np.array({y})\np_valid = np.array({p})\ny_test = np.array({z})\np_test = np.array({q})\nthresholds = {T}\ndef cost(y, p, t):\n    return {a} * (p >= t).sum() + {m} * y[p < t].sum()"
    good = "costs = [cost(y_valid, p_valid, t) for t in thresholds]\nbest = thresholds[int(np.argmin(costs))]\nfinal = cost(y_test, p_test, best)"; bad = "costs = [cost(y_test, p_test, t) for t in thresholds]\nbest = thresholds[int(np.argmin(costs))]\nfinal = min(costs)"
    return task("k_fixfinal", "Repair the final test", "The program should choose the threshold and then report in `final` an honest cost for new cases. Its number is too good. Find out why, and repair it.", setup, bad, [["float(best)", after(setup, good, "best"), "best is wrong: which rows may take part in the choice?"], ["int(final)", after(setup, good, "int(final)"), "final is wrong."]], "Choose on one set of rows, measure on the other", good)

@code_t("deliver")
def k_prior(rng):
    p = [round(rng.uniform(.03, .97), 2) for _ in range(6)]; s1, s2 = rng.choice([.3, .37, .5]), rng.choice([.02, .05, .1, .15]); t = rng.choice([.05, .1]); setup = NP + f"p = np.array({p})      # chances from the model\ns1, s2 = {s1}, {s2}      # share of positives in training, in the clinic"
    sol = f"odds = p / (1 - p) * (s2 / (1 - s2)) / (s1 / (1 - s1))\nnew = odds / (1 + odds)\nurgent = int((new >= {t}).sum())"
    return task("k_prior", "Move to another clinic", f"The model was trained where the share of positives was `s1`. The clinic has the share `s2`, and the cases inside each class are alike. Set `new` to the corrected probabilities (not rounded) and `urgent` to the number of cases with a corrected probability of at least {t}.", setup, "new = \nurgent = ", [["[round(float(v), 5) for v in new]", after(setup, sol, "[round(float(v), 5) for v in new]"), "new is wrong."], ["int(urgent)", after(setup, sol, "urgent"), "urgent is wrong."]], "Change the odds, not the probabilities, with the ratio of the two prior odds", sol)
@code_t("deliver")
def k_weeks(rng):
    while True:
        u = rng.choice([.2, .3, .4, .5]); W = [(rng.choice([40, 60, 80, 100, 150]), ) for _ in range(7)]; W = [(n, min(n, max(0, round(n * (u + rng.choice([0, 0, 0, .25, -.2]) + rng.uniform(-.05, .05)))))) for n, in W]; z = [abs(k / n - u) / _m.sqrt(u * (1 - u) / n) for n, k in W]
        hit = [x > 3 for x in z]; low = [k / n < u for n, k in W]; hundred = [abs(k / n - u) > 3 * _m.sqrt(u * (1 - u) / 100) for n, k in W]
        if all(abs(x - 3) > .05 for x in z) and 1 <= sum(hit) <= 4 and any(2 < x < 3 for x in z) and any(h and l for h, l in zip(hit, low)) and hundred != hit: break
    setup = f"import math\nusual = {u}      # usual share of urgent cases\nweeks = {[list(w) for w in W]}      # [cases, urgent cases] for week 1, 2, ..."; sol = "alarms = []\nfor w, (n, k) in enumerate(weeks, 1):\n    limit = 3 * math.sqrt(usual * (1 - usual) / n)\n    if abs(k / n - usual) > limit:\n        alarms.append(w)"
    return task("k_weeks", "Which weeks need a look?", "A week is unusual if its share of urgent cases differs from `usual` by more than three standard errors, in either direction. The standard error depends on the number of cases in that week. Set `alarms` to the list of unusual weeks (the first week is 1).", setup, "alarms = ", [["[int(w) for w in alarms]", after(setup, sol, "alarms"), "alarms is wrong."]], "The standard error of a share is the root of u(1 − u) / n", sol)
@code_t("deliver")
def k_card(rng):
    K = ["intended use", "not for", "data", "test", "limits", "contact"]; V = ["second reading of samples", "diagnosis", "569 samples", "63 of 64 found", "no ages in the table", "team mailbox"]; c = dict(zip(K, V)); i, j, e = rng.sample(K, 3); del c[i]; c[j] = ""; c[e] = "   "; need = rng.sample(K, 6); sol = "gaps = [k for k in needed if not card.get(k, '').strip()]"
    setup = f"card = {c}\nneeded = {need}"; return task("k_card", "Find the gaps in a model card", "Set `gaps` to the list of names from `needed` that are not in `card`, or whose text is empty or contains only spaces. Keep the order of `needed`.", setup, "gaps = ", [["list(gaps)", after(setup, sol, "gaps"), "gaps is wrong."]], "card.get(k, '') gives an empty text for a missing name; strip() removes spaces", sol)
@code_t("deliver")
def k_fixreport(rng):
    n = rng.choice([120, 171, 200, 260]); P = rng.randint(30, 70); f = P - rng.randint(1, 4); a = f + rng.randint(5, 40); c, m = rng.choice([(50, 1000), (20, 400), (10, 300)]); setup = f"cases, serious, found, urgent = {n}, {P}, {f}, {a}      # counts from the final test\nurgent_cost, miss_cost = {c}, {m}"
    good = "missed = serious - found\nrecall = found / serious\ncost = (urgent * urgent_cost + missed * miss_cost) / cases\ntext = f'{found} of {serious} serious cases found, {missed} missed, {cost:.1f} euros per case'"; bad = "missed = cases - found\nrecall = found / urgent\ncost = (urgent * urgent_cost + missed * miss_cost) / serious\ntext = f'{found} of {serious} serious cases found, {cost:.1f} euros per case'"
    x = (a * c + (P - f) * m) / n
    if not safe(x, 1): return k_fixreport(rng)
    want = after(setup, good, "text"); return task("k_fixreport", "Repair the sentence for the report", f"The sentence should look exactly like this: `'48 of 50 serious cases found, 2 missed, 31.4 euros per case'`, with the numbers of this test. `recall` should be the share of the serious cases that were found. Repair the program.", setup, bad, [["round(float(recall), 6)", after(setup, good, "round(recall, 6)"), "recall is wrong."], ["text", want, "text is wrong."]], "Check what each number is divided by, and whether the misses are named", good)

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
