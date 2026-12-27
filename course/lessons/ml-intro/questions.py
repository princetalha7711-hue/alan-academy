# Machine Learning lesson 1 (what machine learning is): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

PD = "import numpy as np\nimport pandas as pd\n"
def ev(setup, expr): return eval(run(setup, expr))
def pick(rng, a, pool): return [o for o in rng.sample(pool, len(pool)) if o != a]
def noisy(rng, n, lo, hi, cut, flips):
    """n different values and 0/1 labels: 1 above cut, with a few labels turned round."""
    x = rng.sample(range(lo, hi), n)
    if not any(v > cut for v in x): x[0] = hi
    if not any(v <= cut for v in x): x[1] = lo - 1
    y = [int(v > cut) for v in x]
    for i in rng.sample(range(n), flips): y[i] = 1 - y[i]
    if len(set(y)) == 1: y[0] = 1 - y[0]
    return x, y
CASES = [("milk tanks", "temp", "spoiled"), ("deliveries", "km", "late"), ("gym members", "days_away", "left"), ("pumps", "heat", "repair"), ("appointments", "wait_days", "missed")]

# ---------------- multiple choice ----------------
@mcq_t("idea")
def m_when(rng):
    good = rng.choice(["Finding cracks in photos of bridges", "Turning recorded speech into text", "Guessing which parcels will be late", "Noticing strange card payments"])
    bad = rng.sample(["Adding 20% tax to an invoice", "Sorting 5,000 customer names from A to Z", "Refusing drivers below the legal age", "Adding up the hours on a time sheet", "Changing kilometres into miles"], 3)
    return finish(rng, "m_when", "Which task fits **machine learning** better than a rule written by hand?", "", good, bad, "The other tasks have a known, exact rule. This one has examples, but nobody can write down the full rule.")
@mcq_t("idea")
def m_label(rng):
    goal, lab, feats = rng.choice([("whether a flat will be rented within 30 days", "rented within 30 days", ["rent", "distance to the centre", "number of rooms"]), ("how many litres a cow gives tomorrow", "litres tomorrow", ["age of the cow", "litres today", "kind of feed"]),
                                   ("whether a member will leave the gym", "left the gym", ["visits last month", "age", "months of membership"]), ("how long a bus trip takes", "minutes of the trip", ["distance", "time of day", "number of stops"])])
    if rng.random() < .5: return finish(rng, "m_label", f"A model predicts **{goal}**. Which column is the label?", "", lab, feats, "The label is the answer that the model should predict. The other columns are features.")
    f = rng.choice(feats); return finish(rng, "m_label", f"A model predicts **{goal}**. What is the column “{f}”?", "", "A feature", ["The label", "A parameter", "The baseline"], "It is known before the prediction and helps to make it, so it is a feature.")
@mcq_t("idea")
def m_future(rng):
    q, bad, ok = rng.choice([("on the day of the application, whether a loan will be repaid", "number of late payments on this loan", ["monthly income", "size of the loan the customer asks for", "years in the present job"]), ("when an order is placed, whether it will be returned", "date of the refund", ["price of the order before delivery costs", "number of items", "country of the customer"]),
                             ("when a patient books, whether the patient will miss the visit", "reason given for missing the visit", ["number of days from the booking to the visit", "age of the patient", "visits missed last year"]), ("before a match, which team will win", "goals in the second half", ["goals in the last five matches of the team", "days of rest", "home or away"])])
    return finish(rng, "m_future", f"You predict, {q}. Which column can **not** be a feature?", "", bad, ok, "It is only known after the prediction is needed, so it would be a leak.")
@mcq_t("idea")
def m_rate(rng):
    r, k = rng.randint(3, 9), rng.randint(4, 15); w, u, o = rng.choice([("kilometres", "minutes", "delivery"), ("square metres", "euros", "cleaning job"), ("boxes", "seconds", "packing job")])
    if rng.random() < .5: return finish(rng, "m_rate", f"A model says: {u} = rate × {w}. Training found rate = {r}. What does it predict for a {o} with {k} {w}?", "", f"{r * k} {u}", [f"{r + k} {u}", f"{r * k + r} {u}", f"{k} {u}"], f"{r} × {k} = {r * k}.")
    return finish(rng, "m_rate", f"A model says: {u} = rate × {w}. Training found rate = {r}. What is the rate?", "", "A parameter", ["A feature", "A label", "A test score"], "It is a number inside the model that training finds from the examples.")
@mcq_t("kinds")
def m_kind(rng):
    s, a = rng.choice([("the price of a used car", "Regression"), ("the minutes until a taxi arrives", "Regression"), ("the litres of water a field needs", "Regression"), ("whether a card payment is fraud", "Classification"), ("which of five departments should get a letter", "Classification"), ("whether a pump will need a repair", "Classification"),
                       ("typical groups among shoppers, with no groups known", "Clustering"), ("groups of similar songs, with no names given", "Clustering"), ("which moves pay in a game, learned only from wins and losses", "Reinforcement learning")])
    return finish(rng, "m_kind", f"A project wants to find **{s}**. What kind of task is it?", "", a, pick(rng, a, ["Regression", "Classification", "Clustering", "Reinforcement learning"]), "Amount: regression. Category: classification. No labels: clustering. Actions and rewards: reinforcement learning.")
@mcq_t("kinds")
def m_codes(rng):
    s, c = rng.choice([("1 = bus, 2 = tram, 3 = train", "tram"), ("1 = cash, 2 = card, 3 = transfer", "card"), ("1 = wheat, 2 = maize, 3 = rice", "maize"), ("1 = football, 2 = tennis, 3 = golf", "tennis")])
    return finish(rng, "m_codes", f"A label is stored as {s}. Which kind of task is it, and why?", "", "Classification: the numbers are only names", ["Regression: the label is stored as a number", f"Regression: {c} lies between the other two", "Clustering: there are exactly three groups to find"], "The distance between the codes has no meaning.")
@mcq_t("kinds")
def m_super(rng):
    t = rng.choice(["5,000 photos of leaves, each marked healthy or sick by a farmer", "3,000 old loans, each marked repaid or not repaid", "800 homes with their size and last year's energy use", "2,000 phone calls, each marked with the topic"]); u = rng.choice(["5,000 photos of leaves without any notes", "3,000 customers and what they bought", "800 homes with only their size and age", "2,000 unsorted phone calls"])
    sup = rng.random() < .5; q = t if sup else u
    return finish(rng, "m_super", f"You have {q}. You want to learn from exactly this table. Which kind of learning fits?", "" , "Supervised, there are labels" if sup else "Unsupervised, there are no labels", ["Unsupervised, there are no labels" if sup else "Supervised, there are labels", "Reinforcement, there are rewards", "None, a table needs at least a million rows"], "Known answers for the examples make it supervised. Without them it is unsupervised.")
@mcq_t("kinds")
def m_group(rng):
    v = sorted(rng.sample(range(1, 9), 3)) + sorted(rng.sample(range(20, 32), 3)); d = [b - a for a, b in zip(v, v[1:])]
    return finish(rng, "m_group", f"Members visit {', '.join(map(str, v))} times a month. You split them into two groups at the **largest gap**. Where is the cut?", "", f"Between {v[2]} and {v[3]}", [f"Between {v[1]} and {v[2]}", f"Between {v[3]} and {v[4]}", f"Between {v[0]} and {v[1]}"], f"The gaps are {', '.join(map(str, d))}. The largest is {max(d)}.")
@mcq_t("first")
def m_pred(rng):
    w, f, l = rng.choice(CASES); t = rng.randint(10, 40) + .5; x = rng.sample([round(t) - 7, round(t) - 3, round(t) + 4, round(t) + 9], 3); p = [int(v > t) for v in x]
    def s(a): return "[" + ", ".join(map(str, a)) + "]"
    return finish(rng, "m_pred", f"A model predicts `{l}` = 1 if `{f}` > {t}. What does it return for the values {x[0]}, {x[1]} and {x[2]}?", "", s(p), [s([1 - v for v in p]), s([p[0], p[1], 1 - p[2]]), s([1 - p[0], p[1], p[2]])], "Compare each value with the threshold: greater gives 1, otherwise 0.")
@mcq_t("first")
def m_acc(rng):
    n = rng.choice([20, 25, 40, 50, 80, 200]); w = rng.randint(2, n // 4); r = n - w
    return finish(rng, "m_acc", f"A model is wrong for {w} of {n} test cases. What is its accuracy?", "", f"{r / n:.3f}", [f"{w / n:.3f}", f"{w / r:.3f}", f"{(r - w) / n:.3f}", f"{(r - 1) / n:.3f}"], f"Right ÷ all = {r} / {n}.")
@mcq_t("first")
def m_shape(rng):
    n, k = rng.choice([80, 120, 450, 600]), rng.randint(2, 7)
    if rng.random() < .5: return finish(rng, "m_shape", f"You have {n} examples and {k} features. Which shape must `X` have for scikit-learn?", "", f"({n}, {k})", [f"({k}, {n})", f"({n * k},)", f"({n},)"], "Rows are examples, columns are features.")
    c = rng.choice(["temp", "km", "age", "price"])
    return finish(rng, "m_shape", f"`model.fit(df['{c}'], y)` fails with “Expected 2D array”. Which call works?", "", f"`model.fit(df[['{c}']], y)`", [f"`model.fit(df['{c}'].tolist(), y)`", f"`model.fit(y, df['{c}'])`", f"`model.fit(df['{c}'].round(), y)`"], "X must be a table. Two pairs of brackets keep one column as a table.")
@mcq_t("first")
def m_steps(rng):
    q, a = rng.choice([("learns the parameters from old cases", "`fit`"), ("gives answers for new cases without labels", "`predict`"), ("compares the answers with known labels", "`score`")])
    return finish(rng, "m_steps", f"Which scikit-learn method **{q}**?", "", a, pick(rng, a, ["`fit`", "`predict`", "`score`", "`reshape`"]), "fit learns, predict answers, score measures.")
@mcq_t("honest")
def m_over(rng):
    good = rng.randint(78, 84); kind = rng.choice(["over", "fine"]); tr, te = (rng.randint(97, 100), rng.randint(58, 68)) if kind == "over" else (good, good - 1)
    o = {"over": "It memorised accidents of the training data", "fine": "It does about as well on new cases"}; a = o[kind]
    return finish(rng, "m_over", f"A model is right for {tr}% of the training cases and {te}% of the test cases. What does this show?", "", a, [o["fine" if kind == "over" else "over"], "Its test set was used for training", "It is ready for use, whatever the baseline is"], "Compare the two scores: a large gap means overfitting, a small one means that it generalises.")
@mcq_t("honest")
def m_base(rng):
    p = rng.choice([85, 90, 92, 95, 97]); th = rng.choice([("parcels", "arrive on time"), ("payments", "are normal"), ("machines", "run without a fault"), ("patients", "come to their visit")])
    return finish(rng, "m_base", f"{p}% of {th[0]} {th[1]}. A model that must find the others has {p}% accuracy. What is a fair first judgement?", "", "It is no better than the baseline", [f"It finds {p}% of the rare cases", "It is excellent, since the accuracy is high", "It has overfitted, since the accuracy is high"], f"Always giving the common answer already reaches {p}%.")
@mcq_t("honest")
def m_size(rng):
    n, s = rng.choice([200, 400, 600, 1000, 1200]), rng.choice([.2, .25, .3]); k = round(n * s)
    return finish(rng, "m_size", f"You split {n} rows with `test_size={s}`. How many rows does the model learn from?", "", f"{n - k}", [f"{k}", f"{n}", f"{n - 2 * k}"], f"{k} rows are hidden, {n - k} remain for training.")
@mcq_t("honest")
def m_split(rng):
    s, a = rng.choice([("forecast next month's energy use", "Train on early months, test on the latest"), ("predict tomorrow's visitors", "Train on early months, test on the latest"), ("sort photos of fruit taken on one day", "Mix the rows, then hide a quarter"), ("price flats from one single week", "Mix the rows, then hide a quarter")])
    return finish(rng, "m_split", f"A model will **{s}**. Which test fits best?", "", a, pick(rng, a, ["Train on early months, test on the latest", "Mix the rows, then hide a quarter"]) + ["Train and test on the same rows, to use all data", "Hide only the rows that look easy to predict"], "The test must look like real use. When the model predicts the future, the test rows must be later.")
@mcq_t("workflow")
def m_first(rng):
    w = rng.choice(["Find which shops will run out of bread", "Tell us which students need help", "Predict which buses will break down", "Predict which members will leave"])
    return finish(rng, "m_first", f"A manager says: “{w}.” What should you settle first?", "", "Who will do what with the prediction", ["Which model is the most modern one", "How many features the table has", "Which computer the training will run on"], "Without an action, the best prediction changes nothing.")
@mcq_t("workflow")
def m_nomL(rng):
    s, a = rng.choice([("The rule is written in the tax law", "Write the rule as code"), ("There are only 12 past cases", "Collect more examples first"), ("Nobody could act on the prediction", "Do not build the model"), ("You must know whether a new price causes more sales", "Run an experiment")])
    return finish(rng, "m_nomL", f"**{s}.** What fits better than training a model now?", "", a, pick(rng, a, ["Write the rule as code", "Collect more examples first", "Do not build the model", "Run an experiment"]), "Machine learning needs an unknown rule, enough examples and an action. It does not show causes by itself.")
@mcq_t("workflow")
def m_value(rng):
    f, g, c, k = rng.randint(4, 15) * 10, rng.choice([20, 30, 40]), rng.choice([2, 3, 4]), rng.randint(2, 6) * 100; r = rng.choice([200, 300, 500]); v = f * g - k * c - r
    return finish(rng, "m_value", f"A model leads to {k} calls a month at {c} euros each. They keep {f} customers, worth {g} euros each. Running it costs {r} euros. What is its monthly value?", "", f"{v:,} euros", [f"{f * g:,} euros", f"{f * g - k * c:,} euros", f"{f * g - r:,} euros"], f"{f} × {g} − {k} × {c} − {r} = {v}.")
@mcq_t("workflow")
def m_drift(rng):
    s, a = rng.choice([("was good for a year and became worse after the prices changed", "Drift"), ("has 99% in the test because a column is filled in after the result", "Data leakage"), ("is right for 100% of the training rows and 61% of new rows", "Overfitting"), ("is right for 94% of men and 71% of women", "Unequal errors between groups")])
    return finish(rng, "m_drift", f"A model **{s}**. What is the name of this problem?", "", a, pick(rng, a, ["Drift", "Data leakage", "Overfitting", "Unequal errors between groups"]), "Drift: the world changed. Leakage: information from after the result. Overfitting: accidents were learned. Unequal errors: check each group.")

# ---------------- coding ----------------
@code_t("idea")
def k_xy(rng):
    n = rng.randint(6, 9); cols, lab = rng.choice([(["rent", "km", "photos"], "fast"), (["price", "items", "weight"], "returned"), (["age", "visits", "months"], "left")])
    d = {c: [rng.randint(1, 60) for _ in range(n)] for c in cols}; d[lab] = [rng.randint(0, 1) for _ in range(n)]; d[lab][0] = 1; d[lab][1] = 0
    setup = PD + f"df = pd.DataFrame({d})"
    return task("k_xy", "Features and label", f"The label is `{lab}`; all other columns are features. Set `X` to the table of features, `y` to the label column and `share` to the share of rows with label 1, rounded to 3.", setup, "X = \ny = \nshare = ",
                [["[X.shape[0], X.shape[1], sorted(X.columns)]", [n, 3, sorted(cols)], "X is wrong: it needs all rows and only the features."], ["[int(v) for v in y]", d[lab], "y is wrong."], ["float(share)", ev(setup, f"float(round(df['{lab}'].mean(), 3))"), "share is wrong."]],
                f"df.drop(columns='{lab}')", f"X = df.drop(columns='{lab}')\ny = df['{lab}']\nshare = round(y.mean(), 3)")
@code_t("idea")
def k_rate(rng):
    n = rng.randint(5, 8); r = rng.choice([3, 4, 5, 6]); km = rng.sample(range(2, 20), n); m = [r * k + rng.randint(-3, 3) for k in km]; q = rng.randint(21, 40)
    setup = PD + f"km = np.array({km})\nminutes = np.array({m})\nrates = [{', '.join(str(v) for v in range(1, 10))}]"
    e = "[float(np.abs(minutes - r * km).mean()) for r in rates]"
    return task("k_rate", "Learn one number", f"The model is minutes = rate × km. For each value in `rates`, find the average size of the error (ignore the sign). Set `best` to the rate with the smallest average error (the smaller rate if two are equal), and `guess` to the prediction for {q} km.", setup, "best = \nguess = ",
                [["int(best)", ev(setup, f"rates[int(np.argmin({e}))]"), "best is wrong."], ["int(guess)", ev(setup, f"rates[int(np.argmin({e}))] * {q}"), "guess is wrong."]], "np.abs(minutes - r * km).mean()", f"errors = [np.abs(minutes - r * km).mean() for r in rates]\nbest = rates[int(np.argmin(errors))]\nguess = best * {q}")
@code_t("idea")
def k_limit(rng):
    n = rng.randint(9, 13); x, y = noisy(rng, n, 1, 25, rng.randint(7, 17), 1)
    setup = PD + f"days = np.array({x})\nrefused = np.array({y})"
    e = "[int(((days > d).astype(int) != refused).sum()) for d in range(0, 26)]"
    return task("k_limit", "Learn a limit from examples", "The rule is: predict 1 if `days` is greater than the limit, otherwise 0. Try every whole limit from 0 to 25. Set `mistakes` to the list of the 26 mistake counts and `limit` to the limit with the fewest mistakes (the smallest one if several are equal).", setup, "mistakes = \nlimit = ",
                [["[int(v) for v in mistakes]", ev(setup, e), "mistakes is wrong."], ["int(limit)", ev(setup, f"int(np.argmin({e}))"), "limit is wrong."]], "((days > d).astype(int) != refused).sum()", "mistakes = [int(((days > d).astype(int) != refused).sum()) for d in range(26)]\nlimit = mistakes.index(min(mistakes))")
@code_t("kinds")
def k_similar(rng):
    g, num, cat = rng.choice([("weather", "rides", "sold_out"), ("day_type", "visitors", "queue"), ("season", "energy", "alarm")]); a, b = {"weather": ("sun", "rain"), "day_type": ("weekend", "weekday"), "season": ("winter", "summer")}[g]; rows = [a] * 5 + [b] * 3; rng.shuffle(rows)
    v = [rng.randint(300, 500) if r == a else rng.randint(80, 220) for r in rows]; k1, k2 = rng.randint(3, 4), rng.randint(0, 1); ya = ["yes"] * k1 + ["no"] * (5 - k1); yb = ["yes"] * k2 + ["no"] * (3 - k2); rng.shuffle(ya); rng.shuffle(yb); c = [(ya if r == a else yb).pop() for r in rows]
    setup = PD + f"past = pd.DataFrame({{'{g}': {rows}, '{num}': {v}, '{cat}': {c}}})"
    return task("k_similar", "Two kinds of prediction", f"Use the smallest possible models. Set `amount` to a dictionary from each `{g}` to the mean of `{num}`, rounded to 1 (regression). Set `answer` to a dictionary from each `{g}` to the most common value of `{cat}` (classification).", setup, "amount = \nanswer = ",
                [["{k: float(x) for k, x in amount.items()}", ev(setup, f"{{k: float(x) for k, x in past.groupby('{g}')['{num}'].mean().round(1).items()}}"), "amount is wrong."], ["dict(answer)", ev(setup, f"past.groupby('{g}')['{cat}'].agg(lambda s: s.mode()[0]).to_dict()"), "answer is wrong."]],
                "groupby(...).mean() for amounts, s.mode()[0] for categories", f"p = past.groupby('{g}')\namount = p['{num}'].mean().round(1).to_dict()\nanswer = p['{cat}'].agg(lambda s: s.mode()[0]).to_dict()")
@code_t("kinds")
def k_gap(rng):
    lo = rng.sample(range(1, 11), rng.randint(3, 5)); hi = rng.sample(range(24, 36), rng.randint(3, 5)); v = lo + hi; rng.shuffle(v); setup = PD + f"visits = np.array({v})"
    s = sorted(v); g = [b - a for a, b in zip(s, s[1:])]; i = g.index(max(g))
    return task("k_gap", "Two groups without labels", "Sort the visits and find the largest gap between two neighbours. Set `cut` to the point halfway in this gap. Set `group` to a list with 0 or 1 for each member **in the original order**: 1 if the visits are greater than `cut`.", setup, "cut = \ngroup = ",
                [["float(cut)", (s[i] + s[i + 1]) / 2, "cut is wrong."], ["[int(x) for x in group]", [int(x > (s[i] + s[i + 1]) / 2) for x in v], "group is wrong."]], "s = np.sort(visits); i = np.diff(s).argmax()", "s = np.sort(visits)\ni = int(np.diff(s).argmax())\ncut = (s[i] + s[i + 1]) / 2\ngroup = (visits > cut).astype(int).tolist()")
@code_t("kinds")
def k_words(rng):
    t = f"the {rng.choice(['bus', 'nurse', 'train', 'farmer', 'driver'])} {rng.choice(['leaves', 'arrives', 'stops', 'waits'])} {rng.choice(['near', 'behind', 'at'])} the {rng.choice(['station', 'market', 'clinic', 'bridge'])} {rng.choice(['at noon', 'every day', 'after lunch', 'on Monday'])}"; k = rng.choice([1, 2, 3]); w = t.split()
    return task("k_words", "Labels from the text itself", f"Build examples for next-word prediction. Each feature is a text of {k} neighbouring word{'s' if k > 1 else ''} joined by spaces, and the label is the word that follows. Set `pairs` to the list of `(feature, label)` tuples, from left to right.", f"text = {t!r}", "pairs = ",
                [["[list(p) for p in pairs]", [[" ".join(w[i:i + k]), w[i + k]] for i in range(len(w) - k)], "pairs is wrong."]], f"for i in range(len(words) - {k})", f"words = text.split()\npairs = [(' '.join(words[i:i + {k}]), words[i + {k}]) for i in range(len(words) - {k})]")
@code_t("first")
def k_stump(rng):
    w, f, l = rng.choice(CASES); x, y = noisy(rng, rng.randint(7, 10), 10, 60, rng.randint(25, 45), rng.randint(1, 2)); setup = PD + f"{f} = np.array({x})\n{l} = np.array({y})"
    c = f"(lambda v: (v[1:] + v[:-1]) / 2)(np.unique({f}))"; m = f"[int((({f} > c).astype(int) != {l}).sum()) for c in {c}]"
    return task("k_stump", "Find the best threshold", f"The data describes {w}. Try the points halfway between neighbouring sorted values of `{f}`. The model predicts `{l}` = 1 if the value is greater than the threshold. Set `threshold` to the one with the fewest mistakes (the smallest one if several are equal) and `mistakes` to its number of mistakes.", setup, "threshold = \nmistakes = ",
                [["float(threshold)", ev(setup, f"float({c}[int(np.argmin({m}))])"), "threshold is wrong."], ["int(mistakes)", ev(setup, f"min({m})"), "mistakes is wrong."]], f"v = np.unique({f}); (v[1:] + v[:-1]) / 2",
                f"v = np.unique({f})\ncand = (v[1:] + v[:-1]) / 2\ncounts = [int((({f} > c).astype(int) != {l}).sum()) for c in cand]\nmistakes = min(counts)\nthreshold = cand[counts.index(mistakes)]")
@code_t("first")
def k_class(rng):
    w, f, l = rng.choice(CASES); t = rng.randint(20, 40) + .5; x, y = noisy(rng, 8, 10, 55, t, 2); e = rng.sample(range(5, 60), 4) + [t]
    return task("k_class", "Predict and score", f"Finish the model for {w}. `predict(x)` returns a list with 1 for each value **greater** than `self.threshold`, otherwise 0. `score(x, y)` returns the share of right predictions, rounded to 3.", "", "class Model:\n    def __init__(self, threshold):\n        self.threshold = threshold\n\n    def predict(self, x):\n        pass\n\n    def score(self, x, y):\n        pass",
                [[f"[int(v) for v in Model({t}).predict({e})]", [int(v > t) for v in e], "predict is wrong."], [f"float(Model({t}).score({x}, {y}))", round(sum(int(v > t) == b for v, b in zip(x, y)) / 8, 3), "score is wrong."]], "score can call self.predict(x)",
                "class Model:\n    def __init__(self, threshold):\n        self.threshold = threshold\n\n    def predict(self, x):\n        return [int(v > self.threshold) for v in x]\n\n    def score(self, x, y):\n        return round(sum(p == b for p, b in zip(self.predict(x), y)) / len(y), 3)")
@code_t("first")
def k_sklearn(rng):
    w, f, l = rng.choice(CASES); a = rng.sample(range(10, 30), 5); b = rng.sample(range(36, 60), 5); x = a + b; rng.shuffle(x); y = [int(v > 32) for v in x]; new = [rng.randint(5, 28), rng.randint(38, 70), rng.randint(5, 28)]; rng.shuffle(new)
    setup = PD + f"from sklearn.tree import DecisionTreeClassifier\ndf = pd.DataFrame({{'{f}': {x}, '{l}': {y}}})\nnew = pd.DataFrame({{'{f}': {new}}})"
    return task("k_sklearn", "Fit, predict, score", f"Fit a `DecisionTreeClassifier` with `max_depth=1` that predicts `{l}` from `{f}`. Set `threshold` to the limit it learned (`model.tree_.threshold[0]`), `answers` to the list of predictions for `new`, and `accuracy` to its score on `df`.", setup, "model = \nthreshold = \nanswers = \naccuracy = ",
                [["round(float(threshold), 2)", (max(a) + min(b)) / 2, "threshold is wrong."], ["[int(v) for v in answers]", [int(v > 32) for v in new], "answers is wrong."], ["float(accuracy)", 1.0, "accuracy is wrong."]], f"X must be a table: df[['{f}']]",
                f"model = DecisionTreeClassifier(max_depth=1).fit(df[['{f}']], df['{l}'])\nthreshold = model.tree_.threshold[0]\nanswers = model.predict(new[['{f}']]).tolist()\naccuracy = model.score(df[['{f}']], df['{l}'])")
@code_t("honest")
def k_split(rng):
    n = rng.randint(8, 14); s = rng.choice([.2, .25, .3, .4]); o = rng.sample(range(n), n); k = round(n * s); x = [rng.randint(10, 99) for _ in range(n)]
    return task("k_split", "Hide a part of the data", f"`order` holds the mixed row numbers. The first `round(n * {s})` of them are the test rows, the others are the training rows, where n is the number of rows. Set `train` and `test` to the lists of values from `data`, in the mixed order.", f"data = {x}\norder = {o}", "train = \ntest = ",
                [["list(test)", [x[i] for i in o[:k]], "test is wrong."], ["list(train)", [x[i] for i in o[k:]], "train is wrong."]], "k = round(len(data) * share); order[:k]", f"k = round(len(data) * {s})\ntest = [data[i] for i in order[:k]]\ntrain = [data[i] for i in order[k:]]")
@code_t("honest")
def k_base(rng):
    c = rng.choice([("on time", "late"), ("normal", "fraud"), ("stays", "leaves")]); a, b = rng.randint(7, 11), rng.randint(2, 5); tr = [c[0]] * a + [c[1]] * b; rng.shuffle(tr); te = [c[0]] * rng.randint(3, 6) + [c[1]] * rng.randint(2, 7); rng.shuffle(te); p = [t if rng.random() < .75 else c[1 - c.index(t)] for t in te]
    b0 = round(te.count(c[0]) / len(te), 3); m0 = round(sum(x == y for x, y in zip(p, te)) / len(te), 3)
    return task("k_base", "Better than the baseline?", "The baseline always predicts the most common label of `y_train`. Set `baseline` to its accuracy on `y_test` and `model` to the accuracy of `predicted`, both rounded to 3. Set `better` to True if the model's rounded accuracy is greater than the baseline's.", f"y_train = {tr}\ny_test = {te}\npredicted = {p}", "baseline = \nmodel = \nbetter = ",
                [["float(baseline)", b0, "baseline is wrong: take the common label from y_train."], ["float(model)", m0, "model is wrong."], ["bool(better)", m0 > b0, "better is wrong."]], "max(set(y_train), key=y_train.count)", "common = max(set(y_train), key=y_train.count)\nbaseline = round(y_test.count(common) / len(y_test), 3)\nmodel = round(sum(p == t for p, t in zip(predicted, y_test)) / len(y_test), 3)\nbetter = model > baseline")
@code_t("honest")
def k_memory(rng):
    n = 12; x = rng.sample(range(10, 60), n); lim = rng.randint(25, 45); y = [int((v > lim) != (rng.random() < .25)) for v in x]; k = 8; nx = x[k:-1] + [x[0]]; ny = y[k:-1] + [y[0]]
    mem = dict(zip(x[:k], y[:k])); a = round(sum(mem.get(v, 0) == b for v, b in zip(nx, ny)) / 4, 3); s = round(sum(int(v > lim) == b for v, b in zip(nx, ny)) / 4, 3)
    return task("k_memory", "Memory against a rule", f"Build `memory`, a dictionary from each value of `x_old` to its label in `y_old`. It answers 0 for values it does not know. Set `memory_score` to its accuracy on the new cases, and `rule_score` to the accuracy of the rule “1 if the value is greater than {lim}” on the new cases. Round both to 3.", f"x_old = {x[:k]}\ny_old = {y[:k]}\nx_new = {nx}\ny_new = {ny}", "memory = \nmemory_score = \nrule_score = ",
                [["[[int(k), int(v)] for k, v in sorted(memory.items())]", [[a_, b_] for a_, b_ in sorted(mem.items())], "memory is wrong."], ["float(memory_score)", a, "memory_score is wrong."], ["float(rule_score)", s, "rule_score is wrong."]], "memory.get(v, 0)", f"memory = dict(zip(x_old, y_old))\nmemory_score = round(sum(memory.get(v, 0) == t for v, t in zip(x_new, y_new)) / len(y_new), 3)\nrule_score = round(sum(int(v > {lim}) == t for v, t in zip(x_new, y_new)) / len(y_new), 3)")
@code_t("workflow")
def k_value(rng):
    g, c = rng.choice([20, 25, 40]), rng.choice([2, 3, 5]); v = rng.sample(range(2, 10), 3); p = {"nothing": [0, 0, 0], "simple rule": [v[0] * 100, v[0] * 100 * rng.choice([20, 25, 30]) // 100, 0], "model": [v[0] * 100, v[0] * 100 * rng.choice([32, 35, 40]) // 100, rng.choice([150, 500, 900, 2500])]}
    e = f"{{k: h * {g} - n * {c} - r for k, (n, h, r) in plans.items()}}"; setup = f"plans = {p}   # calls, customers kept, running cost"
    w = ev(setup, e); 
    if len(set(w.values())) < 3: p["model"][2] += 7; setup = f"plans = {p}   # calls, customers kept, running cost"; w = ev(setup, e)
    return task("k_value", "Is the model worth it?", f"Each call costs {c} euros and each customer kept is worth {g} euros. Set `value` to a dictionary from each plan to customers kept × {g} − calls × {c} − running cost, and `best` to the name of the plan with the highest value.", setup, "value = \nbest = ",
                [["{k: int(x) for k, x in value.items()}", w, "value is wrong."], ["best", max(w, key=w.get), "best is wrong."]], "for name, (calls, kept, running) in plans.items()", f"value = {{k: kept * {g} - calls * {c} - running for k, (calls, kept, running) in plans.items()}}\nbest = max(value, key=value.get)")
@code_t("workflow")
def k_groups(rng):
    names = rng.choice([["city", "village"], ["north", "south"], ["under 40", "40 and over"]]); g = [names[0]] * rng.randint(7, 9) + [names[1]] * rng.randint(4, 5); rng.shuffle(g); t = [rng.randint(0, 1) for _ in g]; w = {n: rng.sample([i for i, q in enumerate(g) if q == n], k) for n, k in zip(names, rng.choice([(1, 2), (1, 3), (3, 1)]))}; p = [1 - v if i in w[g[i]] else v for i, v in enumerate(t)]
    setup = PD + f"df = pd.DataFrame({{'group': {g}, 'real': {t}, 'predicted': {p}}})"; e = "(df['real'] == df['predicted']).groupby(df['group']).mean()"
    return task("k_groups", "Right for whom?", "Set `overall` to the share of right predictions, rounded to 3. Set `by_group` to a dictionary from each group to its own share, rounded to 3, and `worst` to the group with the lowest share.", setup, "overall = \nby_group = \nworst = ",
                [["float(overall)", ev(setup, "float(round((df['real'] == df['predicted']).mean(), 3))"), "overall is wrong."], ["{k: float(v) for k, v in by_group.items()}", ev(setup, f"{{k: float(v) for k, v in {e}.round(3).items()}}"), "by_group is wrong."], ["worst", ev(setup, f"{e}.idxmin()"), "worst is wrong."]], "right = df['real'] == df['predicted']; right.groupby(df['group']).mean()",
                "right = df['real'] == df['predicted']\noverall = round(right.mean(), 3)\nm = right.groupby(df['group']).mean()\nby_group = m.round(3).to_dict()\nworst = m.idxmin()")
@code_t("workflow")
def k_watch(rng):
    n = 200; lim = rng.choice([.75, .8, .85]); k = rng.randint(4, 6); r = [rng.randint(int(n * lim) + 4, int(n * lim) + 24) for _ in range(k)] + [rng.randint(int(n * lim) - 50, int(n * lim) - 6) for _ in range(rng.randint(2, 4))]
    if rng.random() < .5: r[1] = int(n * lim) - 3
    acc = [round(v / n, 3) for v in r]; low = [i + 1 for i, a in enumerate(acc) if a < lim]; two = next(m for m in low if m + 1 in low) + 1
    return task("k_watch", "Watch the model", f"`right` holds the number of right predictions for each month, out of {n}. Set `accuracy` to the list of monthly shares, rounded to 3. Set `low` to the list of month numbers (starting at 1) with an accuracy below {lim}. Set `alarm` to the first month that is low **and** follows a low month.", f"right = {r}", "accuracy = \nlow = \nalarm = ",
                [["[float(v) for v in accuracy]", acc, "accuracy is wrong."], ["list(low)", low, "low is wrong."], ["int(alarm)", two, "alarm is wrong: it needs two low months in a row."]], "enumerate(accuracy, 1)", f"accuracy = [round(v / {n}, 3) for v in right]\nlow = [i for i, a in enumerate(accuracy, 1) if a < {lim}]\nalarm = next(m for m in low if m - 1 in low)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
