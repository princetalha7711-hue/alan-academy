# Machine Learning lesson 6 (overfitting and regularisation): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m

NP = "import numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
CASES = [("a bus company", "arrival times", "minutes"), ("a bakery", "daily bread sales", "loaves"), ("a clinic", "length of visits", "minutes"), ("a farm", "milk per cow", "litres"),
         ("a housing agency", "heating costs", "euros"), ("a bank", "cash needed at a machine", "notes"), ("a sports club", "ticket sales", "tickets")]
def table(rng, n=None, p=None):
    """setup with a small numeric table: X (n rows, p columns on different scales) and y."""
    n = n or rng.choice([20, 24, 30]); p = p or rng.choice([2, 3, 4]); seed = rng.randint(1, 9999); sc = [rng.choice([1, 5, 20, 100]) for _ in range(p)]; w = [rng.choice([-3, -2, 2, 3, 4]) for _ in range(p)]
    return NP + f"rng = np.random.default_rng({seed})\nZ0 = rng.normal(size=({n}, {p}))\nX = (10 + Z0 * np.array({sc})).round(2)\ny = (50 + Z0 @ np.array({w}) + rng.normal(0, 3, {n})).round(1)"
def xy(rng, n=None):
    """setup with one feature between -1 and 1 and a curved outcome."""
    n = n or rng.choice([24, 30, 36]); seed = rng.randint(1, 9999); a = rng.choice([8, 12, 15, -10])
    return NP + f"rng = np.random.default_rng({seed})\nx = rng.uniform(-1, 1, {n}).round(3)\ny = (30 + {a} * x ** 2 + 4 * x + rng.normal(0, 2, {n})).round(2)"
RM = "np.sqrt(np.mean(({}) ** 2))"

# ---------------- multiple choice ----------------
@mcq_t("gap")
def m_diag(rng):
    who, what, u = rng.choice(CASES); base = rng.randint(30, 50); kind = rng.randrange(3); t = rng.randint(8, 10)
    tr, va = [(base - 5, base - rng.randint(3, 4)), (rng.randint(1, 4), base - rng.randint(4, 10)), (t, t + 1)][kind]
    opts = ["It underfits: it has not learned the pattern", "It overfits: it learned details that do not repeat", "The fit is good: low error and a small gap", "It cannot be judged without more columns"]
    return finish(rng, "m_diag", f"For {who}, a model predicts {what}. The baseline misses by {base} {u}, the model by {tr} on training rows and by {va} on new rows. What is the best diagnosis?", "", opts[kind], [o for i, o in enumerate(opts) if i != kind],
                  f"Compare the level with the baseline ({tr} against {base}) and look at the gap ({va} − {tr} = {va - tr}).")
@mcq_t("gap")
def m_gapnum(rng):
    tr = round(rng.uniform(2, 6), 1); va = round(tr + rng.uniform(1.5, 6), 1); b = round(va + rng.uniform(2, 5), 1)
    return finish(rng, "m_gapnum", f"Training error: {tr}. Validation error: {va}. Baseline error: {b}. What is the generalisation gap?", "", f"{va - tr:.1f}", [f"{b - va + (.1 if abs((b - va) - (va - tr)) < .05 else 0):.1f}", f"{b - tr:.1f}", f"{va + tr:.1f}"], f"Error on unseen data minus training error: {va} − {tr}.")
@mcq_t("gap")
def m_capacity(rng):
    q, good, bad = rng.choice([("a decision tree", "Allow less depth", ["Allow more depth", "Train on fewer rows", "Add a random column"]), ("a k-nearest neighbours model", "Use a larger k", ["Use k = 1", "Train on fewer rows", "Copy every column once"]),
                               ("a polynomial curve", "Lower the degree", ["Raise the degree", "Remove half of the rows", "Add x to the power of 20"]), ("a neural network", "Stop the training earlier", ["Train for many more rounds", "Add more units", "Use half of the rows"]),
                               ("a linear model with 300 columns", "Use a stronger penalty", ["Set the penalty to zero", "Add 300 random columns", "Use half of the rows"])])
    return finish(rng, "m_capacity", f"You have **{q}** that overfits. Which change lowers its capacity?", "", good, bad, "Less capacity means fewer patterns that the model can follow, so it can learn less noise.")
@mcq_t("gap")
def m_trainerr(rng):
    a, b = rng.choice([(2, 5), (3, 8), (4, 9), (5, 12)])
    return finish(rng, "m_trainerr", f"You raise the degree of a least squares curve from {a} to {b} and use the same rows. What can you be sure of?", "", "The training error does not go up", ["The error on new rows does not go up", "The gap to new rows gets smaller", "Both errors fall by the same amount"], f"Degree {b} includes every curve of degree {a}. Nothing is certain about new rows.")
@mcq_t("bias")
def m_parts(rng):
    b, v, s = rng.randint(1, 5), rng.randint(2, 12), rng.randint(2, 6); t = b * b + v + s * s
    return finish(rng, "m_parts", f"A model has bias {b}, variance {v}, and the noise has standard deviation {s}. What squared error do you expect on new data?", "", f"{t}", [f"{b + v + s}", f"{b * b + v}", f"{b * b + v * v + s * s}", f"{t + s}"], f"bias² + variance + noise variance = {b * b} + {v} + {s * s}.")
@mcq_t("bias")
def m_which(rng):
    t = rng.randint(40, 90); hb = rng.random() < .5
    p = [t - rng.randint(14, 20) + d for d in rng.sample([-1, 0, 1, 2], 4)] if hb else [t + d for d in rng.sample([-15, -11, 12, 14], 4)]
    a = "High bias" if hb else "High variance"
    return finish(rng, "m_which", f"The same kind of model is trained on four samples. For one case it predicts {', '.join(map(str, p))}. The true value is {t}. What is the main problem?", "", a, ["High variance" if hb else "High bias", "A high noise floor", "Too many training rows"],
                  f"The mean prediction is {sum(p) / 4:g}. " + ("The predictions agree with each other but miss the truth." if hb else "It is near the truth, but the single predictions are far apart."))
@mcq_t("bias")
def m_cure(rng):
    hb = rng.random() < .5; g = rng.choice(["Add useful features", "Allow a more flexible shape", "Use a weaker penalty"]) if hb else rng.choice(["Train on more rows", "Use a stronger penalty", "Average many models"])
    bad = rng.sample(["Train on more rows of the same kind", "Use a stronger penalty", "Average many models", "Stop the training earlier"], 3) if hb else ["Use a weaker penalty", "Allow a more flexible shape", "Train for many more rounds"]
    return finish(rng, "m_cure", f"A model has **{'high bias and low variance' if hb else 'low bias and high variance'}**. Which step fits?", "", g, bad, "Bias needs a model that can follow the pattern. Variance needs more rows, a penalty or averaging.")
@mcq_t("bias")
def m_floor(rng):
    s = rng.choice([3, 4, 5, 6, 8]); now = round(s * 1.04, 1)
    return finish(rng, "m_floor", f"Repeated cases show a noise standard deviation of about {s}. Your model's RMSE on new data is {now}. What can still help clearly?", "", "A new column that explains part of the noise", ["More rounds of tuning on the same columns", "A much more flexible model on the same columns", "Many more rows with the same columns and the same noise"], "The model is already near the floor of these features. Only new information lowers the floor.")
@mcq_t("cv")
def m_fits(rng):
    s, k, r = rng.choice([4, 6, 8, 10, 12]), rng.choice([5, 10]), rng.choice([2, 3, 4])
    return finish(rng, "m_fits", f"You test {s} settings with {k}-fold cross-validation, repeated {r} times. Then you fit the final model. How many fits is that?", "", f"{s * k * r + 1}", [f"{s * k + r}", f"{s * k * r + k}", f"{s * k + 1}"], f"{s} × {k} × {r} = {s * k * r}, plus 1 final fit.")
@mcq_t("cv")
def m_split(rng):
    q, a = rng.choice([("eight scans of each of 60 patients, for a model used on new patients", 0), ("daily sales of one shop, to forecast next month", 1), ("900 independent loans of which 27 were not repaid", 2), ("ten sound recordings of each of 40 engines, for a model used on new engines", 0),
                       ("hourly power use in time order, to predict tomorrow", 1), ("1,200 unrelated parts of which 30 are broken", 2), ("five visits of each of 200 customers, for a model used on new customers", 0)])
    o = ["Keep all rows of one unit in the same fold", "Train on earlier rows, test on later ones", "Give each fold the same share of the rare class", "Sort by the outcome, then cut into equal parts"]
    return finish(rng, "m_split", f"Your data: **{q}**. How should you make the folds?", "", o[a], [x for i, x in enumerate(o) if i != a], "The split must copy the way the model will be used, and each fold must look like the whole.")
@mcq_t("cv")
def m_onese(rng):
    d = rng.choice(["degree", "depth"]); b = round(rng.uniform(3, 6), 1); se = rng.choice([.3, .4, .5]); i = rng.choice([1, 2, 3]); ks = [2, 3, 4, 6, 8, 10]; rows = {k: b + se + .3 * (i - j) if j < i else b + se - .1 if j == i else b if j == i + 1 else b + .1 * (j - i - 1) for j, k in enumerate(ks)}
    return finish(rng, "m_onese", f"CV errors by {d}: " + ", ".join(f"{k}: {v:.1f}" for k, v in rows.items()) + f". The standard error at the lowest one is {se}. What does the one-standard-error rule choose?", "", str(ks[i]), [str(ks[i - 1]), str(ks[i + 1]), str(rng.choice([k for k in ks if k not in ks[i - 1:i + 2]]))], f"The limit is {b} + {se} = {b + se:.1f}. The simplest setting that is not above it is {ks[i]}.")
@mcq_t("cv")
def m_after(rng):
    k = rng.choice([5, 10])
    return finish(rng, "m_after", f"{k}-fold cross-validation has shown you the best setting. What do you do next?", "", "Fit one model with it on all training rows", [f"Use the best of the {k} fold models", "Choose again with the test set", f"Fit it on one of the {k} folds, because the others have been used for testing"], "The fold models only measured the setting. The final model should learn from all the training rows, and the test set is used once at the end.")
@mcq_t("shrink")
def m_ridge1(rng):
    sx = rng.choice([10, 20, 30, 40]); w = rng.choice([2, 3, 4, 6]); al = sx * rng.choice([1, 2, 3]); r = w * sx / (sx + al)
    return finish(rng, "m_ridge1", f"One centred column has Σxy = {w * sx} and Σx² = {sx}. What is the ridge weight with alpha = {al}?", "", f"{r:.3g}", [f"{w}", f"{w * sx / al + (.25 if al == sx else 0):.3g}", f"{max(w * sx - al, 0) / sx + .1:.3g}"], f"Σxy / (Σx² + alpha) = {w * sx} / ({sx} + {al}).")
@mcq_t("shrink")
def m_penalty(rng):
    q, a = rng.choice([("each lab test costs money, so only a few columns may stay", "Lasso"), ("a list of a few sensors must be printed on one page", "Lasso"), ("200 columns, each with a small effect on the yield", "Ridge"), ("every one of 80 survey answers seems to add a little", "Ridge"),
                       ("groups of near copies among 400 columns, and a short list is needed", "Elastic net"), ("many similar gene measurements, and whole groups should stay together in a short list", "Elastic net")])
    return finish(rng, "m_penalty", f"Which model is the best first choice here: **{q}**?", "", a, [x for x in ["Lasso", "Ridge", "Elastic net", "Least squares without a penalty"] if x != a], "Ridge keeps all columns with small weights, lasso sets some weights to zero, and elastic net does so while it shares weight among similar columns.")
@mcq_t("shrink")
def m_alpha(rng):
    up = rng.random() < .5; n = rng.choice(["ridge", "lasso"])
    return finish(rng, "m_alpha", f"You make alpha much {'larger' if up else 'smaller'} in a {n} model. What do you expect?", "", "More bias, less variance" if up else "Less bias, more variance", ["Less bias, more variance" if up else "More bias, less variance", "Less bias and less variance", "No change until a weight is exactly zero"], "A stronger penalty makes the model react less to its sample, and it follows the pattern less closely.")
@mcq_t("shrink")
def m_c(rng):
    c = rng.choice([0.001, 0.01, 100, 1000]); s = c < 1
    return finish(rng, "m_c", f"In `LogisticRegression`, C is changed from 1 to {c:g}. What happens?", "", f"The penalty gets {'stronger' if s else 'weaker'}", [f"The penalty gets {'weaker' if s else 'stronger'}", "The threshold for “yes” moves", f"The model trains for {c:g} rounds"], "C works like 1 / alpha: a small C is a strong penalty.")
@mcq_t("shrink")
def m_units(rng):
    f, a, b, k = rng.choice([("distance", "kilometres", "metres", "1,000"), ("weight", "kilograms", "grams", "1,000"), ("height", "metres", "centimetres", "100")])
    return finish(rng, "m_units", f"A {f} column is changed from {a} to {b} in a ridge model **without** scaling. What happens?", "", f"Its weight is punished far less than before", ["Nothing, because units never matter in a linear model", "Its weight becomes zero, because the numbers are too large", f"All the other weights become {k} times larger"], f"The same effect needs a weight {k} times smaller, so the penalty hardly touches it. Scale the columns first.")
@mcq_t("curves")
def m_lc(rng):
    hv = rng.random() < .5; n = rng.choice([500, 1000, 2000]); f = rng.randint(6, 9)
    t = [(f - 4, f + 9), (f - 2, f + 4)] if hv else [(f + 6, f + 8), (f + 7, f + 8)]
    return finish(rng, "m_lc", f"With {n:,} rows: training error {t[0][0]}, validation error {t[0][1]}. With {2 * n:,} rows: {t[1][0]} and {t[1][1]}. The noise floor is about {f - 1}. Which step fits best?", "", "Collect more rows of the same kind" if hv else "Find better features or a more flexible model",
                  ["Find better features or a more flexible model" if hv else "Collect more rows of the same kind", "Stop: the noise floor has been reached", "Use fewer rows, because the training error went up"], "An open gap that is closing asks for more rows. Two errors that have met far above the floor ask for a better model.")
@mcq_t("curves")
def m_stop(rng):
    b = rng.randint(2, 4); v = [round(9 - i * rng.uniform(.8, 1.2), 1) for i in range(b + 1)]; pat = rng.choice([2, 3]); v += [round(v[b] + d, 1) for d in rng.sample([.2, .3, .5, .6], pat)]
    return finish(rng, "m_stop", f"Validation errors after rounds 0, 1, 2 and so on: {', '.join(map(str, v))}. The patience is {pat}. Which round's model do you keep?", "", f"Round {b}", [f"Round {b + pat}", f"Round {b + 1}", "Round 0"], f"The lowest error is {v[b]} at round {b}. After {pat} rounds without improvement you stop and go back to it.")
@mcq_t("curves")
def m_first(rng):
    q, a = rng.choice([("validation error 30, baseline error 29", 0), ("training error 25, validation error 26, noise floor 9, baseline 40", 1), ("training error 3, validation error 22, noise floor 10, baseline 40", 2), ("training error 10, validation error 11, noise floor 9.5, baseline 40", 3)])
    o = ["Check the data and the split for mistakes", "Use a more flexible model", "Use a stronger penalty", "Stop tuning this model"]
    return finish(rng, "m_first", f"You see: **{q}**. What is the most sensible next step?", "", o[a], [x for i, x in enumerate(o) if i != a], "Go down the list: useful at all? Bias? Variance? Otherwise the fit is good.")
@mcq_t("curves")
def m_early(rng):
    n = rng.choice([300, 800, 2000])
    return finish(rng, "m_early", f"You trained for {n:,} rounds and used the validation set for early stopping. Which error do you report?", "", "The error on a separate test set", ["The lowest validation error", "The training error of the last round", "The mean of the training error and the validation error"], "The validation rows chose the round, so their lowest error is a little too good.")

# ---------------- coding ----------------
@code_t("gap")
def k_two(rng):
    d = rng.choice([1, 2, 3, 5]); c = rng.choice([14, 16, 18]); setup = xy(rng)
    e = f"(lambda c: [float(round({RM.format(f'y[:{c}] - np.polyval(c, x[:{c}])')}, 3)), float(round({RM.format(f'y[{c}:] - np.polyval(c, x[{c}:])')}, 3))])(np.polyfit(x[:{c}], y[:{c}], {d}))"
    return task("k_two", "Two errors for one curve", f"Fit a curve of degree {d} to the first {c} rows with `np.polyfit`. Set `train` to its RMSE on these rows and `new` to its RMSE on all the other rows. Round both to 3.", setup, "train = \nnew = ",
                [["[float(train), float(new)]", ev(setup, e), "train or new is wrong."]], f"c = np.polyfit(x[:{c}], y[:{c}], {d}), then np.polyval(c, ...)",
                f"c = np.polyfit(x[:{c}], y[:{c}], {d})\ntrain = round(np.sqrt(np.mean((y[:{c}] - np.polyval(c, x[:{c}])) ** 2)), 3)\nnew = round(np.sqrt(np.mean((y[{c}:] - np.polyval(c, x[{c}:])) ** 2)), 3)")
@code_t("gap")
def k_degree(rng):
    c = rng.choice([14, 16, 18]); hi = rng.choice([5, 6, 7]); setup = xy(rng); f = f"[np.sqrt(np.mean((y[{c}:] - np.polyval(np.polyfit(x[:{c}], y[:{c}], d), x[{c}:])) ** 2)) for d in range({hi + 1})]"
    return task("k_degree", "Find the best degree", f"Fit curves of degree 0 to {hi} on the first {c} rows. Set `best` to the degree with the lowest RMSE on the other rows, and `gain` to the baseline's RMSE on those rows (degree 0) minus the best RMSE, rounded to 3.", setup, "best = \ngain = ",
                [["int(best)", ev(setup, f"int(np.argmin({f}))"), "best is wrong."], ["float(gain)", ev(setup, f"(lambda e: float(round(e[0] - min(e), 3)))({f})"), "gain is wrong: baseline error minus best error."]], "Collect the errors in a list, then np.argmin(errors)",
                f"errors = []\nfor d in range({hi + 1}):\n    c = np.polyfit(x[:{c}], y[:{c}], d)\n    errors.append(np.sqrt(np.mean((y[{c}:] - np.polyval(c, x[{c}:])) ** 2)))\nbest = int(np.argmin(errors))\ngain = round(errors[0] - min(errors), 3)")
@code_t("gap")
def k_label(rng):
    b = rng.randint(20, 40); q = [(b * .9, b * .95), (b * .1, b * .8), (b * .2, b * .22), (b * .5, b * 1.1), (b * .3, b * .55)]; q = [(round(u, 1), round(v, 1)) for u, v in q]; rng.shuffle(q); h, g = rng.choice([.6, .7]), rng.choice([.3, .35])
    def lab(t, v): return "useless" if v >= b else "underfit" if t > h * b else "overfit" if v - t > g * b else "good"
    return task("k_label", "Name the problem", f"Write `label(train, new)` for a model whose baseline error is {b}. Return the first that is true: `'useless'` if `new` is at least {b}; `'underfit'` if `train` is more than {h} × {b}; `'overfit'` if `new - train` is more than {g} × {b}; otherwise `'good'`.", "", "def label(train, new):\n    pass",
                [[f"[label(t, v) for t, v in {q}]", [lab(*z) for z in q], "label is wrong."]], "Use if with return, in the given order", f"def label(train, new):\n    if new >= {b}:\n        return 'useless'\n    if train > {h} * {b}:\n        return 'underfit'\n    if new - train > {g} * {b}:\n        return 'overfit'\n    return 'good'")
@code_t("bias")
def k_bv(rng):
    r, c = rng.choice([4, 5, 6]), rng.choice([3, 4]); tr = [rng.randint(20, 60) for _ in range(c)]; P = [[t + rng.randint(-9, 9) + i for i, t in enumerate(tr)] for _ in range(r)]
    setup = NP + f"preds = np.array({P})      # one row per training set, one column per case\ntruth = np.array({tr})"
    return task("k_bv", "Bias and variance from predictions", "For each case (column), bias² is (mean prediction − truth)², and variance is the mean squared distance from the mean prediction. Set `bias2` and `variance` to their averages over the cases, rounded to 3.", setup, "bias2 = \nvariance = ",
                [["float(bias2)", ev(setup, "float(round(((preds.mean(axis=0) - truth) ** 2).mean(), 3))"), "bias2 is wrong: average over the rows first."], ["float(variance)", ev(setup, "float(round(preds.var(axis=0).mean(), 3))"), "variance is wrong."]], "preds.mean(axis=0) and preds.var(axis=0)",
                "bias2 = round(((preds.mean(axis=0) - truth) ** 2).mean(), 3)\nvariance = round(preds.var(axis=0).mean(), 3)")
@code_t("bias")
def k_floor(rng):
    g = rng.sample(["A", "B", "C", "D", "E"], 3); rows = [(k, m + rng.randint(-6, 6)) for k in g for m in [rng.randint(20, 60)] for _ in range(rng.choice([3, 4]))]; rng.shuffle(rows)
    setup = "import pandas as pd\n" + f"df = pd.DataFrame({rows}, columns=['route', 'minutes'])"
    return task("k_floor", "Estimate the noise floor", "Trips on the same route have the same features. Set `noise` to the mean of the routes' variances of `minutes` (use pandas `var`), and `floor` to its square root, the lowest RMSE to hope for. Round both to 2, `floor` from the unrounded noise.", setup, "noise = \nfloor = ",
                [["float(noise)", ev(setup, "float(round(df.groupby('route').minutes.var().mean(), 2))"), "noise is wrong."], ["float(floor)", ev(setup, "float(round(df.groupby('route').minutes.var().mean() ** 0.5, 2))"), "floor is wrong."]], "df.groupby('route')['minutes'].var().mean()",
                "v = df.groupby('route')['minutes'].var().mean()\nnoise = round(v, 2)\nfloor = round(v ** 0.5, 2)")
@code_t("bias")
def k_sim(rng):
    seed, d, R = rng.randint(1, 9999), rng.choice([1, 2, 4]), rng.choice([30, 40]); at = rng.choice([-.5, .2, .6])
    setup = NP + f"rng = np.random.default_rng({seed})\nx = np.linspace(-1, 1, 20)\nY = 20 + 10 * x ** 2 + rng.normal(0, 2, ({R}, 20))      # {R} samples of the same 20 cases"
    e = f"(lambda p: [float(round(np.mean(p), 3)), float(round(np.std(p), 3))])([np.polyval(np.polyfit(x, r, {d}), {at}) for r in Y])"
    return task("k_sim", "Train the same model again and again", f"For each row of `Y`, fit a curve of degree {d} on `x` and predict at x = {at}. Set `centre` to the mean and `spread` to the standard deviation (`np.std`) of these {R} predictions, rounded to 3.", setup, "centre = \nspread = ",
                [["[float(centre), float(spread)]", ev(setup, e), "centre or spread is wrong."]], f"np.polyval(np.polyfit(x, row, {d}), {at}) for each row", f"p = [np.polyval(np.polyfit(x, row, {d}), {at}) for row in Y]\ncentre = round(np.mean(p), 3)\nspread = round(np.std(p), 3)")
@code_t("cv")
def k_kfold(rng):
    d, k = rng.choice([1, 2, 3]), rng.choice([3, 4, 5]); setup = xy(rng) + f"\nfold = np.arange(len(x)) % {k}"
    e = f"[float(round(np.sqrt(np.mean((y[fold == k] - np.polyval(np.polyfit(x[fold != k], y[fold != k], {d}), x[fold == k])) ** 2)), 3)) for k in range({k})]"
    return task("k_kfold", "Cross-validation by hand", f"`fold` holds each row's fold number (0 to {k - 1}). For each fold, fit a curve of degree {d} on the **other** rows and take the RMSE on the fold. Set `errors` to the list of the {k} errors, rounded to 3.", setup, "errors = ",
                [["[float(v) for v in errors]", ev(setup, e), "errors is wrong: train where fold != k, test where fold == k."]], "test = fold == k; np.polyfit(x[~test], y[~test], ...)",
                f"errors = []\nfor k in range({k}):\n    test = fold == k\n    c = np.polyfit(x[~test], y[~test], {d})\n    errors.append(round(np.sqrt(np.mean((y[test] - np.polyval(c, x[test])) ** 2)), 3))")
@code_t("cv")
def k_onese(rng):
    D = [1, 2, 3, 4, 5, 6]; b = rng.randint(4, 6); lvl = [round(4 + .35 * (b - d) + rng.uniform(0, .15), 2) if d < b else round(4 + .12 * (d - b), 2) for d in D]; T = {d: [round(l + z, 2) for z in rng.sample([-.9, -.5, -.1, .1, .5, .9], 5)] for d, l in zip(D, lvl)}
    setup = NP + f"scores = {T}      # degree: the errors of the five folds"
    e = "(lambda m, s: (lambda b: [round(m[b] + s[b], 3), min(d for d in m if m[d] <= m[b] + s[b])])(min(m, key=m.get)))({d: float(np.mean(v)) for d, v in scores.items()}, {d: float(np.std(v, ddof=1) / 5 ** .5) for d, v in scores.items()})"
    return task("k_onese", "The one-standard-error rule", "Find the degree with the lowest mean error. Set `limit` to its mean plus its standard error (standard deviation with `ddof=1`, divided by √5), rounded to 3. Set `choice` to the smallest degree whose mean is not above the unrounded limit.", setup, "limit = \nchoice = ",
                [["float(limit)", ev(setup, e + "[0]"), "limit is wrong."], ["int(choice)", ev(setup, e + "[1]"), "choice is wrong."]], "means = {d: np.mean(v) for d, v in scores.items()}; best = min(means, key=means.get)",
                "means = {d: np.mean(v) for d, v in scores.items()}\nbest = min(means, key=means.get)\nl = means[best] + np.std(scores[best], ddof=1) / 5 ** 0.5\nlimit = round(l, 3)\nchoice = min(d for d in means if means[d] <= l)")
@code_t("cv")
def k_group(rng):
    k = rng.choice([2, 3]); who, n = rng.choice([("patient", "P"), ("machine", "M"), ("shop", "S")]); ids = [f"{n}{i}" for i in range(1, 7)]; g = [i for i in ids for _ in range(rng.randint(1, 3))]; rng.shuffle(g); f = [ids.index(v) % k for v in g]
    return task("k_group", f"Keep each {who} in one fold", f"`rows` names the {who} of each row. Put the different names in sorted order and give name number i (from 0) the fold i % {k}. Set `fold` to the list of fold numbers, one for each **row**. Set `sizes` to the number of rows in each fold, from fold 0 upwards.", f"rows = {g}", "fold = \nsizes = ",
                [["[int(v) for v in fold]", f, "fold is wrong."], ["[int(v) for v in sizes]", [f.count(j) for j in range(k)], "sizes is wrong."]], f"names = sorted(set(rows)); names.index(r) % {k}", f"names = sorted(set(rows))\nfold = [names.index(r) % {k} for r in rows]\nsizes = [fold.count(j) for j in range({k})]")
@code_t("shrink")
def k_ridge(rng):
    al = rng.choice([1, 5, 10, 25]); setup = table(rng); Z = "((X - X.mean(axis=0)) / X.std(axis=0))"
    return task("k_ridge", "Ridge with several columns", f"Scale each column of `X` with its mean and standard deviation (`ddof=0`). Solve (ZᵀZ + {al} × I) w = Zᵀ(y − ȳ). Set `w` to the list of weights, rounded to 3.", setup, "Z = \nw = ",
                [["[float(v) + 0.0 for v in w]", ev(setup, f"[float(v) + 0.0 for v in np.linalg.solve({Z}.T @ {Z} + {al} * np.eye(X.shape[1]), {Z}.T @ (y - y.mean())).round(3)]"), "w is wrong."]], "np.linalg.solve(A, b) with A = Z.T @ Z + alpha * np.eye(X.shape[1])",
                f"Z = (X - X.mean(axis=0)) / X.std(axis=0)\nw = np.linalg.solve(Z.T @ Z + {al} * np.eye(X.shape[1]), Z.T @ (y - y.mean())).round(3).tolist()")
@code_t("shrink")
def k_soft(rng):
    al = rng.choice([.5, 1, 1.5, 2]); c = [round(rng.choice([-1, 1]) * v, 1) for v in (al + rng.uniform(.5, 4), al + rng.uniform(.5, 4), al * .5, al * .2, al + rng.uniform(.5, 4))]; rng.shuffle(c)
    e = "[float((np.sign(v) * max(abs(v) - alpha, 0)).round(2)) + 0.0 for v in c]"; setup = NP + f"c = np.array({c})\nalpha = {al}"
    return task("k_soft", "The lasso step", "For scaled columns, lasso moves each value `c` towards zero by `alpha` and stops at zero. Keep the sign. Set `w` to the list of results, rounded to 2, and `kept` to the number of weights that are not zero.", setup, "w = \nkept = ",
                [["[float(v) + 0.0 for v in w]", ev(setup, e), "w is wrong."], ["int(kept)", ev(setup, "int((abs(c) > alpha).sum())"), "kept is wrong."]], "np.sign(c) * np.maximum(np.abs(c) - alpha, 0)", "s = np.sign(c) * np.maximum(np.abs(c) - alpha, 0)\nw = s.round(2).tolist()\nkept = int((s != 0).sum())")
@code_t("shrink")
def k_pipe(rng):
    al = rng.choice([1, 5, 10, 30]); k = rng.choice([3, 4, 5]); L = rng.random() < .4; M, a = ("Lasso", al / 20) if L else ("Ridge", al)
    setup = f"from sklearn.linear_model import {M}\nfrom sklearn.model_selection import KFold, cross_val_score\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\n" + table(rng, n=40)
    e = f"float(round(-cross_val_score(make_pipeline(StandardScaler(), {M}(alpha={a})), X, y, cv=KFold({k}), scoring='neg_root_mean_squared_error').mean(), 3))"
    return task("k_pipe", "Scale inside the folds", f"Build a pipeline of `StandardScaler()` and `{M}(alpha={a})`. Cross-validate it with `KFold({k})` and `neg_root_mean_squared_error`. Set `error` to the mean RMSE as a **positive** number, rounded to 3.", setup, "model = \nerror = ",
                [["float(error)", ev(setup, e), "error is wrong."], ["len(model.steps)", 2, "model should be a pipeline with two steps."]], "-cross_val_score(model, X, y, cv=..., scoring=...).mean()", f"model = make_pipeline(StandardScaler(), {M}(alpha={a}))\nerror = round(-cross_val_score(model, X, y, cv=KFold({k}), scoring='neg_root_mean_squared_error').mean(), 3)")
@code_t("curves")
def k_lc(rng):
    d = rng.choice([1, 3, 4]); S = rng.choice([[8, 16, 24], [10, 15, 25], [9, 18, 27]]); setup = xy(rng, 50) + f"\nx_val, y_val = x[30:], y[30:]"
    e = f"[float(round({RM.format('y_val - np.polyval(np.polyfit(x[:m], y[:m], %d), x_val)' % d)} - {RM.format('y[:m] - np.polyval(np.polyfit(x[:m], y[:m], %d), x[:m])' % d)}, 3)) for m in {S}]"
    return task("k_lc", "The gap of a learning curve", f"Fit a curve of degree {d} on the first m rows, for m in {S}. Set `gaps` to the list of validation RMSE − training RMSE for each m, rounded to 3 (round only the difference).", setup, "gaps = ",
                [["[float(v) for v in gaps]", ev(setup, e), "gaps is wrong."]], "Write a small rmse function and loop over m", f"def rmse(a, b): return np.sqrt(np.mean((a - b) ** 2))\ngaps = []\nfor m in {S}:\n    c = np.polyfit(x[:m], y[:m], {d})\n    gaps.append(round(rmse(y_val, np.polyval(c, x_val)) - rmse(y[:m], np.polyval(c, x[:m])), 3))")
@code_t("curves")
def k_wait(rng):
    v = [9.0]; 
    for _ in range(9): v.append(round(v[-1] + rng.choice([-1.1, -.7, -.4, .2, .3, .5]), 1))
    best, at, w = v[0], 0, [0]
    for i, e in enumerate(v[1:], 1):
        if e < best: best, at = e, i
        w.append(i - at)
    return task("k_wait", "How long without improvement?", "`errors` holds the validation error after rounds 0, 1, 2 and so on. Set `waited` to a list with, for each round, the number of rounds since the best (lowest) error so far. Round 0 has 0, and an equal error is no improvement. Set `best_round` to the round of the lowest error; if it occurs twice, take the first.", f"errors = {v}", "waited = \nbest_round = ",
                [["[int(x) for x in waited]", w, "waited is wrong."], ["int(best_round)", at, "best_round is wrong."]], "Keep best and at in a loop; append i - at", "best, at, waited = errors[0], 0, []\nfor i, e in enumerate(errors):\n    if e < best:\n        best, at = e, i\n    waited.append(i - at)\nbest_round = at")
@code_t("curves")
def k_descent(rng):
    r = rng.choice([5, 10, 20]); lr = rng.choice([.02, .05, .1]); setup = table(rng, p=3) + "\nZ = (X - X.mean(axis=0)) / X.std(axis=0)\nt = y - y.mean()"
    e = f"(lambda f: f(f, np.zeros(3), {r}))(lambda f, w, k: w if k == 0 else f(f, w - {lr} * 2 * Z.T @ (Z @ w - t) / len(t), k - 1))"
    return task("k_descent", "Few rounds, small weights", f"Start with three zero weights and do {r} rounds of w = w − {lr} × 2 × Zᵀ(Zw − t) / n. Set `w_early` to the weights as a list rounded to 3. Set `size_early` and `size_full` to the sums of squared weights after these rounds and for least squares (`np.linalg.lstsq(Z, t, rcond=None)[0]`), rounded to 3.", setup, "w_early = \nsize_early = \nsize_full = ",
                [["[float(v) + 0.0 for v in w_early]", ev(setup, f"[float(v) + 0.0 for v in {e}.round(3)]"), "w_early is wrong."], ["float(size_early)", ev(setup, f"float(round(({e} ** 2).sum(), 3))"), "size_early is wrong."], ["float(size_full)", ev(setup, "float(round((np.linalg.lstsq(Z, t, rcond=None)[0] ** 2).sum(), 3))"), "size_full is wrong."]],
                "for _ in range(rounds): w = w - rate * 2 * Z.T @ (Z @ w - t) / len(t)", f"w = np.zeros(3)\nfor _ in range({r}):\n    w = w - {lr} * 2 * Z.T @ (Z @ w - t) / len(t)\nw_early = w.round(3).tolist()\nsize_early = round((w ** 2).sum(), 3)\nfull = np.linalg.lstsq(Z, t, rcond=None)[0]\nsize_full = round((full ** 2).sum(), 3)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
