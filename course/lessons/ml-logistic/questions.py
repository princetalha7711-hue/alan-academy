# Machine Learning lesson 3 (logistic regression): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m

NP = "import numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
def sg(z): return 1 / (1 + _m.exp(-z))
YES = [("a parcel is late", "a late parcel"), ("a member cancels", "a cancellation"), ("a pump fails", "a failure"), ("a loan is not paid back", "an unpaid loan"), ("a visit is missed", "a missed visit"), ("a match is won", "a win")]
SIG = "(lambda z: 1 / (1 + np.exp(-z)))"
def small(rng, n=None, cols=1):
    """x (centred numbers) and y (0/1) as plain lists, always overlapping so that training settles."""
    n = n or rng.choice([6, 8]); x = [round(rng.uniform(-3, 3), 1) for _ in range(n)]
    y = [int(v + rng.uniform(-2, 2) > 0) for v in x]
    if len(set(y)) == 1: y[0] = 1 - y[0]
    return x, y

# ---------------- multiple choice ----------------
@mcq_t("score")
def m_line(rng):
    what, _ = rng.choice(YES); v = rng.choice([-0.2, -0.1, 1.2, 1.4, 1.7])
    return finish(rng, "m_line", f"A straight line is used for the chance that {what}. For one case it gives {v}. What does this show?", "", "A line can leave the range from 0 to 1",
                  ["The case is certain, so no more checks are needed", f"The chance is really {abs(v) * 100:.0f}% for this case", "The line was fitted with too few training rows"], "A probability must lie between 0 and 1. The sigmoid keeps it there; a line does not.")
@mcq_t("score")
def m_odds(rng):
    p = rng.choice([0.2, 0.25, 0.75, 0.8, 0.9, 0.6]); o = p / (1 - p)
    return finish(rng, "m_odds", f"The chance that {rng.choice(YES)[0]} is {p}. What are the odds?", "", f"{o:.2f}", [f"{(1 - p) / p:.2f}", f"{p:.2f}", f"{1 / p:.2f}" if abs(1 / p - o) > .01 else f"{p * 2 + .01:.2f}"], f"Odds = p / (1 − p) = {p} / {1 - p:.2f}.")
@mcq_t("score")
def m_even(rng):
    w = rng.choice([0.5, 2, 1.5, 0.25, 4]); x = rng.choice([4, 6, 8, 10, 12]); b = -w * x
    return finish(rng, "m_even", f"A model has the score z = {b:g} + {w:g} × x. For which x is the chance exactly 0.5?", "", f"{x}", [f"{-x}", f"{-b * w:g}" if -b * w != x else f"{x + 1}", f"{-b + w:g}"], f"The chance is 0.5 where the score is 0: x = {-b:g} / {w:g}.")
@mcq_t("score")
def m_scorebig(rng):
    z = rng.choice([-6, -5, -4, 4, 5, 6]); _, th = rng.choice(YES)
    return finish(rng, "m_scorebig", f"The score for {th} is {z}. Without a calculator: what is the chance?", "", "Close to 0" if z < 0 else "Close to 1",
                  ["Close to 1" if z < 0 else "Close to 0", "About 0.5", f"{'Below 0' if z < 0 else 'Above 1'}, because the score is outside the range"], f"The sigmoid of {z} is {sg(z):.3f}. It never leaves the range from 0 to 1.")
@mcq_t("loss")
def m_given(rng):
    p = rng.choice([0.1, 0.2, 0.3, 0.35, 0.7, 0.8, 0.9]); y = rng.randint(0, 1); what, _ = rng.choice(YES); g = p if y else 1 - p
    return finish(rng, "m_given", f"A model gives a chance of {p} that {what}. This {'happens' if y else 'does not happen'}. Which cost does the row add to the log loss (before averaging)?", "", f"−log({g:.2f})", [f"−log({1 - g:.2f})", f"{1 - g:.2f} squared", f"log({g:.2f}), without the minus sign"],
                  "The cost is −log of the chance that the model gave to what really happened.")
@mcq_t("loss")
def m_worst(rng):
    y = rng.randint(0, 1); a = rng.choice([0.01, 0.02, 0.03]); ps = [a, round(rng.uniform(.3, .45), 2), round(rng.uniform(.5, .65), 2), round(rng.uniform(.8, .97), 2)]; q = ps if y else [round(1 - p, 2) for p in ps]
    return finish(rng, "m_worst", f"The real answer is {y}. Which predicted chance of 1 costs the most in log loss?", "", f"{q[0]:.2f}", [f"{v:.2f}" for v in q[1:]], "The cost is highest where the model gave the smallest chance to the real answer. Confident errors cost most.")
@mcq_t("loss")
def m_base(rng):
    n = rng.choice([200, 400, 500, 1000]); s = rng.choice([0.05, 0.1, 0.2, 0.3]); _, th = rng.choice(YES)
    return finish(rng, "m_base", f"In {n} training rows there are {round(n * s)} with {th}. Which prediction is the baseline for log loss?", "", f"{s} for every row", ["0.5 for every row", "0 for every row, the most common answer", f"1 for {round(n * s)} random rows and 0 for the others"], "The baseline uses no features: it always gives the average share of 1s in the training data.")
@mcq_t("loss")
def m_read(rng):
    s = rng.choice([0.1, 0.2, 0.3, 0.4]); b = -(s * _m.log(s) + (1 - s) * _m.log(1 - s)); good = rng.random() < .5; L = round(b * (rng.uniform(.6, .85) if good else rng.uniform(1.1, 1.4)), 3)
    a = "The features help: it beats the baseline"; c = "The features do not help: it is worse than the baseline"
    return finish(rng, "m_read", f"On new data the baseline has a log loss of {b:.3f}. The model has {L:.3f}. What does this mean?", "", a if good else c, [c if good else a, f"The model is right in {max(1, round((1 - L) * 100))}% of the cases", "Nothing, because a log loss can only be compared on training data"], "Smaller is better. Always compare the loss with the baseline on the same rows.")
@mcq_t("loss")
def m_conf(rng):
    k = rng.choice([90, 93, 95, 97])
    return finish(rng, "m_conf", f"A model gives the right class in {k}% of the test rows, but its log loss is worse than the baseline. What is the likely reason?", "", "A few wrong rows had very confident predictions", ["The accuracy and the log loss always move in opposite directions", "The log loss counts only the rows with a correct class", "The model has too few features for a good log loss"], "One row with a chance of 0.001 for the real answer costs about 6.9. A few of these ruin the average.")
@mcq_t("learn")
def m_grad(rng):
    p = rng.choice([0.2, 0.3, 0.6, 0.7, 0.9]); y = rng.randint(0, 1); x = rng.choice([2, 3, 4, 5]); g = (p - y) * x
    return finish(rng, "m_grad", f"For one row p = {p}, y = {y} and x = {x}. What does it add to the gradient of w before averaging?", "", f"{g:.1f}", [f"{-g:.1f}", f"{p * x:.1f}" if y else f"{p + x:.1f}", f"{p - y + .05:.2f}"], f"(p − y) × x = ({p} − {y}) × {x}.")
@mcq_t("learn")
def m_c(rng):
    n, k = rng.choice([(60, 30), (90, 40), (120, 80)])
    return finish(rng, "m_c", f"You train on {n} rows with {k} features. The training loss is very low and the validation loss is high. Which change fits best?", "", "A smaller C", ["A larger C", "penalty=None", "A larger max_iter"], "The model learned chance patterns. In scikit-learn a smaller C is a stronger penalty, so the weights shrink.")
@mcq_t("learn")
def m_rate(rng):
    s, a = rng.choice([("jumps up and down and does not settle", "The learning rate is too large"), ("falls very slowly and is still falling after 5,000 steps", "The learning rate is too small"), ("falls quickly and then stays flat, close to scikit-learn's value", "Training has reached the lowest point")])
    o = ["The learning rate is too large", "The learning rate is too small", "Training has reached the lowest point", "The labels must be numbers from 1 to 10"]
    return finish(rng, "m_rate", f"The training loss **{s}**. What does this suggest?", "", a, [x for x in o if x != a], "Large steps jump over the lowest point; small steps need very long to reach it.")
@mcq_t("learn")
def m_differs(rng):
    a = round(rng.uniform(1.2, 2.4), 2); b = round(a * rng.uniform(.6, .8), 2)
    return finish(rng, "m_differs", f"Your own training loop gives w = {a}. `LogisticRegression()` gives {b} on the same small data. Your gradient check is fine and the loss has settled. Why do they differ?", "", "scikit-learn uses a penalty by default", ["scikit-learn starts from random weights each time", "scikit-learn uses squared error and not log loss", "scikit-learn trains on only a part of the rows"], "The default is an L2 penalty with C = 1. With penalty=None the two agree.")
@mcq_t("boundary")
def m_thr(rng):
    a, c = rng.choice([(1, 50), (2, 40), (5, 100), (10, 40), (30, 120), (20, 400), (3, 10)]); act, bad = rng.choice([("A reminder", "a missed visit"), ("An inspection", "a breakdown"), ("A phone call", "a lost customer")])
    return finish(rng, "m_thr", f"{act} costs {a} euros and always prevents {bad}, which costs {c} euros. From which chance does acting pay off?", "", f"{a / c:g}", ["0.5" if a / c != .5 else "0.7", f"{1 - a / c:g}", f"{a / c / 10:g}"], f"Act when p × {c} is larger than {a}: threshold = {a} / {c}.")
@mcq_t("boundary")
def m_move(rng):
    a, b = rng.choice([(0.5, 0.2), (0.5, 0.8), (0.3, 0.6)])
    return finish(rng, "m_move", f"You change the threshold from {a} to {b}. What happens to the decision boundary in a map of two features?", "", "It moves to a parallel line", ["It turns around the middle of the data", "It stays, because the weights do not change", "It becomes a curve"], "The weights set the direction of the line. The threshold only decides which score is needed.")
@mcq_t("boundary")
def m_curve(rng):
    s = rng.choice(["Young and old drivers have many accidents, middle-aged drivers few", "Plants die with very little and with very much water", "Machines fail at very low and at very high speed", "Shops earn little at very low and at very high prices"])
    return finish(rng, "m_curve", f"{s}. How can logistic regression learn this pattern?", "", "Add the square of the feature", ["Lower the threshold until both ends are found", "Use a much larger C, so that the line can bend", "It cannot, whatever features you give it"], "The model is linear in its features. With x and x² the chance can fall and rise again.")
@mcq_t("boundary")
def m_or(rng):
    r = rng.choice([1.5, 2, 3, 4]); f = rng.choice(["smoking", "an earlier fall", "a late payment last year", "an old filter"])
    return finish(rng, "m_or", f"In a model, {f} has an odds ratio of {r:g}. Which sentence is right?", "", f"The odds are {r:g} times as high, other features equal", [f"The probability is {r:g} times as high for every person, whatever the start", f"The probability is {r:g} percentage points higher", f"It is the cause in {r:g} of 10 cases"], "eʷ multiplies the odds. The change in the probability depends on where it starts.")
@mcq_t("boundary")
def m_orn(rng):
    r = rng.choice([1.1, 1.2, 1.5]); k = rng.choice([2, 3]); 
    return finish(rng, "m_orn", f"One more year of age has an odds ratio of {r}. What is the odds ratio of {k} more years?", "", f"{r ** k:.2f}", [f"{r * k:.2f}", f"{1 + (r - 1) * k:.2f}", f"{r:.2f}"], f"Each year multiplies the odds again: {r} to the power {k}.")
@mcq_t("classes")
def m_ovr(rng):
    k = rng.choice([4, 5, 6, 8]); w = rng.choice(["kinds of support message", "types of fruit", "ways to travel", "wards in a hospital"])
    return finish(rng, "m_ovr", f"You use one-vs-rest for {k} {w}. How many yes/no models do you train?", "", f"{k}", [f"{k - 1}", f"{k * (k - 1) // 2}", "1"], "One model per class: this class against all the others.")
@mcq_t("classes")
def m_shift(rng):
    d = rng.choice([3, 5, 10, 100])
    return finish(rng, "m_shift", f"Every softmax score of a row rises by {d}. What happens to its probabilities?", "", "They do not change", ["They all rise by the same amount", "The largest one becomes 1", "They become more equal"], "Every e to the power z is multiplied by the same number, which cancels in the division.")
@mcq_t("classes")
def m_multi(rng):
    s, a = rng.choice([("a photo shows exactly one of four fruits", "One softmax model"), ("a customer picks one of three delivery options", "One softmax model"), ("a message can be about price, delivery and returns together", "One yes/no model per label"), ("a patient can have several of five conditions together", "One yes/no model per label")])
    return finish(rng, "m_multi", f"Which model fits this case: **{s}**?", "", a, [x for x in ["One softmax model", "One yes/no model per label", "One straight line per label", "One softmax model with a lower threshold"] if x != a][:3], "Softmax makes the chances add up to 1, so it fits only when exactly one class is true.")
@mcq_t("classes")
def m_ce(rng):
    p = rng.sample([0.1, 0.2, 0.3, 0.4], 2); p.append(round(1 - sum(p), 1)); n = rng.sample(["bike", "bus", "car", "train", "tram"], 3); i = rng.randrange(3)
    c = [-_m.log(v) for v in p]; o = [f"{c[j]:.2f}" for j in range(3) if j != i]
    return finish(rng, "m_ce", f"A model gives {', '.join(f'{a} {b}' for a, b in zip(n, p))}. The person took the {n[i]}. What does this row cost in cross-entropy?", "", f"{c[i]:.2f}", o + [f"{sum(c) + .01:.2f}", f"{1 - p[i]:.2f}"], f"Only the chance of the true class counts: −log({p[i]}).")

# ---------------- coding ----------------
@code_t("score")
def k_prob(rng):
    b = round(rng.uniform(-3, 1), 1); w = [round(rng.uniform(.2, 1.2), 1), round(rng.uniform(-1.2, -.2), 1)]; X = [[rng.randint(0, 6), rng.randint(0, 5)] for _ in range(4)]
    setup = NP + f"X = np.array({X})\nb, w = {b}, np.array({w})"
    return task("k_prob", "Score, then probability", "Each row of `X` is a customer with two features. Set `z` to the list of scores (b plus weights times features) and `p` to the list of probabilities, both rounded to 3.", setup, "z = \np = ",
                [["[float(v) + 0.0 for v in z]", ev(setup, "[float(v) + 0.0 for v in (b + X @ w).round(3)]"), "z is wrong."], ["[float(v) for v in p]", ev(setup, f"[float(v) for v in {SIG}(b + X @ w).round(3)]"), "p is wrong: use the unrounded scores in the sigmoid."]], "s = b + X @ w, then 1 / (1 + np.exp(-s))",
                "s = b + X @ w\nz = s.round(3).tolist()\np = (1 / (1 + np.exp(-s))).round(3).tolist()")
@code_t("score")
def k_odds(rng):
    ps = [round(v, 2) for v in rng.sample([.05, .1, .2, .3, .4, .6, .7, .75, .8, .9, .95], 4)]; setup = NP + f"p = np.array({ps})"
    return task("k_odds", "Probability to odds to score", "Set `odds` to the list of odds and `scores` to the list of log odds (natural logarithm of the unrounded odds) for the probabilities in `p`. Round both to 3.", setup, "odds = \nscores = ",
                [["[float(v) for v in odds]", ev(setup, "[float(v) for v in (p / (1 - p)).round(3)]"), "odds is wrong."], ["[float(v) for v in scores]", ev(setup, "[float(v) for v in np.log(p / (1 - p)).round(3)]"), "scores is wrong."]], "p / (1 - p)", "o = p / (1 - p)\nodds = o.round(3).tolist()\nscores = np.log(o).round(3).tolist()")
@code_t("score")
def k_need(rng):
    b = -rng.choice([3, 4, 5, 6]); w = rng.choice([0.4, 0.5, 0.8, 1.2]); t = rng.choice([.2, .3, .7, .8, .9])
    setup = NP + f"b, w = {b}, {w}"
    return task("k_need", "Where is the chance high enough?", f"The model has one feature: z = b + w × x. Set `even` to the x where the chance is 0.5, and `x_t` to the x where the chance is {t}. Round both to 2.", setup, "even = \nx_t = ",
                [["float(even)", ev(setup, "round(-b / w, 2)"), "even is wrong."], ["float(x_t)", ev(setup, f"float(round((np.log({t} / (1 - {t})) - b) / w, 2))"), f"x_t is wrong: the score must equal the log odds of {t}."]], f"solve b + w * x = np.log({t} / (1 - {t}))", f"even = round(-b / w, 2)\nx_t = round((np.log({t} / (1 - {t})) - b) / w, 2)")
@code_t("loss")
def k_loss(rng):
    n = rng.randint(5, 8); y = [rng.randint(0, 1) for _ in range(n)]; y[0], y[1] = 0, 1; p = [round(rng.uniform(.05, .95), 2) for _ in range(n)]
    setup = NP + f"y = np.array({y})\np = np.array({p})"
    return task("k_loss", "Log loss by hand", "Set `cost` to the list of the costs of the rows, −log(chance given to the real answer), rounded to 3. Set `loss` to the average of the unrounded costs, rounded to 4.", setup, "cost = \nloss = ",
                [["[float(v) for v in cost]", ev(setup, "[float(v) for v in (-np.log(np.where(y == 1, p, 1 - p))).round(3)]"), "cost is wrong: use 1 - p when y is 0."], ["float(loss)", ev(setup, "float((-np.log(np.where(y == 1, p, 1 - p))).mean().round(4))"), "loss is wrong."]], "np.where(y == 1, p, 1 - p)", "c = -np.log(np.where(y == 1, p, 1 - p))\ncost = c.round(3).tolist()\nloss = c.mean().round(4)")
@code_t("loss")
def k_base(rng):
    n = rng.choice([20, 25, 40]); k = rng.randint(3, 9); y = [1] * k + [0] * (n - k); rng.shuffle(y); m = 8; t = [1, 0] + [rng.randint(0, 1) for _ in range(m - 2)]; p = [round(min(.95, max(.05, (.65 if v else .25) + rng.uniform(-.25, .25))), 2) for v in t]
    setup = NP + f"y_train = np.array({y})\ny_test = np.array({t})\np_test = np.array({p})      # the model's chances for the test rows"
    L = "(lambda y, p: -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())"
    return task("k_base", "Is the model better than the baseline?", "The baseline gives every test row the share of 1s in `y_train`. Set `base` to its log loss on the test rows and `model` to the log loss of `p_test`, both rounded to 4. Set `better` to True if the model has the lower loss.", setup, "base = \nmodel = \nbetter = ",
                [["float(base)", ev(setup, f"float(round({L}(y_test, np.full(len(y_test), y_train.mean())), 4))"), "base is wrong: use the share from the training data."], ["float(model)", ev(setup, f"float(round({L}(y_test, p_test), 4))"), "model is wrong."], ["bool(better)", ev(setup, f"bool({L}(y_test, p_test) < {L}(y_test, np.full(len(y_test), y_train.mean())))"), "better is wrong."]],
                "np.full(len(y_test), y_train.mean())", "def loss(y, p):\n    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()\nbase = round(loss(y_test, np.full(len(y_test), y_train.mean())), 4)\nmodel = round(loss(y_test, p_test), 4)\nbetter = bool(model < base)")
@code_t("loss")
def k_expensive(rng):
    n = 7; ids = rng.sample(["P11", "P24", "P32", "P47", "P58", "P63", "P75", "P86"], n); y = [rng.randint(0, 1) for _ in range(n)]; p = [round((.6 + .35 * rng.random()) if v else (.4 - .35 * rng.random()), 2) for v in y]
    i = rng.randrange(n); p[i] = rng.choice([.01, .02, .03]) if y[i] else rng.choice([.97, .98, .99]); setup = NP + f"ids = {ids}\ny = np.array({y})\np = np.array({p})"
    c = "(-np.log(np.where(y == 1, p, 1 - p)))"
    return task("k_expensive", "Find the confident error", "Set `worst` to the id of the row with the highest cost in log loss. Set `share` to its cost divided by the sum of all costs, in percent, rounded to 1.", setup, "worst = \nshare = ",
                [["str(worst)", ids[i], "worst is wrong."], ["float(share)", ev(setup, f"float(round({c}.max() / {c}.sum() * 100, 1))"), "share is wrong."]], "cost = -np.log(np.where(y == 1, p, 1 - p)); cost.argmax()", "cost = -np.log(np.where(y == 1, p, 1 - p))\nworst = ids[cost.argmax()]\nshare = round(cost.max() / cost.sum() * 100, 1)")
@code_t("learn")
def k_grad(rng):
    x, y = small(rng); b, w = round(rng.uniform(-.5, .5), 1), round(rng.uniform(.2, 1), 1); r = rng.choice([.1, .5, 1])
    setup = NP + f"x = np.array({x})\ny = np.array({y})\nb, w, rate = {b}, {w}, {r}"; p = f"{SIG}(b + w * x)"
    return task("k_grad", "One step of gradient descent", "Calculate the chances with the present `b` and `w`. Set `grad_b` and `grad_w` to the gradient of the log loss (averages over the rows), rounded to 4. Set `new_w` to w after one step with the learning rate `rate`, using the unrounded gradient, rounded to 4.", setup, "grad_b = \ngrad_w = \nnew_w = ",
                [["[float(grad_b), float(grad_w)]", ev(setup, f"[float(round(({p} - y).mean(), 4)), float(round((({p} - y) * x).mean(), 4))]"), "grad_b or grad_w is wrong."], ["float(new_w)", ev(setup, f"float(round(w - rate * (({p} - y) * x).mean(), 4))"), "new_w is wrong: step against the gradient."]],
                "error = p - y; (error * x).mean()", "p = 1 / (1 + np.exp(-(b + w * x)))\ng = ((p - y) * x).mean()\ngrad_b = round((p - y).mean(), 4)\ngrad_w = round(g, 4)\nnew_w = round(w - rate * g, 4)")
@code_t("learn")
def k_loop(rng):
    x, y = small(rng, 8); s = rng.choice([50, 100, 200]); r = rng.choice([.1, .2, .3])
    setup = NP + f"x = np.array({x})\ny = np.array({y})"
    sol = f"b, w = 0.0, 0.0\nfor step in range({s}):\n    p = 1 / (1 + np.exp(-(b + w * x)))\n    b, w = b - {r} * (p - y).mean(), w - {r} * ((p - y) * x).mean()\nb, w = round(b, 3), round(w, 3)"
    return task("k_loop", "Train the model", f"Start with `b = 0` and `w = 0`. Do {s} steps of gradient descent on the log loss with learning rate {r}. Update both weights from the same chances. Round `b` and `w` to 3 at the end.", setup, "b = 0.0\nw = 0.0\n",
                [["[float(b) + 0.0, float(w) + 0.0]", ev(setup + "\n" + sol, "[float(b) + 0.0, float(w) + 0.0]"), "b or w is wrong."]], "p = 1 / (1 + np.exp(-(b + w * x))) inside the loop", sol)
@code_t("learn")
def k_pickc(rng):
    seed = rng.randint(1, 9999); cs = rng.choice([[.01, .1, 1, 100], [.005, .05, 1, 50], [.02, .2, 2, 200]])
    setup = NP + f"from sklearn.linear_model import LogisticRegression\nfrom sklearn.metrics import log_loss\nrng = np.random.default_rng({seed})\nX = rng.normal(size=(300, 12))\ny = (rng.random(300) < 1 / (1 + np.exp(-(X[:, 0] - 0.7 * X[:, 1])))).astype(int)\nX_tr, y_tr, X_val, y_val = X[:80], y[:80], X[80:], y[80:]\nvalues = {cs}"
    e = "{c: float(round(log_loss(y_val, LogisticRegression(C=c).fit(X_tr, y_tr).predict_proba(X_val)[:, 1]), 3)) for c in values}"
    return task("k_pickc", "Choose C on validation data", "For each C in `values`, fit `LogisticRegression(C=C)` on the training rows and calculate the log loss on the validation rows. Set `losses` to a dictionary from C to the loss rounded to 3, and `best` to the C with the lowest loss (the first one if two are equal).", setup, "losses = \nbest = ",
                [["{str(k): float(v) for k, v in losses.items()}", ev(setup, f"{{str(k): v for k, v in {e}.items()}}"), "losses is wrong."], ["float(best)", ev(setup, f"(lambda d: float(min(d, key=d.get)))({e})"), "best is wrong."]], "model.predict_proba(X_val)[:, 1] gives the chance of class 1",
                "losses = {}\nfor C in values:\n    m = LogisticRegression(C=C).fit(X_tr, y_tr)\n    losses[C] = round(log_loss(y_val, m.predict_proba(X_val)[:, 1]), 3)\nbest = min(losses, key=losses.get)")
@code_t("boundary")
def k_cost(rng):
    a, c = rng.choice([(2, 40), (5, 50), (10, 40), (20, 200)]); n = 10; p = [round(rng.uniform(.01, .7), 2) for _ in range(n)]; y = [int(rng.random() < max(v, .2)) for v in p]
    setup = NP + f"p = np.array({p})\nhappened = np.array({y})\naction, miss = {a}, {c}      # euros: acting on one case, one missed case"
    cost = "(lambda t: int((p >= t).sum() * action + ((p < t) & (happened == 1)).sum() * miss))"
    return task("k_cost", "What does a threshold cost?", "Acting on a case prevents the loss. Set `best` to the break-even threshold (cost of acting ÷ cost of a missed case). Set `cost_half` and `cost_best` to the total cost in euros with the thresholds 0.5 and `best`. Act when p is at least the threshold.", setup, "best = \ncost_half = \ncost_best = ",
                [["round(float(best), 4)", a / c, "best is wrong."], ["int(cost_half)", ev(setup, f"{cost}(0.5)"), "cost_half is wrong."], ["int(cost_best)", ev(setup, f"{cost}(action / miss)"), "cost_best is wrong."]], "act = p >= t; missed = ~act & (happened == 1)",
                "def cost(t):\n    act = p >= t\n    return act.sum() * action + (~act & (happened == 1)).sum() * miss\nbest = action / miss\ncost_half = cost(0.5)\ncost_best = cost(best)")
@code_t("boundary")
def k_border(rng):
    b = -rng.choice([4, 6, 8]); w1, w2 = rng.choice([.4, .5, .8]), rng.choice([.5, 1, 2]); t = rng.choice([.2, .3, .7, .8]); xs = rng.sample(range(0, 9), 3)
    setup = NP + f"b, w1, w2 = {b}, {w1}, {w2}\nx1 = np.array({xs})"
    return task("k_border", "Draw the boundary", f"For each value in `x1`, find the x2 on the decision boundary. Set `half` to the list for the threshold 0.5 and `strict` to the list for the threshold {t}. Round to 2.", setup, "half = \nstrict = ",
                [["[float(v) + 0.0 for v in half]", ev(setup, "[float(v) + 0.0 for v in (-(b + w1 * x1) / w2).round(2)]"), "half is wrong."], ["[float(v) + 0.0 for v in strict]", ev(setup, f"[float(v) + 0.0 for v in ((np.log({t} / (1 - {t})) - b - w1 * x1) / w2).round(2)]"), "strict is wrong: the score must equal the log odds of the threshold."]], "solve b + w1 * x1 + w2 * x2 = np.log(t / (1 - t)) for x2",
                f"half = (-(b + w1 * x1) / w2).round(2).tolist()\nstrict = ((np.log({t} / (1 - {t})) - b - w1 * x1) / w2).round(2).tolist()")
@code_t("boundary")
def k_ratio(rng):
    c = rng.sample(["age", "late_payments", "visits", "debt", "distance"], 3); w = [round(rng.uniform(-1.2, 1.2), 2) or .1 for _ in c]; b = round(rng.uniform(-3, -1), 1); k = rng.choice([2, 5]); 
    setup = NP + f"b = {b}\nweights = {dict(zip(c, w))}"
    return task("k_ratio", "Odds ratios and a chance", f"Set `ratios` to a dictionary from each feature to its odds ratio, rounded to 2. All features are 0 for a new case except `{c[0]}`, which is {k}. Set `p` to its probability, rounded to 3.", setup, "ratios = \np = ",
                [["{k: float(v) for k, v in ratios.items()}", ev(setup, "{k: float(round(np.exp(v), 2)) for k, v in weights.items()}"), "ratios is wrong: e to the power of the weight."], ["float(p)", ev(setup, f"float(round(1 / (1 + np.exp(-(b + weights['{c[0]}'] * {k}))), 3))"), "p is wrong."]], "np.exp(weight)", f"ratios = {{k: round(float(np.exp(v)), 2) for k, v in weights.items()}}\np = round(1 / (1 + np.exp(-(b + weights['{c[0]}'] * {k}))), 3)")
@code_t("classes")
def k_soft(rng):
    n = rng.sample(["bike", "bus", "car", "train"], 3); z = rng.sample([-2, -1, -.5, 0, .5, 1, 1.5, 2, 3], 3); big = rng.choice([0, 1000]); t = rng.choice(n)
    setup = NP + f"names = {n}\nscores = np.array({[v + big for v in z]})\ntrue = '{t}'"
    e = "(lambda e: e / e.sum())(np.exp(scores - scores.max()))"
    return task("k_soft", "Softmax and its loss", "Set `p` to the list of softmax probabilities, rounded to 3. Subtract the largest score first, because scores can be very large. Set `guess` to the name with the highest probability and `cost` to −log(unrounded probability of `true`), rounded to 3.", setup, "p = \nguess = \ncost = ",
                [["[float(v) for v in p]", ev(setup, f"[float(v) for v in {e}.round(3)]"), "p is wrong."], ["str(guess)", ev(setup, "names[int(scores.argmax())]"), "guess is wrong."], ["float(cost)", ev(setup, f"float(round(-np.log({e}[names.index(true)]), 3)) + 0.0"), "cost is wrong."]], "e = np.exp(scores - scores.max()); e / e.sum()",
                "e = np.exp(scores - scores.max())\nq = e / e.sum()\np = q.round(3).tolist()\nguess = names[q.argmax()]\ncost = round(-np.log(q[names.index(true)]), 3)")
@code_t("classes")
def k_table(rng):
    n = 5; Z = [[round(rng.uniform(-2, 2), 1) for _ in range(3)] for _ in range(n)]; y = [rng.randint(0, 2) for _ in range(n)]
    setup = NP + f"Z = np.array({Z})      # one row per message, one score per class\ny = np.array({y})      # the true class: 0, 1 or 2"
    P = "(np.exp(Z) / np.exp(Z).sum(axis=1, keepdims=True))"
    return task("k_table", "Cross-entropy for several rows", "Turn each **row** of `Z` into probabilities with softmax. Set `loss` to the cross-entropy, the average of −log(probability of the true class), rounded to 4. Set `right` to the number of rows where the most likely class is the true one.", setup, "loss = \nright = ",
                [["float(loss)", ev(setup, f"float(round(-np.log({P}[np.arange(len(y)), y]).mean(), 4))"), "loss is wrong: each row must add up to 1."], ["int(right)", ev(setup, "int((Z.argmax(axis=1) == y).sum())"), "right is wrong."]], "E.sum(axis=1, keepdims=True), then P[np.arange(len(y)), y]", "E = np.exp(Z)\nP = E / E.sum(axis=1, keepdims=True)\nloss = round(-np.log(P[np.arange(len(y)), y]).mean(), 4)\nright = (P.argmax(axis=1) == y).sum()")
@code_t("classes")
def k_perclass(rng):
    n = rng.sample(["payment", "delivery", "returns", "account"], 3); t = [n[0]] * 6 + [n[1]] * 3 + [n[2]] * 3; rng.shuffle(t); g = [v if rng.random() < .65 else rng.choice(n) for v in t]
    setup = NP + f"true = np.array({t})\nguess = np.array({g})"
    return task("k_perclass", "A result for each class", "Set `found` to a dictionary from each class (in alphabetical order) to the share of its messages that were guessed correctly, rounded to 2. Set `total` to the share of all correct guesses and `base` to the share you get by always guessing the most common true class, both rounded to 2.", setup, "found = \ntotal = \nbase = ",
                [["{str(k): float(v) for k, v in found.items()}", ev(setup, "{str(k): float(round((guess[true == k] == k).mean(), 2)) for k in np.unique(true)}"), "found is wrong: divide by the number of true messages in the class."], ["float(total)", ev(setup, "float(round((true == guess).mean(), 2))"), "total is wrong."], ["float(base)", 0.5, "base is wrong."]], "(guess[true == k] == k).mean()",
                "found = {str(k): round((guess[true == k] == k).mean(), 2) for k in np.unique(true)}\ntotal = round((true == guess).mean(), 2)\nbase = round(max((true == k).mean() for k in np.unique(true)), 2)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
