# Machine Learning lesson 9 (support vector machines): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

NP = "import numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
PAIR = [("vibration", "heat", "machine"), ("weight", "echo", "bottle"), ("length", "width", "part"), ("sugar", "firmness", "melon"), ("speed", "braking", "trip")]
TRI = [(3, 4, 5), (6, 8, 10), (4, 3, 5), (5, 12, 13), (8, 6, 10)]
def cloud(rng, n=6, gap=0):
    """two groups of whole-number points, and labels -1 / +1."""
    a = rng.randint(4, 7) + gap; X = [[rng.randint(0, 3), rng.randint(0, 3)] for _ in range(n // 2)] + [[a + rng.randint(0, 3), a + rng.randint(0, 3)] for _ in range(n - n // 2)]
    return X, [-1] * (n // 2) + [1] * (n - n // 2)
def noisy(rng, n, d=2, s=1.0):
    """seeded setup with n rows, d columns and overlapping classes."""
    return NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\ny = np.where(rng.random({n}) < 0.5, 1, -1)\nX = (rng.normal(0, 1, ({n}, {d})) + {s} * y[:, None]).round(2)"

# ---------------- multiple choice ----------------
@mcq_t("margin")
def m_dist(rng):
    a, b, l = rng.choice(TRI); d = rng.choice([2, 3, 4]); sgn = rng.choice([-1, 1]); s = sgn * d * l; c, e = ("+1", "−1") if sgn > 0 else ("−1", "+1"); x = rng.choice(PAIR)[2]
    return finish(rng, "m_dist", f"A linear rule has w = ({a}, {b}). One {x} has score {s}. What do we know about it?", "", f"Class {c}, {d} units from the boundary",
                  [f"Class {e}, {d} units from the boundary", f"Class {c}, {abs(s)} units from the boundary", f"Class {c}, {round(abs(s) / (a + b), 2):g} units from the boundary"], f"The sign gives the class. ‖w‖ = √({a}² + {b}²) = {l}, and {abs(s)} / {l} = {d}.")
@mcq_t("margin")
def m_width(rng):
    n = rng.choice([0.1, 0.2, 0.25, 0.4, 0.5, 4, 5, 8]); w = 2 / n
    return finish(rng, "m_width", f"The edges of the street have scores −1 and +1, and ‖w‖ = {n:g}. How wide is the street from edge to edge?", "", f"{w:g}", [f"{1 / n:g}", f"{2 * n:g}", f"{4 / n:g}"], f"Width = 2 / ‖w‖ = 2 / {n:g} = {w:g}. The distance from the boundary to one edge is half of that.")
@mcq_t("margin")
def m_gap(rng):
    lo = sorted(rng.sample(range(1, 12), 3)); g = rng.choice([3, 5, 7]); hi = [lo[-1] + g] + sorted(rng.sample(range(lo[-1] + g + 1, lo[-1] + g + 9), 2)); a, b = rng.sample(["healthy", "failing", "sound", "cracked"], 2); m = lo[-1] + g / 2
    return finish(rng, "m_gap", f"Along one direction, class −1 lies at {lo} and class +1 at {hi}. Where does a widest-street rule put its cut-off?", "", f"At {m:g}", [f"At {lo[-1]}", f"At {hi[0]}", f"At {round((sum(lo) + sum(hi)) / 6 + (0.3 if abs((sum(lo) + sum(hi)) / 6 - m) < 0.1 else 0), 1):g}"], f"The gap runs from {lo[-1]} to {hi[0]}, and the cut-off stands in its middle. The averages of the classes do not matter.")
@mcq_t("margin")
def m_remove(rng):
    x = rng.choice(PAIR)[2]; k = rng.choice([3, 5, 10])
    case, a = rng.choice([(f"{k} cases far outside the street, on the right side", "The boundary stays where it is"), ("one case on the edge of the street, the only support vector of its class", "The boundary can move, and the street can become wider")])
    return finish(rng, "m_remove", f"A separable data set describes one {x} per row. You delete **{case}**, and train the hard-margin SVM again. What happens?", "", a,
                  [o for o in ["The boundary stays where it is", "The boundary can move, and the street can become wider", "The boundary moves away from the deleted rows", "The street becomes narrower, because there is less data"] if o != a], "Only support vectors hold the street. Taking one away removes a limit, so the street can only stay or grow.")
@mcq_t("soft")
def m_hinge(rng):
    y = rng.choice([-1, 1]); s = rng.choice([-1.6, -0.7, -0.4, 0.3, 0.6, 0.8, 1.4, 2.2]); h = max(0, 1 - y * s); o = max(0, 1 + y * s)
    w = [x for x in (f"{o:g}", f"{abs(s):g}", f"{round(-h, 2):g}" if h else f"{round(1 - y * s, 2):g}", f"{round(h + 1, 2):g}", "0.5") if x != f"{round(h, 2):g}"]
    return finish(rng, "m_hinge", f"A case has label {y:+d} and score {s:+g}. What is its hinge loss?", "", f"{round(h, 2):g}", list(dict.fromkeys(w)), f"max(0, 1 − y × score) with y × score = {y * s:g}.")
@mcq_t("soft")
def m_zone(rng):
    v = rng.choice([round(rng.uniform(1.1, 3), 1), round(rng.uniform(0.1, 0.9), 1), -round(rng.uniform(0.2, 2), 1)])
    opts = ["Right side, outside the street", "Right side, but inside the street", "Wrong side of the boundary", "Exactly on the boundary"]; a = opts[0 if v > 1 else 1 if v > 0 else 2]
    return finish(rng, "m_zone", f"A training case has y × score = {v}. Where does it stand?", "", a, [o for o in opts if o != a], "1 or more: outside the street. Between 0 and 1: inside it, still right. Below 0: wrong side.")
@mcq_t("soft")
def m_c(rng):
    tr, va = rng.choice([(99, 78), (98, 74), (100, 81)]); lo = rng.choice([54, 57, 61]); over = rng.random() < 0.5; c = rng.choice([100, 1000]) if over else rng.choice([0.0001, 0.001])
    q = f"A linear SVM with C = {c:g} scores {tr}% on training and {va}% on validation data." if over else f"A linear SVM with C = {c:g} scores {lo}% on training and {lo - 1}% on validation data. The larger class is {lo - 2}%."
    a, b = "Lower C, to widen the street", "Raise C, to make mistakes cost more"
    return finish(rng, "m_c", q + " What do you try first?", "", a if over else b, [b if over else a, "Keep C, and judge only by the training score", "Delete all the support vectors"], "A big gap to validation means overfitting: regularise more with a smaller C. Low scores on both mean that mistakes are too cheap.")
@mcq_t("soft")
def m_loss(rng):
    v = rng.choice([1.5, 2, 3, 4])
    q, a, w = rng.choice([(f"A case has y × score = {v:g}. How do hinge loss and log loss differ there?", "Hinge loss is exactly 0; log loss is small, but above 0", ["Both are exactly 0", "Log loss is exactly 0; hinge loss is small, but above 0", "Both keep falling in a straight line as the score grows"]),
                          ("Why does an SVM ignore cases far on the right side, while logistic regression does not?", "The hinge loss is flat there, so they push with zero", ["The SVM deletes these easy cases before the training starts", "The log loss is flat there, so they push with zero", "The SVM gives each case the same weight"])])
    return finish(rng, "m_loss", q, "", a, w, "Hinge loss is 0 from y × score = 1 on. Log loss only comes close to 0.")
@mcq_t("train")
def m_push(rng):
    v = [round(rng.uniform(1.1, 3), 1), round(rng.uniform(0.1, 0.9), 1), -round(rng.uniform(0.2, 2), 1), round(rng.uniform(1.1, 3), 1)]; n = ["A", "B", "C", "D"]; o = list(range(4)); rng.shuffle(o); v = [v[i] for i in o]
    f = lambda t: " and ".join(n[i] for i in range(4) if t(v[i])); a = f(lambda z: z < 1)
    return finish(rng, "m_push", "Four cases have these values of y × score: " + ", ".join(f"{k} = {z}" for k, z in zip(n, v)) + ". Which ones push w in the next sub-gradient step?", "", a, [f(lambda z: z > 1), f(lambda z: z < 0) + " only", "All four"], "A case pushes when y × score is below 1: in the street or on the wrong side.")
@mcq_t("train")
def m_lam(rng):
    n, lam = rng.choice([(200, 0.01), (500, 0.01), (1000, 0.001), (100, 0.05), (400, 0.02), (2000, 0.001)]); c = 1 / (lam * n)
    return finish(rng, "m_lam", f"You train with λ = {lam:g} and the average hinge loss on {n:,} rows. Which C in `SVC` gives the same balance?", "", f"{c:g}", [f"{lam * n:g}" if lam * n != c else f"{2 * c:g}", f"{1 / lam:g}", f"{lam:g}"], f"C = 1 / (λ × n) = 1 / ({lam:g} × {n}).")
@mcq_t("train")
def m_scale(rng):
    a, ra, b, rb = rng.choice([("age in years", "20 to 70", "income in euros", "20,000 to 80,000"), ("height in metres", "1.5 to 2.0", "weight in grams", "50,000 to 100,000"), ("rooms", "1 to 6", "price in euros", "90,000 to 700,000"), ("sleep in hours", "4 to 10", "steps a day", "500 to 20,000")])
    return finish(rng, "m_scale", f"An RBF SVM gets two raw columns: {a} ({ra}) and {b} ({rb}). What happens?", "", f"The distance depends almost only on {b.split(' in ')[0]}", [f"The distance depends almost only on {a.split(' in ')[0]}", "Both columns count equally, whatever their units are", "The training stops with an error about the units"], "The column with the largest numbers dominates every distance. Scale the columns first.")
@mcq_t("train")
def m_tool(rng):
    q, a = rng.choice([("30,000 short texts with 40,000 word columns, all in memory", "`LinearSVC`"), ("400 parts with 4 scaled measurements and a curved boundary", "`SVC(kernel=\"rbf\")`"), ("a number to predict, with errors up to 2 units free", "`SVR`"), ("rows that arrive in parts and never fit in memory together", "`SGDClassifier(loss=\"hinge\")`")])
    return finish(rng, "m_tool", f"Which scikit-learn class do you try first for **{q}**?", "", a, [o for o in ["`LinearSVC`", "`SVC(kernel=\"rbf\")`", "`SVR`", "`SGDClassifier(loss=\"hinge\")`"] if o != a], "Kernels suit small data, linear models suit large data, SGD can learn in parts, and SVR predicts numbers.")
@mcq_t("kernel")
def m_poly(rng):
    a, b = [rng.randint(1, 4), rng.randint(1, 4)], [rng.randint(1, 4), rng.randint(0, 3)]; d = a[0] * b[0] + a[1] * b[1]
    return finish(rng, "m_poly", f"The polynomial kernel is (a · b + 1)². What is it for a = ({a[0]}, {a[1]}) and b = ({b[0]}, {b[1]})?", "", f"{(d + 1) ** 2}", [f"{d ** 2 + 1}", f"{d ** 2}", f"{2 * (d + 1)}"] + [f"{(d + 2) ** 2}"], f"a · b = {d}. Add 1 and square: {d + 1}².")
@mcq_t("kernel")
def m_gamma(rng):
    n = rng.choice([200, 500, 800]); big = rng.random() < 0.5
    q = f"99% on training data, 79% on validation data, and {round(n * 0.95)} of {n} rows are support vectors" if big else "the same class for almost every case, on training and on validation data, with gamma = 0.0001"
    a = "Gamma is too large: lower it" if big else "Gamma is too small: raise it"
    return finish(rng, "m_gamma", f"An RBF SVM shows this: {q}. What is the most likely reason?", "", a, [o for o in ["Gamma is too large: lower it", "Gamma is too small: raise it", "The kernel needs more classes", "The labels should be 0 and 1"] if o != a], "A large gamma draws islands around single cases. A tiny one makes all cases look alike.")
@mcq_t("kernel")
def m_rbf(rng):
    g = rng.choice([0.1, 0.5, 2]); q, a = rng.choice([("two equal cases", "1"), ("two cases that are extremely far apart", "Almost 0")])
    return finish(rng, "m_rbf", f"What is the RBF similarity exp(−{g} × squared distance) for **{q}**?", "", a, [o for o in ["1", "Almost 0", f"{g}", f"Almost −{g}"] if o != a], "exp(0) = 1 for equal cases, and the value falls towards 0 with distance. It is never negative.")
@mcq_t("kernel")
def m_lift(rng):
    lo, hi, u = rng.choice([(2, 8, "°C"), (10, 20, "minutes"), (30, 50, "% humidity"), (6, 8, "pH")]); m = (lo + hi) / 2
    return finish(rng, "m_lift", f"A product is good only between {lo} and {hi} {u}. Which new column lets **one** cut-off separate good from bad?", "", f"(x − {m:g})²", [f"(x − {m:g}) × 2", f"{m:g} × x + {hi}", f"x − {lo}"], "The squared distance from the middle is small for good values and large on both sides. The others only shift or stretch the column.")
@mcq_t("work")
def m_pairs(rng):
    k = rng.randint(4, 9); a = k * (k - 1) // 2; w = rng.choice(["kinds of fruit", "types of vehicle", "topics of messages", "grades of wood"])
    return finish(rng, "m_pairs", f"`SVC` learns to sort {k} {w} with one-vs-one. How many two-class models does it train?", "", f"{a}", [f"{k}", f"{k * (k - 1)}", f"{k - 1}"], f"{k} × {k - 1} / 2 = {a}: one model for each pair.")
@mcq_t("work")
def m_mem(rng):
    n, f = rng.choice([1000, 2000, 5000]), rng.choice([3, 4, 5, 10])
    return finish(rng, "m_mem", f"Your data grows from {n:,} to {n * f:,} rows. How many times larger is the full kernel table?", "", f"{f * f} times", [f"{f} times", f"{2 * f} times", f"{f ** 3} times"], f"The table has rows × rows entries: {f} × {f} = {f * f}.")
@mcq_t("work")
def m_eps(rng):
    e = rng.choice([2, 3, 5]); r = rng.randint(30, 80); k = rng.choice([-9, -7, -6, -1, 1, 6, 8, 10]); c = max(0, abs(k) - e)
    return finish(rng, "m_eps", f"SVR uses epsilon = {e}. The real value is {r} and the prediction {r + k}. What does this case cost?", "", f"{c}", [f"{abs(k) + e}", f"{abs(k)}", f"{-c if c else e}"], f"The error is {abs(k)}. The first {e} are free: max(0, {abs(k)} − {e}).")
@mcq_t("work")
def m_model(rng):
    q, a = rng.choice([("a chance of default for each loan, to calculate the expected loss", "Logistic regression"), ("900 scaled lab samples, two classes, and a clearly curved boundary", "An RBF SVM"), ("900,000 rows with categories, missing values and a curved boundary", "A tree ensemble")])
    return finish(rng, "m_model", f"Which model is a sensible first choice for **{q}**?", "", a, [o for o in ["Logistic regression", "An RBF SVM", "A tree ensemble", "SVR with epsilon 0"] if o != a], "Logistic regression gives probabilities, kernels suit small numeric data, and tree ensembles suit large mixed tables.")
@mcq_t("work")
def m_edge(rng):
    g = rng.choice([[0.01, 0.1, 1], [0.1, 1, 10], [1, 10, 100]]); up = rng.random() < 0.5; b = g[-1] if up else g[0]; n = b * 10 if up else b / 10
    return finish(rng, "m_edge", f"A cross-validated grid over C = {g[0]:g}, {g[1]:g}, {g[2]:g} finds that C = {b:g} is best. What do you do next?", "", f"Add C = {n:g} to the grid and search again", [f"Take C = {g[1]:g}, the middle of the grid", f"Compare the three values on the test data", f"Add C = {round(b * 1.01, 5):g} to the grid and search again"], "The best value is at the edge of the grid, so a better one may lie outside. Move in steps of ten.")

# ---------------- coding ----------------
@code_t("margin")
def k_score(rng):
    X, _ = cloud(rng, 5); a, b, l = rng.choice(TRI); c = -rng.randint(10, 40) - 0.5; p, q, t = rng.choice(PAIR)
    setup = NP + f"X = np.array({X})      # {p}, {q}: one row per {t}\nw = np.array([{a}, {b}])\nb = {c}"
    return task("k_score", "Scores, classes and distances", "Set `score` to w · x + b for every row, `label` to 1 where the score is above 0 and −1 elsewhere, and `distance` to the size of the score divided by the length of w, rounded to 2. All three as lists.", setup, "score = \nlabel = \ndistance = ",
                [["[float(v) for v in score]", ev(setup, "[float(v) for v in X @ w + b]"), "score is wrong."], ["[int(v) for v in label]", ev(setup, "[int(v) for v in np.where(X @ w + b > 0, 1, -1)]"), "label is wrong."], ["[float(v) for v in distance]", ev(setup, "[float(v) for v in (np.abs(X @ w + b) / np.linalg.norm(w)).round(2)]"), "distance is wrong: divide by the length of w."]],
                "X @ w + b, and np.linalg.norm(w)", "s = X @ w + b\nscore = s.tolist()\nlabel = np.where(s > 0, 1, -1).tolist()\ndistance = (np.abs(s) / np.linalg.norm(w)).round(2).tolist()")
@code_t("margin")
def k_width(rng):
    X, y = cloud(rng, 6); step = rng.choice([5, 10, 15])
    setup = NP + f"X = np.array({X})\ny = np.array({y})\nangles = list(range(0, 91, {step}))      # degrees"
    f = "(lambda d: (lambda p: p[y == 1].min() - p[y == -1].max())(X @ np.array([np.cos(np.radians(d)), np.sin(np.radians(d))])))"
    return task("k_width", "Search for the widest street", "For an angle in degrees, the direction is u = (cos, sin). The width is the smallest X · u of class +1 minus the largest X · u of class −1. Set `width` to the largest width over all `angles`, rounded to 3, and `widths` to the list of all widths, in the order of `angles`, each rounded to 3.", setup, "widths = \nwidth = ",
                [["[float(v) for v in widths]", ev(setup, f"[float(round({f}(d), 3)) for d in angles]"), "widths is wrong."], ["float(width)", ev(setup, f"float(round(max({f}(d) for d in angles), 3))"), "width is wrong."]],
                "a = np.radians(d); u = np.array([np.cos(a), np.sin(a)]); p = X @ u", "widths = []\nfor d in angles:\n    a = np.radians(d)\n    p = X @ np.array([np.cos(a), np.sin(a)])\n    widths.append(float(round(p[y == 1].min() - p[y == -1].max(), 3)))\nwidth = max(widths)")
@code_t("margin")
def k_sv(rng):
    k = rng.choice([1, 2, 4]); dx, dy = rng.choice([(3, 4), (4, 3), (6, 8)]); x0, y0 = rng.randint(0, 3), rng.randint(0, 3); q = dx * dx + dy * dy; w = [round(2 * dx / q, 4), round(2 * dy / q, 4)]; b = round(-1 - w[0] * x0 - w[1] * y0, 4)
    P = [([x0, y0], -1), ([x0 + dx, y0 + dy], 1)] + [([x0 - rng.randint(1, 3), y0 - rng.randint(0, 2)], -1) for _ in range(2)] + [([x0 + dx + rng.randint(1, 3), y0 + dy + rng.randint(0, 2)], 1) for _ in range(2)]; rng.shuffle(P)
    setup = NP + f"X = np.array({[p for p, _ in P]})\ny = np.array({[l for _, l in P]})\nw = np.array({w})\nb = {b}"
    return task("k_sv", "Who holds the street in place?", "The edges of the street have scores −1 and +1. Set `width` to the width of the street, rounded to 2. Set `support` to the list of row positions whose y × score, rounded to 2, is exactly 1.", setup, "width = \nsupport = ",
                [["float(width)", ev(setup, "float(round(2 / np.linalg.norm(w), 2))"), "width is wrong."], ["[int(i) for i in support]", ev(setup, "[int(i) for i in np.flatnonzero((y * (X @ w + b)).round(2) == 1)]"), "support is wrong."]],
                "2 / np.linalg.norm(w), and np.flatnonzero(condition)", "width = round(float(2 / np.linalg.norm(w)), 2)\nsupport = np.flatnonzero((y * (X @ w + b)).round(2) == 1).tolist()")
@code_t("soft")
def k_hinge(rng):
    n = rng.choice([6, 7, 9]); y = [rng.choice([-1, 1]) for _ in range(n)]; s = [round(rng.uniform(-2.5, 2.5), 1) for _ in range(n)]
    setup = NP + f"y = np.array({y})\nscore = np.array({s})"
    return task("k_hinge", "Hinge loss", "Set `loss` to the list of hinge losses max(0, 1 − y × score), each rounded to 2, and `average` to the mean of the unrounded losses, rounded to 3.", setup, "loss = \naverage = ",
                [["[float(v) + 0.0 for v in loss]", ev(setup, "[float(v) + 0.0 for v in np.maximum(0, 1 - y * score).round(2)]"), "loss is wrong."], ["float(average)", ev(setup, "float(round(np.maximum(0, 1 - y * score).mean(), 3))"), "average is wrong."]],
                "np.maximum(0, 1 - y * score)", "h = np.maximum(0, 1 - y * score)\nloss = h.round(2).tolist()\naverage = round(float(h.mean()), 3)")
@code_t("soft")
def k_zones(rng):
    setup = noisy(rng, 40, s=rng.choice([0.6, 0.8, 1.0])) + f"\nw = np.array([{rng.choice([0.6, 0.8, 1.1])}, {rng.choice([0.5, 0.9, 1.2])}])\nb = {rng.choice([-0.2, 0.1, 0.3])}"
    m = "(y * (X @ w + b))"
    return task("k_zones", "Count the three zones", "Use y × score. Set `outside` to the number of cases with a value of 1 or more, `inside` to the number from 0 up to, but not including, 1, and `wrong` to the number below 0.", setup, "outside = \ninside = \nwrong = ",
                [["[int(outside), int(inside), int(wrong)]", ev(setup, f"[int(({m} >= 1).sum()), int((({m} >= 0) & ({m} < 1)).sum()), int(({m} < 0).sum())]"), "a count is wrong."]],
                "m = y * (X @ w + b); (m >= 1).sum()", "m = y * (X @ w + b)\noutside = (m >= 1).sum()\nwrong = (m < 0).sum()\ninside = len(m) - outside - wrong")
@code_t("soft")
def k_goal(rng):
    X, y = cloud(rng, 6); y0 = max(p[0] for p in X[:3]); X.append([rng.randint(4, 5), rng.randint(3, 4)]); y.append(-1); C = rng.choice([0.05, 0.1, 1, 10])
    setup = NP + f"X = np.array({X})\ny = np.array({y})\nC = {C}\nwide = (np.array([0.2, 0.2]), {-rng.choice([1.5, 1.7])})      # w and b\nnarrow = (np.array([1.0, 1.0]), {-rng.choice([8.0, 8.5, 9.0])})"
    g = "(lambda w, b: 0.5 * w @ w + C * np.maximum(0, 1 - y * (X @ w + b)).sum())"
    return task("k_goal", "Which street does C prefer?", "The goal is ½ × ‖w‖² + C × the **sum** of the hinge losses. Write `goal(w, b)`, which returns it rounded to 4. Set `best` to `\"wide\"` or `\"narrow\"`, the rule with the smaller goal.", setup, "def goal(w, b):\n    pass\n\nbest = ",
                [["[float(goal(*wide)), float(goal(*narrow))]", ev(setup, f"[float(round({g}(*wide), 4)), float(round({g}(*narrow), 4))]"), "goal is wrong."], ["best", ev(setup, f"'wide' if {g}(*wide) < {g}(*narrow) else 'narrow'"), "best is wrong."]],
                "0.5 * w @ w + C * np.maximum(0, 1 - y * (X @ w + b)).sum()", "def goal(w, b):\n    return round(float(0.5 * w @ w + C * np.maximum(0, 1 - y * (X @ w + b)).sum()), 4)\n\nbest = 'wide' if goal(*wide) < goal(*narrow) else 'narrow'")
@code_t("train")
def k_step(rng):
    X, y = cloud(rng, 6); lam, st = rng.choice([0.1, 0.2, 0.5]), rng.choice([0.05, 0.1, 0.2])
    setup = NP + f"X = np.array({X})\ny = np.array({y})\nw = np.array([{rng.choice([0.0, 0.1, 0.2])}, {rng.choice([0.0, 0.1, 0.3])}])\nb = {rng.choice([0.0, -0.3, -0.8])}\nlam, step = {lam}, {st}"
    e = "(lambda k: [[float(v) for v in (w - step * (lam * w - (y[k, None] * X[k]).sum(axis=0) / len(y))).round(4)], float(round(b + step * y[k].sum() / len(y), 4))])(y * (X @ w + b) < 1)"
    return task("k_step", "One sub-gradient step", "Cases with y × score **below** 1 push. Set `new_w` to w − step × (lam × w − (sum of y × x over the pushing rows) / n) and `new_b` to b + step × (sum of y over the pushing rows) / n, where n counts **all** rows. Round to 4.", setup, "near = \nnew_w = \nnew_b = ",
                [["[[float(v) for v in new_w], float(new_b)]", ev(setup, e), "new_w or new_b is wrong."]], "near = y * (X @ w + b) < 1; (y[near, None] * X[near]).sum(axis=0) / len(y)",
                "near = y * (X @ w + b) < 1\nnew_w = (w - step * (lam * w - (y[near, None] * X[near]).sum(axis=0) / len(y))).round(4)\nnew_b = round(b + step * y[near].sum() / len(y), 4)")
@code_t("train")
def k_loop(rng):
    lam = rng.choice([0.05, 0.1, 0.2]); steps = rng.choice([50, 100, 200]); setup = noisy(rng, 30, s=1.2) + f"\nlam, steps = {lam}, {steps}"
    sol = "w, b = np.zeros(2), 0.0\nfor t in range(steps):\n    near = y * (X @ w + b) < 1\n    step = 1 / (lam * (t + 100))\n    w = w - step * (lam * w - (y[near, None] * X[near]).sum(axis=0) / len(y))\n    b = b + step * y[near].sum() / len(y)\nright = float((np.where(X @ w + b > 0, 1, -1) == y).mean())"
    ns = {}; exec(setup + "\n" + sol, ns)
    return task("k_loop", "Train a linear SVM", "Start with zero weights and b = 0. In step t = 0, 1, ..., steps − 1 use the step size 1 / (lam × (t + 100)). Cases with y × score below 1 push: add step × (sum of y × x) / n to w and step × (sum of y) / n to b, and subtract step × lam × w (the old w) from w. Set `right` to the share of rows that the final rule sorts correctly.", setup, "w, b = np.zeros(2), 0.0\n\nright = ",
                [["[round(float(v), 3) for v in w]", [round(float(v), 3) for v in ns["w"]], "w is wrong."], ["round(float(b), 3)", round(float(ns["b"]), 3), "b is wrong."], ["round(float(right), 3)", round(ns["right"], 3), "right is wrong."]], "near = y * (X @ w + b) < 1, and change w and b only after near is calculated", sol)
@code_t("train")
def k_scale(rng):
    seed = rng.randint(1, 9999); m = rng.choice([1200, 35000, 52000]); n = rng.choice([30, 40])
    setup = NP + f"rng = np.random.default_rng({seed})\ntrain = np.column_stack([rng.uniform(20, 70, {n}).round(), rng.normal({m}, {m // 5}, {n}).round()])\ntest = np.column_stack([rng.uniform(20, 70, 5).round(), rng.normal({m}, {m // 5}, 5).round()])"
    return task("k_scale", "Scale without a leak", "Scale `test` with the mean and standard deviation of each column of **`train`** (NumPy's default standard deviation). Set `scaled` to the result, rounded to 3, as a list of lists. Set `before` and `after` to the distance between the first two test rows, before and after scaling (from the unrounded values), rounded to 2.", setup, "scaled = \nbefore = \nafter = ",
                [["[[float(v) + 0.0 for v in r] for r in scaled]", ev(setup, "[[float(v) + 0.0 for v in r] for r in ((test - train.mean(axis=0)) / train.std(axis=0)).round(3)]"), "scaled is wrong: use the training mean and sd."], ["float(before)", ev(setup, "float(round(np.linalg.norm(test[0] - test[1]), 2))"), "before is wrong."], ["float(after)", ev(setup, "float(round(np.linalg.norm((test[0] - test[1]) / train.std(axis=0)), 2))"), "after is wrong."]],
                "(test - train.mean(axis=0)) / train.std(axis=0)", "z = (test - train.mean(axis=0)) / train.std(axis=0)\nscaled = z.round(3).tolist()\nbefore = round(np.linalg.norm(test[0] - test[1]), 2)\nafter = round(np.linalg.norm(z[0] - z[1]), 2)")
@code_t("kernel")
def k_poly(rng):
    a, b = [rng.randint(-3, 5), rng.randint(1, 5)], [rng.randint(1, 5), rng.randint(-3, 4)]
    setup = NP + f"a = np.array({a})\nb = np.array({b})"
    return task("k_poly", "The kernel trick with numbers", "Write `expand(p)`: for p = (x1, x2), an array with 1, √2 × x1, √2 × x2, x1², x2² and √2 × x1 × x2, in this order. Set `long_way` to the dot product of the two expanded rows, rounded to 6, and `short_way` to (a · b + 1)².", setup, "def expand(p):\n    pass\n\nlong_way = \nshort_way = ",
                [["[round(float(v), 4) for v in expand(a)]", ev(setup, "[round(float(v), 4) for v in (1, 2 ** .5 * a[0], 2 ** .5 * a[1], a[0] ** 2, a[1] ** 2, 2 ** .5 * a[0] * a[1])]"), "expand is wrong."], ["round(float(long_way), 4) + 0.0", ev(setup, "float((a @ b + 1) ** 2)"), "long_way is wrong."], ["float(short_way)", ev(setup, "float((a @ b + 1) ** 2)"), "short_way is wrong."]],
                "r = np.sqrt(2); np.array([1, r * x1, ...])", "def expand(p):\n    x1, x2 = p\n    r = np.sqrt(2)\n    return np.array([1, r * x1, r * x2, x1 ** 2, x2 ** 2, r * x1 * x2])\n\nlong_way = round(float(expand(a) @ expand(b)), 6)\nshort_way = (a @ b + 1) ** 2")
@code_t("kernel")
def k_rbf(rng):
    X = [[rng.randint(0, 5), rng.randint(0, 5)] for _ in range(4)]; g = rng.choice([0.05, 0.1, 0.2]); new = [rng.randint(0, 5) + 0.5, rng.randint(0, 5)]
    setup = NP + f"X = np.array({X})\nnew = np.array({new})\ngamma = {g}"
    return task("k_rbf", "RBF similarity", "Set `sim` to the list of similarities exp(−gamma × squared distance) between `new` and each row of `X`, rounded to 4. Set `nearest` to the largest value in `sim`.", setup, "sim = \nnearest = ",
                [["[float(v) for v in sim]", ev(setup, "[float(v) for v in np.exp(-gamma * ((X - new) ** 2).sum(axis=1)).round(4)]"), "sim is wrong: use the squared distance."], ["float(nearest)", ev(setup, "float(np.exp(-gamma * ((X - new) ** 2).sum(axis=1)).round(4).max())"), "nearest is wrong."]],
                "((X - new) ** 2).sum(axis=1)", "sim = np.exp(-gamma * ((X - new) ** 2).sum(axis=1)).round(4).tolist()\nnearest = max(sim)")
@code_t("kernel")
def k_vote_sv(rng):
    S = [[rng.randint(0, 4), rng.randint(0, 4)] for _ in range(4)]; c = [round(rng.uniform(0.3, 2), 1) for _ in range(3)]; c = [c[0], -c[1], c[2]]; c.append(round(-sum(c), 1)); c[3] = c[3] or 0.5
    setup = NP + f"S = np.array({S})      # support vectors\ncoef = np.array({c})      # weight x label of each one\nb = {rng.choice([-0.3, 0.1, 0.4])}\ngamma = {rng.choice([0.1, 0.3, 0.5])}\nnew = np.array({[[rng.randint(0, 4), rng.randint(0, 4)] for _ in range(3)]})"
    e = "np.array([coef @ np.exp(-gamma * ((S - p) ** 2).sum(axis=1)) + b for p in new])"
    return task("k_vote_sv", "Rebuild the score of a kernel SVM", "The score of a case is the sum of coef × RBF similarity to each support vector, plus b. Set `score` to the list of scores of the rows of `new`, rounded to 4, and `label` to 1 where the score is above 0 and −1 elsewhere.", setup, "score = \nlabel = ",
                [["[float(v) + 0.0 for v in score]", ev(setup, f"[float(v) + 0.0 for v in {e}.round(4)]"), "score is wrong."], ["[int(v) for v in label]", ev(setup, f"[int(v) for v in np.where({e} > 0, 1, -1)]"), "label is wrong."]],
                "for p in new: k = np.exp(-gamma * ((S - p) ** 2).sum(axis=1))", "s = np.array([coef @ np.exp(-gamma * ((S - p) ** 2).sum(axis=1)) + b for p in new])\nscore = s.round(4).tolist()\nlabel = np.where(s > 0, 1, -1).tolist()")
@code_t("work")
def k_ovo(rng):
    n = sorted(rng.sample(["bike", "bus", "car", "tram", "walk", "train"], 3)); win = rng.randrange(3); pairs = [(0, 1), (0, 2), (1, 2)]; s = []
    for i, j in pairs: sg = 1 if i == win else -1 if j == win else rng.choice([-1, 1]); s.append(sg * round(rng.uniform(0.2, 3), 1))
    d = {f"{n[i]}-{n[j]}": v for (i, j), v in zip(pairs, s)}; setup = f"scores = {d}"
    return task("k_ovo", "Let the pairs vote", "Each key names a pair of classes. A score above 0 is a vote for the **first** name, otherwise for the second. Set `votes` to a dictionary with the votes of **every** class (0 included), and `winner` to the class with the most votes.", setup, "votes = \nwinner = ",
                [["{k: int(v) for k, v in votes.items()}", {c: sum(1 for (i, j), v in zip(pairs, s) if (n[i] if v > 0 else n[j]) == c) for c in n}, "votes is wrong."], ["winner", n[win], "winner is wrong."]],
                "first, second = pair.split('-')", "votes = {}\nfor pair, s in scores.items():\n    first, second = pair.split('-')\n    votes.setdefault(first, 0)\n    votes.setdefault(second, 0)\n    votes[first if s > 0 else second] += 1\nwinner = max(votes, key=votes.get)")
@code_t("work")
def k_eps(rng):
    n = rng.choice([6, 7, 9]); r = [rng.randint(30, 90) for _ in range(n)]; p = [v + rng.choice([-9, -6, -4, -2, 0, 1, 3, 5, 7, 11]) for v in r]; p[0] = r[0] + 8; p[1] = r[1] + 1; e = rng.choice([2, 3, 4])
    setup = NP + f"real = np.array({r})\npredicted = np.array({p})\nepsilon = {e}"
    return task("k_eps", "The tube of SVR", "Set `cost` to the list of costs max(0, |real − predicted| − epsilon). Set `free` to the number of cases that cost nothing, and `mae` to the mean absolute error (without the tube), rounded to 2.", setup, "cost = \nfree = \nmae = ",
                [["[int(v) for v in cost]", ev(setup, "[int(v) for v in np.maximum(0, np.abs(real - predicted) - epsilon)]"), "cost is wrong."], ["int(free)", ev(setup, "int((np.abs(real - predicted) <= epsilon).sum())"), "free is wrong."], ["float(mae)", ev(setup, "float(round(np.abs(real - predicted).mean(), 2))"), "mae is wrong."]],
                "np.maximum(0, np.abs(real - predicted) - epsilon)", "e = np.abs(real - predicted)\ncost = np.maximum(0, e - epsilon).tolist()\nfree = (e <= epsilon).sum()\nmae = round(e.mean(), 2)")
@code_t("work")
def k_sk(rng):
    seed = rng.randint(1, 9999); C, g = rng.choice([1, 10]), rng.choice([0.3, 0.5, 1]); u = rng.choice([60, 100])
    setup = NP + f"from sklearn.svm import SVC\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\nrng = np.random.default_rng({seed})\nX = np.column_stack([rng.normal(200, 15, {2 * u}), rng.normal(5, 1, {2 * u})])\nr = ((X - [200, 5]) / [15, 1]) ** 2\ny = np.where(r.sum(axis=1) < 1.5, 1, -1)\nA, a, B, b = X[:{u}], y[:{u}], X[{u}:], y[{u}:]"
    fit = f"make_pipeline(StandardScaler(), SVC(C={C}, gamma={g})).fit(A, a)"
    return task("k_sk", "An RBF SVM in a pipeline", f"Make a pipeline of `StandardScaler()` and an RBF `SVC` with C = {C} and gamma = {g}, and train it on `A`, `a`. Set `score` to its accuracy on `B`, `b`, `baseline` to the share of the most common class in `b`, and `n_support` to the number of support vectors. Round the two shares to 3.", setup, "score = \nbaseline = \nn_support = ",
                [["round(float(score), 3)", ev(setup, f"round(float({fit}.score(B, b)), 3)"), "score is wrong."], ["round(float(baseline), 3)", ev(setup, "round(float(max((b == 1).mean(), (b == -1).mean())), 3)"), "baseline is wrong."], ["int(n_support)", ev(setup, f"int(len({fit}[-1].support_))"), "n_support is wrong."]],
                "m = make_pipeline(StandardScaler(), SVC(C=..., gamma=...)).fit(A, a); m[-1].support_", f"m = {fit}\nscore = round(m.score(B, b), 3)\nbaseline = round(max((b == 1).mean(), (b == -1).mean()), 3)\nn_support = len(m[-1].support_)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
