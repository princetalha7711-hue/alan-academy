# Machine Learning lesson 2 (linear regression and gradient descent): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m

NP = "import numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
_task = task
def task(key, title, prompt, setup, starter, checks, hint, solution, tol=0.0011):
    """Decimal answers may differ in the last rounded digit, because a different order of the same sums can round a tie the other way."""
    out = []
    for e, want, msg in checks:
        if isinstance(want, float) or isinstance(want, list) and want and all(isinstance(v, (float, list)) for v in want):
            e = f"(lambda v, t: t if np.shape(v) == np.shape(t) and np.allclose(v, t, rtol=0, atol={tol}) else v)({e}, {want})"
        out.append([e, want, msg])
    return _task(key, title, prompt, setup, starter, out, hint, solution)
def g(v, d=2): return f"{round(v, d) + 0.0:g}".replace("-", "−")
JOBS = [("km", "traffic lights", "minutes of driving"), ("floors", "windows", "hours of cleaning"), ("rooms", "people", "kWh a day"), ("guests", "courses", "minutes of cooking"), ("beds", "nurses", "meals ordered")]
def table(rng, n, p=2, noise=4):
    """n rows with p columns on different scales, and an outcome."""
    s = rng.randint(1, 9999); w = [rng.choice([2, 3, -4, 5]), rng.choice([0.4, 0.7, -0.5]), rng.choice([6, -8, 9])][:p]
    cols = ["r.uniform(0, 10, N)", "r.uniform(20, 90, N)", "r.uniform(1, 5, N)"][:p]
    return NP + f"r = np.random.default_rng({s})\nN = {n}\nX = np.column_stack([{', '.join(cols)}]).round(1)\ny = (20 + X @ np.array({w}) + r.normal(0, {noise}, N)).round(1)"

# ---------------- multiple choice ----------------
@mcq_t("line")
def m_pred(rng):
    a, b, out = rng.choice(JOBS); w1, w2, c = rng.randint(2, 9), rng.choice([0.5, 1.5, 2.5, -0.5, -1.5]), rng.randint(3, 20); x, z = rng.randint(2, 9), rng.randrange(2, 13, 2); r = w1 * x + w2 * z + c
    return finish(rng, "m_pred", f"A model says: {out} = {w1} × {a} {'+' if w2 > 0 else '−'} {abs(w2)} × {b} + {c}. What does it predict for {a} = {x} and {b} = {z}?", "", g(r), [g(r - c), g(w1 * x - w2 * z + c), g(w1 * x + w2 * z - c), g((w1 + w2) * (x + z) + c)], f"{w1} × {x} {'+' if w2 > 0 else '−'} {abs(w2)} × {z} + {c} = {g(r)}. The bias is always added.")
@mcq_t("line")
def m_mse(rng):
    e = rng.choice([(1, -2, 4), (2, -2, 5), (1, -1, 5), (3, -1, 4), (2, -3, 4), (1, 3, -5)]); e = rng.sample(e, 3); s = sum(v * v for v in e)
    return finish(rng, "m_mse", f"The residuals of three rows are {', '.join(g(v) for v in e)}. What is the mean squared error?", "", g(s / 3), [g(sum(map(abs, e)) / 3), g((sum(e) / 3) ** 2), g(s), g((s / 3) ** .5)], f"Square each one, add them to get {s}, and divide by 3. Squares never cancel each other.")
@mcq_t("line")
def m_const(rng):
    v = sorted(rng.sample(range(1, 9), 4)) + [rng.randint(20, 45)]; sq = rng.random() < .5; what = rng.choice(["Waiting times in days", "Delivery times in days", "Repair costs in tens of euros"])
    mean, med = sum(v) / 5, v[2]
    return finish(rng, "m_const", f"{what}: {', '.join(map(str, v))}. Which single number has the lowest **{'squared' if sq else 'absolute'}** loss?", "", g(mean if sq else med), [g(med if sq else mean), g((v[0] + v[-1]) / 2), g(v[-1]), g(v[0])], f"The mean ({g(mean)}) is best for squared loss and the median ({med}) for absolute loss.")
@mcq_t("line")
def m_grid(rng):
    k, w = rng.choice([10, 20, 50]), rng.choice([2, 3, 4])
    return finish(rng, "m_grid", f"You try {k} values for each of {w} weights, in every combination. How many models do you have to check?", "", f"{k ** w:,}", [f"{k * w:,}", f"{k + w:,}", f"{w ** k:,}" if k < 20 else f"{k * w * w:,}", f"{k ** (w + 1):,}"], f"{k} to the power {w}. Each new weight multiplies the work by {k}, so this search is hopeless for many weights.")
@mcq_t("line")
def m_which(rng):
    c, good = rng.choice([("A bus that runs out of energy stops on the road, so large misses are far worse than small ones", "Squared error"), ("Every minute of error costs the same, whether the miss is small or large", "Absolute error")])
    return finish(rng, "m_which", f"{c}. Which loss fits this best?", "", good, [{"Squared error": "Absolute error", "Absolute error": "Squared error"}[good], "The plain mean of the residuals", "The number of rows with an error above the average error"], "Squared loss makes a miss of 10 cost 100 times a miss of 1. Absolute loss makes it cost 10 times as much.")
@mcq_t("descent")
def m_step(rng):
    w, s, r = rng.choice([1, 2, 3, 5]), rng.choice([-12, -8, -5, 4, 6, 10]), rng.choice([0.01, 0.1, 0.2]); a = w - r * s
    return finish(rng, "m_step", f"A weight is {w}, the slope of the loss for it is {g(s)}, and the learning rate is {r}. What is the weight after one step of gradient descent?", "", g(a, 3), [g(w + r * s, 3), g(w - s, 3), g(-r * s, 3), g(w * r - s, 3)], f"{w} − {r} × {f'({g(s)})' if s < 0 else s} = {g(a, 3)}.")
@mcq_t("descent")
def m_sign(rng):
    s = rng.choice([-1, 1]) * rng.choice([3, 7, 15, 40]); up = s < 0
    return finish(rng, "m_sign", f"At the present weights, the slope of the loss for the weight of **{rng.choice(['distance', 'age', 'floor area', 'price'])}** is {g(s)}. What does the next step do?", "", "It raises this weight" if up else "It lowers this weight", ["It lowers this weight" if up else "It raises this weight", f"It sets this weight to {g(s)}", "It leaves this weight as it is and changes only the bias"], "The step goes against the slope: a negative slope raises the weight, a positive slope lowers it.")
@mcq_t("descent")
def m_diag(rng):
    a = rng.randint(20, 60); up = [a, a * 3, a * 9 + 4, a * 28]; slow = [a, a - .1, a - .2, a - .3]; seq, good = rng.choice([(up, "Use a smaller learning rate"), (slow, "Use a larger learning rate")])
    return finish(rng, "m_diag", f"The features are scaled. The loss in the first four steps is {', '.join(g(v, 1) for v in seq)}. What is the best next move?", "", good, [{"Use a smaller learning rate": "Use a larger learning rate", "Use a larger learning rate": "Use a smaller learning rate"}[good], "Stop, because training is finished", "Remove the rows with the largest errors from the training data"], "A loss that explodes means steps that jump too far. A loss that hardly moves from the very start means steps that are too short.")
@mcq_t("descent")
def m_updates(rng):
    b, k, e = rng.choice([20, 50, 100]), rng.choice([40, 60, 100, 200]), rng.choice([3, 5, 10]); n = b * k
    return finish(rng, "m_updates", f"There are {n:,} training rows, mini-batches of {b} rows and {e} epochs. How many times are the weights updated?", "", f"{k * e:,}", [f"{k:,}", f"{n * e:,}", f"{e:,}", f"{b * e:,}"], f"One epoch has {n:,} / {b} = {k} steps. {e} epochs have {k * e:,}.")
@mcq_t("many")
def m_count(rng):
    n, p = rng.choice([200, 500, 1200, 5000]), rng.randint(4, 30)
    return finish(rng, "m_count", f"A feature matrix has the shape ({n}, {p}). How many numbers does a linear model with a bias learn?", "", f"{p + 1}", [f"{p}", f"{n}", f"{n * p:,}", f"{n + 1}"], f"One weight for each of the {p} columns, and one bias.")
@mcq_t("many")
def m_leak(rng):
    n = rng.choice([60, 90, 200]); m1, m2 = rng.randint(40, 60), rng.randint(61, 80); s = rng.choice([4, 5, 10]); x = m1 + s * rng.choice([2, 3, -2])
    return finish(rng, "m_leak", f"In the training rows, age has mean {m1} and standard deviation {s}. In the {n} test rows it has mean {m2} and standard deviation {s * 2}. What is the scaled value of a **test** patient aged {x}?", "", g((x - m1) / s), [g((x - m2) / (s * 2)), g((x - m2) / s), g((x - m1) / (s * 2)), g(x - m1)], f"Use the training numbers: ({x} − {m1}) / {s}.")
@mcq_t("many")
def m_unit(rng):
    s, k = rng.choice([4, 5, 8, 10, 20]), rng.choice([0.5, 1.5, 2, 3]); w = s * k; f, u = rng.choice([("Floor area", "square metre"), ("Distance", "kilometre"), ("Age", "year")])
    return finish(rng, "m_unit", f"{f} was scaled with a standard deviation of {s}. Its weight in the scaled model is {g(w)}. How much does the prediction change for one more {u}?", "", g(k), [g(w), g(w * s), g(w + s), g(w - s if w != s else w + 2 * s)], f"{g(w)} belongs to one standard deviation, which is {s} units. {g(w)} / {s} = {g(k)}.")
@mcq_t("many")
def m_solver(rng):
    big = rng.random() < .5; case = rng.choice([("900 million rows, read from disk in blocks", True), ("200,000 features, so XᵀX does not fit in memory", True)]) if big else rng.choice([("2,000 rows and 8 features", False), ("40,000 rows and 15 features", False)])
    good = "Gradient descent with mini-batches" if case[1] else "A direct least squares solution"
    return finish(rng, "m_solver", f"You need a linear model with squared loss for this data: {case[0]}. What is the most suitable way to train it?", "", good, [{True: "A direct least squares solution", False: "Gradient descent with mini-batches"}[case[1]], "A search over a grid of possible weights", "A separate model for each feature, with the predictions added at the end"], "A direct solution is simple and exact for a small number of features that fits in memory. Descent can read blocks of rows and never builds XᵀX.")
@mcq_t("many")
def m_whyscale(rng):
    a, b = rng.choice([("income (up to 90,000)", "number of children"), ("floor area (up to 300)", "number of lifts"), ("weight in grams", "age in years")])
    return finish(rng, "m_whyscale", f"The features are {a} and {b}. Why does gradient descent on the raw numbers go badly?", "", "One learning rate cannot suit both weights", ["The loss has many separate lowest points", f"The weight of {b} must be zero", "Large numbers cannot be multiplied by small weights without losing the row"], "The loss is steep in the direction of the large feature and flat in the other. A rate that is safe for one is far too slow for the other.")
@mcq_t("curves")
def m_curve(rng):
    a, b, c = rng.randint(10, 60), rng.choice([2, 3, -4, 5]), rng.choice([0.5, -0.5, 2, -2]); x = rng.choice([2, 4, 6]); r = a + b * x + c * x * x
    return finish(rng, "m_curve", f"A model predicts {a} {'+' if b > 0 else '−'} {abs(b)}x {'+' if c > 0 else '−'} {abs(c)}x². What does it predict at x = {x}?", "", g(r), [g(a + b * x + (c * x) ** 2), g(a + b * x + 2 * c * x), g(a + b * x), g((a + b + c) * x), g(a + b * x - c * x * x)], f"x² = {x * x}, and only x is squared, not the weight: {a} + {g(b * x)} + {g(c * x * x)}.".replace("+ −", "− "))
@mcq_t("curves")
def m_linear(rng):
    good = rng.choice(["b + w₁ × x + w₂ × log(x)", "b + w₁ × x² + w₂ × x³", "b + w₁ × x + w₂ × x × z", "b + w₁ × max(0, x − 5) + w₂ × z"])
    return finish(rng, "m_linear", "Which model can be trained with ordinary linear regression after adding new columns?", "", good, ["b + x to the power w₁", "b + w₁ × max(0, x − w₂)", "b + w₁ × x to the power (w₂ + 1) + z"], "It is a sum of weight × column, and each column can be calculated before training. In the others a weight sits inside a non-linear calculation.")
@mcq_t("curves")
def m_hinge(rng):
    c = rng.choice([12, 15, 18, 20]); w, k = rng.choice([2, 3, 4]), rng.randint(20, 60); t = c + rng.choice([-10, -6, -4, 3, 5, 8]); h = max(0, c - t)
    return finish(rng, "m_hinge", f"Heating energy = {k} + {w} × max(0, {c} − temperature). What does the model predict at {t} degrees?", "", g(k + w * h), [g(k + w * (c - t)) if t > c else g(k), g(k + w * t), g(w * h + w), g(k + w * c)], f"max(0, {c} − {t}) = {h}, so the prediction is {k} + {w} × {h}.")
@mcq_t("curves")
def m_ncols(rng):
    p = rng.randint(3, 12); r = p + p + p * (p - 1) // 2
    return finish(rng, "m_ncols", f"You have {p} features and add all their squares and all products of two different features. How many columns are there now, without the bias?", "", f"{r}", [f"{2 * p}", f"{p * p}", f"{p + p * p}", f"{r - p}", f"{r + p * 3}", f"{r + 1}"], f"{p} originals + {p} squares + {p * (p - 1) // 2} products.")
@mcq_t("curves")
def m_degree(rng):
    b = rng.uniform(3, 8); v = [round(b * f, 1) for f in (2.1, 1, 1.2, 3.4)]; tr = [round(b * f, 1) for f in (1.9, .95, .8, .5)]; d = [1, 2, 5, 11]; i = 1
    if rng.random() < .4: v[1], v[2], i = v[2], v[1], 2
    txt = "; ".join(f"degree {d[j]}: {tr[j]} and {v[j]}" for j in range(4))
    return finish(rng, "m_degree", f"Errors on training and on validation rows are — {txt}. Which degree do you choose?".replace(" — ", ": "), "", f"Degree {d[i]}", [f"Degree {d[j]}" for j in range(4) if j != i], "Choose the lowest validation error. The training error keeps falling even when the model only learns noise.")
@mcq_t("practice")
def m_rmse(rng):
    u = rng.choice(["minutes", "euros", "kWh", "litres"]); a = rng.randint(3, 9); big = rng.randint(4, 6)
    return finish(rng, "m_rmse", f"Two models have the same MAE of {a} {u}. Model A has an RMSE of {a + .4} and model B has {a * big}. What follows?", "", "B makes a few very large errors", ["A makes a few very large errors", "B is better on an ordinary row", "One RMSE is wrong, since equal MAE means equal RMSE"], "RMSE squares the errors, so a few huge misses raise it far above the MAE.")
@mcq_t("practice")
def m_r2(rng):
    sst = rng.choice([200, 400, 500]); f = rng.choice([0.1, 0.3, 0.4, 1.2, 1.5]); sse = round(sst * f)
    return finish(rng, "m_r2", f"On the test rows, the model's squared errors add up to {sse}. The squared distances from the test mean add up to {sst}. What is R²?", "", g(1 - f), [g(f), g(round(sst / sse, 2) if round(sst / sse, 2) not in (round(1 - f, 2), f) else f / 2), g(f - 1), g(1 + f)], f"1 − {sse} / {sst} = {g(1 - f)}. It is negative when the model is worse than the mean.")
@mcq_t("practice")
def m_huber(rng):
    d = rng.choice([2, 3, 4]); e = rng.choice([d - 1, d + 3, d + 6, d + 10]); h = e * e / 2 if e <= d else d * (e - d / 2)
    return finish(rng, "m_huber", f"Huber loss is ½ × error² up to a limit d, and d × (size of the error − ½d) above it. With d = {d}, what is the loss of an error of {e}?", "", g(h), [g(d * (e - d / 2)) if e <= d else g(e * e / 2), g(e * e), g(d * e + 1), g(h + d)], f"{e} is {'not above' if e <= d else 'above'} the limit of {d}, so the {'squared' if e <= d else 'straight-line'} part is used.")
@mcq_t("practice")
def m_group(rng):
    a, b = rng.choice([("weekdays", "weekends"), ("flat routes", "hilly routes"), ("small homes", "large homes"), ("adults", "children")]); v = rng.randint(6, 15) * rng.choice([1, -1]); low = v > 0
    return finish(rng, "m_group", f"The mean test residual (real − predicted) is 0.1 for {a} and {g(v)} for {b}. What does this show?", "", f"The model predicts too {'little' if low else 'much'} for {b}", [f"The model predicts too {'much' if low else 'little'} for {b}", f"The model is equally good for {a} and {b}", f"The rows of {b} are wrong and should be deleted before testing again"], "Real minus predicted is positive when the prediction is too low, and negative when it is too high.")

# ---------------- coding ----------------
@code_t("line")
def k_predict(rng):
    a, b, out = rng.choice(JOBS); n = rng.randint(4, 6); x = [rng.randint(1, 20) for _ in range(n)]; z = [rng.randint(1, 9) for _ in range(n)]; w1, w2, c = rng.choice([1.5, 2.5, 3]), rng.choice([-1.2, 0.8, 2]), rng.randint(3, 15)
    y = [round(w1 * p + w2 * q + c + rng.choice([-3, -2, 2, 3, 4])) for p, q in zip(x, z)]
    setup = NP + f"# x1 = {a}, x2 = {b}, y = {out}\nx1 = np.array({x})\nx2 = np.array({z})\ny = np.array({y})\nw1, w2, b = {w1}, {w2}, {c}"
    return task("k_predict", "Predict with a weighted sum", "Set `pred` to the predictions of the model w1 × x1 + w2 × x2 + b, as an array. Set `loss` to their mean squared error against `y`, rounded to 3.", setup, "pred = \nloss = ",
                [["[round(float(v), 6) for v in pred]", ev(setup, "[round(float(v), 6) for v in w1 * x1 + w2 * x2 + b]"), "pred is wrong."], ["float(loss)", ev(setup, "float(round(((y - w1 * x1 - w2 * x2 - b) ** 2).mean(), 3))"), "loss is wrong."]], "w1 * x1 + w2 * x2 + b, and ((y - pred) ** 2).mean()", "pred = w1 * x1 + w2 * x2 + b\nloss = round(((y - pred) ** 2).mean(), 3)")
@code_t("line")
def k_best(rng):
    n = 6; x = rng.sample(range(1, 15), n); k = rng.choice([1.5, 2, 3]); y = [round(4 + k * v + rng.uniform(-3, 3), 1) for v in x]; m = [(round(k + rng.uniform(-1, 1), 1), rng.randint(0, 9)) for _ in range(5)]
    setup = NP + f"x = np.array({x})\ny = np.array({y})\nmodels = {m}      # (w, b) pairs"
    e = "[float(((y - w * x - b) ** 2).mean()) for w, b in models]"
    return task("k_best", "Which model has the lowest loss?", "Set `losses` to the list of the mean squared errors of the five models, each rounded to 2. Set `best` to the position (0 to 4) of the model with the lowest loss, found before rounding.", setup, "losses = \nbest = ",
                [["[float(v) for v in losses]", ev(setup, f"[round(v, 2) for v in {e}]"), "losses is wrong."], ["int(best)", ev(setup, f"int(np.argmin({e}))"), "best is wrong."]], "((y - (w * x + b)) ** 2).mean() for w, b in models", "raw = [((y - (w * x + b)) ** 2).mean() for w, b in models]\nlosses = [round(float(v), 2) for v in raw]\nbest = int(np.argmin(raw))", tol=0.011)
@code_t("line")
def k_base(rng):
    y = [rng.randint(5, 40) for _ in range(7)]; y[rng.randrange(7)] = rng.randint(90, 140); new = [rng.randint(5, 45) for _ in range(5)]; setup = NP + f"train = np.array({y})      # days to finish a repair\ntest = np.array({new})"
    return task("k_base", "Two baselines", "Set `mean_mae` to the mean absolute error on `test` when you always predict the **mean** of `train`. Set `median_mae` to the same error for the **median** of `train`. Round both to 2.", setup, "mean_mae = \nmedian_mae = ",
                [["float(mean_mae)", ev(setup, "float(round(np.abs(test - train.mean()).mean(), 2))"), "mean_mae is wrong."], ["float(median_mae)", ev(setup, "float(round(np.abs(test - np.median(train)).mean(), 2))"), "median_mae is wrong."]], "np.abs(test - train.mean()).mean()", "mean_mae = round(np.abs(test - train.mean()).mean(), 2)\nmedian_mae = round(np.abs(test - np.median(train)).mean(), 2)", tol=0.011)
def small(rng):
    n = rng.randint(4, 6); x = [rng.randint(1, 5) for _ in range(n)]; x[0], x[1] = 1, 5; k = rng.choice([1.5, 2, 3]); y = [round(rng.choice([1, 2, 3]) + k * v + rng.uniform(-1, 1), 1) for v in x]
    return NP + f"x = np.array({x})\ny = np.array({y})"
LOOP = "(lambda f: f(f))(lambda f, w=0.0, b=0.0, k=0: (w, b) if k == {n} else f(f, w - {r} * 2 * ((w * x + b - y) * x).mean(), b - {r} * 2 * (w * x + b - y).mean(), k + 1))"
@code_t("descent")
def k_grad(rng):
    w, b, r = rng.choice([0, 0.5, 1]), rng.choice([0, 1, 2]), rng.choice([0.01, 0.02, 0.05]); setup = small(rng) + f"\nw, b, rate = {w}, {b}, {r}"
    return task("k_grad", "One step of gradient descent", "Set `slope_w` and `slope_b` to the slopes of the mean squared error at the given `w` and `b`. Then set `new_w` and `new_b` to the weights after one step. Round all four to 4, from unrounded slopes.", setup, "slope_w = \nslope_b = \nnew_w = \nnew_b = ",
                [["[float(slope_w), float(slope_b)]", ev(setup, "[float(round(2 * ((w * x + b - y) * x).mean(), 4)), float(round(2 * (w * x + b - y).mean(), 4))]"), "slope_w or slope_b is wrong."], ["[float(new_w), float(new_b)]", ev(setup, "[float(round(w - rate * 2 * ((w * x + b - y) * x).mean(), 4)), float(round(b - rate * 2 * (w * x + b - y).mean(), 4))]"), "new_w or new_b is wrong."]],
                "error = w * x + b - y; the slope for w is 2 * (error * x).mean()", "error = w * x + b - y\ngw, gb = 2 * (error * x).mean(), 2 * error.mean()\nslope_w, slope_b = round(gw, 4), round(gb, 4)\nnew_w, new_b = round(w - rate * gw, 4), round(b - rate * gb, 4)")
@code_t("descent")
def k_loop(rng):
    n, r = rng.choice([10, 25, 50, 80]), rng.choice([0.01, 0.02, 0.03]); setup = small(rng)
    e = LOOP.format(n=n, r=r)
    return task("k_loop", "Write the training loop", f"Start with w = 0 and b = 0. Take exactly **{n}** steps of gradient descent on the mean squared error with a learning rate of **{r}**, using all rows in each step. Leave the results in `w` and `b`, rounded to 3 after the last step.", setup, "w, b = 0.0, 0.0\n",
                [["[round(float(w), 3), round(float(b), 3)]", ev(setup, f"[round(float(v), 3) for v in {e}]"), "w or b is wrong: calculate both slopes before you change w."]], "for step in range(...): error = w * x + b - y", f"w, b = 0.0, 0.0\nfor step in range({n}):\n    error = w * x + b - y\n    gw, gb = 2 * (error * x).mean(), 2 * error.mean()\n    w, b = w - {r} * gw, b - {r} * gb\nw, b = round(w, 3), round(b, 3)")
@code_t("descent")
def k_rates(rng):
    setup = small(rng); ns = {}; exec(setup, ns); np = ns["np"]; A = np.column_stack([ns["x"], np.ones(len(ns["x"]))]); lim = float(2 / np.linalg.eigvalsh(2 * A.T @ A / len(A)).max())
    rates = [round(lim * f, 4) for f in (.05, .4, .85, 1.25, 1.8)]; rng.shuffle(rates); setup += f"\nrates = {rates}"
    e = f"[float(((w * x + b - y) ** 2).mean()) for r in rates for w, b in [{LOOP.format(n=60, r='r')}]]"
    return task("k_rates", "Which learning rates explode?", "For each rate, start with w = 0 and b = 0 and take 60 steps of gradient descent on the mean squared error. Set `explodes` to the list of rates whose loss after 60 steps is **larger** than the loss at the start, in the order of `rates`.", setup, "explodes = []\n",
                [["[float(v) for v in explodes]", [r for r in rates if r > lim], "explodes is wrong."]], "start = (y ** 2).mean() is the loss when w = 0 and b = 0", "explodes = []\nfor rate in rates:\n    w, b = 0.0, 0.0\n    for step in range(60):\n        error = w * x + b - y\n        gw, gb = 2 * (error * x).mean(), 2 * error.mean()\n        w, b = w - rate * gw, b - rate * gb\n    if ((w * x + b - y) ** 2).mean() > (y ** 2).mean():\n        explodes.append(rate)")
@code_t("many")
def k_scale(rng):
    s = rng.randint(1, 9999); setup = NP + f"r = np.random.default_rng({s})\nX_train = np.column_stack([r.uniform(20, 90, 12), r.uniform(0, 5, 12)]).round(1)\nX_test = np.column_stack([r.uniform(20, 90, 3), r.uniform(0, 5, 3)]).round(1)"
    return task("k_scale", "Scale without a leak", "Scale the two columns of `X_test` with the means and standard deviations (NumPy's `std`) of `X_train`. Set `Z_test` to the result, an array of the same shape as `X_test`, rounded to 3.", setup, "Z_test = ",
                [["[[float(v) + 0.0 for v in row] for row in Z_test]", ev(setup, "[[float(v) + 0.0 for v in row] for row in ((X_test - X_train.mean(axis=0)) / X_train.std(axis=0)).round(3)]"), "Z_test is wrong: use the training rows, one mean and one std for each column."]], "X_train.mean(axis=0) gives one mean for each column", "Z_test = ((X_test - X_train.mean(axis=0)) / X_train.std(axis=0)).round(3)")
@code_t("many")
def k_normal(rng):
    setup = table(rng, rng.choice([20, 30, 50]), 3)
    return task("k_normal", "Solve the normal equation", "Add a column of ones **in front of** `X` and solve (AᵀA)w = Aᵀy. Set `w` to the four numbers (bias first), as a list rounded to 3. Set `loss` to the mean squared error of the unrounded solution, rounded to 3.", setup, "w = \nloss = ",
                [["[round(float(v), 2) for v in w]", ev(setup, "[round(float(v), 2) for v in np.linalg.lstsq(np.column_stack([np.ones(N), X]), y, rcond=None)[0].round(3)]"), "w is wrong."], ["round(float(loss), 2)", ev(setup, "round(float(round(((np.column_stack([np.ones(N), X]) @ np.linalg.lstsq(np.column_stack([np.ones(N), X]), y, rcond=None)[0] - y) ** 2).mean(), 3)), 2)"), "loss is wrong."]],
                "np.linalg.solve(A.T @ A, A.T @ y)", "A = np.column_stack([np.ones(len(y)), X])\ns = np.linalg.solve(A.T @ A, A.T @ y)\nw = s.round(3).tolist()\nloss = round(((A @ s - y) ** 2).mean(), 3)")
@code_t("many")
def k_matrix(rng):
    setup = table(rng, rng.choice([8, 12]), 3) + f"\nw = np.array([{rng.choice([1, 2, -1])}, {rng.choice([0.5, -0.5])}, {rng.choice([3, -2])}])\nb = {rng.randint(5, 30)}"
    return task("k_matrix", "The gradient for several features", "Set `slope_w` to the list of slopes of the mean squared error for the three weights, 2 × Xᵀ @ error / n, and `slope_b` to the slope for the bias. The error is prediction − real. Round to 3.", setup, "slope_w = \nslope_b = ",
                [["[float(v) for v in slope_w]", ev(setup, "[float(v) for v in (2 * X.T @ (X @ w + b - y) / N).round(3)]"), "slope_w is wrong."], ["float(slope_b)", ev(setup, "float(round(2 * (X @ w + b - y).mean(), 3))"), "slope_b is wrong."]], "error = X @ w + b - y", "error = X @ w + b - y\nslope_w = (2 * X.T @ error / len(y)).round(3).tolist()\nslope_b = round(2 * error.mean(), 3)")
@code_t("curves")
def k_square(rng):
    s = rng.randint(1, 9999); q = rng.choice([8, 14, 18]); setup = NP + f"r = np.random.default_rng({s})\ntemp = r.uniform(-5, 30, 40).round(1)\nenergy = (0.1 * (temp - {q}) ** 2 + 10 + r.normal(0, 3, 40)).round(1)"; t = rng.choice([0, 5, 12, 25])
    A = "np.column_stack([np.ones(40), temp, temp ** 2])"; e = f"np.linalg.lstsq({A}, energy, rcond=None)[0]"
    return task("k_square", "Fit a curve with a linear model", f"Fit `energy` with a bias, `temp` and `temp ** 2` (`np.linalg.lstsq`). Set `guess` to the prediction at {t} degrees and `loss` to the mean squared error on the 40 rows. Round both to 2.", setup, "guess = \nloss = ",
                [["float(guess)", ev(setup, f"float(round(np.array([1, {t}, {t * t}]) @ {e}, 2))"), "guess is wrong."], ["float(loss)", ev(setup, f"float(round((({A} @ {e} - energy) ** 2).mean(), 2))"), "loss is wrong."]], "np.column_stack([np.ones(len(temp)), temp, temp ** 2])", f"A = np.column_stack([np.ones(len(temp)), temp, temp ** 2])\nw = np.linalg.lstsq(A, energy, rcond=None)[0]\nguess = round(w @ [1, {t}, {t * t}], 2)\nloss = round(((A @ w - energy) ** 2).mean(), 2)", tol=0.011)
@code_t("curves")
def k_hinge(rng):
    n = 6; km = [rng.randint(5, 60) for _ in range(n)]; c, h = rng.choice([14, 16, 18]), rng.choice([22, 24, 26]); t = [rng.randint(-6, c - 2), rng.randint(-6, c - 2), rng.randint(c, h), rng.randint(c, h), rng.randint(h + 1, 36), rng.randint(h + 1, 36)]; rng.shuffle(t); setup = NP + f"km = np.array({km})\ntemp = np.array({t})"
    return task("k_hinge", "Heating and cooling features", f"Heating runs below {c} degrees and cooling above {h} degrees, for the whole trip. Set `heating` to km × (degrees below {c}) and `cooling` to km × (degrees above {h}). Both are arrays and are 0 when the system is off.", setup, "heating = \ncooling = ",
                [["[int(v) for v in heating]", ev(setup, f"[int(v) for v in km * np.maximum(0, {c} - temp)]"), "heating is wrong."], ["[int(v) for v in cooling]", ev(setup, f"[int(v) for v in km * np.maximum(0, temp - {h})]"), "cooling is wrong."]], "np.maximum(0, limit - temp) works on the whole array", f"heating = km * np.maximum(0, {c} - temp)\ncooling = km * np.maximum(0, temp - {h})")
@code_t("curves")
def k_degree(rng):
    s = rng.randint(1, 9999); k = rng.choice([0.4, 0.8, -0.6]); setup = NP + f"r = np.random.default_rng({s})\nx = r.uniform(0, 5, 60).round(2)\ny = (3 + 2 * x + {k} * x ** 2 + r.normal(0, 1, 60)).round(2)\nx_train, y_train, x_valid, y_valid = x[:35], y[:35], x[35:], y[35:]"
    e = "[float(((np.polyval(np.polyfit(x_train, y_train, d), x_valid) - y_valid) ** 2).mean() ** 0.5) for d in (1, 2, 3, 4)]"
    return task("k_degree", "Choose the degree", "For the degrees 1, 2, 3 and 4, fit a polynomial on the training rows (`np.polyfit`) and measure the RMSE on the validation rows. Set `errors` to the list of the four RMSEs, rounded to 3, and `degree` to the degree with the lowest one before rounding.", setup, "errors = \ndegree = ",
                [["[float(v) for v in errors]", ev(setup, f"[round(v, 3) for v in {e}]"), "errors is wrong."], ["int(degree)", ev(setup, f"int(np.argmin({e})) + 1"), "degree is wrong."]], "np.polyval(np.polyfit(x_train, y_train, d), x_valid)", "raw = []\nfor d in (1, 2, 3, 4):\n    p = np.polyval(np.polyfit(x_train, y_train, d), x_valid)\n    raw.append(((p - y_valid) ** 2).mean() ** 0.5)\nerrors = [round(float(v), 3) for v in raw]\ndegree = int(np.argmin(raw)) + 1")
@code_t("practice")
def k_metrics(rng):
    n = 6; y = [rng.randint(20, 90) for _ in range(n)]; p = [v + rng.choice([-9, -5, -3, 2, 4, 7]) for v in y]; m = rng.randint(35, 75); setup = NP + f"y_test = np.array({y})\npred = np.array({p})\ntrain_mean = {m}"
    return task("k_metrics", "Report a regression model", "Set `mae`, `rmse` and `r2` for the predictions (R² against the mean of `y_test`), and `baseline` to the MAE of always predicting `train_mean`. Round `r2` to 3 and the others to 2.", setup, "mae = \nrmse = \nr2 = \nbaseline = ",
                [["float(mae)", ev(setup, "float(round(np.abs(y_test - pred).mean(), 2))"), "mae is wrong."], ["float(rmse)", ev(setup, "float(round(((y_test - pred) ** 2).mean() ** 0.5, 2))"), "rmse is wrong."], ["float(r2)", ev(setup, "float(round(1 - ((y_test - pred) ** 2).sum() / ((y_test - y_test.mean()) ** 2).sum(), 3))"), "r2 is wrong."], ["float(baseline)", ev(setup, "float(round(np.abs(y_test - train_mean).mean(), 2))"), "baseline is wrong."]],
                "e = y_test - pred, then np.abs(e).mean() and (e ** 2).mean() ** 0.5", "e = y_test - pred\nmae = round(np.abs(e).mean(), 2)\nrmse = round((e ** 2).mean() ** 0.5, 2)\nr2 = round(1 - (e ** 2).sum() / ((y_test - y_test.mean()) ** 2).sum(), 3)\nbaseline = round(np.abs(y_test - train_mean).mean(), 2)", tol=0.011)
@code_t("practice")
def k_huber(rng):
    d = rng.choice([1.5, 2, 3]); e = [round(rng.uniform(-d, d), 1) for _ in range(4)] + [rng.choice([-1, 1]) * rng.randint(8, 25), rng.randint(5, 9)]; rng.shuffle(e); setup = NP + f"error = np.array({e})\nd = {d}"
    x = "np.where(np.abs(error) <= d, error ** 2 / 2, d * (np.abs(error) - d / 2))"
    return task("k_huber", "Huber loss by hand", "Set `huber` to the list of the Huber losses: ½ × error² when the size of the error is at most `d`, otherwise d × (size of the error − ½d). Set `share` to the share of the total Huber loss that comes from the largest error (by size). Round everything to 3.", setup, "huber = \nshare = ",
                [["[float(v) for v in huber]", ev(setup, f"[float(v) for v in {x}.round(3)]"), "huber is wrong: remember negative errors."], ["float(share)", ev(setup, f"float(round({x}.max() / {x}.sum(), 3))"), "share is wrong."]], "size = np.abs(error); np.where(size <= d, ..., ...)", "size = np.abs(error)\nh = np.where(size <= d, error ** 2 / 2, d * (size - d / 2))\nhuber = h.round(3).tolist()\nshare = round(h.max() / h.sum(), 3)")
@code_t("practice")
def k_sklearn(rng):
    n = rng.choice([40, 60]); setup = "from sklearn.linear_model import LinearRegression\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\n" + table(rng, n, 3) + f"\nX_train, X_test, y_train, y_test = X[:{n - 10}], X[{n - 10}:], y[:{n - 10}], y[{n - 10}:]"
    e = f"np.abs(y_test - np.column_stack([np.ones(10), X_test]) @ np.linalg.lstsq(np.column_stack([np.ones({n - 10}), X_train]), y_train, rcond=None)[0]).mean()"
    return task("k_sklearn", "A pipeline in scikit-learn", "Build `model` with `make_pipeline`: a `StandardScaler`, then a `LinearRegression`. Fit it on the training rows. Set `mae` to its mean absolute error on the test rows, rounded to 3.", setup, "model = \nmae = ",
                [["[type(s).__name__ for _, s in model.steps]", ["StandardScaler", "LinearRegression"], "model should hold a StandardScaler and a LinearRegression."], ["int(model[0].n_samples_seen_)", n - 10, "Fit the model on the training rows only."], ["float(mae)", ev(setup, f"float(round({e}, 3))"), "mae is wrong."]],
                "make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)", "model = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)\nmae = round(float(np.abs(y_test - model.predict(X_test)).mean()), 3)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
