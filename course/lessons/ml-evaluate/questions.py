# Machine Learning lesson 4 (evaluating models): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

NP = "import numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
def pick(rng, right, wrongs, k=3):   # wrong options in a random order, so that no fixed set appears
    w = [x for x in wrongs if x != right]; rng.shuffle(w); return w[:k]
def pct(x): return f"{x * 100:.1f}%"
def scored(rng, n=None, same=False):
    """setup with y (1 = positive) and scores; with same=True some scores are equal."""
    n = n or rng.randint(10, 14); k = rng.randint(3, n // 2); y = [1] * k + [0] * (n - k); rng.shuffle(y)
    pool = [round(i * 0.05, 2) for i in range(1, 20)]; s = [rng.choice(pool[4:14]) for _ in y] if same else rng.sample(pool, n)
    s = [min(0.99, round(v + 0.22 * t, 2)) if rng.random() < .7 else v for v, t in zip(s, y)]
    if not same:
        while len(set(s)) < n: s = [v if s.index(v) == i else round(v - 0.01 * i, 3) for i, v in enumerate(s)]
    return NP + f"y = np.array({y})\nscores = np.array({s})"
CASES = [("frauds", "payments", "honest payments"), ("broken pumps", "pumps", "working pumps"), ("ill patients", "patients", "healthy patients"), ("bad parts", "parts", "good parts"), ("lost parcels", "parcels", "delivered parcels")]

# ---------------- multiple choice ----------------
@mcq_t("split")
def m_kind(rng):
    case, a = rng.choice([("Each patient has 4 to 9 scans, and the model will be used for new patients", "Grouped split"), ("Each machine sends 500 readings, and the model will run on newly bought machines", "Grouped split"), ("Several matches of each player are in the data, and the model will rate unknown players", "Grouped split"),
        ("A model will forecast next month's water use from past months", "Split by time"), ("A shop will predict next week's orders from the last two years", "Split by time"), ("A bus company will predict tomorrow's delays from last year's trips", "Split by time"),
        ("Each of 9,000 customers has one row, and 2% of them cancel", "Stratified random split"), ("Each of 4,000 loans is a different person, and 3% are not paid back", "Stratified random split")])
    return finish(rng, "m_kind", f"{case}. Which split fits best?", "", a, pick(rng, a, ["Grouped split", "Split by time", "Stratified random split", "No split: test on the training rows"]), "The test must copy the way the model will be used: new groups, later dates, or independent rows with a rare class.")
@mcq_t("split")
def m_job(rng):
    task_, a = rng.choice([("choose between six models", "Validation set"), ("choose the alarm threshold", "Validation set"), ("choose the strength of the regularisation", "Validation set"), ("fit the weights of the model", "Training set"), ("calculate the mean and standard deviation used for scaling", "Training set"), ("give the final, fair score of the chosen model", "Test set")])
    return finish(rng, "m_job", f"Which data do you use to **{task_}**?", "", a, pick(rng, a, ["Training set", "Validation set", "Test set", "All rows together"]), "Learn on training rows, choose on validation rows, and measure once on test rows.")
@mcq_t("split")
def m_strat(rng):
    n = rng.choice([2000, 4000, 5000, 10_000]); share = rng.choice([1, 2, 3, 4]); part = rng.choice([10, 20, 25]); pos = n * share // 100; a = pos * part // 100
    return finish(rng, "m_strat", f"Of {n:,} rows, {share}% are positive. A stratified test set takes {part}% of the rows. About how many positives does it hold?", "", f"{a}", [f"{pos}", f"{n * part // 100}", f"{pos - a}"], f"{share}% of {n:,} is {pos} positives, and {part}% of them is {a}.")
@mcq_t("split")
def m_winner(rng):
    k = rng.choice([30, 50, 80, 200]); v = rng.randint(84, 93)
    return finish(rng, "m_winner", f"You compare {k} settings. The best one scores {v}% on the validation set. What do you expect on new data?", "", "Probably a little less, since luck helped the winner",
                  [f"Exactly {v}%, since the model did not learn from the validation rows", "Probably more, since new data is always easier than validation data", f"About {v / k:.1f}%, since the score is shared between the settings"], "The highest of many scores is partly good and partly lucky. The luck does not repeat.")
@mcq_t("matrix")
def m_pr(rng):
    w, al, _ = rng.choice(CASES); tp = rng.choice([30, 40, 60, 80]); fp = rng.choice([20, 40, 90, 120]); fn = rng.choice([10, 15, 35, 70]); what = rng.choice(["precision", "recall"])
    p, r = tp / (tp + fp), tp / (tp + fn); a = p if what == "precision" else r
    ws = [pct(x) for x in [r if what == "precision" else p, tp / (tp + fp + fn), 2 * tp / (2 * tp + fp + fn), fp / (tp + fp), fn / (tp + fn)]]; ws = [x for x in dict.fromkeys(ws) if x != pct(a)]
    return finish(rng, "m_pr", f"A model finds {tp} {w}, misses {fn} and raises {fp} false alarms. What is its **{what}**?", "", pct(a), ws, f"Precision = {tp} / {tp + fp} = {pct(p)}. Recall = {tp} / {tp + fn} = {pct(r)}.")
@mcq_t("matrix")
def m_cell(rng):
    case, a = rng.choice([("The model says a healthy patient is ill", "False positive"), ("The model says an ill patient is healthy", "False negative"), ("The model lets a fraud pass as honest", "False negative"), ("The model stops an honest payment", "False positive"), ("The model warns about a pump that really breaks", "True positive"), ("The model stays quiet about a pump that keeps working", "True negative")])
    return finish(rng, "m_cell", f"{case}. The event we search for is the positive class. What is this case?", "", a, pick(rng, a, ["True positive", "False positive", "True negative", "False negative"]), "The second word is what the model said. The first word says whether it was right.")
@mcq_t("matrix")
def m_trap(rng):
    w, al, h = rng.choice(CASES); s = rng.choice([1, 2, 3, 4]); acc = round(100 - s - rng.choice([.3, .5, .8]), 1)
    return finish(rng, "m_trap", f"Only {s}% of all {al} are {w}. A model has an accuracy of {acc}%. What is a fair judgement?", "", f"It is below the {100 - s}% that a model with no alarms would reach",
                  [f"It is a strong model, since it is wrong for only {100 - acc:.1f}% of all {al}", f"It finds {acc}% of the {w}", f"It is right for {acc}% of its alarms, so the team can trust them"], "Compare accuracy with the baseline of always saying no, and then look at precision and recall.")
@mcq_t("matrix")
def m_rare(rng):
    s = rng.choice([1, 2, 5]); r, f = rng.choice([80, 90]), rng.choice([5, 10]); tp, fp = 10_000 * s // 100 * r // 100, 10_000 * (100 - s) // 100 * f // 100
    return finish(rng, "m_rare", f"Recall is {r}%, and {f}% of negatives get a false alarm. In a group of 10,000 people, {s}% are positive. What is the precision?", "", pct(tp / (tp + fp)), [f"{r:.1f}%", f"{100 - f:.1f}%", pct(tp / (tp + fp) + .31), f"{s:.1f}%", f"{f:.1f}%"], f"True alarms: {tp}. False alarms: {fp}. Precision = {tp} / {tp + fp}.")
@mcq_t("threshold")
def m_move(rng):
    up = rng.random() < .5
    a = "Recall stays the same or falls" if up else "Recall stays the same or rises"
    return finish(rng, "m_move", f"You {'raise' if up else 'lower'} the threshold of a trained model. What is certain?", "", a, ["Recall stays the same or rises" if up else "Recall stays the same or falls", "Precision always moves in the same direction as recall", "ROC AUC becomes larger"], "A higher threshold can only remove alarms, and a lower one can only add them. Precision can move either way, and AUC does not change.")
@mcq_t("threshold")
def m_even(rng):
    a, m = rng.choice([(5, 95), (10, 190), (20, 180), (50, 150), (30, 270), (60, 40), (10, 40)]); w = rng.choice(["fraud", "water leak", "machine failure", "late payment"]); t = a / (a + m)
    return finish(rng, "m_even", f"A false alarm costs {a} euros and a missed {w} costs {m} euros. The probabilities can be trusted. From which probability is an alarm cheaper?", "", f"{t:.2f}", [f"{m / (a + m):.2f}", f"{a / m:.3f}", "0.50"], f"Alarm cost / (alarm cost + miss cost) = {a} / {a + m}.")
@mcq_t("threshold")
def m_cost(rng):
    miss, al = rng.choice([(100, 20), (200, 5), (500, 10), (100, 60), (60, 90), (20, 100), (20, 200)]); o = []
    while len({miss * f + al * p for f, p in o}) < 4 or len(o) != 4: o = [(rng.randint(1, 5), rng.randint(60, 120)), (rng.randint(6, 12), rng.randint(20, 50)), (rng.randint(14, 20), rng.randint(5, 15)), (rng.randint(24, 30), rng.randint(0, 3))]
    c = [miss * f + al * p for f, p in o]; ts = ["0.05", "0.20", "0.50", "0.80"]; i = c.index(min(c))
    return finish(rng, "m_cost", f"A missed case costs {miss} euros and a false alarm {al} euros. On validation data: " + "; ".join(f"at {t} there are {f} missed and {p} false alarms" for t, (f, p) in zip(ts, o)) + ". Which threshold is cheapest?", "", ts[i], [t for j, t in enumerate(ts) if j != i], "Costs in this order: " + ", ".join(f"{x:,}" for x in c) + " euros.")
@mcq_t("threshold")
def m_limit(rng):
    case, a = rng.choice([("The team can check only 40 cases a day", "Take the 40 cases with the highest scores"), ("At least 95% of all leaks must be found", "Take the highest threshold that reaches recall 0.95"), ("At most 1% of honest customers may be stopped", "Take the lowest threshold with specificity 0.99")])
    return finish(rng, "m_limit", f"{case}. How do you set the threshold?", "", a, pick(rng, a, ["Take the 40 cases with the highest scores", "Take the highest threshold that reaches recall 0.95", "Take the lowest threshold with specificity 0.99", "Keep 0.5, because the model was trained with this value"]), "A limit on work, on missed cases or on false alarms fixes the threshold without exact costs.")
@mcq_t("curves")
def m_auc(rng):
    a = rng.choice([.65, .72, .81, .88, .93]); w, al, h = rng.choice(CASES)
    return finish(rng, "m_auc", f"A model that searches for {w} has a ROC AUC of {a}. What does this mean?", "", f"In {a:.0%} of random pairs, the positive case has the higher score", [f"The model gives the right answer for {a:.0%} of all {al} in the test data", f"The model finds {a:.0%} of the {w}", f"Of all alarms at threshold 0.5, {a:.0%} are right, and the others are false alarms"], "AUC compares pairs of one positive and one negative. It does not belong to one threshold.")
@mcq_t("curves")
def m_pairs(rng):
    while True:
        p, n = rng.sample(range(20, 96, 5), 3), rng.sample(range(10, 90, 5), 4)
        if set(p) & set(n): continue
        w = sum(x > y for x in p for y in n)
        if 6 < w < 12: break
    f = lambda v: ", ".join(f"{x / 100:.2f}" for x in sorted(v, reverse=True))
    return finish(rng, "m_pairs", f"Positives have the scores {f(p)}. Negatives have {f(n)}. What is the ROC AUC?", "", f"{w / 12:.2f}", [f"{(12 - w) / 12:.2f}", f"{(w - 1) / 12:.2f}", "0.50", f"{(w + 1) / 12:.2f}", "1.00"], f"There are 3 × 4 = 12 pairs, and the positive wins {w} of them.")
@mcq_t("curves")
def m_base(rng):
    s = rng.choice([1, 2, 3, 5, 10]); ap = round(s / 100 * rng.choice([4, 6, 8]), 2)
    return finish(rng, "m_base", f"With {s}% positives, a model has an average precision of {ap:.2f}. What is the value of a random order?", "", f"About {s / 100:.2f}", ["About 0.50", f"About {1 - s / 100:.2f}", "Exactly 0.00"], "Random scores give an average precision near the share of positives. For ROC AUC the random value is 0.5.")
@mcq_t("curves")
def m_which(rng):
    case, a = rng.choice([("Positives are 0.5% of the data, and people check each alarm", "Precision-recall curve"), ("An inspector can visit exactly 30 houses a week", "Precision at 30"), ("The predicted probability is multiplied by the value of the loan", "Log loss and calibration"), ("You want to know how well scores order positives above negatives, whatever the share of positives", "ROC AUC")])
    return finish(rng, "m_which", f"{case}. Which measure fits best?", "", a, pick(rng, a, ["Precision-recall curve", "Precision at 30", "Log loss and calibration", "ROC AUC"]), "Choose the measure that looks at the part of the output you will use: the order, the top of the list, the alarms or the size of the probability.")
@mcq_t("report")
def m_reg(rng):
    e = rng.choice([[2, -2, 2, -10], [5, -5, 5, 25], [1, 3, -1, -15], [4, -4, 8, -20]]); s = rng.choice([1, 2, 3]); e = [x * s for x in e]; mae = sum(map(abs, e)) / 4; bias = sum(e) / 4; rm = (sum(x * x for x in e) / 4) ** .5
    return finish(rng, "m_reg", f"The errors (predicted − real) of four forecasts are {', '.join(map(str, e))}. What is the MAE?".replace("-", "−"), "", f"{mae:.2f}", [f"{bias:.2f}".replace("-", "−"), f"{rm:.2f}", f"{max(map(abs, e)):.2f}"], f"Mean of the absolute errors: {sum(map(abs, e))} / 4. The bias is the plain mean, {bias:.2f}, and RMSE is {rm:.2f}.".replace("-", "−"))
@mcq_t("report")
def m_macro(rng):
    r = [rng.choice([.9, .95, .98]), rng.choice([.7, .8, .85]), rng.choice([.1, .2, .3])]; n = [rng.choice([700, 800]), rng.choice([150, 180]), rng.choice([20, 40])]; mac = sum(r) / 3; wei = sum(a * b for a, b in zip(r, n)) / sum(n)
    return finish(rng, "m_macro", f"Three classes have recall {r[0]}, {r[1]} and {r[2]}, with {n[0]}, {n[1]} and {n[2]} real cases. What is the **macro** recall?", "", f"{mac:.3f}", [f"{wei:.3f}", f"{r[1]:.3f}", f"{(r[0] + r[2]) / 2 + (.011 if abs((r[0] + r[2]) / 2 - mac) < .002 else 0):.3f}"], f"Macro is the plain mean of the three values. The weighted average would be {wei:.3f} and would hide the rare class.")
@mcq_t("report")
def m_width(rng):
    big, small = rng.choice([(50_000, 14), (80_000, 11), (20_000, 9)]); n2, p2 = rng.choice([(2000, 300), (3000, 400), (1500, 250)])
    return finish(rng, "m_width", f"Test set A has {big:,} rows with {small} positives. Test set B has {n2:,} rows with {p2} positives. Which gives the narrower interval for **recall**?", "", "B, because it has more positives", ["A, because it has more rows, and more rows always give a narrower interval", "Both the same", "A, because its positives are rarer"], "Recall is calculated from the positives only, so their number decides how sure it is.")
@mcq_t("report")
def m_diff(rng):
    lo, hi = rng.choice([(1.2, 6.4), (0.8, 5.1), (-1.5, 3.9), (-2.2, 4.0)]); ok = lo > 0; f = lambda v: f"{v}".replace("-", "−")
    A, B = "B is better on data like this", "The data cannot tell which model is better"
    return finish(rng, "m_diff", f"Two models ran on the same test rows. The paired 95% interval for accuracy of B minus A is {f(lo)} to {f(hi)} points. What do you report?", "", A if ok else B, [B if ok else A, "A and B are proven to be exactly equal", f"B will be right for {hi}% more of all cases every time it is used"], "If 0 lies inside the interval of the difference, both directions fit the data. If it lies outside, the direction is clear.")

# ---------------- coding ----------------
@code_t("split")
def k_parts(rng):
    n, a, b, seed = rng.choice([50, 80, 120, 200]), rng.choice([.5, .6, .7]), rng.choice([.1, .2]), rng.randint(0, 999)
    setup = NP + f"n = {n}\norder = np.random.default_rng({seed}).permutation(n)      # row numbers in random order"
    i, j = round(n * a), round(n * (a + b))
    return task("k_parts", "Three sets by hand", f"Cut `order` into three parts: `train` gets the first {i} row numbers, `val` the next {j - i}, and `test` all the others. Keep them as arrays.", setup, "train = \nval = \ntest = ",
                [["[int(v) for v in train]", ev(setup, f"[int(v) for v in order[:{i}]]"), "train is wrong."], ["[int(v) for v in val]", ev(setup, f"[int(v) for v in order[{i}:{j}]]"), "val is wrong."], ["[int(v) for v in test]", ev(setup, f"[int(v) for v in order[{j}:]]"), "test is wrong."]], "order[:a], order[a:b], order[b:]", f"train = order[:{i}]\nval = order[{i}:{j}]\ntest = order[{j}:]")
@code_t("split")
def k_group(rng):
    k = rng.randint(5, 7); names = rng.sample([f"P{i}" for i in range(10, 60)], k); rows = [x for x in names for _ in range(rng.randint(2, 4))]; rng.shuffle(rows); t = sorted(rng.sample(names, 2))
    setup = NP + f"patient = np.array({rows})\ntest_patients = {t}"
    return task("k_group", "Keep each patient on one side", "Every visit of a patient in `test_patients` belongs to the test set. Set `test_rows` and `train_rows` to the lists of row numbers (starting at 0), in ascending order. Set `shared` to the number of patients that appear in both sets.", setup, "test_rows = \ntrain_rows = \nshared = ",
                [["[int(v) for v in test_rows]", [i for i, x in enumerate(rows) if x in t], "test_rows is wrong."], ["[int(v) for v in train_rows]", [i for i, x in enumerate(rows) if x not in t], "train_rows is wrong."], ["int(shared)", 0, "shared is wrong."]], "np.isin(patient, test_patients)",
                "mask = np.isin(patient, test_patients)\ntest_rows = np.flatnonzero(mask).tolist()\ntrain_rows = np.flatnonzero(~mask).tolist()\nshared = len(set(patient[mask]) & set(patient[~mask]))")
@code_t("split")
def k_scale(rng):
    x = [rng.randint(20, 200) for _ in range(10)]; c = rng.choice([6, 7])
    setup = NP + f"x = np.array({x})      # in order of time\ncut = {c}                  # the first {c} rows are for training"
    return task("k_scale", "Learn the scale from the past only", "The rows are in order of time. Split `x` at `cut`. Scale the **test** rows with the mean and the standard deviation (`.std()`) of the **training** rows. Set `test_scaled` to the list, rounded to 3.", setup, "test_scaled = ",
                [["[float(v) + 0.0 for v in test_scaled]", ev(setup, "[float(v) + 0.0 for v in ((x[cut:] - x[:cut].mean()) / x[:cut].std()).round(3)]"), "test_scaled is wrong: use the mean and spread of the training rows only."]], "train, test = x[:cut], x[cut:]", "train, test = x[:cut], x[cut:]\ntest_scaled = ((test - train.mean()) / train.std()).round(3).tolist()")
@code_t("matrix")
def k_counts(rng):
    n = rng.randint(12, 18); y = [1, 1, 0, 0] + [int(rng.random() < .4) for _ in range(n - 4)]; p = [1, 0, 1, 0] + [v if rng.random() < .7 else 1 - v for v in y[4:]]; o = list(range(n)); rng.shuffle(o)
    setup = NP + f"real = np.array({[y[i] for i in o]})\npred = np.array({[p[i] for i in o]})"
    return task("k_counts", "Count the four outcomes", "Class 1 is positive. Set `tp`, `fp`, `fn` and `tn` to the four counts.", setup, "tp = \nfp = \nfn = \ntn = ",
                [["[int(tp), int(fp), int(fn), int(tn)]", ev(setup, "[int(((pred == a) & (real == b)).sum()) for a, b in [(1, 1), (1, 0), (0, 1), (0, 0)]]"), "One of the counts is wrong (order: tp, fp, fn, tn)."]], "((pred == 1) & (real == 1)).sum()", "tp = ((pred == 1) & (real == 1)).sum()\nfp = ((pred == 1) & (real == 0)).sum()\nfn = ((pred == 0) & (real == 1)).sum()\ntn = ((pred == 0) & (real == 0)).sum()")
@code_t("matrix")
def k_rates(rng):
    q = [(rng.randint(5, 90), rng.randint(1, 80), rng.randint(1, 40)) for _ in range(3)] + [(0, 0, rng.randint(2, 9)), (0, rng.randint(2, 9), 0)]
    def f(tp, fp, fn): return [round(tp / (tp + fp), 3) if tp + fp else 0.0, round(tp / (tp + fn), 3) if tp + fn else 0.0, round(2 * tp / (2 * tp + fp + fn), 3)]
    return task("k_rates", "Precision, recall and F1 without a crash", "Write `rates(tp, fp, fn)`. Return the list `[precision, recall, f1]`, each rounded to 3, with F1 = 2TP / (2TP + FP + FN). If the bottom of a fraction is 0, use 0.0.", "", "def rates(tp, fp, fn):\n    pass",
                [[f"[[float(v) for v in rates(*q)] for q in {q}]", [f(*x) for x in q], "rates is wrong. Check the cases with no alarms and with no positives."]], "round(a / b, 3) if b else 0.0", "def rates(tp, fp, fn):\n    def div(a, b):\n        return round(a / b, 3) if b else 0.0\n    return [div(tp, tp + fp), div(tp, tp + fn), div(2 * tp, 2 * tp + fp + fn)]")
@code_t("matrix")
def k_prev(rng):
    r, s, sh = rng.choice([.8, .85, .9, .95]), rng.choice([.9, .95, .98]), rng.sample([.001, .005, .01, .02, .05, .1, .2, .3, .5], 4)
    setup = f"recall, specificity = {r}, {s}\nshares = {sh}      # share of positives in four places"
    return task("k_prev", "The same model in four places", "Set `precisions` to the list of expected precisions for the four shares, rounded to 3. Use share × recall for the true alarms and (1 − share) × (1 − specificity) for the false ones.", setup, "precisions = ",
                [["[float(v) for v in precisions]", ev(setup, "[round(p * recall / (p * recall + (1 - p) * (1 - specificity)), 3) for p in shares]"), "precisions is wrong."]], "good / (good + false) for each share", "precisions = []\nfor p in shares:\n    good = p * recall\n    false = (1 - p) * (1 - specificity)\n    precisions.append(round(good / (good + false), 3))")
@code_t("threshold")
def k_at(rng):
    setup = scored(rng) + f"\nthresholds = {sorted(rng.sample([.2, .3, .4, .5, .6, .7], 3))}"
    return task("k_at", "Recall and alarms at several thresholds", "An alarm starts at score ≥ threshold. For each value in `thresholds`, set `alarms` to the list of the numbers of alarms and `recalls` to the list of recalls, rounded to 3.", setup, "alarms = \nrecalls = ",
                [["[int(v) for v in alarms]", ev(setup, "[int((scores >= t).sum()) for t in thresholds]"), "alarms is wrong."], ["[float(v) for v in recalls]", ev(setup, "[float(round((scores[y == 1] >= t).mean(), 3)) for t in thresholds]"), "recalls is wrong."]], "(scores[y == 1] >= t).mean()", "alarms = [int((scores >= t).sum()) for t in thresholds]\nrecalls = [round(float((scores[y == 1] >= t).mean()), 3) for t in thresholds]")
@code_t("threshold")
def k_cheap(rng):
    setup = scored(rng) + f"\nmiss, alarm = {rng.choice([50, 120, 200])}, {rng.choice([10, 20, 30])}"
    c = "(lambda t: int(miss * ((y == 1) & (scores < t)).sum() + alarm * ((y == 0) & (scores >= t)).sum()))"
    return task("k_cheap", "The cheapest threshold", "A payment gets an alarm at score ≥ t. The cost is miss × FN + alarm × FP. Try each value in `scores` as the threshold. Set `lowest` to the smallest cost and `best` to its threshold. If several thresholds have the same cost, take the highest.", setup, "lowest = \nbest = ",
                [["int(lowest)", ev(setup, f"min({c}(t) for t in scores)"), "lowest is wrong."], ["float(best)", ev(setup, f"float(min(scores, key=lambda t: ({c}(t), -t)))"), "best is wrong."]], "Write a function cost(t), then compare all values of scores.",
                "def cost(t):\n    fn = ((y == 1) & (scores < t)).sum()\n    fp = ((y == 0) & (scores >= t)).sum()\n    return miss * fn + alarm * fp\nbest = min(scores, key=lambda t: (cost(t), -t))\nlowest = cost(best)")
@code_t("threshold")
def k_reach(rng):
    setup = scored(rng, 14) + f"\nneeded = {rng.choice([.5, .6, .75, .8, .9])}"
    e = "float(max(t for t in scores if (scores[y == 1] >= t).mean() >= needed))"
    return task("k_reach", "Find enough cases", "Set `t` to the **highest** value in `scores` that gives a recall of at least `needed` (alarm at score ≥ t). Set `precision` to the precision at this threshold, rounded to 3.", setup, "t = \nprecision = ",
                [["float(t)", ev(setup, e), "t is wrong."], ["float(precision)", ev(setup, f"float(round(y[scores >= {e}].mean(), 3))"), "precision is wrong."]], "Go through sorted(scores, reverse=True) and stop when recall is high enough.", "for t in sorted(scores, reverse=True):\n    if (scores[y == 1] >= t).mean() >= needed:\n        break\nprecision = round(float(y[scores >= t].mean()), 3)")
@code_t("curves")
def k_auc(rng):
    setup = scored(rng, same=True)
    return task("k_auc", "AUC from pairs", "Compare each positive with each negative. Set `wins` to the number of pairs in which the positive has the higher score, `ties` to the number of equal pairs, and `auc` to (wins + ties / 2) / all pairs, rounded to 4.", setup, "wins = \nties = \nauc = ",
                [["[int(wins), int(ties)]", ev(setup, "(lambda g: [int((g > 0).sum()), int((g == 0).sum())])(scores[y == 1][:, None] - scores[y == 0][None, :])"), "wins or ties is wrong."], ["float(auc)", ev(setup, "(lambda g: round(float(((g > 0).sum() + (g == 0).sum() / 2) / g.size), 4))(scores[y == 1][:, None] - scores[y == 0][None, :])"), "auc is wrong."]],
                "gap = scores[y == 1][:, None] - scores[y == 0][None, :]", "gap = scores[y == 1][:, None] - scores[y == 0][None, :]\nwins, ties = (gap > 0).sum(), (gap == 0).sum()\nauc = round(float((wins + ties / 2) / gap.size), 4)")
@code_t("curves")
def k_roc(rng):
    setup = scored(rng)
    return task("k_roc", "The points of a ROC curve", "Sort the cases by score, highest first. After each case, note the share of positives and the share of negatives seen so far. Set `tpr` and `fpr` to these two lists (one value for each case), rounded to 3.", setup, "tpr = \nfpr = ",
                [["[float(v) for v in tpr]", ev(setup, "(lambda s: [float(v) for v in (np.cumsum(s) / s.sum()).round(3)])(y[np.argsort(-scores)])"), "tpr is wrong."], ["[float(v) for v in fpr]", ev(setup, "(lambda s: [float(v) for v in (np.cumsum(1 - s) / (1 - s).sum()).round(3)])(y[np.argsort(-scores)])"), "fpr is wrong."]],
                "s = y[np.argsort(-scores)], then np.cumsum(s) / s.sum()", "s = y[np.argsort(-scores)]\ntpr = (np.cumsum(s) / s.sum()).round(3).tolist()\nfpr = (np.cumsum(1 - s) / (1 - s).sum()).round(3).tolist()")
@code_t("curves")
def k_ap(rng):
    k = rng.randint(3, 6); setup = scored(rng) + f"\nk = {k}"
    return task("k_ap", "Average precision and the top of the list", "Sort by score, highest first. Set `ap` to the mean of the precision values at the places where a positive stands. Set `top` to the precision among the first `k` cases. Round both to 3.", setup, "ap = \ntop = ",
                [["float(ap)", ev(setup, "(lambda s: float(round((np.cumsum(s) / np.arange(1, len(s) + 1))[s == 1].mean(), 3)))(y[np.argsort(-scores)])"), "ap is wrong."], ["float(top)", ev(setup, "float(round(y[np.argsort(-scores)][:k].mean(), 3))"), "top is wrong."]], "precision after each case: np.cumsum(s) / np.arange(1, len(s) + 1)",
                "s = y[np.argsort(-scores)]\nprecision = np.cumsum(s) / np.arange(1, len(s) + 1)\nap = round(float(precision[s == 1].mean()), 3)\ntop = round(float(s[:k].mean()), 3)")
@code_t("report")
def k_reg(rng):
    n = rng.randint(6, 9); r = [rng.randint(40, 200) for _ in range(n)]; p = [max(1, v + rng.choice([-30, -12, -7, -3, 4, 8, 15])) for v in r]; m = rng.randint(80, 140)
    setup = NP + f"real = np.array({r})\npred = np.array({p})\ntrain_mean = {m}"
    return task("k_reg", "Errors with a baseline", "Set `mae` and `rmse` for the model, `bias` to the mean of predicted − real, and `base` to the MAE of always predicting `train_mean`. Round all four to 2.", setup, "mae = \nrmse = \nbias = \nbase = ",
                [["[float(mae), float(rmse)]", ev(setup, "[float(round(np.abs(pred - real).mean(), 2)), float(round(np.sqrt(((pred - real) ** 2).mean()), 2))]"), "mae or rmse is wrong."], ["float(bias) + 0.0", ev(setup, "float(round((pred - real).mean(), 2)) + 0.0"), "bias is wrong."], ["float(base)", ev(setup, "float(round(np.abs(train_mean - real).mean(), 2))"), "base is wrong."]],
                "e = pred - real", "e = pred - real\nmae = round(np.abs(e).mean(), 2)\nrmse = round(np.sqrt((e ** 2).mean()), 2)\nbias = round(e.mean(), 2)\nbase = round(np.abs(train_mean - real).mean(), 2)")
@code_t("report")
def k_macro(rng):
    t = [[rng.randint(60, 150) if i == j == 0 else rng.randint(5, 30) if i == j else rng.randint(1, 9) for j in range(3)] for i in range(3)]
    setup = NP + f"table = np.array({t})      # rows = real class, columns = predicted class"
    return task("k_macro", "Three classes, three averages", "Set `recalls` to the list of the recalls of the three classes (rounded to 3), `macro` to their plain mean and `accuracy` to the share of all cases on the diagonal (both rounded to 3, from unrounded values).", setup, "recalls = \nmacro = \naccuracy = ",
                [["[float(v) for v in recalls]", ev(setup, "[float(v) for v in (table.diagonal() / table.sum(axis=1)).round(3)]"), "recalls is wrong: divide by the row totals."], ["float(macro)", ev(setup, "float(round((table.diagonal() / table.sum(axis=1)).mean(), 3))"), "macro is wrong."], ["float(accuracy)", ev(setup, "float(round(table.trace() / table.sum(), 3))"), "accuracy is wrong."]],
                "table.diagonal() / table.sum(axis=1)", "r = table.diagonal() / table.sum(axis=1)\nrecalls = r.round(3).tolist()\nmacro = round(r.mean(), 3)\naccuracy = round(table.trace() / table.sum(), 3)")
@code_t("report")
def k_boot(rng):
    n = rng.choice([80, 120, 200]); a = [int(rng.random() < .75) for _ in range(n)]; b = [1 - v if rng.random() < .15 else v for v in a]; b[0] = 1 - a[0]; s = rng.randint(0, 99)
    setup = NP + f"ok_a = np.array({a})\nok_b = np.array({b})\nrng = np.random.default_rng({s})\nrounds = rng.integers(0, {n}, (500, {n}))      # 500 rounds of row numbers"
    return task("k_boot", "Is model B really better?", "`ok_a` and `ok_b` say for the same rows whether each model was right. Set `diff` to the mean of ok_b − ok_a. Each line of `rounds` holds the rows of one bootstrap round: take the mean difference of each round, and set `low` and `high` to the 2.5 and 97.5 percentiles. Round all three to 4.", setup, "diff = \nlow = \nhigh = ",
                [["float(diff) + 0.0", ev(setup, "float(round((ok_b - ok_a).mean(), 4)) + 0.0"), "diff is wrong."], ["[float(low) + 0.0, float(high) + 0.0]", ev(setup, "[float(v) + 0.0 for v in np.percentile((ok_b - ok_a)[rounds].mean(axis=1), [2.5, 97.5]).round(4)]"), "low or high is wrong."]],
                "d = ok_b - ok_a, then d[rounds].mean(axis=1)", "d = ok_b - ok_a\ndiff = round(d.mean(), 4)\nmeans = d[rounds].mean(axis=1)\nlow, high = np.percentile(means, [2.5, 97.5]).round(4)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
