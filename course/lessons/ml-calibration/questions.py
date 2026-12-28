# Machine Learning lesson 15 (calibration and prediction intervals): question templates. Answers are computed by running Python.
import math
try:
    from qlib import *
except ImportError:
    pass

NP = "import numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
def f3(v): return f"{v:.3f}"
def near(rng, right, cands, fmt=f3):
    """three wrong numbers, different after formatting, with a random number of them above the right one"""
    out = []
    for c in cands + [right * k for k in (.6, .75, 1.3, 1.6, .5, 1.9)]:
        if fmt(c) != fmt(right) and fmt(c) not in [fmt(v) for v in out]: out.append(c)
    keep = out[:1]; rest = out[1:]; up = [c for c in rest if c > right]; dn = [c for c in rest if c < right]
    want = rng.randint(0, 2); pick = up[:want] + dn[:2 - want]; pick += [c for c in rest if c not in pick][:2 - len(pick)]
    return [fmt(c) for c in keep + pick]
def others(rng, all_, right): return rng.sample([o for o in all_ if o != right], 3)
EVENTS = [("patients", "came back"), ("loans", "were paid late"), ("parcels", "were damaged"), ("customers", "left"), ("pumps", "failed"), ("fields", "had the disease"), ("flights", "were delayed")]
def an(c): return ("an " if c in (.8,) else "a ") + f"{c:.0%}"
def sig(z): return 1 / (1 + math.exp(-z))
def lo(p): return math.log(p / (1 - p))

# ---------------- multiple choice: meaning ----------------
@mcq_t("meaning")
def m_bin(rng):
    w, e = rng.choice(EVENTS); n = rng.choice([200, 300, 400, 500, 800]); s = rng.choice([.2, .3, .4, .5, .6, .7]); d = rng.choice([-.14, -.1, 0, .1, .14]); k = round(n * (s + d)) + (rng.choice([-3, -2, 2, 3]) if d == 0 else 0)
    a = "It promises too much" if d < 0 else "It promises too little" if d > 0 else "The numbers agree, apart from luck"
    return finish(rng, "m_bin", f"A bin holds {n} {w} with a mean prediction of {s:.2f}. {k} of them {e}. What does the model do in this bin?", "", a, others(rng, ["It promises too much", "It promises too little", "The numbers agree, apart from luck", "It puts the cases in the wrong order"], a), f"The real share is {k} ÷ {n} = {k / n:.2f}, and the promise was {s:.2f}. Luck explains about ± {2 * math.sqrt(s * (1 - s) / n):.2f}.")
@mcq_t("meaning")
def m_expect(rng):
    w, e = rng.choice(EVENTS); a, b = rng.choice([100, 200, 300, 400]), rng.choice([50, 150, 250, 500]); p, q = rng.choice([.05, .1, .15, .2]), rng.choice([.4, .5, .6, .8]); r = a * p + b * q; F = lambda v: f"{v:.0f}"
    return finish(rng, "m_expect", f"A well calibrated model gives {p:.0%} to {a} {w} and {q:.0%} to {b} others. About how many of all {a + b} {w} have the outcome “{e}”?", "", F(r), near(rng, r, [(a + b) * (p + q) / 2, b * q, a * q + b * p, b if q >= .5 else a * p], F), f"Add up the chances: {a} × {p} + {b} × {q} = {r:.0f}.")
@mcq_t("meaning")
def m_shape(rng):
    said = [.1, .3, .5, .7, .9]; j = lambda: rng.choice([-.01, 0, .01]); kind = rng.choice(["extreme", "careful", "much", "little"])
    f = {"extreme": lambda p: sig(.45 * lo(p)), "careful": lambda p: sig(2.1 * lo(p)), "much": lambda p: sig(lo(p) - rng.uniform(.8, 1.1)), "little": lambda p: sig(lo(p) + rng.uniform(.8, 1.1))}[kind]
    names = {"extreme": "The predictions are too extreme", "careful": "The predictions are too close to the middle", "much": "The model promises too much everywhere", "little": "The model promises too little everywhere"}
    t = "said   real share\n" + "\n".join(f"{p:.2f}   {f(p) + j():.2f}" for p in said)
    return finish(rng, "m_shape", "Each bin of this calibration curve holds more than 1,000 cases. What is the diagnosis?", t, names[kind], [v for k, v in names.items() if k != kind], "Compare the two columns at the low end and at the high end. Errors in opposite directions mean too extreme or too close to the middle.")
@mcq_t("meaning")
def m_luck(rng):
    n, p = rng.choice([100, 200, 400, 900, 1600]), rng.choice([.1, .2, .3, .4, .5]); r = 2 * math.sqrt(p * (1 - p) / n)
    return finish(rng, "m_luck", f"A model is honest. A bin holds {n} cases with a mean prediction of {p}. By how much can the real share differ by luck (about 95% of the time)?", "", "± " + f3(r), ["± " + v for v in near(rng, r, [r / 2, 2 * p * (1 - p) / math.sqrt(n), 2 / math.sqrt(n), 2 * p * (1 - p)])], f"2 × √({p} × {1 - p:.1f} ÷ {n}) = {r:.3f}.")
@mcq_t("meaning")
def m_auc(rng):
    w, e = rng.choice(EVENTS); t, both = rng.choice([("adds 1 to the log odds of each chance", 0), ("divides each chance by 2", 0), ("squares each chance", 0), ("takes the square root of each chance", 0), ("replaces each chance p by 1 − p", 1), ("gives each case the same chance, the average share", 2)])
    a = ["AUC stays the same, calibration becomes worse", "AUC falls below 0.5, calibration becomes worse", "AUC falls to 0.5, the total number of cases still fits"][both]
    return finish(rng, "m_auc", f"A model for {w} that {e} is well calibrated with an AUC of {rng.choice([.72, .75, .78, .81, .84])}. A colleague {t}. What happens?", "", a, ["AUC stays the same, calibration becomes worse", "AUC falls below 0.5, calibration becomes worse", "AUC falls to 0.5, the total number of cases still fits", "AUC stays the same, and so does the calibration"][:both] + ["AUC falls below 0.5, calibration becomes worse", "AUC falls to 0.5, the total number of cases still fits", "AUC and calibration both become better", "AUC stays the same, and so does the calibration"][both:], "AUC depends only on the order. A rising change keeps the order, but the size of the numbers no longer fits the real shares.")
@mcq_t("meaning")
def m_thin(rng):
    w, e = rng.choice(EVENTS); n = [rng.randint(1200, 1900), rng.randint(300, 600), rng.randint(90, 160), rng.randint(3, 7)]; s = [.08, .27, .46, .71]; k = [round(a * b) for a, b in zip(n[:3], s)] + [rng.choice([round(n[3] * .71) - 1, n[3]])]
    t = "said   real   cases\n" + "\n".join(f"{a:.2f}   {b / c:.2f}   {c}" for a, b, c in zip(s, k, n))
    return finish(rng, "m_thin", f"A colleague looks at this calibration table for {w} and says: “The model fails for high chances.” What is wrong with this conclusion?", t, f"The last bin has only {n[3]} cases, so the gap can be luck", [rng.choice(["The first bins must be removed first"] + ["The bins with many cases must be removed first, because they hide the error at high chances"] * 3), "The table shows the ranking", f"A gap matters only above {rng.choice([.5, .6, .7])}"], "The real share of so few cases jumps by luck. The bins with many cases agree well.")

# ---------------- multiple choice: score ----------------
@mcq_t("score")
def m_brier(rng):
    n = 4; p = [rng.choice([.1, .2, .3, .4, .6, .7, .8, .9]) for _ in range(n)]; y = [int(rng.random() < v) for v in p]; b = sum((a - c) ** 2 for a, c in zip(p, y)) / n; F = lambda v: f"{v:.4f}"
    return finish(rng, "m_brier", "What is the Brier score of these four predictions?", f"p = {p}\ny = {y}", F(b), near(rng, b, [sum(abs(a - c) for a, c in zip(p, y)) / n, b * n, math.sqrt(b), sum((a - (1 - c)) ** 2 for a, c in zip(p, y)) / n], F), "Square each difference p − y and take the mean.")
@mcq_t("score")
def m_skill(rng):
    q = rng.choice([.05, .1, .2, .3, .4, .5]); b = q * (1 - q); s = rng.choice([-.1, .05, .1, .2, .25, .4]); v = b * (1 - s); r = 1 - round(v, 4) / b
    return finish(rng, "m_skill", f"The outcome happens in {q:.0%} of cases. A model has a Brier score of {v:.4f}. What is its Brier skill score?", "", f"{r:.2f}", near(rng, r, [1 - v, v / b, 1 - v / q, 1 - v / .25], lambda z: f"{z:.2f}"), f"The baseline is {q} × {1 - q:.2f} = {b:.4f}. Skill = 1 − {v:.4f} ÷ {b:.4f}.")
@mcq_t("score")
def m_one(rng):
    p = rng.choice([.05, .1, .2, .3, .4, .6, .7, .8, .9, .95]); y = rng.randint(0, 1); c = p if y else 1 - p; log = rng.random() < .5; r = -math.log(c) if log else (p - y) ** 2; o = (p - y) ** 2 if log else -math.log(c)
    return finish(rng, "m_one", f"A model says {p}. The event {'happens' if y else 'does not happen'}. What does this case add to the sum of the {'log loss' if log else 'squared errors'}?", "", f3(r), near(rng, r, [o, -math.log(1 - c) if log else (p - (1 - y)) ** 2, abs(p - y)]), f"{'−log(chance given to the real result) = −log(' + f'{c:.2f})' if log else f'({p} − {y})²'}.")
@mcq_t("score")
def m_parts(rng):
    q = rng.choice([.2, .3, .4, .5]); u = q * (1 - q); rel = rng.choice([.005, .01, .02, .03, .04]); res = rng.choice([.05, .06, .08, .1]); F = lambda v: f"{v:.3f}"; b = rel - res + u
    if rng.random() < .5: return finish(rng, "m_parts", f"Reliability is {rel}, resolution is {res}, and {q:.0%} of the cases have the outcome. What is the Brier score?", "", F(b), near(rng, b, [res - rel + u, rel + res + u, u - rel, u - res], F), f"Reliability − resolution + uncertainty = {rel} − {res} + {u:.2f}.")
    return finish(rng, "m_parts", f"A model has reliability {rel}, resolution {res} and uncertainty {u:.2f}. What Brier score remains if a repair removes the whole calibration error and keeps the groups?", "", F(u - res), near(rng, u - res, [b, u, rel, u - rel], F), f"Only reliability becomes 0: 0 − {res} + {u:.2f}.")
@mcq_t("score")
def m_ece(rng):
    n = rng.choice([[100, 300, 600], [500, 300, 200], [200, 200, 600], [700, 200, 100]]); s = [.1, .4, .8]; d = [rng.choice([-.05, .02, .04, .08]), rng.choice([-.1, -.06, .06, .1]), rng.choice([-.12, -.04, .08])]; r = sum(a * abs(b) for a, b in zip(n, d)) / 1000
    return finish(rng, "m_ece", "What is the expected calibration error (ECE)?", "cases   said   real\n" + "\n".join(f"{a}     {b:.2f}   {b + c:.2f}" for a, b, c in zip(n, s, d)), f3(r), near(rng, r, [sum(map(abs, d)) / 3, abs(sum(a * b for a, b in zip(n, d)) / 1000), max(map(abs, d)), sum(a * b * b for a, b in zip(n, d)) / 1000]), "Take the size of each gap, weight it by the share of cases in the bin, and add.")
@mcq_t("score")
def m_pick(rng):
    q = rng.choice([.1, .2, .3]); u = round(q * (1 - q), 3); n = rng.sample("ABCD", 3); g = round(u * rng.uniform(.75, .85), 3); m = round(u * rng.uniform(.88, .95), 3); rows = [(n[0], .5, u, 0.0), (n[1], rng.choice([.79, .81]), g, rng.choice([.02, .03])), (n[2], rng.choice([.7, .73]), m, .01)]; rng.shuffle(rows)
    return finish(rng, "m_pick", f"Three models were tested on the same new cases ({q:.0%} have the outcome). A colleague chooses model {n[0]}, because it has the best ECE. What do you say?", "model   AUC    Brier   ECE\n" + "\n".join(f"{a}       {b:.2f}   {c:.3f}   {d:.2f}" for a, b, c, d in rows), f"{n[0]} gives everybody the average; {n[1]} has the best Brier score", [rng.choice(["The choice is right: an ECE of 0 is perfect"] + [f"The choice is right: an ECE of 0 is the best possible result, so {n[0]} is perfect"] * 3), f"{n[2]} is the best compromise in all columns", "An ECE of 0 is impossible with an AUC of 0.5"], f"An AUC of 0.5 and a Brier score equal to {q} × {1 - q:.1f} are the marks of an empty model. ECE does not see that.")
@mcq_t("score")
def m_slope(rng):
    s = rng.choice([.4, .5, .6, 1.0, 1.7, 2.0]); r = rng.choice([1.0, 1.0, 1.01, 1.4, 1.6]) if s != 1 else rng.choice([1.4, 1.5, 1.7, .6, .7]); a = "The total is wrong, but the slope is fine" if s == 1 else ("High chances are too high and low chances too low" if s < 1 else "The chances lie too close to the middle")
    if s != 1: r = rng.choice([.98, .99, 1.0, 1.01, 1.02])
    return finish(rng, "m_slope", f"On {rng.choice([2, 3, 5, 8])},000 new cases, a model has a calibration slope of {s} and an expected ÷ real ratio of {r}. What is the problem?", "", a, others(rng, ["The total is wrong, but the slope is fine", "High chances are too high and low chances too low", "The chances lie too close to the middle", "There is no problem with these probabilities, because the order of the cases is right"], a), "A slope below 1 means too extreme, above 1 too careful. The ratio looks only at the total.")

# ---------------- multiple choice: fix ----------------
def pav(v):
    b = []
    for x in v:
        b.append([x, 1])
        while len(b) > 1 and b[-1][0] * b[-2][1] < b[-2][0] * b[-1][1]: s, n = b.pop(); b[-1][0] += s; b[-1][1] += n
    return [s / n for s, n in b for _ in range(n)]
@mcq_t("fix")
def m_pav(rng):
    while True:
        y = [rng.randint(0, 1) for _ in range(6)]; r = pav(y)
        if len(set(r)) >= 3 and r != sorted(y) and r != y: break
    F = lambda v: ", ".join(f"{x:.3g}" for x in v); W = [F(sorted(y)), F(y), F([sum(y) / 6] * 6), F([round(sum(y[max(0, i - 1):i + 1]) / len(y[max(0, i - 1):i + 1]), 3) for i in range(6)])]
    return finish(rng, "m_pav", f"The outcomes, sorted by score, are {', '.join(map(str, y))}. What does isotonic regression give?", "", F(r), rng.sample([w for w in W if w != F(r)], 3), "Merge neighbours into a block with their average until no step goes down.")
@mcq_t("fix")
def m_platt(rng):
    p = rng.choice([.05, .1, .2, .8, .9, .95]); a = rng.choice([-1, -.5, 0, 0, .5]); b = rng.choice([.4, .5, .6, 1.5]); r = sig(a + b * lo(p)); F = lambda v: f"{v:.2f}"
    return finish(rng, "m_platt", f"Platt scaling on the log odds found a = {a} and b = {b}. A model says {p}. What is the corrected chance?", "import math\ndef log_odds(p): return math.log(p / (1 - p))\ndef sigmoid(z): return 1 / (1 + math.exp(-z))", F(r), near(rng, r, [p, sig(a + b * p), min(.99, max(.01, a + b * p)), sig(b + a * lo(p)), sig(lo(p) + a), 1 - r], F), f"The log odds of {p} are {lo(p):.2f}. sigmoid({a} + {b} × {lo(p):.2f}) = {r:.2f}.")
@mcq_t("fix")
def m_leak(rng):
    m = rng.choice(["RandomForestClassifier", "DecisionTreeClassifier", "HistGradientBoostingClassifier", "GaussianNB"]); me = rng.choice(["sigmoid", "isotonic"]); k = rng.randint(0, 2)
    code = [f"model = {m}().fit(X_train, y_train)\ncal = CalibratedClassifierCV(FrozenEstimator(model), method='{me}').fit(X_train, y_train)\nprint(brier_score_loss(y_test, cal.predict_proba(X_test)[:, 1]))",
            f"model = {m}().fit(X_train, y_train)\ncal = CalibratedClassifierCV(FrozenEstimator(model), method='{me}').fit(X_test, y_test)\nprint(brier_score_loss(y_test, cal.predict_proba(X_test)[:, 1]))",
            f"cal = CalibratedClassifierCV({m}(), method='{me}', cv=5).fit(X_train, y_train)\nprint(brier_score_loss(y_test, cal.predict_proba(X_test)[:, 1]))"][k]
    o = ["The correction is learned on rows that trained the model", "The correction is scored on the rows it was learned from", "Nothing: each fold corrects a model that has not seen it", "The Brier score needs classes"]
    return finish(rng, "m_leak", "What is wrong with this program?", code, o[k], [v for i, v in enumerate(o) if i != k], "Training, correction and test need different rows. With cv=5 the class makes the first two parts itself.")
@mcq_t("fix")
def m_method(rng):
    big = rng.random() < .5; n = rng.choice([3000, 5000, 8000, 20000]) if big else rng.choice([120, 150, 200, 250]); w = rng.choice(EVENTS)[0]
    s = "the curve rises, is flat in the middle and rises again" if big else rng.choice(["the model is too extreme at both ends", "the curve looks like a smooth S"])
    a = "Isotonic regression on these rows" if big else "Platt scaling on these rows"
    return finish(rng, "m_method", f"You have {n:,} {w} that the model has not seen, about half of them with the outcome. In the calibration curve, {s}. Which repair is the best first choice?", "", a, others(rng, ["Isotonic regression on these rows", "Platt scaling on these rows", "Isotonic regression on the training rows", "A higher threshold for the decision"], a), "A sigmoid has only two parameters: safe with few rows, but it cannot follow every shape. The staircase needs many rows.")
@mcq_t("fix")
def m_after(rng):
    auc = rng.choice([.68, .71, .74, .77, .8, .83]); k = rng.randint(0, 2); q = [f"A model has an AUC of {auc}. You apply Platt scaling with b = {rng.choice([.4, .5, .7, 1.4])} to its log odds. What is the AUC on the same cases now?", f"Isotonic calibration is applied to a model with an AUC of {auc}. What can happen to the ranking?", f"Platt scaling finds b = {rng.choice([-.3, -.5, -.8])} for a model that is meant to give high scores to risky cases. What does this mean?"][k]
    o = [f"Exactly {auc}, because the order is unchanged", "Some cases get equal values, so the AUC can change a little", "The scores run in the wrong direction on these rows", f"Clearly above {auc}"]
    return finish(rng, "m_after", q, "", o[k], [v for i, v in enumerate(o) if i != k], "Platt scaling with a positive b keeps the order. A staircase makes ties. A negative b turns the order around.")
@mcq_t("fix")
def m_zero(rng):
    n = rng.randint(4, 30); w, e = rng.choice(EVENTS); v = rng.choice([0, 1])
    return finish(rng, "m_zero", f"The {'first' if v == 0 else 'last'} block of an isotonic calibration holds {n} {w}. {'None' if v == 0 else 'All'} of them {e}, so it says {v * 100}%. How do you report this to a user?", "", f"“{'Below' if v == 0 else 'Above'} the other groups, but based on only {n} cases”", [rng.choice([f"“{'Impossible' if v == 0 else 'Certain'}, as proved by the calibration”"] + [f"“{'Impossible' if v == 0 else 'Certain'}: the calibration has proved this for all {w} of this kind”"] * 3), "“No value: the method has failed here”", "“50%, because the block is small”"], f"{n} cases without a counter-example do not prove certainty. The next case can go the other way.")

# ---------------- multiple choice: interval ----------------
def pos(n, c): return math.ceil(round((n + 1) * c, 9))
@mcq_t("interval")
def m_pos(rng):
    n, c = rng.choice([19, 39, 49, 79, 99, 150, 199, 250, 499]), rng.choice([.8, .9, .95]); k = pos(n, c); F = lambda v: f"{v:.0f}"
    if n == 19 and c == .95: n, k = 39, 38
    return finish(rng, "m_pos", f"You have {n} calibration misses and want {an(c)} interval with split conformal prediction. At which position of the sorted misses is the margin?", "", F(k), near(rng, k, [k - 1, k + 1, math.floor(n * c) - 1, pos(n, 1 - c), n], F), f"({n} + 1) × {c} = {(n + 1) * c:g}, rounded up.")
@mcq_t("interval")
def m_cover(rng):
    n, c = rng.choice([500, 1000, 2000]), rng.choice([.8, .9]); d = rng.choice([-.15, -.09, 0, .08]); d = min(d, .97 - c) if d > 0 else d; k = round(n * (c + d)); a = "The intervals are too narrow" if d < 0 else "The intervals are wider than promised" if d > 0 else "The intervals keep their promise"
    return finish(rng, "m_cover", f"{c:.0%} intervals were made for {n} new {rng.choice(['repairs', 'deliveries', 'hospital stays', 'harvests'])}. {k} real values lie inside. What do you conclude?", "", a, others(rng, ["The intervals are too narrow", "The intervals are wider than promised", "The intervals keep their promise", "Coverage says nothing about new cases"], a), f"The coverage is {k} ÷ {n} = {k / n:.0%}, and the promise was {c:.0%}.")
@mcq_t("interval")
def m_pin(rng):
    q = rng.choice([.1, .2, .8, .9]); y = rng.randint(10, 60); d = rng.choice([-10, -6, -4, 4, 6, 10]); f = y - d; r = q * d if d > 0 else (1 - q) * -d; F = lambda v: f"{v:.1f}"
    return finish(rng, "m_pin", f"A model for the {q} quantile predicts {f}. The real value is {y}. What is the quantile loss of this case?", "", F(r), near(rng, r, [(1 - q) * abs(d), q * abs(d), abs(d), abs(d) / 2, d * d / 10], F), f"The real value is {'above' if d > 0 else 'below'} the prediction, so the weight is {q if d > 0 else round(1 - q, 1)}, and the distance is {abs(d)}.")
@mcq_t("interval")
def m_margin(rng):
    m = sorted(rng.sample(range(2, 60), 9)); m = [v / 10 for v in m]; c = rng.choice([.5, .6, .7, .8, .9]); k = pos(9, c); p = rng.randint(8, 20); sh = m[:]; rng.shuffle(sh); F = lambda v: f"{p - v:.1f} to {p + v:.1f}"; r = m[k - 1]
    w = [m[i] for i in (k - 2, k, k - 3, 8, 0) if 0 <= i < 9 and m[i] != r] + [sum(m) / 9]
    return finish(rng, "m_margin", f"These are the absolute misses of nine calibration cases, in days. A model predicts {p} days for a new case. What is the {c:.0%} conformal range?", f"misses = {sh}", F(r), [F(v) for v in w][:3], f"Position (9 + 1) × {c} = {k}. The miss number {k} from the smallest is {r}.")
@mcq_t("interval")
def m_groups(rng):
    a, b = rng.choice([("islands", "mainland"), ("night shift", "day shift"), ("old machines", "new machines"), ("rare breeds", "common breeds")]); ca, cb, n = rng.randint(61, 74), rng.randint(93, 97), rng.choice([80, 100, 120]); N = n * rng.choice([5, 6, 8]); tot = (n * ca + N * cb) / (n + N)
    return finish(rng, "m_groups", f"A report says: “Our 90% ranges are honest for everybody.” What is wrong?", f"group            cases   coverage\n{a:14}   {n:5}   {ca}%\n{b:14}   {N:5}   {cb}%\ntotal            {n + N:5}   {tot:.0f}%", f"The ranges for “{a}” are too narrow", [f"The ranges for “{b}” are too narrow", "The total should be a plain mean", "Nothing: the total is above 85%"], "The promise of one common margin is an average. A small group with larger errors gets less.")
@mcq_t("interval")
def m_edges(rng):
    c = rng.choice([.5, .6, .7, .8, .9, .95, .98]); a = (1 - c) / 2; F = lambda x, y: f"{x:g} and {y:g}"; w = rng.choice(["repair times", "energy use", "house prices", "waiting times"]); R = lambda v: round(v, 4)
    return finish(rng, "m_edges", f"You want {c:.0%} ranges for {w}, with the same share of cases above and below. Which two quantiles do you train?", "", F(R(a), R(1 - a)), [F(R(1 - c), R(c)) if c != .5 else F(.4, .6), F(R(a / 2), R(1 - a / 2)), F(0, R(c))], f"{1 - c:.0%} may lie outside, half of it on each side: {R(a):g}.")
@mcq_t("interval")
def m_wrong(rng):
    c = rng.choice([.8, .9, .95]); m = rng.choice(["RandomForestRegressor", "HistGradientBoostingRegressor", "DecisionTreeRegressor"]); k = rng.randint(0, 2); A = ["X_train", "X_cal", "X_cal"][k]; B = ["y_train", "y_cal", "y_cal"][k]
    mis = [f"abs({B} - model.predict({A}))", f"{B} - model.predict({A})", f"abs({B} - model.predict({A}))"][k]; q = f"k = math.ceil((len(misses) + 1) * {c if k != 2 else round(1 - c, 2)})"
    o = ["The misses come from rows that trained the model", "Misses need absolute values, or large negative ones are lost", "The position belongs to the wrong share of the cases", "The margin must be the mean miss"]
    return finish(rng, "m_wrong", f"This program should give {c:.0%} ranges. What is wrong?", f"model = {m}().fit(X_train, y_train)\nmisses = np.sort({mis})\n{q}\nmargin = misses[k - 1]", o[k], [v for i, v in enumerate(o) if i != k], f"Absolute misses, on calibration rows, at position (n + 1) × {c}.")

# ---------------- multiple choice: use ----------------
@mcq_t("use")
def m_need(rng):
    n = rng.choice([20, 50, 80, 150]); u, a = rng.choice([(f"A team visits the {n} cases with the highest scores each week", 0), (f"A prize goes to the {n} best applications by score", 0), (f"A planner adds up the chances of {n * 10} cases to order beds", 1), (f"An insurer multiplies the chance by a loss of {n * 100} euros", 1), (f"A letter tells {n * 10} people their personal chance", 1), (f"An alarm starts when the chance is above a threshold calculated from costs, for {n} machines", 1)])
    o = ["Only a good order of the cases", "Chances whose size is right"]
    return finish(rng, "m_need", f"{u}. What must the model deliver?", "", o[a], [o[1 - a], "A training accuracy close to 100%", "A chance above 0.5 for each case with the outcome"], "A list of the top cases needs only the order. Sums, costs and messages use the size of the numbers.")
@mcq_t("use")
def m_cost(rng):
    a = rng.choice([10, 20, 30, 50, 60]); m = a * rng.choice([4, 5, 8, 10, 20]); said = rng.choice([.3, .4, .5]); real = rng.choice([.02, .04, .3, .35]); t = a / m; act = real > t
    o = ["Act: the real chance is above the threshold", "Do not act: the real chance is below the threshold", "Act: the model's number is above 0.5", "Do not act: the correction makes the model less sure"]
    if abs(real - t) < 1e-9: real = .35; act = True
    return finish(rng, "m_cost", f"A check costs {a} euros and always avoids a loss of {m} euros if there is a fault. The model says {said}, but calibration on many new cases shows that this means {real}. What is right?", "", o[0 if act else 1], [v for i, v in enumerate(o) if i != (0 if act else 1)], f"The threshold is {a} ÷ {m} = {t:g}. Compare it with the corrected chance, {real}.")
@mcq_t("use")
def m_month(rng):
    e = rng.choice([120, 200, 300, 400]); luck = round(2 * math.sqrt(e * .8)); d = rng.choice([-1, 0, 0, 1]); r = e + (rng.randint(-luck // 2, luck // 2) if d == 0 else d * round(luck * rng.uniform(2, 3))); w = rng.choice(["late parcels", "failed pumps", "returns", "missed visits"])
    o = ["No clear change: this can be luck", "The model now promises too little", "The model now promises too much", "The ranking of the cases has become worse"]; a = o[0 if d == 0 else 1 if d > 0 else 2]
    return finish(rng, "m_month", f"This month the model expected {e} ± {luck} {w} (about 95% of lucky results). In reality there were {r}. What do you conclude?", "", a, [v for v in o if v != a], "Compare the real number with the range. The total says nothing about the order of the cases.")
@mcq_t("use")
def m_shift(rng):
    e, r = rng.choice([(500, 250), (300, 450), (200, 420), (600, 400), (150, 300), (900, 600), (240, 120)]); auc = rng.choice([.74, .78, .81]); up = r > e
    o = ["Add a positive constant to the log odds", "Add a negative constant to the log odds", "Train a new model with more columns", "Change only the threshold"]
    return finish(rng, "m_shift", f"Since a rule changed, a model expects {e} cases a month, but {r} happen. The AUC is still {auc} and the slope is 1. The chances are shown to customers. What is the smallest correct repair?", "", o[0 if up else 1], [v for i, v in enumerate(o) if i != (0 if up else 1)], f"The order and the slope are fine, only the level is wrong. The chances must {'rise' if up else 'fall'}.")
@mcq_t("use")
def m_cancel(rng):
    a, b = rng.choice([("town", "country"), ("women", "men"), ("branch A", "branch B"), ("summer", "winter")]); r1, r2 = rng.choice([200, 300, 400]), rng.choice([200, 300, 400]); d = rng.choice([60, 80, 100, 120]); e1, e2 = r1 + d, r2 - d
    return finish(rng, "m_cancel", "The model's report says “expected ÷ real = 1.00”. What do you add?", f"group       expected   real\n{a:9}   {e1:8}   {r1:4}\n{b:9}   {e2:8}   {r2:4}", f"Too much is promised for {a}, too little for {b}", [f"Too little is promised for {a}, too much for {b}", "Nothing, the total is right", "The groups are in the wrong order"], f"The ratios are {e1 / r1:.2f} and {e2 / r2:.2f}. The errors cancel only in the sum.")
@mcq_t("use")
def m_say(rng):
    p = rng.choice([.12, .18, .24, .31, .37]); av = rng.choice([.08, .15, .2]); w, t = rng.choice([("patients like you", "came back within 30 days"), ("homes like yours", "had water damage within ten years"), ("machines of this kind", "stopped within a month"), ("trips like this one", "arrived more than 15 minutes late")]); n = round(p * 100)
    return finish(rng, "m_say", rng.choice(["Which message tells a chance in the clearest and most honest way?", "Which sentence belongs in the letter to the customer?", "How do you tell this chance to someone without a course in statistics?"]), "", f"“Of 100 {w}, about {n} {t}. The average is {round(av * 100)}.”", [f"“Your risk score of {p + .00371:.5f} was calculated with a calibrated machine learning model.”", f"“{'This will not happen to you' if p < .3 else 'This will happen to you'}, because the chance is {n}%.”", f"“You belong to the {rng.choice(['red', 'yellow', 'orange'])} group.”"], "A good message names a group, a time or event, a frequency and a comparison. It does not pretend to be certain or too exact.")

# ---------------- coding ----------------
def draw(rng, n, slope=1.0, shift=0.0, nd=2, m=-.6):
    """chances said by a model, and outcomes from the true chances; both classes are present"""
    z = [rng.gauss(m, 1.2) for _ in range(n)]; p = [min(.99, max(.01, round(sig(slope * v + shift), nd))) for v in z]; y = [int(rng.random() < sig(v)) for v in z]
    y[0], y[1] = 1, 0; return p, y
WHAT = ["patient came back", "loan was paid late", "parcel was damaged", "customer left", "pump failed"]
def data(rng, n, **k):
    p, y = draw(rng, n, **k); return NP + f"p = np.array({p})   # what the model says\ny = np.array({y})   # 1 = {rng.choice(WHAT)}", p, y
def ask(key, title, prompt, setup, starter, exprs, hint, sol):
    return task(key, title, prompt, setup, starter, [[e, ev(setup + "\n" + sol, e), m] for e, m in exprs], hint, sol)

@code_t("meaning")
def k_width(rng):
    s, p, y = data(rng, rng.randint(24, 34)); b = rng.choice([3, 4, 5])
    sol = f"bins = np.minimum((p * {b}).astype(int), {b - 1})\ntable = {{}}\nfor k in range({b}):\n    m = bins == k\n    if m.any():\n        table[k] = [round(p[m].mean(), 3), round(y[m].mean(), 3), int(m.sum())]"
    return ask("k_width", "A calibration table", f"Divide the range from 0 to 1 into {b} bins of equal width. The bin number is the whole part of p × {b}. Set `table` to a dictionary from bin number to a list: mean prediction and real share, both rounded to 3, and the number of cases. Leave out empty bins.", s, "table = ", [("{int(k): [float(v) for v in r] for k, r in table.items()}", "table is wrong.")], f"(p * {b}).astype(int) gives the bin numbers", sol)
@code_t("meaning")
def k_equal(rng):
    k = rng.choice([3, 4]); n = k * rng.randint(5, 7); p = sorted(rng.sample(range(2, 98), n)); y = [int(rng.random() < v / 100) for v in p]; o = list(range(n)); rng.shuffle(o); s = NP + f"p = np.array({[p[i] / 100 for i in o]})\ny = np.array({[y[i] for i in o]})   # 1 = {rng.choice(WHAT)}"
    sol = f"order = np.argsort(p)\ngaps = [round(p[g].mean() - y[g].mean(), 3) for g in np.array_split(order, {k})]"
    return ask("k_equal", "Groups of equal size", f"Sort the cases by prediction and divide them into {k} groups of equal size. Set `gaps` to a list with the mean prediction minus the real share of each group, lowest group first, rounded to 3.", s, "gaps = ", [("[float(v) for v in gaps]", "gaps is wrong.")], f"np.array_split(np.argsort(p), {k})", sol)
@code_t("meaning")
def k_luck(rng):
    B = [(rng.choice([40, 90, 150, 400, 900]), round(rng.uniform(.1, .8), 2)) for _ in range(5)]; T = [[n, s, min(n, max(0, round(n * (s + rng.choice([-.13, -.02, 0, .03, .1]))))) ] for n, s in B]; s = NP + f"bins = {T}   # cases, mean prediction, cases with the outcome"
    sol = "outside = []\nfor i, (n, said, k) in enumerate(bins):\n    luck = 2 * np.sqrt(said * (1 - said) / n)\n    if abs(k / n - said) > luck:\n        outside.append(i)"
    return ask("k_luck", "Luck or a real gap?", "Each bin is given as [cases, mean prediction, cases with the outcome]. Set `outside` to the list of bin numbers (from 0) whose real share is further from the mean prediction than 2 × √(p × (1 − p) ÷ n).", s, "outside = ", [("[int(v) for v in outside]", "outside is wrong.")], "luck = 2 * np.sqrt(said * (1 - said) / n)", sol)
@code_t("meaning")
def k_repair(rng):
    s, p, y = data(rng, rng.randint(20, 28)); b = rng.choice([4, 5]); p[2] = 1.0; s = NP + f"p = np.array({p})\ny = np.array({y})"
    sol = f"def curve(p, y):\n    bins = np.minimum((p * {b}).astype(int), {b - 1})\n    return [round(y[bins == k].mean(), 3) for k in range({b}) if (bins == k).any()]"
    return ask("k_repair", "Repair the calibration curve", f"This function should return the real share in each of {b} bins of equal width, without empty bins. It has two faults: a prediction of exactly 1.0 is lost, and it returns the mean prediction instead of the real share. Repair it.", s, f"def curve(p, y):\n    bins = (p * {b}).astype(int)\n    return [round(p[bins == k].mean(), 3) for k in range({b}) if (bins == k).any()]", [("[float(v) for v in curve(p, y)]", "curve is still wrong."), ("[float(v) for v in curve(np.array([0.05, 1.0]), np.array([1, 0]))]", "a prediction of 1.0 belongs to the last bin.")], f"np.minimum(bins, {b - 1}) puts 1.0 into the last bin", sol)
@code_t("score")
def k_brier(rng):
    s, p, y = data(rng, rng.randint(10, 18)); sol = "brier = round(((p - y) ** 2).mean(), 4)\nq = y.mean()\nskill = round(1 - ((p - y) ** 2).mean() / (q * (1 - q)), 3)"
    return ask("k_brier", "Brier score and skill", "Set `brier` to the Brier score, rounded to 4. Set `skill` to 1 minus the unrounded Brier score divided by q × (1 − q), where q is the share of 1 in `y`, rounded to 3.", s, "brier = \nskill = ", [("float(brier)", "brier is wrong."), ("float(skill)", "skill is wrong.")], "((p - y) ** 2).mean()", sol)
@code_t("score")
def k_parts(rng):
    G = [[rng.randint(20, 90), v] for v in sorted(rng.sample([.1, .2, .3, .5, .6, .8, .9], 3))]; G = [[n, v, min(n - 1, max(1, round(n * (v + rng.choice([-.1, 0, .05, .1])))))] for n, v in G]; s = NP + f"groups = np.array({G}, dtype=float)   # cases, prediction, cases with the outcome"
    sol = "n, p, k = groups.T\nr = k / n\nq = k.sum() / n.sum()\nw = n / n.sum()\nreliability = round((w * (p - r) ** 2).sum(), 4)\nresolution = round((w * (r - q) ** 2).sum(), 4)"
    return ask("k_parts", "Two parts of the Brier score", "All cases in a group have the same prediction. Set `reliability` to the average of (prediction − real share)² and `resolution` to the average of (real share − total share)², both weighted by the number of cases and rounded to 4.", s, "reliability = \nresolution = ", [("float(reliability)", "reliability is wrong."), ("float(resolution)", "resolution is wrong.")], "n, p, k = groups.T; then r = k / n and q = k.sum() / n.sum()", sol)
@code_t("score")
def k_ece(rng):
    s, p, y = data(rng, rng.randint(24, 36), slope=1.8); b = rng.choice([4, 5, 10])
    sol = f"bins = np.minimum((p * {b}).astype(int), {b - 1})\necestimate = 0\nfor k in range({b}):\n    m = bins == k\n    if m.any():\n        ecestimate += m.mean() * abs(p[m].mean() - y[m].mean())\nece = round(ecestimate, 4)".replace("ecestimate", "total")
    return ask("k_ece", "Expected calibration error", f"Use {b} bins of equal width on the range from 0 to 1. Set `ece` to the sum over the bins of (share of cases in the bin) × (size of the gap between mean prediction and real share), rounded to 4.", s, "ece = ", [("float(ece)", "ece is wrong.")], "m.mean() is the share of cases in the bin", sol)
@code_t("score")
def k_log(rng):
    n = rng.randint(8, 14); p, y = draw(rng, n); p[0], p[1] = 0.0, 1.0; e = rng.choice(["1e-6", "1e-4", "0.001"]); s = NP + f"p = np.array({p})\ny = np.array({y})"
    sol = f"def loss(p, y):\n    p = np.clip(p, {e}, 1 - {e})\n    return round(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(), 4)"
    return ask("k_log", "Repair the log loss", f"This function gives an infinite or missing value, because two predictions are exactly 0 and 1. Repair it: first limit each prediction to the range from {e} to 1 − {e}. Then return the log loss, rounded to 4.", s, "def loss(p, y):\n    return round(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(), 4)", [("float(loss(p, y))", "loss is wrong."), ("float(loss(np.array([0.5, 0.0]), np.array([1, 0])))", "loss is wrong for a certain and correct prediction.")], f"np.clip(p, {e}, 1 - {e})", sol)
SK = NP + "from sklearn.linear_model import LogisticRegression\nfrom sklearn.isotonic import IsotonicRegression\n"
@code_t("fix")
def k_apply(rng):
    a, b = rng.choice([-1, -.4, .3, .8]), rng.choice([.4, .6, .8, 1.5]); p = [rng.randint(3, 97) / 100 for _ in range(rng.randint(5, 8))]; s = NP + f"p = np.array({p})\na, b = {a}, {b}"
    sol = "z = a + b * np.log(p / (1 - p))\nnew = (1 / (1 + np.exp(-z))).round(3)"
    return ask("k_apply", "Apply Platt scaling", "Turn each chance into log odds, log(p ÷ (1 − p)). Calculate a + b × log odds, and turn the result back into a chance with the sigmoid. Set `new` to the corrected chances, rounded to 3.", s, "new = ", [("[float(v) for v in new]", "new is wrong.")], "np.log(p / (1 - p)) and 1 / (1 + np.exp(-z))", sol)
@code_t("fix")
def k_pav(rng):
    y = [int(rng.random() < i / 12 + .1) for i in range(rng.randint(8, 12))]; s = f"y = {y}   # outcomes, sorted by score"; T = [[1, 0], [0, 1, 1, 0, 1], [0, 0, 1]]
    sol = "def stairs(y):\n    blocks = []\n    for v in y:\n        blocks.append([v, 1])\n        while len(blocks) > 1 and blocks[-1][0] / blocks[-1][1] < blocks[-2][0] / blocks[-2][1]:\n            total, n = blocks.pop()\n            blocks[-1][0] += total\n            blocks[-1][1] += n\n    return [round(t / n, 3) for t, n in blocks for _ in range(n)]"
    return ask("k_pav", "Isotonic regression by hand", "Write `stairs(y)` for outcomes that are sorted by score. Start a block for each case, and merge a block with the one before it whenever its mean is lower. Return one value per case: the mean of its block, rounded to 3.", s, "def stairs(y):\n    pass", [("[float(v) for v in stairs(y)]", "stairs is wrong."), (f"[[float(v) for v in stairs(t)] for t in {T}]", "stairs is wrong for a short list.")], "Keep [sum, number] for each block. After each new case, merge while the last mean is below the one before.", sol)
@code_t("fix")
def k_split(rng):
    sd = rng.randint(1, 9999); n = rng.choice([200, 300]); s = SK + f"rng = np.random.default_rng({sd})\nz = rng.normal(-0.5, 1, {2 * n})\ny = (rng.random({2 * n}) < 1 / (1 + np.exp(-z))).astype(int)\nscore = 2.5 * z + 1                    # log odds of a model that is too extreme\nS_cal, y_cal = score[:{n}].reshape(-1, 1), y[:{n}]\nS_test, y_test = score[{n}:].reshape(-1, 1), y[{n}:]"
    sol = "m = LogisticRegression(penalty=None).fit(S_cal, y_cal)\nnew = m.predict_proba(S_test)[:, 1]\nold = 1 / (1 + np.exp(-S_test[:, 0]))\nbefore = round(((old - y_test) ** 2).mean(), 3)\nafter = round(((new - y_test) ** 2).mean(), 3)"
    return ask("k_split", "Repair a dishonest test", "This program learns the correction on the test rows and measures it on the same rows. Repair it: fit the correction on the calibration rows. Then set `before` and `after` to the Brier scores of the old and the corrected chances on the test rows, rounded to 3.", s, "m = LogisticRegression(penalty=None).fit(S_test, y_test)\nnew = m.predict_proba(S_test)[:, 1]\nold = 1 / (1 + np.exp(-S_test[:, 0]))\nbefore = \nafter = ", [("float(m.coef_[0, 0].round(3))", "the correction must be learned on the calibration rows."), ("float(before)", "before is wrong."), ("float(after)", "after is wrong.")], "fit(S_cal, y_cal), then predict_proba(S_test)", sol)
@code_t("fix")
def k_iso(rng):
    p, y = draw(rng, rng.randint(24, 32), slope=1.8); new = sorted(rng.randint(1, 99) / 100 for _ in range(5)); s = SK + f"p_cal = np.array({p})\ny_cal = np.array({y})\np_new = np.array({new})"
    sol = "m = IsotonicRegression(out_of_bounds='clip').fit(p_cal, y_cal)\nnew = m.predict(p_new).round(3)\nlevels = len(np.unique(m.predict(p_cal).round(6)))"
    return ask("k_iso", "Isotonic regression with scikit-learn", "Fit `IsotonicRegression(out_of_bounds='clip')` on the calibration rows. Set `new` to the corrected chances for `p_new`, rounded to 3. Set `levels` to the number of different corrected values for `p_cal`, after rounding them to 6.", s, "new = \nlevels = ", [("[float(v) for v in new]", "new is wrong."), ("int(levels)", "levels is wrong.")], "m.fit(p_cal, y_cal), m.predict(p_new), np.unique", sol)
@code_t("interval")
def k_margin(rng):
    n = rng.randint(12, 25); real = [rng.randint(20, 90) for _ in range(n)]; pred = [v + rng.randint(-14, 14) for v in real]; c = rng.choice([.7, .8, .9]); q = rng.randint(30, 80); s = "import math\n" + NP + f"real = np.array({real})   # minutes, calibration rows\npred = np.array({pred})\nnew = {q}   # prediction for a new case"
    sol = f"misses = np.sort(abs(real - pred))\nk = math.ceil(round((len(misses) + 1) * {c}, 9))\nmargin = misses[k - 1]\nlow, high = new - margin, new + margin"
    return ask("k_margin", "A conformal range", f"Make {an(c)} range for the new case. The margin is the absolute miss at position (n + 1) × {c}, rounded up, counted from the smallest. Set `margin`, `low` and `high`.", s, "margin = \nlow = \nhigh = ", [("float(margin)", "margin is wrong."), ("[float(low), float(high)]", "low or high is wrong.")], "np.sort(abs(real - pred)) and math.ceil", sol)
@code_t("interval")
def k_cover(rng):
    g = rng.choice([["lift", "stairs"], ["day", "night"], ["town", "island"]]); n = rng.randint(14, 20); rows = [(g[i % 2], rng.randint(20, 60)) for i in range(n)]; low = [v - rng.randint(4, 9) for _, v in rows]; high = [v + rng.randint(4, 9) for _, v in rows]; real = [v + rng.randint(-6 - 6 * (a == g[1]), 6 + 6 * (a == g[1])) for a, v in rows]
    s = f"import pandas as pd\ndf = pd.DataFrame({{'group': {[a for a, _ in rows]},\n    'low': {low},\n    'high': {high},\n    'real': {real}}})"
    sol = "inside = (df['real'] >= df['low']) & (df['real'] <= df['high'])\ntotal = round(inside.mean(), 3)\nby_group = inside.groupby(df['group']).mean().round(3).to_dict()"
    return ask("k_cover", "Coverage in total and for each group", "A value equal to an edge counts as inside. Set `total` to the share of real values inside their range, and `by_group` to a dictionary from group to its share, all rounded to 3.", s, "total = \nby_group = ", [("float(total)", "total is wrong."), ("{k: float(v) for k, v in by_group.items()}", "by_group is wrong.")], "inside.groupby(df['group']).mean()", sol)
@code_t("interval")
def k_pinball(rng):
    q = rng.choice([.1, .2, .7, .8, .9]); y = [rng.randint(5, 60) for _ in range(rng.choice([11, 13, 17]))]; c = sorted(rng.sample(range(5, 61), 5)); s = NP + f"y = np.array({y})   # demand on past days\nchoices = {c}"
    sol = f"def loss(f):\n    return round(np.where(y > f, {q} * (y - f), {round(1 - q, 1)} * (f - y)).mean(), 4)\nbest = min(choices, key=loss)"
    return ask("k_pinball", "The best number for a quantile", f"Write `loss(f)`: the mean quantile loss of the forecast f for q = {q}, rounded to 4. A real value above f costs {q} for each unit, a value below f costs {round(1 - q, 1)}. Set `best` to the choice with the smallest loss (for ties, the first one).", s, "def loss(f):\n    pass\nbest = ", [("[float(loss(f)) for f in choices]", "loss is wrong."), ("int(best)", "best is wrong.")], "np.where(y > f, q * (y - f), (1 - q) * (f - y)).mean()", sol)
@code_t("interval")
def k_cqr(rng):
    n = rng.randint(12, 19); y = [rng.randint(20, 60) for _ in range(n)]; lo_ = [v - rng.randint(-5, 9) for v in y]; hi = [max(a + 2, v + rng.randint(-5, 9)) for a, v in zip(lo_, y)]; c = rng.choice([.8, .9]); s = "import math\n" + NP + f"y = np.array({y})      # calibration rows\nlow = np.array({lo_})    # learned lower edges\nhigh = np.array({hi})"
    sol = f"miss = np.sort(np.maximum(low - y, y - high))\nk = math.ceil(round((len(y) + 1) * {c}, 9))\nm = miss[k - 1]\nbefore = round(((y >= low) & (y <= high)).mean(), 3)"
    return ask("k_cqr", "Correct the learned edges", f"The miss of a case is the larger of low − y and y − high (negative inside the range). Set `m` to the miss at position (n + 1) × {c}, rounded up, counted from the smallest: this is how far both edges must move. Set `before` to the share of cases inside the learned edges, edges included, rounded to 3.", s, "m = \nbefore = ", [("float(m)", "m is wrong."), ("float(before)", "before is wrong.")], "np.maximum(low - y, y - high)", sol)
@code_t("interval")
def k_posfix(rng):
    c = rng.choice([.8, .9, .95]); m = [rng.randint(1, 99) for _ in range(rng.randint(24, 40))]; s = "import math\n" + NP + f"misses = {m}"; T = [[3, 1, 2], list(range(1, 20))]
    sol = f"def margin(misses):\n    k = math.ceil(round((len(misses) + 1) * {c}, 9))\n    if k > len(misses):\n        return math.inf\n    return sorted(misses)[k - 1]"
    return ask("k_posfix", "Repair the margin", f"This function should return the {c:.0%} conformal margin. It has three faults: it does not sort, it uses n instead of n + 1 for the position, and it does not return `math.inf` when the position is larger than n. Round (n + 1) × {c} to 9 decimals before you round it up.", s, f"def margin(misses):\n    k = math.ceil(len(misses) * {c})\n    return misses[k - 1]", [("float(margin(misses))", "margin is wrong for the given misses."), (f"[str(float(margin(t))) for t in {T}]", "margin is wrong for a short list: check the position and math.inf.")], "k = math.ceil(round((len(misses) + 1) * c, 9))", sol)
@code_t("use")
def k_cost(rng):
    s, p, y = data(rng, rng.randint(24, 34), shift=1.0); a = rng.choice([10, 20, 50]); m = a * rng.choice([4, 5, 8]); s += f"\nnew = (p * 0.6).round(3)   # corrected chances"
    sol = f"limit = {a} / {m}\ndef cost(q):\n    act = q > limit\n    return int({a} * act.sum() + {m} * y[~act].sum())\ncosts = [cost(p), cost(new)]"
    return ask("k_cost", "What does the correction save?", f"A check costs {a} euros. A case with the outcome (y = 1) that is not checked costs {m} euros. Check a case if its chance is above {a} ÷ {m}. Set `costs` to a list with the total cost when you use `p` and when you use `new`.", s, "costs = ", [("[int(v) for v in costs]", "costs is wrong.")], f"act = q > {a} / {m}; cost = {a} * act.sum() + {m} * y[~act].sum()", sol)
@code_t("use")
def k_months(rng):
    n = rng.randint(5, 7); T = [[rng.randint(80, 400), 0] for _ in range(n)]; T = [[e, max(5, round(e / rng.choice([.95, 1.0, 1.05, 1.35, .7])))] for e, _ in T]; lim = rng.choice([.1, .15, .2]); s = f"months = {T}   # expected number, real number"
    sol = f"ratios = [round(e / r, 2) for e, r in months]\nalarm = next((i for i, (e, r) in enumerate(months) if abs(e / r - 1) > {lim}), None)"
    return ask("k_months", "Watch the ratio", f"Set `ratios` to the list of expected ÷ real, rounded to 2. Set `alarm` to the number (from 0) of the first month whose unrounded ratio differs from 1 by more than {lim}, or to `None` if there is no such month.", s, "ratios = \nalarm = ", [("[float(v) for v in ratios]", "ratios is wrong."), ("alarm", "alarm is wrong.")], "abs(e / r - 1)", sol)
@code_t("use")
def k_shift(rng):
    p = [rng.randint(5, 60) / 100 for _ in range(rng.randint(10, 16))]; r = max(1, min(len(p) - 1, round(sum(p) * rng.choice([.6, 1.5, 1.8])))); s = NP + f"p = np.array({p})\nreal = {r}   # number of events that happened"
    sol = "z = np.log(p / (1 - p))\ndef total(d):\n    return (1 / (1 + np.exp(-(z + d)))).sum()\nlo, hi = -5.0, 5.0\nfor _ in range(50):\n    mid = (lo + hi) / 2\n    if total(mid) < real:\n        lo = mid\n    else:\n        hi = mid\nd = round(mid, 2)"
    return ask("k_shift", "Repair the level", "Find the constant d between −5 and 5 for which the chances sigmoid(log odds of p + d) add up to `real`. Halve the interval 50 times: if the total is too small, d must be larger. Set `d`, rounded to 2.", s, "d = ", [("float(d) + 0.0", "d is wrong.")], "z = np.log(p / (1 - p)); compare (1 / (1 + np.exp(-(z + mid)))).sum() with real", sol)
@code_t("use")
def k_group(rng):
    g = rng.choice([["North", "South", "West"], ["day", "night"], ["new", "old"]]); n = rng.randint(18, 26); p, y = draw(rng, n, m=0); G = [g[i % len(g)] for i in range(n)]
    for i, w in enumerate(g): y[i] = 1
    s = f"import pandas as pd\ndf = pd.DataFrame({{'group': {G},\n    'p': {p},\n    'y': {y}}})"
    sol = "s = df.groupby('group')[['p', 'y']].sum()\nr = s['p'] / s['y']\nratio = r.round(3).to_dict()\nworst = (r - 1).abs().idxmax()"
    return ask("k_group", "The ratio for each group", "For each group, divide the sum of the chances by the number of events. Set `ratio` to a dictionary from group to this ratio, rounded to 3, and `worst` to the group whose unrounded ratio is furthest from 1.", s, "ratio = \nworst = ", [("{k: float(v) for k, v in ratio.items()}", "ratio is wrong."), ("worst", "worst is wrong.")], "df.groupby('group')[['p', 'y']].sum()", sol)

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
