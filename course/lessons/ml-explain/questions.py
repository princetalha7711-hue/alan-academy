# Machine Learning lesson 22 (explaining models): question templates. Answers are computed by running Python.
import math
from itertools import permutations
try:
    from qlib import *
except ImportError:
    pass

NP = "import numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
def f2(v): return f"{v + 0.0:.2f}"
def f1(v): return f"{round(v, 1) + 0.0:.1f}"
def near(rng, right, cands, fmt=f2):
    """three wrong numbers, different after formatting; 0 to 3 of them lie above the right one, typical mistakes first"""
    step = max(abs(right) * .3, 10 ** -(len(fmt(1.0).partition(".")[2]) if "about" not in fmt(1.0) else 4) * 2); up, dn, seen = [], [], {fmt(right)}
    for c in cands + [right + k * step for k in (1, -1, 2, -2, 3, -3)]:
        if fmt(c) not in seen: seen.add(fmt(c)); (up if c > right else dn).append(c)
    u = rng.randint(0, 3)
    return [fmt(c) for c in up[:u] + dn[:3 - u]]
def alt(rng, p, short, long): return short if rng.random() < p else long      # a wrong option is not always the longest
def others(rng, all_, right): return rng.sample([o for o in all_ if o != right], 3)
def sig(z): return 1 / (1 + math.exp(-z))
# feature names with a usual mean, a spread, and a weight for one unit
TABLES = [("the chance of a late loan", [("debt", 30, 15, .04), ("income", 3, 1, -.4), ("years in job", 10, 6, -.07), ("late payments", 1, 1, .6)]),
          ("the days in hospital", [("age", 60, 15, .05), ("fever", 38, 1, .9), ("blood pressure", 130, 15, -.03), ("earlier stays", 1, 1, .7)]),
          ("the rent of a flat", [("size", 80, 25, 8), ("rooms", 3, 1, 40), ("distance", 5, 3, -20), ("floor", 3, 2, 5)]),
          ("the fuel use of a trip", [("load", 500, 100, .02), ("distance", 200, 60, .08), ("hills", 4, 2, .5), ("tyre pressure", 8, 1, -1.5)]),
          ("the harvest of a field", [("rain", 60, 15, .05), ("clay", 25, 8, -.04), ("fertiliser", 90, 20, .03), ("weeds", 12, 5, -.1)])]
def case(rng, k=4):
    what, F = rng.choice(TABLES); F = rng.sample(F, k); return what, [(n, m, s, w, round(m + rng.choice([k for k in (-2, -1.5, -1, -.5, .5, 1, 1.5, 2) if m + k * s >= 0]) * s, 1)) for n, m, s, w in F]

# ---------------- multiple choice: ask ----------------
@mcq_t("ask")
def m_reader(rng):
    A = ["A local explanation of one prediction", "A global effect curve", "Permutation importance", "A counterfactual"]
    who = rng.choice([("customer", "loan"), ("patient", "place on the waiting list"), ("farmer", "insurance"), ("student", "scholarship"), ("driver", "contract")])
    S = [(f"A {who[0]} asks which facts of the own case led to the refusal of the {who[1]}", 0), ("A nurse asks why the model gives this patient ten days", 0), ("An engineer asks why pump 17 has such a high chance of failure today", 0), ("A clerk asks what pushed the price of this one flat above the average", 0),
         ("A manager asks how the predicted demand moves in general as the price rises", 1), ("A doctor asks whether the predicted risk keeps rising after the age of 70", 1), ("A farmer's union asks from which amount of rain on the predicted harvest stops growing", 1), ("A transport planner asks at which load the predicted fuel use starts to rise faster", 1),
         ("A developer asks which column can be dropped with the smallest loss of accuracy", 2), ("A data team asks which sensor the score of the model depends on most", 2), ("A hospital asks which measurement the accuracy of the model needs most", 2),
         (f"A {who[0]} asks what would have to be different to get the {who[1]}", 3), ("A pipe is on the repair list. The team asks which change would take it off the list", 3), ("A shop asks what is the smallest price cut with which the model would predict a sale", 3)]
    q, a = rng.choice(S)
    return finish(rng, "m_reader", f"{q}. Which tool answers this question most directly?", "", A[a], [v for i, v in enumerate(A) if i != a], "Ask first: one case or many? The prediction or the score? What was the reason, or what would have to change?")
@mcq_t("ask")
def m_part(rng):
    what, F = case(rng, 1); n, m, s, w, x = F[0]; r = w * (x - m)
    return finish(rng, "m_part", f"A linear model predicts {what}. The weight of “{n}” is {w}, and its mean in the training data is {m}. A case has the value {x}. What part of the prediction comes from this feature, compared with the average case?", "", f2(r), near(rng, r, [-r, w * x, w * m]), f"{w} × ({x} − {m}) = {r:.2f}.")
@mcq_t("ask")
def m_total(rng):
    what, F = case(rng, 2); b = rng.choice([4, 5, 6, 8, 12]); parts = [w * (x - m) for _, m, _, w, x in F]; r = b + sum(parts)
    t = f"{'feature':15} weight   mean   this case\n" + "\n".join(f"{n:15} {w:6}  {m:5}   {x:6}" for n, m, _, w, x in F)
    return finish(rng, "m_total", f"A linear model has these two features. For the average case its result is {b}. What is the result for this case?", t, f2(r), near(rng, r, [b + sum(w * x for _, _, _, w, x in F), b - sum(parts), b + parts[0], sum(parts)]), f"Add the parts to the average result: {b} + ({parts[0]:.2f}) + ({parts[1]:.2f}) = {r:.2f}.")
@mcq_t("ask")
def m_keep(rng):
    base = rng.choice([.12, .15, .18, .21]); s = round(base * rng.uniform(.8, .9), 4); se = rng.choice([.0008, .001, .0012, .0015]); k = rng.choice([-.8, .4, 1.1, 4, 5, 6]); b = round(s - k * se, 4)
    a = "The boosting model: the gain is far larger than luck" if k > 3 else "The logistic regression: the gain is missing or can be luck"
    return finish(rng, "m_keep", "The predictions go to customers together with reasons. All scores come from the same new rows. Which model do you propose on this evidence?", f"model                 Brier score\naverage               {base:.4f}\nlogistic regression   {s:.4f}\nboosting              {b:.4f}\nstandard error of the difference between the last two: {se}", a, others(rng, ["The boosting model: the gain is far larger than luck", "The logistic regression: the gain is missing or can be luck", alt(rng, .5, "The average: it needs no explanation", "The average: it needs no explanation and is more accurate than both of the others"), "No model: Brier scores cannot be compared"], a), f"The gain of boosting is {s - b:+.4f}, which is {(s - b) / se:.1f} standard errors. Below two, prefer the model whose reasons are exact.")
@mcq_t("ask")
def m_main(rng):
    while True:
        what, F = case(rng, 4); P = sorted([(abs(w * (x - m)), n) for n, m, _, w, x in F], reverse=True)
        if P[0][0] > 1.3 * P[1][0]: break
    t = f"{'feature':15} weight   mean   this case\n" + "\n".join(f"{n:15} {w:6}  {m:5}   {x:6}" for n, m, _, w, x in F)
    return finish(rng, "m_main", f"A linear model predicts {what}. Which feature moves this case furthest from the average prediction?", t, P[0][1], [n for _, n in P[1:]], "Neither the weight nor the value alone decides. Multiply the weight by the distance from the mean: " + ", ".join(f"{n} {v:.2f}" for v, n in P) + ".")
@mcq_t("ask")
def m_plan(rng):
    m = rng.choice(["RandomForestClassifier", "HistGradientBoostingClassifier", "GradientBoostingClassifier"]); k = rng.randint(0, 2); d = rng.choice(["loans", "patients", "pumps", "orders"])
    c = [f"box = {m}().fit(X_train, y_train)\nline = LogisticRegression().fit(X_train, y_train)\nprint(brier_score_loss(y_train, box.predict_proba(X_train)[:, 1]))\nprint(brier_score_loss(y_train, line.predict_proba(X_train)[:, 1]))",
         f"box = {m}().fit(X_train, y_train)\nprint(brier_score_loss(y_new, box.predict_proba(X_new)[:, 1]))\nprint(brier_score_loss(y_new, np.full(len(y_new), y_train.mean())))",
         f"line = LogisticRegression().fit(X_train, y_train)      # columns in euros, years and percent\nfor name, w in sorted(zip(names, abs(line.coef_[0])), key=lambda t: -t[1]):\n    print(name, w)                                       # “most important first”"][k]
    o = ["The comparison uses rows from the training", "A strong simple model is missing from the comparison", "The weights depend on the units of the columns", alt(rng, .75, "A black box may never be compared with a line", "A black box may never be compared with a line, because the two calculations are different")]
    return finish(rng, "m_plan", f"A team wants to know whether it needs a black box for its {d}, and what matters most. What is wrong with this program?", c, o[k], [v for i, v in enumerate(o) if i != k], "Compare on new rows, include a line or a short rule, and scale before you compare weights.")

# ---------------- multiple choice: effect ----------------
WHO = [("home", "temperature"), ("field", "rain"), ("shop", "price"), ("patient", "age"), ("truck", "load"), ("flat", "size")]
def curves(rng, n=3, k=3): return [[rng.randint(5, 40) for _ in range(k)] for _ in range(n)]
@mcq_t("effect")
def m_pd(rng):
    w, x = rng.choice(WHO); n = rng.choice([3, 4]); C = curves(rng, n); g = rng.sample(range(10, 90, 10), 3); g.sort(); j = rng.randint(0, 2); own = [rng.randint(0, 2) for _ in range(n)]; r = sum(c[j] for c in C) / n
    t = f"{x} set to   " + "".join(f"{v:6}" for v in g) + "\n" + "\n".join(f"{w} {i + 1:<9}" + "".join(f"{v:6}" for v in c) for i, c in enumerate(C))
    return finish(rng, "m_pd", f"The table shows the predictions of a model for {n} {w}s when only “{x}” is changed. What is the partial dependence at {x} = {g[j]}?", t, f2(r), near(rng, r, [sum(map(sum, C)) / 3 / n, sorted(c[j] for c in C)[n // 2], sum(c[(j + 1) % 3] for c in C) / n]), "Take the mean over the rows in one column of the table.")
@mcq_t("effect")
def m_ice(rng):
    w, x = rng.choice(WHO); k = rng.randint(0, 2); d = rng.randint(6, 12); s = [rng.randint(15, 35) for _ in range(4)]
    D = [[d, d, -d, -d], [d, d, d, d], [0, 0, 0, 0]][k]; order = list(range(4)); rng.shuffle(order); D = [D[i] for i in order]
    t = f"{'':9} low {x}   high {x}\n" + "\n".join(f"{w} {i + 1:<4}   {a:6}   {a + b:6}" for i, (a, b) in enumerate(zip(s, D)))
    o = [f"The average curve is flat, but {x} matters for each {w}", f"{x.capitalize()} moves each {w} by the same amount and not by 0, so there is no sign of an interaction", f"The model does not react to {x} for these {w}s", f"The {w}s with a high level react most strongly to {x}"]
    return finish(rng, "m_ice", f"These are predictions for four {w}s at a low and a high value of “{x}”; all other columns stay the same. What do they show?", t, o[k], [v for i, v in enumerate(o) if i != k], "Look at the change in each row first, then at the mean of the changes.")
@mcq_t("effect")
def m_ale(rng):
    S = [[rng.randint(-6, 12) for _ in range(rng.choice([2, 3]))] for _ in range(3)]; m = [sum(s) / len(s) for s in S]; k = rng.choice([2, 3]); r = sum(m[:k]); w, x = rng.choice(WHO)
    t = "\n".join(f"interval {i + 1}: " + ", ".join(f"{v:+d}" for v in s) for i, s in enumerate(S))
    return finish(rng, "m_ale", f"For accumulated local effects of “{x}”, each row was moved from the lower to the upper edge of its interval. These are the changes of the prediction. The curve starts at 0. What is its value at the upper edge of interval {k}?", t, f2(r), near(rng, r, [m[k - 1], sum(sum(s) for s in S[:k]), sum(sum(s) for s in S[:k]) / sum(len(s) for s in S[:k])]), "Mean change per interval: " + ", ".join(f"{v:.2f}" for v in m) + f". Add the first {k}.")
@mcq_t("effect")
def m_which(rng):
    R = [("age and years in the job", .8), ("size and number of rooms", .9), ("height and weight", .75), ("load and number of parcels", .95), ("engine size and power", .9), ("rain and cloud hours", .8)]; U = [("day of the week and room temperature", .02), ("colour code and weight", .03), ("shoe size and distance to the shop", -.04), ("order number and price", .01), ("weekday and parcel weight", .05), ("house number and age of the owner", -.02)]
    rel = rng.random() < .5; c, r = rng.choice(R if rel else U); n = rng.choice([800, 2000, 5000, 12000])
    a = "Accumulated local effects, since partial dependence would use impossible rows" if rel else "Partial dependence with single-case curves, the easiest to explain"
    o = ["Accumulated local effects, since partial dependence would use impossible rows", "Partial dependence with single-case curves, the easiest to explain", "Permutation importance, because it shows the direction", alt(rng, .5, "The mean prediction of the rows in each interval", "The mean prediction of the rows in each interval, because it removes the effect of the other column")]
    return finish(rng, "m_which", f"A model uses {n:,} rows with two columns, {c}. Their correlation is {r}, and a chart shows no other pattern between them. You want the effect of the first column in the model. What is the best first choice?", "", a, [v for v in o if v != a], "The question is whether changed rows could exist. Related columns call for small steps inside intervals.")
@mcq_t("effect")
def m_count(rng):
    n, g, b = rng.choice([200, 500, 1000, 3000, 8000]), rng.choice([10, 20, 25, 40, 50]), rng.choice([5, 10, 20]); pd_ = rng.random() < .5; r = n * g if pd_ else 2 * n; F = lambda v: f"{int(round(v)):,}"
    q = f"a partial dependence curve with {g} grid values" if pd_ else f"accumulated local effects with {b} intervals"
    return finish(rng, "m_count", f"You have {n:,} rows and want {q}. How many single predictions does the model make?", "", F(r), near(rng, r, [n * g * 2, n * b, n, 2 * b, 2 * n if pd_ else n * g], F), f"Partial dependence predicts each row at each grid value ({n:,} × {g}). Accumulated effects predict each row at the two edges of its interval (2 × {n:,})." if pd_ else f"Each row is moved to the two edges of its own interval: 2 × {n:,}. The number of intervals does not matter.")
@mcq_t("effect")
def m_bug(rng):
    k = rng.randint(0, 2); j = rng.randint(0, 4); g = rng.choice(["np.linspace(0, 60, 13)", "[10, 20, 30, 40]", "np.quantile(X[:, %d], [0.1, 0.5, 0.9])" % j])
    c = [f"curve = []\nfor v in {g}:\n    near = X[abs(X[:, {j}] - v) < 5]\n    curve.append(model.predict(near).mean())",
         f"curve = []\nfor v in {g}:\n    Z = np.tile(X.mean(axis=0), (len(X), 1))\n    Z[:, {j}] = v\n    curve.append(model.predict(Z).mean())",
         f"curve = []\nfor v in {g}:\n    Z = X.copy()\n    Z[:, {j}] = v\n    curve.append(y[Z[:, {j}] == v].mean())"][k]
    o = ["It mixes in the effects of related columns", "All rows become the same average case, so the real rows are not used", "It averages real outcomes, not predictions of the model", "It must train the model again for each value"]
    return finish(rng, "m_bug", "This program should calculate a partial dependence curve. What is wrong?", c, o[k], [v for i, v in enumerate(o) if i != k], "Partial dependence keeps all real rows, changes one column in a copy, and averages the predictions.")

# ---------------- multiple choice: shapley ----------------
PAIR = [("age", "infection", "days in hospital"), ("load", "hills", "litres of fuel"), ("rain", "warm nights", "tonnes of harvest"), ("discount", "advert", "extra orders"), ("size", "garden", "price in thousands")]
@mcq_t("shapley")
def m_two(rng):
    a, b, u = rng.choice(PAIR); e = rng.randint(3, 20); A, B, I = rng.randint(1, 9), rng.randint(1, 9), rng.choice([-4, -2, 2, 4, 6, 8]); r = A + I / 2
    t = f"known: nothing            {e}\nknown: {a:18} {e + A}\nknown: {b:18} {e + B}\nknown: both               {e + A + B + I}"
    return finish(rng, "m_two", f"A model predicts {u}. What is the Shapley value of “{a}”?", t, f1(r), near(rng, r, [A, A + I, B + I / 2, (A + B + I) / 2], f1), f"{a} first: it adds {A}. {a} second: it adds {A + I}. The mean is {r:g}.")
@mcq_t("shapley")
def m_left(rng):
    b = rng.choice([.1, .15, .2, .25, .3]); s = [rng.choice([-.12, -.08, -.05, .04, .07, .11, .16, .2]) for _ in range(4)]; p = b + sum(s)
    while not .02 < p < .98: s = [rng.choice([-.05, .04, .07, .11, .16, .2]) for _ in range(4)]; p = b + sum(s)
    r = s[3]
    return finish(rng, "m_left", f"The base value is {b:.2f}, and the model predicts {p:.2f} for a case. Three of its four Shapley values are {s[0]:+.2f}, {s[1]:+.2f} and {s[2]:+.2f}. What is the fourth?", "", f"{r:+.2f}", near(rng, r, [p - sum(s[:3]), -r, p - b], lambda v: f"{v:+.2f}"), f"All four add up to {p:.2f} − {b:.2f} = {p - b:+.2f}.")
@mcq_t("shapley")
def m_rule(rng):
    n = rng.choice(["income", "age", "load", "humidity", "distance", "clay"]); k = rng.randint(0, 3); o = ["Efficiency", "Symmetry", "Dummy", "Additivity"]
    q = [[f"The shares of a case sum to 7.1, but the prediction is {rng.randint(11, 14)} and the base value {rng.choice([2, 3])}", "The shares and the base value together do not give the prediction", f"Someone deletes the small share of “{n}” from the list, and the rest no longer reaches the prediction"],
         [f"“{n}” and “weekday” add the same amount to every group of features, but get different shares", f"Two copies of “{n}” that the model treats in the same way get the shares 5 and 1", f"“{n}” and “season” change every group by the same amount, but one gets twice the share of the other"],
         [f"The model never uses “{n}”, but its share is {rng.choice([.3, .5, .8])}", f"Adding “{n}” to any group of features changes nothing, but it receives a share", f"The row number is not used by the model and still gets a share of {rng.choice([.1, .2, .4])}"],
         ["The shares for a forest differ from the mean of the shares of its trees", f"A price is the sum of two models. “{n}” has the shares 2 and 3 in them, but 9 in the sum", f"Two models are added. The share of “{n}” in the sum is not the sum of its two shares"]][k]
    return finish(rng, "m_rule", f"Which rule of Shapley values is broken? {rng.choice(q)}.", "", o[k], [v for i, v in enumerate(o) if i != k], "Efficiency: shares add up. Symmetry: equal work, equal share. Dummy: no change, no share. Additivity: sums of models give sums of shares.")
@mcq_t("shapley")
def m_weight(rng):
    from fractions import Fraction
    d = rng.choice([3, 4, 5, 6]); s = rng.randint(0, d - 1); W = lambda d, s: Fraction(math.factorial(s) * math.factorial(d - s - 1), math.factorial(d)); r = W(d, s); w = []
    for c in [Fraction(1, d), Fraction(1, 2 ** (d - 1)), Fraction(1, math.factorial(d)), W(d, (s + 1) % d), W(d + 1, s), Fraction(s + 1, d * d)]:
        if c != r and str(c) not in w: w.append(str(c))
    return finish(rng, "m_weight", f"A model has {d} features. In which part of all orders does one certain group of {s} other feature{'s' if s != 1 else ''} come before feature j, and all remaining features after it?", "", str(r), rng.sample(w, 3) if len(w) > 3 else w, f"{s}! × {d - s - 1}! ÷ {d}! = {r}. This is the weight of the group in the Shapley value.")
@mcq_t("shapley")
def m_orders(rng):
    m, e, k = rng.choice([50, 100, 200, 400]), rng.choice([.12, .2, .3, .6, .9]), rng.choice([2, 3, 4, 5, 10]); F = lambda v: f"{int(round(v)):,}"
    if rng.random() < .5: return finish(rng, "m_orders", f"With {m} random orders, sampled Shapley values have a mean error of about {e}. How many orders bring it down to about {e / k:.3g}?", "", F(m * k * k), near(rng, m * k * k, [m * k, m * k ** 3, m * (k * k + k), m * 2 ** k], F), f"The error falls with the square root of the number. {k} times smaller needs {k * k} times as many orders.")
    return finish(rng, "m_orders", f"With {m} random orders, sampled Shapley values have a mean error of about {e}. What do you expect with {m * k * k:,} orders?", "", f"about {e / k:.3g}", near(rng, e / k, [e / (k * k), e, e / (k + 2)], lambda v: f"about {v:.3g}"), f"{k * k} times as many orders make the error √{k * k} = {k} times smaller.")
@mcq_t("shapley")
def m_read(rng):
    n, u = rng.choice([("debt", "chance of late payment"), ("age", "days in hospital"), ("load", "litres of fuel"), ("rain", "tonnes of harvest"), ("size", "rent in hundreds")]); s = rng.choice([.8, 1.2, 1.7, 2.3]) / (10 if "chance" in u else 1); bg = rng.choice(["all cases of last year", "1,000 random cases", "the approved cases", "the cases of the same town"]); o = rng.sample(["location", "weekday", "season", "type"], 2); up = rng.random() < .5; v = s if up else -s
    t = f"background: {bg}\n{n:10} {v:+.2f}\n{o[0]:10} {-s / 4:+.2f}\n{o[1]:10} {s / 8:+.2f}"
    return finish(rng, "m_read", f"This is a Shapley explanation of one prediction ({u}). Which reading is correct?", t, f"Compared with the background, {n} moved this prediction {'up' if up else 'down'} most", [f"If {n} were 0, this prediction would {'fall' if up else 'rise'} by exactly {s:.2f}", f"{n.capitalize()} causes the {'rise' if up else 'fall'} in the real world", f"For every case, {n} moves the prediction {'up' if up else 'down'} by {s:.2f}" + alt(rng, .2, "", " against the background, whatever its own value is")], "A share belongs to one case, one model and one background. It is a mean over many comparisons, not the result of one change, and not a cause.")
@mcq_t("shapley")
def m_swap(rng):
    n = rng.choice(["infection", "diabetes", "a garden", "a night shift", "a hill on the route", "a late payment"]); k = rng.randint(0, 1); d = rng.choice([3, 4, 5, 6]); b = rng.randint(3, 9)
    a = ["It is 0, because every background row agrees with the case", "It grows, because fewer background rows have it"][k]; bg = [f"only cases with {n}", f"only cases without {n}"][k]
    return finish(rng, "m_swap", f"Compared with all cases (base value {b}), “{n}” has a share of {d / 2:g} for a case that has it. Now you use {bg} as the background. What happens to this share, if the feature always raises the prediction?", "", a, [["It is 0, because every background row agrees with the case", "It grows, because fewer background rows have it"][1 - k], alt(rng, .5, "It stays the same", "It stays the same, because the model and the case are the same as before"), "It turns negative"], "The unknown value comes from the background rows. If they all have the feature, knowing it changes nothing. If none has it, the contrast is largest.")

# ---------------- multiple choice: local ----------------
@mcq_t("local")
def m_kernel(rng):
    w = rng.choice([.5, 1, 2, 4, 5, 10]); k = rng.choice([.25, .5, .75, 1, 1.25, 1.5, 2]); d = w * k; r = math.exp(-k * k)
    return finish(rng, "m_kernel", f"A LIME explanation uses a width of {w:g}. The weight falls with the square of the distance, as in this lesson. What weight does a neighbour at distance {d:g} get?", "", f2(r), near(rng, r, [math.exp(-k), 1 - r, max(0, 1 - k / 2), math.exp(-d * d / w) if w != 1 else .5]), f"e to the power −({d:g} ÷ {w:g})² = e^−{k * k:g} = {r:.2f}.")
@mcq_t("local")
def m_step(rng):
    w, u = rng.choice([("debt", "percentage points"), ("load", "kg"), ("age", "years"), ("pressure", "units"), ("price", "euros")]); p = rng.choice([.2, .3, .4, .5]); s = rng.choice([.004, .006, .01, .015, .02]) * rng.choice([1, -1]); d = rng.choice([2, 3, 5, 8]) * rng.choice([1, -1]); r = p + s * d
    return finish(rng, "m_step", f"A local line at a case has the slope {s} for “{w}”. The model says {p} for the case. What does the line expect if {w} {'rises' if d > 0 else 'falls'} by {abs(d)} {u}, and nothing else changes?", "", f"about {r:.3f}", ["about " + v for v in near(rng, r, [p - s * d, p + s, abs(s * d)], lambda v: f"{v:.3f}")], f"{p} + ({s}) × ({d}) = {r:.3f}. This is valid only for small steps near the case.")
@mcq_t("local")
def m_diag(rng):
    k = rng.randint(0, 2); b = rng.choice([.3, .4, .5, .6]); j = lambda a: rng.uniform(-a, a); sm, bg = rng.choice([50, 80, 100]), rng.choice([10000, 20000, 50000])
    if k == 0: R = [(.2, sm, b + .25 + j(.05)), (.2, sm, b - .28 + j(.05)), (.2, bg, b + j(.01)), (.2, bg, b + j(.01))]
    elif k == 1: R = [(.2, bg, b + j(.01)), (.2, bg, b + j(.01)), (3, bg, -b / 2 + j(.01)), (3, bg, -b / 2 + j(.01))]
    else: R = [(.2, bg, b + j(.01)), (.2, bg, b + j(.01)), (3, bg, b + j(.01)), (3, bg, b + j(.01))]
    o = ["Few neighbours make the weight jump by luck", "The model bends: near the case it behaves differently from the wider region", "The model is close to a straight line in this feature", alt(rng, .75, "The model was trained again between the runs", "The model was trained again between the runs, so its weights have changed from row to row")]
    return finish(rng, "m_diag", "LIME explains the same case four times, each time with another seed. What does the table show?", "width   neighbours   weight\n" + "\n".join(f"{a:5}   {n:10,}   {v:+.2f}" for a, n, v in R), o[k], [v for i, v in enumerate(o) if i != k], "Compare rows with equal settings first (luck), then rows with different widths (shape of the model).")
@mcq_t("local")
def m_cheap(rng):
    lim = rng.choice([.2, .25, .3]); sd = {"debt": 16, "income": 1.2, "savings": 4, "age": 12}; now = {"debt": 48, "income": 2.1, "savings": 2, "age": 30}
    while True:
        plans = [("debt", -rng.choice([16, 20, 24, 28])), ("income", rng.choice([.9, 1.2, 1.8, 2.4])), ("savings", rng.choice([2, 5, 7, 9])), ("age", rng.choice([3, 6]))]; c = {n: abs(d) / sd[n] for n, d in plans}; bad = rng.choice(["debt", "income", "savings"]); ch = {n: round(lim - rng.uniform(.01, .04), 2) for n in c}; ch[bad] = round(lim + rng.uniform(.03, .08), 2)
        ok = sorted((c[n], n) for n in c if n not in (bad, "age"))
        if ok[1][0] - ok[0][0] > .15: break
    T = lambda n: f"{n} {now[n] + dict(plans)[n]:g} instead of {now[n]:g}"; P = plans[:]; rng.shuffle(P)
    return finish(rng, "m_cheap", f"A loan is refused if the chance of late payment is above {lim}. Age cannot be changed. Measure each change in standard deviations. Which change belongs in the letter as the smallest one?", "change                          std of column   new chance\n" + "\n".join(f"{T(n):30}  {sd[n]:12}   {ch[n]:.2f}" for n, _ in P), T(ok[0][1]), [T(n) for n in c if n != ok[0][1]], f"Leave out age, and {bad}, which stays above the limit. Sizes of the others: " + ", ".join(f"{n} {v:.2f}" for v, n in ok) + ".")
@mcq_t("local")
def m_fault(rng):
    k = rng.randint(0, 3); y = rng.choice([8, 12, 15])
    S = [[f"“You would be approved if you were {y} years older.”", "“You would be approved if you had been born in another town.”", f"“You would be approved if you had not paid late {rng.choice(['last year', 'in spring', 'two years ago'])}.”", "“The answer would be yes if your parents had owned a house.”"],
         [f"“You would be approved with {y + 14} years in your present job.” (The person is 24.)", "“The rent is fair with 7 rooms in your 28 m².”", "“The pump is safe at 0 litres an hour and full power.”", "“The offer changes with three children and a household of one person.”"],
         [f"“Lower your debt to {y + 10}%, and we will approve your loan next year.”", f"“Bring your income to {y / 4:g} thousand euros, and you will certainly get the loan.”", "“Save 2,000 euros. Then the bank must accept you.”", f"“With {y} fewer cigarettes a day, you will not become ill.”"],
         ["“Change your income by 40 euros, debt by 1.3, savings by 210, job years by 0.4, rent by 12 and cards by 1.”", f"“Turn 9 settings of the machine by between 0.1 and {y / 10:g} units each.”", "“Eat 12 g less salt, walk 9 minutes more, sleep 14 minutes more, drink 0.2 litres more and lose 0.8 kg.”", "“Change the price, colour, weight, name, picture, text and delivery time a little.”"]][k]
    o = ["Nobody can make this change", "The new case could hardly exist", "It is worded as a promise", "It has too many small changes to be useful"]
    return finish(rng, "m_fault", f"What is the main fault of this counterfactual? {rng.choice(S)}", "", o[k], [v for i, v in enumerate(o) if i != k], "A good counterfactual is possible, plausible, short and honest about what it does not promise.")
@mcq_t("local")
def m_solve(rng):
    w = rng.choice([.03, .04, .05, .06]); n = rng.choice([("debt", "percentage points"), ("load", "tonnes"), ("pressure", "units")]); lim = rng.choice([.1, .2, .25, .3]); p = rng.choice([.4, .45, .5, .55, .6]); L = lambda v: math.log(v / (1 - v)); r = (L(p) - L(lim)) / w
    return finish(rng, "m_solve", f"In a logistic regression, “{n[0]}” has the weight {w} for one unit. A case has the chance {p}. By how many {n[1]} must {n[0]} fall to bring the chance down to {lim}, if nothing else changes?", "import math\ndef log_odds(p): return math.log(p / (1 - p))", f1(r), near(rng, r, [c for c in [(p - lim) / w, abs(L(lim)) / w, (p - lim) * 100] if abs(c - r) > 1], f1), f"The log odds must fall from {L(p):.2f} to {L(lim):.2f}. Divide the distance by the weight {w}.")

# ---------------- multiple choice: limits ----------------
@mcq_t("limits")
def m_claim(rng):
    x, y, c = rng.choice([("umbrellas in the hall", "a wet floor", "the rain"), ("a visit by the fire service", "large damage", "the size of the fire"), ("a stay in intensive care", "death", "the severity of the illness"), ("a discount", "a customer who leaves", "earlier complaints"), ("many police patrols", "crime", "the choice of the area"), ("extra lessons", "a failed exam", "weak earlier marks"), ("a repair last month", "a new failure", "the poor state of the machine"), ("a walking stick", "a fall", "weak legs")])
    d = rng.choice([.04, .06, .09, .12]); k = rng.randint(0, 1)
    a = [f"The model uses {x} as a sign; the reason can be {c}", f"Cases with {x} get a higher predicted chance; a cause is not shown"][k]
    return finish(rng, "m_claim", f"In an explanation, “{x}” raises the predicted chance of {y} by {d}. Which sentence is correct?", "", a, [f"Without {x}, the real chance of {y} would be {d} lower", f"The model is wrong, because {x} cannot cause {y}", alt(rng, .5, f"The data prove that {x} cause {y}", f"The explanation proves that {x} is the most important cause of {y} in these data")], f"The explanation describes the model. Here {c} can stand behind both.")
@mcq_t("limits")
def m_twin(rng):
    a, b = rng.choice([("load", "parcels"), ("size", "rooms"), ("height", "weight"), ("age", "years in job"), ("rain", "clouds")]); t = rng.choice([3, 4, 5, 6]); A = [t + rng.choice([-1, 1]) * rng.randint(3, 6), round(t / 2 + rng.choice([-.4, .3]), 1), rng.choice([0.5, -1.5, t + 1])]; e = [round(rng.uniform(-.2, .2), 1) for _ in A]; rows = [(v, round(t + q - v, 1)) for v, q in zip(A, e)]
    return finish(rng, "m_twin", f"Three models with nearly equal errors explain the same case. “{a}” and “{b}” are strongly related. What do you report?", f"model   {a:>12}   {b:>12}\n" + "\n".join(f"{i + 1}       {u:+12.1f}   {v:+12.1f}" for i, (u, v) in enumerate(rows)), f"One common share for both columns, about {t:+d}", [f"“{a}” with {rows[0][0]:+.1f}, from the first model", f"“{b}” with {sum(v for _, v in rows) / 3:+.1f}, the mean" + alt(rng, .25, "", " over the three models, and nothing about the other column"), f"That two of the models are broken"], "The division between the two columns changes from model to model. Their sum is stable.")
@mcq_t("limits")
def m_test(rng):
    k = rng.randint(0, 3); m = rng.choice(["Shapley values", "a LIME explanation", "an importance chart", "the reasons in a letter"]); n = rng.choice([3, 5, 10])
    S = [[f"You invent data in which only two columns matter, and look whether {m} find them", f"You build a model from a formula that you wrote, and compare {m} with the formula", f"You make a table with a fixed effect of {n} euros for each unit, and look for this number in {m}"],
         [f"You shuffle the outcomes, train the model again and look whether {m} change", f"You give the training rows random answers and check that {m} no longer look the same", f"You train on outcomes that were mixed {n} times, and compare the pictures"],
         [f"You set the {n} features with the largest shares to background values and measure how far the prediction moves", f"You take the main reasons out of the case, one after another, and compare with random features", f"You exchange the top {n} features for average values and expect a large change of the prediction"],
         [f"You calculate {m} with {n} other seeds and compare the main reasons", f"You draw {n} new samples of the background and look whether the order of the reasons stays", f"You calculate {m} {n} times with other neighbours and write down the range"]][k]
    o = ["Known truth", "Mixed labels", "Replacement", "Repetition"]
    return finish(rng, "m_test", f"Which test of an explanation is this? {rng.choice(S)}.", "", o[k], [v for i, v in enumerate(o) if i != k], "Known truth: you made the effect. Mixed labels: the model learns noise. Replacement: top features must move the prediction. Repetition: the reasons must stay.")
@mcq_t("limits")
def m_stand(rng):
    s, c = rng.choice([("origin", "postcode"), ("sex", "job title"), ("age", "year of the school exam"), ("religion", "first name"), ("illness", "medicine orders")]); hi = rng.random() < .5; auc = rng.choice([.86, .89, .92, .95] if hi else [.5, .51, .52]); g1 = rng.choice([22, 25, 28]); g2 = g1 + (rng.choice([14, 18, 22]) if hi else rng.choice([-1, 0, 1]))
    a = f"“{s.capitalize()}” can act through {c}: check the refusals further" if hi else f"No sign that other columns stand in for “{s}”; keep watching"
    return finish(rng, "m_stand", f"A model has no column “{s}”, so its explanation never names it. A team makes two checks on real rows. What follows?", f"“{s}” predicted from the other columns: AUC {auc:.2f}\nrefused in group 1 (n = 5,000): {g1}%\nrefused in group 2 (n = 5,000): {g2}%", a, [f"“{s.capitalize()}” can act through {c}: check the refusals further" if not hi else f"No sign that other columns stand in for “{s}”; keep watching", alt(rng, .5, "The model is fair, because the column is missing", "The model is fair, because a column that is not in the table cannot have any effect"), f"“{s.capitalize()}” must have a Shapley value of {auc:.2f}"], f"An AUC near 0.5 means that the other columns say nothing about “{s}”; near 1 they nearly contain it. The refusals show the result.")
@mcq_t("limits")
def m_move(rng):
    k = rng.randint(0, 1); r = sorted(rng.uniform(.5, 3) for _ in range(3)); u = rng.choice(["euros", "days", "litres", "points"]); T = [v * rng.uniform(1.9, 2.8) for v in r] if k == 0 else [v * rng.uniform(.93, 1.04) for v in r]
    if k == 0: T = sorted(T)
    o = ["The explanation finds features that really move the prediction", "The explanation is no better than a random list", alt(rng, .6, "These features cause the outcome", "The features with large shares cause the outcome in the real world")]; o.append("The model has a small error" if len(o[2]) < 40 else "The model has a small error on new cases, because its predictions move when features change")
    return finish(rng, "m_move", f"In a replacement test, features are set to background values. The table shows the mean change of the prediction in {u}. What follows?", "replaced   largest shares   random features\n" + "\n".join(f"{i + 1}          {a:8.2f}         {b:8.2f}" for i, (a, b) in enumerate(zip(T, r))), o[k], [v for i, v in enumerate(o) if i != k], "Compare the two columns. The test checks the explanation against the model, not the model against the world.")
@mcq_t("limits")
def m_letter(rng):
    n, v, av, u = rng.choice([("debt", rng.randint(42, 58), rng.randint(27, 32), "% of your income"), ("number of late payments", rng.randint(3, 5), 1, " in two years")]); s = rng.choice([.41, .58, .73, .86]); f = rng.choice([12, 18, 23, 31])
    k = rng.randint(0, 1)
    a = [f"“The main reason is your {n}: {v}{u}. The average is {av}.”", f"“Of 100 people with similar values, about {f} pay late. If a number is wrong, please call us.”"][k]
    return finish(rng, "m_letter", f"A customer was refused. The {n} was {v}{u.replace('your ', 'the ')}; the average is {av}. " + rng.choice(["Which sentence belongs in the letter?", "Which sentence helps the customer most?", "Which wording is clear and honest for a reader without technical knowledge?"]), "", a, [*rng.choice([[f"“Shapley value of {n}: {s:+.2f}.”", f"“Your {n} will certainly make you pay late.”"]] + [[f"“The Shapley value of {n} is {s:+.2f} in log odds against the background.”", f"“Your {n} will certainly make you pay late, as our explanation has proved for your own case.”"]] * 2), rng.choice(["“The computer decided. Reasons cannot be given.”", "“Our model has an AUC of 0.83, so the decision is right.”", "“Please improve your profile.”"])], "Name the reason and a comparison, or an honest frequency and a contact, in plain words. No technical units, no certainty.")

# ---------------- coding ----------------
def ask(key, title, prompt, setup, starter, exprs, hint, sol):
    return task(key, title, prompt, setup, starter, [[e, ev(setup + "\n" + sol, e), m] for e, m in exprs], hint, sol)
def table(rng, n, k):
    what, F = case(rng, k); X = [[round(max(0, m + rng.gauss(0, 1) * s), 1) for _, m, s, _, _ in F] for _ in range(n)]
    return what, [f[0] for f in F], X, [f[3] for f in F], [f[4] for f in F]
@code_t("ask")
def k_parts(rng):
    what, N, X, w, x = table(rng, rng.randint(5, 8), 3); s = NP + f"names = {N}\nX = np.array({X})   # training rows\nw = np.array({w})   # weights of a linear model\nx = np.array({x})   # the case to explain"
    sol = "p = w * (x - X.mean(axis=0))\nparts = {n: round(v, 3) for n, v in zip(names, p)}\ngap = round(p.sum(), 3)"
    return ask("k_parts", "The parts of a linear prediction", f"A linear model predicts {what}. Set `parts` to a dictionary from feature name to its part for the case `x`, compared with the average training row, rounded to 3. Set `gap` to the distance between the prediction for `x` and the prediction for the average row, rounded to 3.", s, "parts = \ngap = ", [("{k: float(v) for k, v in parts.items()}", "parts is wrong."), ("float(gap)", "gap is wrong.")], "A value has a meaning only compared with the mean of its column.", sol)
@code_t("ask")
def k_reasons(rng):
    while True:      # until the typical mistake gives another result
        what, N, X, w, x = table(rng, 6, 4); m = [round(sum(r[i] for r in X) / 6, 1) for i in range(4)]; k = rng.choice([1, 2]); s = NP + f"names = {N}\nmean = np.array({m})\nw = np.array({w})\nx = np.array({x})"
        sol = f"p = w * (x - mean)\nup = [names[i] for i in np.argsort(-p) if p[i] > 0][:{k}]\nlargest = names[int(np.argmax(abs(p)))]"
        if rng.random() < .15 or ev(s + "\n" + sol, "bool(p.max() > 0 and largest != names[int(np.argmax(p))])"): break
    return ask("k_reasons", "Reasons in the right order", f"A linear model predicts {what}. Set `up` to a list with the names of the features that raise the prediction for `x` above the average case, strongest first, at most {k}. Set `largest` to the feature that moves the prediction most, in either direction.", s, "up = \nlargest = ", [("list(up)", "up is wrong."), ("largest", "largest is wrong.")], "Calculate all parts first; then sort. A part can be negative.", sol)
@code_t("ask")
def k_need(rng):
    while True:      # until the typical mistake gives another result
        n = rng.randint(16, 26); y = [int(rng.random() < .4) for _ in range(n)]; y[0], y[1] = 0, 1; q = rng.choice([.05, .2]); L = [round(min(.95, max(.05, .5 + (v - .5) * .4 + rng.uniform(-.25, .25))), 2) for v in y]; B = [round(min(.97, max(.03, l + (v - .5) * q + rng.uniform(-.12, .12))), 2) for l, v in zip(L, y)]
        s = NP + f"y = np.array({y})   # real outcomes of new rows\nline = np.array({L})   # chances from a logistic regression\nbox = np.array({B})   # chances from a forest"
        sol = "d = (line - y) ** 2 - (box - y) ** 2\ngain = round(d.mean(), 4)\nraw = d.std(ddof=1) / np.sqrt(len(d))\nse = round(raw, 4)\nuse_box = bool(d.mean() > 2 * raw)"
        if rng.random() < .2 or ev(s + "\n" + sol, "bool(d.mean() > 0 and not use_box)"): break
    return ask("k_need", "Is the black box needed?", "Set `gain` to the Brier score of the line minus the Brier score of the box, rounded to 4. Set `se` to the standard error of the mean of the paired differences (standard deviation with `ddof=1`), rounded to 4. Set `use_box` to `True` if the unrounded gain is larger than two unrounded standard errors, otherwise to `False`.", s, "gain = \nse = \nuse_box = ", [("float(gain)", "gain is wrong."), ("float(se)", "se is wrong."), ("bool(use_box)", "use_box is wrong.")], "Take the difference of the two squared errors for each row first.", sol)
@code_t("ask")
def k_fixparts(rng):
    while True:
        what, N, X, w, x = table(rng, 5, 3); m = [sum(r[i] for r in X) / 5 for i in range(3)]; p = [a * (b - c) for a, b, c in zip(w, x, m)]; o = sorted(range(3), key=lambda i: -abs(p[i]))
        if min(p) < 0 and o != sorted(range(3), key=lambda i: -p[i]) and len({round(abs(v), 3) for v in p}) == 3: break
    s = NP + f"names = {N}\nX = np.array({X})\nw = np.array({w})\nx = np.array({x})"
    sol = "def reasons(X, w, x):\n    p = w * (x - X.mean(axis=0))\n    order = np.argsort(-abs(p))\n    return [(names[i], round(p[i], 3)) for i in order]"
    return ask("k_fixparts", "Repair the list of reasons", "`reasons` should return a list of tuples (name, part) for the case `x`: how far each feature of the linear model moves the prediction away from the prediction for the average row. The strongest effect comes first, no matter in which direction. Parts are rounded to 3. The program gives wrong lists. Find the faults and repair it.", s, "def reasons(X, w, x):\n    p = w * x - X.mean(axis=0)\n    order = np.argsort(-p)\n    return [(names[i], round(p[i], 3)) for i in order]", [("[[n, float(v)] for n, v in reasons(X, w, x)]", "reasons is still wrong."), ("[[n, float(v)] for n, v in reasons(X + 1, w, x)]", "reasons is wrong for another table.")], "Test it with a small case by hand. What should the part be if x equals the mean?", sol)
def func(rng, d=2):
    a, b, c = rng.randint(1, 4), rng.randint(1, 4), rng.choice([-2, -1, 1, 2]); return (f"def f(X):   # the black box\n    return {a} * X[:, 0] + {b} * np.maximum(X[:, 1] - {rng.randint(2, 5)}, 0) + {c} * X[:, 0] * X[:, 1]" + (f" + {rng.randint(1, 5)} * X[:, 2]" if d == 3 else ""))
def xs(rng, n, d=2): return [[rng.randint(0, 9) for _ in range(d)] for _ in range(n)]
@code_t("effect")
def k_pd(rng):
    s = NP + func(rng) + f"\nX = np.array({xs(rng, rng.randint(6, 10))}, dtype=float)\ngrid = {sorted(rng.sample(range(10), 4))}"; j = 0
    sol = f"curve = []\nfor v in grid:\n    Z = X.copy()\n    Z[:, {j}] = v\n    curve.append(round(f(Z).mean(), 3))"
    return ask("k_pd", "Partial dependence by hand", f"Set `curve` to the partial dependence of the box `f` on column {j}, one value for each value in `grid`, rounded to 3. The table `X` must not change.", s, "curve = ", [("[float(v) for v in curve]", "curve is wrong."), ("float(X.sum())", "the table X was changed.")], "Work on a copy of X for each grid value.", sol)
@code_t("effect")
def k_ice(rng):
    s = NP + func(rng) + f"\nX = np.array({xs(rng, rng.randint(7, 12))}, dtype=float)\nlow, high = {rng.randint(0, 2)}, {rng.randint(6, 9)}"; j = rng.randint(0, 1)
    sol = f"a, b = X.copy(), X.copy()\na[:, {j}], b[:, {j}] = low, high\nchange = [round(v, 3) for v in f(b) - f(a)]\nopposite = bool((f(b) - f(a) > 0).any() and (f(b) - f(a) < 0).any())"
    return ask("k_ice", "Do single cases disagree?", f"For each row of `X`, change column {j} from `low` to `high` and keep the other column. Set `change` to the list of the changes of the prediction, rounded to 3. Set `opposite` to `True` if at least one row rises and at least one falls, otherwise `False`.", s, "change = \nopposite = ", [("[float(v) for v in change]", "change is wrong."), ("bool(opposite)", "opposite is wrong.")], "Make two copies of X, one with low and one with high.", sol)
@code_t("effect")
def k_ale(rng):
    X = xs(rng, rng.randint(8, 12)); e = [0, rng.randint(2, 4), rng.randint(5, 7), 9]; X[0][0], X[1][0], X[2][0], X[3][0] = 1, e[1] + 1, 9, 0; s = NP + func(rng) + f"\nX = np.array({X}, dtype=float)\nedges = {e}"
    sol = "effect = [0.0]\nfor lo, hi in zip(edges, edges[1:]):\n    m = (X[:, 0] > lo) & (X[:, 0] <= hi)\n    if lo == edges[0]:\n        m |= X[:, 0] == lo\n    a, b = X[m].copy(), X[m].copy()\n    a[:, 0], b[:, 0] = lo, hi\n    effect.append(effect[-1] + (f(b) - f(a)).mean())\neffect = [round(v, 3) for v in effect]"
    return ask("k_ale", "Accumulated local effects", "Set `effect` to the accumulated local effect of column 0 at each edge in `edges`, rounded to 3. The first value is 0. A value equal to an edge belongs to the interval below it; the lowest edge belongs to the first interval. Round only at the end.", s, "effect = ", [("[float(v) for v in effect]", "effect is wrong.")], "For each interval: only its own rows, moved to both edges, mean difference. Then add up.", sol)
@code_t("effect")
def k_fixpd(rng):
    s = NP + func(rng, 3) + f"\nX = np.array({xs(rng, rng.randint(6, 9), 3)}, dtype=float)"; j = rng.randint(0, 2); g = sorted(rng.sample(range(10), 3))
    sol = "def curve(X, j, grid):\n    out = []\n    for v in grid:\n        Z = X.copy()\n        Z[:, j] = v\n        out.append(round(f(Z).mean(), 3))\n    return out"
    return ask("k_fixpd", "Repair the effect curve", "`curve(X, j, grid)` should return the partial dependence of `f` on column j as a list, rounded to 3. A colleague says: “The first call looks strange, and after it even the table is different.” Find the faults and repair the function.", s, "def curve(X, j, grid):\n    out = []\n    for v in grid:\n        Z = X\n        Z[:, j] = v\n        out.append(round(f(Z).max(), 3))\n    return out", [(f"[float(v) for v in curve(X, {j}, {g})]", "curve is still wrong."), ("float(X.sum())", "the table X was changed."), (f"[float(v) for v in curve(X[:3], {(j + 1) % 3}, [1, 2])]", "curve is wrong for another column.")], "Print X before and after a call. Then calculate one point by hand.", sol)
@code_t("shapley")
def k_orders(rng):
    N = rng.sample(["age", "fever", "alone", "load", "hills", "rain", "size"], 3); m = [rng.randint(0, 8) for _ in range(3)]; I = [rng.choice([-2, 0, 1, 2, 4]) for _ in range(3)]; e = rng.randint(2, 9); v = {(): e, (0,): e + m[0], (1,): e + m[1], (2,): e + m[2], (0, 1): e + m[0] + m[1] + I[0], (0, 2): e + m[0] + m[2] + I[1], (1, 2): e + m[1] + m[2] + I[2], (0, 1, 2): e + sum(m) + sum(I) + rng.choice([0, 3])}
    s = f"from itertools import permutations\nnames = {N}\nv = {v}   # prediction when these features are known"
    sol = "total = [0, 0, 0]\nfor order in permutations(range(3)):\n    known = ()\n    for j in order:\n        new = tuple(sorted(known + (j,)))\n        total[j] += v[new] - v[known]\n        known = new\nshares = {n: round(t / 6, 3) for n, t in zip(names, total)}"
    return ask("k_orders", "Fair shares for three features", "The dictionary `v` gives the prediction for every group of known features (0, 1 and 2 are positions in `names`). Set `shares` to a dictionary from name to Shapley value, rounded to 3.", s, "shares = ", [("{k: float(v) for k, v in shares.items()}", "shares is wrong.")], "Go through all orders. The keys of v are sorted tuples.", sol)
@code_t("shapley")
def k_model(rng):
    s = NP + func(rng) + f"\nbackground = np.array({xs(rng, rng.randint(5, 8))}, dtype=float)\nx = np.array({xs(rng, 1)[0]}, dtype=float)"
    sol = "def v(cols):\n    Z = background.copy()\n    Z[:, cols] = x[cols]\n    return f(Z).mean()\nn, a, b, ab = v([]), v([0]), v([1]), v([0, 1])\nbase = round(n, 3)\nshares = [round(((a - n) + (ab - b)) / 2, 3), round(((b - n) + (ab - a)) / 2, 3)]"
    return ask("k_model", "Shapley values of a small model", "The box `f` has two columns. Set `base` to the base value for these background rows, and `shares` to the list with the Shapley values of column 0 and column 1 for the case `x`, all rounded to 3.", s, "base = \nshares = ", [("float(base)", "base is wrong."), ("[float(t) for t in shares]", "shares is wrong.")], "Four mean predictions are enough: nothing known, one column known (twice), both known.", sol)
@code_t("shapley")
def k_sample(rng):
    m = rng.randint(3, 5); O = [rng.sample(range(3), 3) for _ in range(m)]; s = NP + func(rng, 3) + f"\nx = np.array({xs(rng, 1, 3)[0]}, dtype=float)   # the case\nstart = np.array({xs(rng, m, 3)}, dtype=float)   # one background row for each order\norders = {O}"
    sol = "total = np.zeros(3)\nfor z, order in zip(start, orders):\n    z = z[None].copy()\n    last = f(z)[0]\n    for j in order:\n        z[0, j] = x[j]\n        now = f(z)[0]\n        total[j] += now - last\n        last = now\nestimate = [round(t, 3) for t in total / len(orders)]"
    return ask("k_sample", "Shapley values from random orders", "The random orders and background rows are already drawn. Start each order at its row in `start`, switch the columns to the values of `x` in the given order, and note what each step adds. Set `estimate` to the list of the mean added value of each column, rounded to 3.", s, "estimate = ", [("[float(t) for t in estimate]", "estimate is wrong.")], "Keep the last prediction, and subtract it from the new one after each switch.", sol)
@code_t("shapley")
def k_fixshap(rng):
    s = "from itertools import combinations\nfrom math import factorial\n" + NP + func(rng, 3) + f"\nbackground = np.array({xs(rng, rng.randint(5, 7), 3)}, dtype=float)\nx = np.array({xs(rng, 1, 3)[0]}, dtype=float)\ndef v(cols):\n    Z = background.copy()\n    Z[:, list(cols)] = x[list(cols)]\n    return f(Z).mean()"
    good = "def share(j, d=3):\n    rest = [i for i in range(d) if i != j]\n    total = 0\n    for s in range(d):\n        for S in combinations(rest, s):\n            weight = factorial(s) * factorial(d - s - 1) / factorial(d)\n            total += weight * (v(S + (j,)) - v(S))\n    return round(total, 3)"
    k = rng.randint(0, 2); bad = good.replace(*[("factorial(d - s - 1)", "factorial(d - s)"), ("range(d):\n        for", "range(1, d):\n        for"), ("- v(S))", "- v(()))")][k])
    return ask("k_fixshap", "Repair the Shapley function", "`share(j)` should return the Shapley value of column j, rounded to 3. But the three shares do not add up to the prediction for `x` minus the base value. `v` is correct. Find the fault in `share` and repair it.", s, bad, [("[float(share(j)) for j in range(3)]", "share is still wrong."), ("round(float(sum(share(j) for j in range(3))), 1)", "the shares must add up to v((0, 1, 2)) − v(()).")], "Count the orders: how large must the weights of all groups be together? Which groups are visited?", good)
@code_t("local")
def k_kernel(rng):
    s = NP + f"x = np.array({[rng.randint(20, 60), rng.randint(1, 9)]}, dtype=float)\nsd = np.array({[rng.choice([5, 8, 10]), rng.choice([1, 2])]})\nZ = np.array({[[rng.randint(20, 60), rng.randint(1, 9)] for _ in range(rng.randint(5, 8))]}, dtype=float)   # neighbours"; w = rng.choice([2, 3])
    sol = f"d2 = (((Z - x) / sd) ** 2).sum(axis=1)\nweights = [round(v, 4) for v in np.exp(-d2 / {w} ** 2)]\nnearest = int(np.argmin(d2))"
    return ask("k_kernel", "Weights for the neighbours", f"Scale the columns with `sd`, and measure the Euclidean distance between each neighbour and `x`. Set `weights` to the LIME weights of this lesson for a width of {w}, rounded to 4, and `nearest` to the row number of the neighbour with the smallest distance (for ties, the first).", s, "weights = \nnearest = ", [("[float(v) for v in weights]", "weights is wrong."), ("int(nearest)", "nearest is wrong.")], "Divide the differences by sd before you square them. At a distance of one width, the weight is 0.37.", sol)
@code_t("local")
def k_line(rng):
    x = rng.randint(3, 6); a, b = rng.randint(3, 6), rng.choice([1, 2]); z = sorted(rng.sample(range(0, 11), 7)); s = NP + f"def f(z):   # the black box with one column\n    return {b} * np.maximum(z - {a}, 0) ** 2 + {rng.randint(1, 3)} * z\nx = {x}\nz = np.array({z}, dtype=float)   # neighbours\nwidth = {rng.choice([1, 1.5, 2, 3])}"
    sol = "w = np.exp(-(z - x) ** 2 / width ** 2)\nA = np.column_stack([np.ones(len(z)), z])\nr = np.sqrt(w)\nslope = round(np.linalg.lstsq(A * r[:, None], f(z) * r, rcond=None)[0][1], 3)\nplain = round(np.polyfit(z, f(z), 1)[0], 3)"
    return ask("k_line", "A local line", "Weight the neighbours `z` by their closeness to `x`, as LIME does in this lesson. Set `slope` to the slope of the weighted least-squares line (with an intercept) through the predictions of `f`, rounded to 3. Set `plain` to the slope without weights, rounded to 3.", s, "slope = \nplain = ", [("float(slope)", "slope is wrong."), ("float(plain)", "plain is wrong.")], "np.linalg.lstsq with each row multiplied by the square root of its weight, or np.polyfit(z, f(z), 1, w=np.sqrt(w)).", sol)
def bank(rng):
    c = [rng.choice([-.5, -.4, -.3]), rng.choice([.04, .05, .06]), rng.choice([-.05, -.08])]; x = [round(rng.uniform(1.5, 2.6), 1), rng.randint(42, 58), rng.randint(20, 40)]; lim = rng.choice([.25, .3, .35]); s = NP + f"def chance(x):   # income, debt, age\n    return 1 / (1 + np.exp(-({rng.choice([.3, .5, .7])} + {c[0]} * x[0] + {c[1]} * x[1] + {c[2]} * x[2])))\nx = np.array({x})\nlimit = {lim}\nsd = np.array([1.2, 16.0, 12.0])"; return s
@code_t("local")
def k_search(rng):
    while True:
        s = bank(rng) + f"\nincomes = {[round(2.5 + .5 * i, 1) for i in range(rng.randint(6, 10))]}\ndebts = {list(range(40, -1, -4))}"
        sol = "found = []\nfor j, values in [(0, incomes), (1, debts)]:\n    for v in values:\n        z = x.copy()\n        z[j] = v\n        if chance(z) <= limit:\n            found.append((abs(v - x[j]) / sd[j], j, v))\nbest = list(min(found)[1:]) if found else None"
        if ev(s, "bool(chance(x) > limit)") and ev(s + "\n" + sol, "bool(len(found) > 1 and sorted(found)[1][0] - sorted(found)[0][0] > 1e-6 and min((c * sd[j], j, v) for c, j, v in found)[1:] != min(found)[1:])"): break
    return ask("k_search", "The smallest change", "The loan `x` is refused, because its chance is above `limit`. Try each value in `incomes` for column 0 and each value in `debts` for column 1, one change at a time. Approved means a chance not above `limit`. Set `best` to a list [column number, new value] for the change with the smallest size in standard deviations (`sd`), or to `None` if nothing helps.", s, "best = ", [("None if best is None else [float(v) for v in best]", "best is wrong.")], "Collect all changes that are enough, with their size, and take the minimum.", sol)
@code_t("local")
def k_fixcf(rng):
    while True:
        s = bank(rng) + "\npermitted = {0: [2.5, 3.0, 3.5, 4.0, 5.0, 6.0], 1: [40, 35, 30, 25, 20, 15, 10, 5, 0]}   # age is not permitted\nevery = {0: permitted[0], 1: permitted[1], 2: [45, 50, 55, 60, 70]}"
        good = "def smallest(x, options):\n    best = None\n    for j in options:\n        for v in options[j]:\n            z = x.copy()\n            z[j] = v\n            size = abs(v - x[j]) / sd[j]\n            if chance(z) <= limit and (best is None or size < best[0]):\n                best = (size, j, v)\n    return None if best is None else [best[1], best[2]]"
        bad = "def smallest(x, options):\n    best = None\n    for j in options:\n        for v in options[j]:\n            z = x\n            z[j] = v\n            size = abs(v - x[j])\n            if chance(z) <= limit and (best is None or size < best[0]):\n                best = (size, j, v)\n    return None if best is None else [best[1], best[2]]"
        r = ev(s + "\n" + good, "smallest(x, permitted)")
        if ev(s, "bool(chance(x) > limit)") and r is not None and r != ev(s + "\n" + good.replace(" / sd[j]", ""), "smallest(x, permitted)"): break
    return ask("k_fixcf", "Repair the search for a counterfactual", "`smallest(x, options)` should return [column number, new value] for the one change that turns the refusal into a yes (chance not above `limit`) and is smallest in relation to the usual spread of its column, or `None`. The program changes one column at a time. Its answers are wrong. Find the faults and repair it.", s, bad, [("[float(v) for v in smallest(x.copy(), permitted)]", "smallest is still wrong."), ("(lambda t: [t.tolist(), smallest(t, permitted) and 0, t.tolist()][2])(x.copy())", "the case itself must not change."), ("smallest(x.copy(), {0: [x[0]]})", "with no change that helps, the answer is None.")], "Print x after the call. Then ask whether one unit of income and one unit of debt are equally large.", good)
@code_t("limits")
def k_switch(rng):
    n = rng.randint(8, 12); X = [[rng.randint(1, 9), i % 2, rng.randint(0, 5)] for i in range(n)]; rng.shuffle(X); a, b = rng.choice([.03, .05]), rng.choice([0, .1, .2]); s = NP + f"X = np.array({X}, dtype=float)   # income, district (0 or 1), late payments\ndef f(X):\n    return 0.5 - {a} * X[:, 0] + {b} * X[:, 1] * (X[:, 2] > {rng.randint(0, 2)}) + 0.02 * X[:, 2]"
    sol = "p = f(X)\ngap = round(p[X[:, 1] == 1].mean() - p[X[:, 1] == 0].mean(), 4)\na, b = X.copy(), X.copy()\na[:, 1], b[:, 1] = 0, 1\nswitch = round((f(b) - f(a)).mean(), 4)"
    return ask("k_switch", "Two checks on real rows", "Set `gap` to the mean chance of the rows in district 1 minus the mean chance of the rows in district 0. Set `switch` to the mean change of the chance when each row is moved from district 0 to district 1 and keeps its other values. Round both to 4.", s, "gap = \nswitch = ", [("float(gap) + 0.0", "gap is wrong."), ("float(switch) + 0.0", "switch is wrong.")], "gap uses the rows as they are. switch needs two copies of the whole table.", sol)
@code_t("limits")
def k_common(rng):
    t = rng.randint(3, 8); k = rng.randint(4, 6); R = []
    for _ in range(k): a = round(rng.uniform(-5, 9), 1); R.append([a, round(t - a + rng.uniform(-.4, .4), 1), round(rng.uniform(-1, 1), 1)])
    N = rng.choice([["load", "parcels", "hills"], ["size", "rooms", "floor"], ["height", "weight", "age"]]); s = NP + f"names = {N}   # the first two are strongly related\nparts = np.array({R})   # one row for each of {k} models, same case"
    sol = "width = [round(v, 2) for v in parts.max(axis=0) - parts.min(axis=0)]\nboth = parts[:, 0] + parts[:, 1]\ncommon = [round(both.mean(), 2), round(both.min(), 2), round(both.max(), 2)]"
    return ask("k_common", "One share for related columns", "Set `width` to a list with the range (largest minus smallest part) of each column over the models. Then join the two related columns into one share for each model, and set `common` to a list with the mean, the smallest and the largest of these joint shares. Round to 2.", s, "width = \ncommon = ", [("[float(v) for v in width]", "width is wrong."), ("[float(v) for v in common]", "common is wrong.")], "Add the two columns within each row before you compare the rows.", sol)
def lin(rng, d=4):
    n = rng.randint(4, 7); w = rng.sample([-4, -3, -2, 1, 2, 3, 5], d); return NP + f"w = np.array({w})\ndef f(X):\n    return X @ w\ncases = np.array({xs(rng, n, d)}, dtype=float)\nmean = np.array({[rng.randint(3, 6) for _ in range(d)]}, dtype=float)   # background means\nshares = w * (cases - mean)   # one row of shares for each case"
@code_t("limits")
def k_replace(rng):
    s = lin(rng); sol = "def move(col):\n    z = cases.copy()\n    i = np.arange(len(z))\n    z[i, col] = mean[col]\n    return round(abs(f(z) - f(cases)).mean(), 3)\ntop = move(np.argmax(abs(shares), axis=1))\nlow = move(np.argmin(abs(shares), axis=1))"
    return ask("k_replace", "The replacement test", "For each case, replace the feature whose share is furthest from 0 by its background mean. Set `top` to the mean size of the change of the prediction (without its sign). Do the same with the feature whose share is closest to 0, and set `low`. Round to 3.", s, "top = \nlow = ", [("float(top)", "top is wrong."), ("float(low)", "low is wrong.")], "z[np.arange(len(z)), col] = mean[col] replaces one feature in each row.", sol)
@code_t("limits")
def k_fixtest(rng):
    while True:
        s = lin(rng); good = "def test(cases, shares, k):\n    order = np.argsort(-abs(shares), axis=1)[:, :k]\n    z = cases.copy()\n    np.put_along_axis(z, order, mean[order], axis=1)\n    return round(abs(f(z) - f(cases)).mean(), 3)"
        bad = "def test(cases, shares, k):\n    order = np.argsort(shares, axis=1)[:, :k]\n    z = cases.copy()\n    np.put_along_axis(z, order, mean[order], axis=1)\n    return round((f(z) - f(cases)).mean(), 3)"
        # the k largest shares must be the same set for every sorting method
        if ev(s, "all(len(set(abs(r))) == len(r) for r in shares.tolist() and shares)") and ev(s + "\n" + good, "float(test(cases, shares, 1))") != ev(s + "\n" + bad, "float(test(cases, shares, 1))"): break
    return ask("k_fixtest", "Repair the replacement test", "`test(cases, shares, k)` should replace the k features with the strongest influence in each case by the background mean, and return how far the predictions move on average, without a direction, rounded to 3. A strong negative share counts as much as a strong positive one. The program gives strange numbers, even below 0. Find the faults and repair it.", s, bad, [("[float(test(cases, shares, k)) for k in (1, 2, 3)]", "test is still wrong."), ("float(test(cases[:2], shares[:2], 1))", "test is wrong for two cases.")], "Two places ignore or misuse the sign. Look at one row of shares and at the order that comes out.", good)

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
