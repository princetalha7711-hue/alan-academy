# Machine Learning lesson 24 (theory and optimisation): question templates. Answers are computed by running Python.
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
    r = fmt.format(right); num = lambda s: float(s.replace(",", "").strip("%")); w = [x for x in dict.fromkeys(fmt.format(v) for v in wrong) if num(x) != num(r)]
    lo, hi = [x for x in w if num(x) < num(r)], [x for x in w if num(x) > num(r)]; rng.shuffle(lo); rng.shuffle(hi)
    while len(lo) + len(hi) < 3: hi.append(fmt.format(num(r) * (2.5 + len(hi)) + 1))
    k = rng.randint(max(0, 3 - len(hi)), min(3, len(lo)))
    return r, lo[:k] + hi[:3 - k]
def others(o, a): return [x for i, x in enumerate(o) if i != a]
JOBS = [("a courier", "late parcels", "parcels"), ("a clinic", "missed visits", "visits"), ("a bank", "late payments", "loans"), ("a farm", "sick plants", "plants"), ("a factory", "broken parts", "parts"), ("a shop", "returned orders", "orders"), ("a bus company", "engine faults", "buses"), ("a sports club", "members who leave", "members")]

# ---------------- multiple choice ----------------
@mcq_t("risk")
def m_gap(rng):
    n, K, fail = rng.choice([200, 400, 500, 800, 1000, 2000, 5000]), rng.choice([1, 1, 10, 50, 100, 500]), rng.choice([.01, .05, .1]); g = _m.sqrt(_m.log(2 * K / fail) / (2 * n))
    r, w = near(rng, g, [g * _m.sqrt(2), g / _m.sqrt(2), g * g, g * 2, g / 2, _m.log(2 * K / fail) / _m.sqrt(2 * n) * 1.1, g * 1.7, g * .6], "{:.3f}")
    return finish(rng, "m_gap", f"{'One rule was' if K == 1 else f'{K} rules were'} fixed before the data was collected. There are {n:,} independent rows, and the promise may fail with a chance of {fail:g}. Which gap is promised? (ln({2 * K / fail:,.0f}) = {_m.log(2 * K / fail):.2f})", "", r, w, f"√({_m.log(2 * K / fail):.2f} ÷ (2 × {n:,})) = {g:.3f}.")
@mcq_t("risk")
def m_quarter(rng):
    n, f, up = rng.choice([100, 200, 300, 500, 800, 1000]), rng.choice([2, 3, 4, 5]), rng.random() < .5; g = rng.choice([.06, .12, .24])
    if up:
        r, w = near(rng, n * f * f, [n * f, n * 2 ** f if 2 ** f != f * f else n * 2 ** f + n, n * _m.sqrt(f), n * f * 2 if f != 2 else n * 3, n * f ** 3, n * f * f * 2], "{:,.0f}")
        return finish(rng, "m_quarter", f"{n:,} rows promise a gap of {g:g} for a fixed list of rules. How many rows promise a gap of {g / f:.3g}, with everything else the same?", "", r, w, f"The gap shrinks with 1 / √n. A gap {f} times smaller needs {f}² = {f * f} times the rows.")
    r, w = near(rng, g / f, [g / f / f, g / _m.sqrt(f), g, g / (2 * f), g * f / 10 if f != 1 else 1, g / f * 1.5], "{:.4f}")
    return finish(rng, "m_quarter", f"{n:,} rows promise a gap of {g:g} for a fixed list of rules. Which gap do {n * f * f:,} rows promise, with everything else the same?", "", r, w, f"{f * f} times the rows make the gap √{f * f} = {f} times smaller.")
@mcq_t("risk")
def m_union(rng):
    K, p = rng.choice([3, 4, 5, 6, 8, 12]), rng.choice([.01, .02, .03]); back = rng.random() < .5
    if back:
        t = rng.choice([.05, .1]); K = rng.choice([5, 10, 20, 25, 40, 50]); r, w = near(rng, t / K, [t, t * K, t / K ** 2, t / _m.sqrt(K), t / (2 * K), 2 * t / K], "{:.5g}")
        return finish(rng, "m_union", f"You make {K} promises, one for each of {K} rules. The chance that any of them fails should be at most {t:g}. Which chance of failure may each single promise have, by the union bound?", "", r, w, f"{t:g} ÷ {K} = {t / K:.5g}. The sum of {K} such chances is {t:g}.")
    r, w = near(rng, K * p, [p, 1 - (1 - p) ** K + .5 * p, p ** 2 * K, p / K, K * p * 1.5, (K + 2) * p, 2 * K * p], "{:.3g}")
    return finish(rng, "m_union", f"{K} promises fail with a chance of at most {p:g} each. You do not know if the failures are related. What can you say about the chance that at least one fails? It is at most:", "", r, w, f"The union bound adds the chances: {K} × {p:g} = {K * p:.3g}. It needs no independence.")
@mcq_t("risk")
def m_break(rng):
    who, what, unit = rng.choice(JOBS); K, n = rng.choice([20, 50, 200, 400]), rng.choice([600, 1500, 3000, 8000]); m = rng.choice([10, 20, 30]); a = rng.randrange(4)
    q = [f"The {K} rules were written after the team had looked at a chart of the same rows", f"The {n:,} rows are {m} repeated records for each of {n // m} {unit}", f"The rows come from last winter only, and the rule will be used all year", f"The {K} rules are very similar to each other"][a]
    o = ["The list was not fixed before the data was seen", "The rows are not independent", "The old rows and the new cases have different sources", "Nothing: the promise still holds"]
    return finish(rng, "m_break", f"For {who} that looks for {what}, a team calculates the gap for {K} rules and {n:,} rows. What is wrong with the promise? **{q}.**", "", o[a], others(o, a), ["Rules that are invented after a look at the data hide many more tries.", "Records of the same unit are alike, so they carry less information than independent rows.", "The formula speaks only about new cases from the same source.", "The union bound allows any relation between the rules. The promise is only more careful than necessary."][a])
@mcq_t("risk")
def m_code(rng):
    K, n = rng.choice([50, 120, 300, 500]), rng.choice([400, 900, 1500]); a = rng.randrange(4); f = rng.choice([.05, .01])
    L = ["best = min(rules, key=lambda r: risk(r, train))", f"gap = np.sqrt(np.log(2 * len(rules) / {f}) / (2 * len(train)))", "print('true risk at most', risk(best, train) + gap)"]
    if a == 0: L[1] = L[1].replace("2 * len(rules)", "2 * 1")
    if a == 1: L[1] = L[1].replace("np.sqrt(np.log(", "np.sqrt((").replace(") / (2", ") / (2")
    if a == 2: L[2] = "print('true risk at most', risk(best, train))"
    o = ["It treats the chosen rule as if only one had been tried", "The logarithm is missing", "It reports the training risk without the gap", "Nothing is wrong"]
    return finish(rng, "m_code", f"`rules` is a list of {K} rules, fixed in advance, and `train` has {n:,} independent rows. What is wrong with this program?", "\n".join(L), o[a], others(o, a), ["The rule was chosen among many, so all of them count.", "The number of rules sits inside a natural logarithm.", "The training risk of the chosen rule can be too low. The limit is training risk + gap.", "All rules count, the logarithm is there, and the gap is added."][a])
@mcq_t("risk")
def m_limit(rng):
    n, e = rng.choice([200, 250, 400, 500, 800, 1000]), rng.randint(20, 60); g = rng.choice([.04, .05, .06, .07, .08]); t = e / n; two = rng.random() < .5
    if two:
        r, w = near(rng, 2 * g, [g, g / 2, 4 * g, g * g, 3 * g, t, t + g], "{:.3f}")
        return finish(rng, "m_limit", f"For every rule of a list, training risk and true risk differ by at most {g:g}. You choose the rule with the lowest training risk. How much worse than the best rule of the list can its **true** risk be, at most?", "", r, w, f"The chosen rule can look better than it is by {g:g}, and the best rule can look worse by {g:g}: together {2 * g:g}.")
    r, w = near(rng, t + g, [t, g, t - g, t + 2 * g, t * (1 + g), t + g / 2, t + g * g], "{:.3f}")
    return finish(rng, "m_limit", f"The chosen rule makes {e} errors on {n} training rows. The promised gap for the whole list is {g:g}. With the promised confidence, what is the highest true risk?", "", r, w, f"{e} ÷ {n} = {t:.3f}, plus the gap {g:g}.")

@mcq_t("capacity")
def m_patterns(rng):
    n, k = rng.randint(4, 12), rng.choice(["t", "i"]); v = n + 1 if k == "t" else n * (n + 1) // 2 + 1
    r, w = near(rng, v, [n, n + 2, 2 * n, 2 ** n, n * (n - 1) // 2, n * (n + 1) // 2, n * n, n * (n + 1) // 2 + 1, n + 1], "{:.0f}")
    return finish(rng, "m_patterns", f"How many different patterns of yes and no can {'a threshold `yes if x > t`' if k == 't' else 'an interval `yes if low < x < high`'} give to {n} different points on a line?", "", r, w, f"The cut can lie in {n} + 1 places." if k == "t" else f"One pattern without yes, and one for each run of neighbours: {n} × {n + 1} ÷ 2 + 1.")
@mcq_t("capacity")
def m_vc(rng):
    d = rng.randint(3, 60); q, v = rng.choice([(f"linear rules with a bias on {d} columns", d + 1)] * 5 + [("thresholds `yes if x > t`", 1), ("intervals `yes if low < x < high`", 2), ("straight lines in the plane", 3)])
    r, w = near(rng, v, [v - 1, v + 1, 2 * v, v + 2, 2 * v + 1, max(v // 2, 0)], "{:.0f}")
    return finish(rng, "m_vc", f"What is the VC dimension of {q}?", "", r, w, "For linear rules it is the number of columns plus 1. A threshold has 1, and an interval has 2.")
@mcq_t("capacity")
def m_imposs(rng):
    n = 4; x = sorted(rng.sample(range(1, 40), n)); k = rng.choice(["t", "i"]); T = lambda p: ", ".join("yes" if v else "no" for v in p)
    P = [tuple(bool(i >> j & 1) for j in range(n)) for i in range(2 ** n)]; ones = lambda p: [j for j in range(n) if p[j]]
    ok = lambda p: (not ones(p) or ones(p) == list(range(ones(p)[0], ones(p)[-1] + 1))) and (k == "i" or not ones(p) or ones(p)[-1] == n - 1)
    r = T(rng.choice([p for p in P if not ok(p)])); w = [T(p) for p in rng.sample([p for p in P if ok(p)], 3)]
    return finish(rng, "m_imposs", f"The points are {', '.join(map(str, x))}. Which pattern can {'the threshold `yes if x > t`' if k == 't' else 'an interval `yes if low < x < high`'} **not** give them, in this order?", "", r, w, "A threshold says yes to all points on the right of the cut." if k == "t" else "An interval says yes to one run of neighbours. A no between two yes is impossible.")
@mcq_t("capacity")
def m_finite(rng):
    e = rng.randint(3, 12); K = 2 ** e + rng.choice([0, 0, rng.randint(1, 2 ** e - 1)]); r, w = near(rng, e, [e - 1, e + 1, e + 2, 2 * e, K, K // 2, e - 2], "{:,.0f}")
    return finish(rng, "m_finite", f"A family contains exactly {K:,} rules. What is the largest number of points that it could possibly shatter?", "", r, w, f"D points have 2^D patterns, and each needs its own rule. 2^{e} = {2 ** e:,} is not above {K:,}, but 2^{e + 1} is.")
@mcq_t("capacity")
def m_bound(rng):
    b, t = round(rng.uniform(.5, 1.6), 2), round(rng.uniform(.01, .06), 3); m = rng.choice(["logistic regression", "linear SVM", "linear rule"]); n = rng.choice([300, 800, 2000]); hi = b >= 1
    r = "It says nothing here, because an error rate is never above 1" if hi else "The real gap may be much smaller: this is a worst case"
    w = [f"The model will be wrong for {min(b, 1):.0%} of the new cases", "The formula is wrong, because the test set shows another number", "The model needs more columns, so that the promised gap becomes smaller"]
    return finish(rng, "m_bound", f"For a {m} on {n:,} rows, the VC formula gives a gap of {b}. A test set shows a gap of {t}. How do you read the {b}?", "", r, w, "A bound must hold for every source of data. It is a limit, not an estimate. More columns raise the VC dimension and the bound.")
@mcq_t("capacity")
def m_double(rng):
    n = rng.choice([50, 80, 100, 150, 200, 400]); s = [n // 10, n // 3, n, n * 4, n * 40]; e = [round(rng.uniform(1.8, 2.4), 2), round(rng.uniform(1.2, 1.6), 2), round(rng.uniform(20, 90), 1), round(rng.uniform(1.05, 1.18), 2), round(rng.uniform(.7, .95), 2)]; tr = [round(e[0] * .9, 2), round(e[1] * .6, 2), 0.0, 0.0, 0.0]
    code = "columns   training error   error on new rows\n" + "\n".join(f"{a:7,} {b:14.2f} {c:14.2f}" for a, b, c in zip(s, tr, e)); a = rng.randrange(3)
    q = [f"Why is the error so high with {n} columns?", f"What does the table say about the model with {n * 40:,} columns?", "What is this shape of the error on new rows called?"][a]
    r = ["The model just fits every row, with very large weights", "It fits every training row and still does best on new rows", "Double descent"][a]
    w = [["The model is too simple to describe the training rows", "The training was stopped before it reached the lowest error", "The new rows come from another source"], ["Its training error of 0 proves that it is useless", "Its low error shows that it has a VC dimension near 0", "It is worse than the model with the fewest columns"], ["The noise floor", "The union bound", "Shattering"]][a]
    return finish(rng, "m_double", f"A least-squares model with random columns was trained on {n} rows. When many solutions fit, the one with the smallest weights is taken. {q}", code, r, w, "The peak lies where columns = rows. Beyond it, many solutions fit, and small weights give a calm curve.")
@mcq_t("capacity")
def m_proof(rng):
    D = rng.randint(2, 9); a = rng.randrange(4)
    q = [f"We found one set of {D} points that gets all patterns.", f"We found one set of {D + 1} points that does not get all patterns.", f"One set of {D} points gets all patterns, and no set of {D + 1} points does.", f"No set of {D + 1} points gets all patterns."][a]
    o = [f"It is at least {D}", "Nothing certain", f"It is exactly {D}", f"It is at most {D}"]
    return finish(rng, "m_proof", f"**{q}** What follows for the VC dimension of this family?", "", o[a], others(o, a), "One shattered set gives a lower limit. An upper limit needs a proof for all sets of the next size.")

@mcq_t("convex")
def m_rate(rng):
    e = sorted(rng.sample([.2, .5, 1, 2, 4, 5, 8, 10, 16, 20, 25, 40, 50, 80, 100], 3)); r, w = near(rng, 2 / e[2], [1 / e[2], 2 / e[0], 2 / e[1], 4 / e[2], 2 / sum(e) if 2 / sum(e) else 1, .5 / e[2], e[2] / 2, 3 / e[2]], "{:.3g}")
    return finish(rng, "m_rate", f"The curvature matrix of a squared loss has the eigenvalues {', '.join(f'{v:g}' for v in e)}. Below which learning rate does gradient descent settle at the minimum?", "", r, w, f"2 ÷ λmax = 2 ÷ {e[2]:g} = {2 / e[2]:.3g}. The steepest direction decides.")
@mcq_t("convex")
def m_factor(rng):
    c, k = rng.choice([2, 4, 5, 8, 10]), rng.choice([-.8, -.5, -.2, .2, .4, .5, .8, -1.2, -1.5]); rate = (1 - k) / c; t = rng.choice([2, 3]); w0 = rng.choice([1, 2, 5, 10]); v = w0 * k ** t
    r, w = near(rng, v, [w0 * k, -v, w0 * (1 - rate * c * t), w0 * (1 - rate) ** t, w0 * k ** (t + 1), w0 * abs(k) ** (t - 1), w0 - rate * c * t], "{:.3g}")
    return finish(rng, "m_factor", f"The loss is {c} × w² ÷ 2, so its slope is {c} × w. Gradient descent starts at w = {w0} with the learning rate {rate:.3g}. What is w after {t} steps?", "", r, w, f"Each step multiplies w by 1 − {rate:.3g} × {c} = {k:g}. So w = {w0} × ({k:g})^{t} = {v:.3g}.")
@mcq_t("convex")
def m_behave(rng):
    c = rng.choice([2, 4, 5, 10, 20, 50]); a = rng.randrange(4); s = [rng.uniform(.2, .7), rng.uniform(1.3, 1.8), 2, rng.uniform(2.2, 3)][a]; rate = float(f"{s / c:.3g}")
    o = ["It moves to the bottom from one side", "It jumps over the bottom, but the distance shrinks", "It jumps between two points for ever", "It moves further away with each step"]
    return finish(rng, "m_behave", f"A loss has one weight and the curvature {c} everywhere. What does the weight do with the learning rate {rate:g}?", "", o[a], others(o, a), f"The factor of each step is 1 − {rate:g} × {c} = {1 - rate * c:.2f}.")
@mcq_t("convex")
def m_kappa(rng):
    lo, k = rng.choice([.1, .2, .5, 1, 2, 4]), rng.choice([4, 9, 16, 25, 40, 100, 250]); mid = lo * rng.choice([1.5, 2, 3]); e = [lo * k, mid, lo]; rng.shuffle(e); r, w = near(rng, k, [k / 2, 2 * k, _m.sqrt(k), k * lo + .5, k - 1, lo * k / mid, k * k, k + lo * 3], "{:.4g}")
    return finish(rng, "m_kappa", f"A curvature matrix has the eigenvalues {', '.join(f'{v:g}' for v in e)}. What is its condition number?", "", r, w, f"Largest ÷ smallest = {lo * k:g} ÷ {lo:g} = {k}.")
@mcq_t("convex")
def m_chord(rng):
    x, d = rng.randint(-5, 4), rng.choice([2, 4, 6]); f0, f1 = rng.randint(2, 20), rng.randint(2, 20); h = (f0 + f1) / 2; bad = rng.random() < .5; fm = round(h + (rng.uniform(.6, 3) if bad else -rng.uniform(.6, 3)), 1)
    o = ["The loss is certainly not convex", "The loss may be convex, but three points do not prove it", "The loss is certainly convex, because one chord was tested", f"The lowest point lies exactly at w = {x + d // 2}"]
    return finish(rng, "m_chord", f"A loss is {f0} at w = {x} and {f1} at w = {x + d}. At w = {x + d // 2} it is {fm}. What follows?", "", o[0 if bad else 1], others(o, 0 if bad else 1), f"Half way the chord has the value {h:g}. A value above it disproves convexity. A value below it proves nothing, because other chords were not tested.")
@mcq_t("convex")
def m_remedy(rng):
    a = rng.randrange(4); k = rng.choice([800, 5000, 20000, 90000]); C = rng.choice([("income in euros", "age in years"), ("distance in metres", "number of stops"), ("cell count in thousands", "temperature"), ("floor area", "number of people")])
    q = [f"Columns: {C[0]} and {C[1]}, both raw. Condition number {k:,}. The loss falls very slowly.", f"All columns are scaled. Two of them are {C[0]} and almost the same value from a second source. Condition number {k:,}. The loss falls very slowly.", f"The columns are scaled, κ is {rng.choice([2, 3, 4])}. The loss goes {rng.randint(3, 9)}, {rng.randint(20, 40)}, {rng.randint(200, 500)}, {rng.randint(3000, 9000):,}.", f"A small neural network ends with loss {rng.uniform(.5, .9):.2f} from one start and {rng.uniform(.1, .3):.2f} from another. The slope is 0 both times."][a]
    o = ["Scale the columns", "Remove one of the related columns, or add a ridge penalty", "Lower the learning rate", "Train from several starting points and keep the best"]
    return finish(rng, "m_remedy", f"Which remedy fits best? **{q}**", "", o[a], others(o, a), ["Different units make the valley narrow.", "Scaling does not remove a relation between columns.", "A loss that grows in each step means a rate above 2 ÷ λmax.", "The loss is not convex, so the start decides which minimum is reached."][a])
@mcq_t("convex")
def m_ridge(rng):
    lo, hi = rng.choice([.01, .02, .05, .1]), rng.choice([2, 4, 6, 8]); al = rng.choice([.2, .5, 1, 2]); v = (hi + 2 * al) / (lo + 2 * al); r, w = near(rng, v, [hi / lo, (hi + al) / (lo + al), hi / (lo + 2 * al), hi / (2 * al), v * 2, v + 1.5, hi / lo / (2 * al)], "{:.3g}")
    return finish(rng, "m_ridge", f"The curvature matrix of a loss has the largest eigenvalue {hi:g} and the smallest {lo:g}. You add the penalty {al:g} × w² for every weight. What is the new condition number?", "", r, w, f"The penalty adds 2 × {al:g} = {2 * al:g} to each eigenvalue: ({hi:g} + {2 * al:g}) ÷ ({lo:g} + {2 * al:g}) = {v:.3g}.")

@mcq_t("sgd")
def m_spread(rng):
    B, f, s = rng.choice([4, 10, 16, 25, 50]), rng.choice([2, 3, 4, 5]), rng.choice([.6, 1.2, 1.8, 2.4, 6]); r, w = near(rng, s / f, [s / f / f, s, s / _m.sqrt(f), s * f, s / (2 * f), s / f * 1.5], "{:.3g}")
    return finish(rng, "m_spread", f"With random batches of {B} rows, the slope has a spread of {s:g}. What spread do you expect with batches of {B * f * f} rows?", "", r, w, f"The batch is {f * f} times larger, so the spread is √{f * f} = {f} times smaller.")
@mcq_t("sgd")
def m_sched(rng):
    s, t0, k = rng.choice([.1, .2, .3, .5, 1, 2]), rng.choice([10, 20, 50, 100]), rng.choice([1, 3, 4, 9, 19]); t = t0 * k; r, w = near(rng, s / (1 + k), [s / k if k > 1 else s, s / t, s * (1 - 1 / (1 + k)) * 1.01, s / _m.sqrt(1 + k), s / (1 + t), s / (2 + k), s * .9], "{:.3g}")
    return finish(rng, "m_sched", f"A schedule uses the learning rate {s:g} ÷ (1 + t ÷ {t0}). What is the rate at step t = {t}?", "", r, w, f"1 + {t} ÷ {t0} = {1 + k}, and {s:g} ÷ {1 + k} = {s / (1 + k):.3g}.")
@mcq_t("sgd")
def m_memory(rng):
    b = rng.choice([.5, .8, .9]); g = [rng.choice([-4, -3, -2, 2, 3, 4, 5]) for _ in range(3)]; u = 0; H = []
    for v in g: u = b * u + v; H.append(u)
    r, w = near(rng, u, [sum(g), sum(g) / 3, g[2], H[1], u * (1 - b), b * (H[1] + g[2]), u + g[0], b * u], "{:.4g}")
    return finish(rng, "m_memory", f"Momentum uses beta = {b}, and its memory u starts at 0. The slopes of three steps are {g[0]}, {g[1]} and {g[2]}. What is u after the third step?", "", r, w, f"u is {H[0]:g}, then {H[1]:.4g}, then {b} × {H[1]:.4g} + ({g[2]}) = {u:.4g}.")
@mcq_t("sgd")
def m_long(rng):
    b, rate, g = rng.choice([.5, .8, .9, .95]), rng.choice([.001, .01, .02, .1]), rng.choice([2, 3, 4, 5]); v = rate * g / (1 - b); r, w = near(rng, v, [rate * g, rate * g * b, rate * g * (1 + b), rate * g * (1 - b), rate / (1 - b), v * 2, v * 1.5], "{:.3g}")
    return finish(rng, "m_long", f"On a long, even slope of {g}, you use momentum with beta = {b} and the learning rate {rate:g}. How long is each step in the end?", "", r, w, f"The memory reaches {g} ÷ (1 − {b}) = {g / (1 - b):g}. Times {rate:g} this is {v:.3g}.")
@mcq_t("sgd")
def m_mlimit(rng):
    b, L = rng.choice([.5, .8, .9]), rng.choice([4, 10, 20, 25, 40, 50, 100]); v = (2 + 2 * b) / L; r, w = near(rng, v, [2 / L, 2 / L / (1 - b), 2 * b / L, 1 / L, (2 - 2 * b) / L, 4.4 / L], "{:.3g}")
    return finish(rng, "m_mlimit", f"The largest eigenvalue of the curvature matrix is {L}. Up to which learning rate does descent with momentum (beta = {b}) settle, if all rows are used in each step?", "", r, w, f"(2 + 2 × {b}) ÷ {L} = {v:.3g}. Without momentum the limit is {2 / L:.3g}.")
@mcq_t("sgd")
def m_symptom(rng):
    a = rng.randrange(4); L = round(rng.uniform(.2, .6), 2); B = rng.choice([8, 16, 32]); q = [f"The loss falls fast to about {L}. Then it moves up and down between {L - .03:.2f} and {L + .04:.2f} for {rng.randint(10, 40)} epochs. The rate is constant.", f"The loss is infinite after {rng.randint(5, 30)} steps with batches of {B}.", f"With all rows in each step, the loss on a table with κ = {rng.choice([500, 2000, 9000])} falls without jumps, but extremely slowly. The rate is at its limit.", f"You added momentum 0.9 to a well-tuned SGD with batches of {B} and kept the rate. Now the loss is much less steady."][a]
    o = ["Noise floor: let the learning rate fall", "The rate is above the limit: lower it a lot", "Narrow valley: add momentum", "The long-run steps are ten times longer: lower the rate"]
    if a in (1, 3): o[4 - a] = "The batches are too large: use fewer rows for each step"
    return finish(rng, "m_symptom", f"What is the best explanation and answer? **{q}**", "", o[a], others(o, a), ["Close to the bottom only the noise of the batches is left. Shorter steps make it smaller.", "Steps that grow without limit are a sign of a rate above 2 ÷ λmax.", "Momentum adds up the small slopes along the valley.", "The memory reaches slope ÷ (1 − 0.9)."][a])
@mcq_t("sgd")
def m_sgdbug(rng):
    a = rng.randrange(4); b, r0, B = rng.choice([.8, .9]), rng.choice([.1, .05, .02]), rng.choice([20, 32, 50]); L = ["w, u, t = np.zeros(d), np.zeros(d), 0", "for epoch in range(epochs):", "    order = rng.permutation(n)", f"    for i in range(0, n, {B}):", f"        rows = order[i:i + {B}]", f"        u = {b} * u + slope(w, X[rows], y[rows])", f"        w = w - {r0} / (1 + t / 100) * u", "        t = t + 1"]
    if a == 0: L[4] = f"        rows = order[:{B}]"
    if a == 1: L[5] = f"        u = {b} * slope(w, X[rows], y[rows])"
    if a == 2: L[6] = f"        w = w + {r0} / (1 + t / 100) * u"
    if a == 3: L[7] = "        t = 0"
    o = ["Most rows are never used in an epoch", "The old slopes are forgotten", "The weights move uphill", "The learning rate never falls"]
    return finish(rng, "m_sgdbug", "This program should run SGD with momentum and a falling learning rate. What is wrong?", "\n".join(L), o[a], others(o, a), ["The batch must start at position i, not always at 0.", "The memory needs beta times the old memory, plus the new slope.", "The step goes against the slope, so it needs a minus.", "The step counter must grow, or 1 + t / 100 stays 1."][a])

@mcq_t("adam")
def m_slope(rng):
    k = rng.choice(["log", "sq"]); x = rng.choice([-3, -2, 2, 3, 4, 5])
    if k == "log":
        p, y = rng.choice([.1, .2, .3, .4, .6, .7, .8, .9]), rng.choice([0, 1]); v = (p - y) * x; q = f"A row has the feature x = {x}, the outcome y = {y} and the predicted chance p = {p}. What is the slope of its **log loss** for the weight of x?"; w_ = [-v, p * x, p - y, 2 * v, p * (1 - p) * x, v * p, (1 - p) * x]; why = f"(p − y) × x = ({p} − {y}) × {x} = {v:.3g}."
    else:
        z, y = rng.randint(2, 20), rng.randint(2, 20); y = y + 1 if y == z else y; v = 2 * (z - y) * x; q = f"A row has the feature x = {x}, the outcome y = {y} and the prediction {z}. What is the slope of its **squared loss** for the weight of x?"; w_ = [-v, v / 2, 2 * (z - y), (z - y) ** 2, 2 * z * x, (z - y) ** 2 * x, -v / 2]; why = f"2 × (prediction − y) × x = 2 × ({z - y}) × {x} = {v}."
    r, w = near(rng, v, w_, "{:.3g}"); return finish(rng, "m_slope", q, "", r, w, why)
@mcq_t("adam")
def m_adagrad(rng):
    g, rate, t = rng.choice([2, 3, 5, 8, 20]), rng.choice([.1, .2, .5, 1]), rng.choice([4, 9, 16, 25, 100]); v = rate / _m.sqrt(t); r, w = near(rng, v, [rate, rate / t, rate * g / t, rate * g / _m.sqrt(t), rate / g / _m.sqrt(t), v * 1.4, v / 2], "{:.3g}")
    return finish(rng, "m_adagrad", f"The slope of a weight is {g} in every step. AdaGrad uses the rate {rate:g}. How long is step number {t}, if tiny is ignored?", "", r, w, f"s = {t} × {g}², and its root is {_m.isqrt(t)} × {g}. The step is {rate:g} × {g} ÷ {_m.isqrt(t) * g} = {v:.3g}.")
@mcq_t("adam")
def m_first(rng):
    g, rate, w0 = rng.choice([-800, -50, -6, -.4, .3, 5, 40, 700]), rng.choice([.001, .01, .1, .2]), rng.choice([1, 2, 5, -3]); s = 1 if g > 0 else -1; v = w0 - rate * s
    r, w = near(rng, v, [w0 + rate * s, w0 - .1 * rate * s, w0 - rate * s * 2, w0 - rate * s * .5, w0, w0 - rate * s * 3, w0 + rate * s * 2], "{:.6g}")
    return finish(rng, "m_first", f"A weight is {w0}, and its first slope is {g:g}. Adam uses the rate {rate:g}, with the usual settings. What is the weight after the first step (tiny is ignored)?", "", r, w, f"After the correction, the first step is the rate times the sign of the slope: {w0} − ({s * rate:g}) = {v:.6g}.")
@mcq_t("adam")
def m_fairavg(rng):
    g1, g2 = rng.choice([-6, -4, 2, 4, 6, 8]), rng.choice([-5, -3, 1, 3, 5, 7, 10]); a = .9 * .1 * g1 + .1 * g2; v = a / .19; r, w = near(rng, v, [a, a / .81, .9 * g1 + .1 * g2, a / .1, .1 * g1 + .9 * g2, .9 * g1 + g2, -v], "{:.3g}")
    return finish(rng, "m_fairavg", f"Adam's average slope starts at 0, with beta1 = 0.9. The first two slopes are {g1} and {g2}. What is the average after two steps, **after** the correction of the start?", "", r, w, f"a = 0.9 × {.1 * g1:.2g} + 0.1 × {g2} = {a:.3g}. Divided by 1 − 0.9² = 0.19 it is {v:.3g}.")
@mcq_t("adam")
def m_choose(rng):
    who, what, unit = rng.choice(JOBS); n, d = rng.choice([2000, 5000, 20000]), rng.choice([15, 40, 90]); a = rng.randrange(4); q = [f"a logistic regression with {d} scaled columns and {n:,} rows, all in memory", f"a straight line for a number, with {rng.randint(3, 9)} columns and {n:,} rows", f"a neural network with {d * 10} rare yes/no columns that stay unscaled, and {rng.randint(3, 9)} million rows", f"weight decay that shrinks every weight by the same share, in a network that is already trained with Adam"][a]
    o = ["L-BFGS", "The direct solution (normal equation)", "Adam with mini-batches", "AdamW"]; w = others(o, a)
    if a == 0: w = ["One pass of plain SGD", "Adam with batches of one row", "AdaGrad without tuning"]
    if a == 1: w = ["AdamW with a warm-up", "Adam with batches of one row", "Momentum with beta 0.99"]
    if a == 2: w = ["The direct solution (normal equation)", "L-BFGS on all rows", "Plain SGD with one fixed rate"]
    if a == 3: w = ["Adam with a penalty added to the loss", "AdaGrad", "Adam with a larger beta2"]
    return finish(rng, "m_choose", f"{who[0].upper() + who[1:]} predicts {what}. What is the best first choice for **{q}**?", "", o[a], w, ["The loss is smooth and convex, and all rows fit into memory. L-BFGS needs no learning rate.", "With few columns, the squared loss is solved in one calculation.", "Too many rows for full passes, and rare columns need longer steps for their weights.", "Only the decoupled decay is not divided by the memory of the squared slopes."][a])
@mcq_t("adam")
def m_fair(rng):
    a = rng.randrange(4); l = rng.uniform(.3, .5); g = [.03, .03, .001, .04][a]; n = rng.choice([20, 40, 60]); seeds = [5, 1, 5, 5][a]; T = [(1, n), (n, n), (n, n), (n, n)][a]; E = [(10, 10), (10, 10), (10, 10), (5, 50)][a]
    code = "method   rates tried   seeds   passes   loss on new rows\n" + "\n".join(f"{m:<8} {t:>8} {seeds:>9} {e:>7} {v:>12.3f}{'' if a == 1 else f' ± {s:.3f}'}" for m, t, e, v, s in [("SGD", T[0], E[0], l + g, .004), ("Adam", T[1], E[1], l, .004)])
    o = ["SGD was not tuned", "One seed cannot show if the gain is luck", "The gain is smaller than the spread between the seeds", "Adam had more passes over the data"]
    return finish(rng, "m_fair", "A report recommends to replace SGD by Adam. What is the main objection? (± is the standard deviation between the seeds.)", code, o[a], others(o, a), ["A single standard rate can be far from the best one. Give both the same number of tries.", "Repeat with several seeds and compare the difference with the spread.", "A difference of 0.001 against a spread of 0.004 can be luck.", "Compare after equal work."][a])
@mcq_t("adam")
def m_adambug(rng):
    a = rng.randrange(4); r = rng.choice([.001, .003, .01, .02, .05]); L = ["for t in range(1, steps + 1):", "    g = slope(w)", "    a = 0.9 * a + 0.1 * g", "    s = 0.999 * s + 0.001 * g ** 2", "    a_fair, s_fair = a / (1 - 0.9 ** t), s / (1 - 0.999 ** t)", f"    w = w - {r} * a_fair / (np.sqrt(s_fair) + 1e-8)"]
    if a == 0: L[4] = "    a_fair, s_fair = a, s"
    if a == 1: L[5] = f"    w = w - {r} * a_fair / (s_fair + 1e-8)"
    if a == 2: L[3] = "    s = 0.999 * s + 0.001 * g"
    if a == 3: L[1] = "    g = slope(w) + 0.01 * w      # weight decay, as in AdamW"
    o = ["The averages are not corrected for their start at 0", "The square root is missing", "The second memory holds slopes, not squared slopes", "The decay goes through the scaling, so this is not AdamW"]
    return finish(rng, "m_adambug", "`a` and `s` start at 0. What is wrong in this program?", "\n".join(L), o[a], others(o, a), ["Divide a by 1 − 0.9^t and s by 1 − 0.999^t.", "Divide by the root of the average squared slope, or the step has the wrong size.", "The second average needs g squared. A negative value would break the root.", "AdamW subtracts rate × decay × w directly from the weight."][a])

# ---------------- coding ----------------
@code_t("risk")
def k_gap(rng):
    q = [(rng.choice([1, 5, 40, 300]), rng.choice([150, 600, 2500]), rng.choice([.01, .05, .1])) for _ in range(4)]; sol = "def gap(K, n, fail):\n    return math.sqrt(math.log(2 * K / fail) / (2 * n))"
    return task("k_gap", "The promised gap", "Write `gap(K, n, fail)`: the gap between training risk and true risk that Hoeffding's inequality and the union bound promise for all K fixed rules at once. There are n independent rows, and the promise may fail with probability `fail`. Do not round.", "import math", "def gap(K, n, fail):\n    pass", [[f"[round(float(gap(*q)), 5) for q in {q}]", after("import math", sol, f"[round(gap(*q), 5) for q in {q}]"), "gap is wrong."]], "Give each rule the share fail / K, then solve 2·e^(−2·n·gap²) = fail / K for the gap", sol)
@code_t("risk")
def k_rows(rng):
    q = [(rng.choice([1, 20, 150, 700]), rng.choice([.02, .03, .05, .08]), rng.choice([.01, .05, .1])) for _ in range(4)]; sol = "def rows(K, gap, fail):\n    return math.ceil(math.log(2 * K / fail) / (2 * gap ** 2))"
    return task("k_rows", "How many rows do we need?", "Write `rows(K, gap, fail)`: the smallest whole number of independent rows for which the promise of this topic holds: with probability 1 − `fail`, all K fixed rules have a true risk within `gap` of their training risk.", "import math", "def rows(K, gap, fail):\n    pass", [[f"[int(rows(*q)) for q in {q}]", after("import math", sol, f"[rows(*q) for q in {q}]"), "rows is wrong."]], "Solve the formula of the gap for n and round up with math.ceil", sol)
@code_t("risk")
def k_best(rng):
    while True:
        n = rng.choice([40, 60, 80]); sd = rng.randint(1, 9999); K = sorted(rng.sample(range(5, 95, 5), rng.randint(5, 9))); setup = NP + f"rng = np.random.default_rng({sd})\nkm = rng.integers(1, 100, {n})\nlate = rng.random({n}) < 0.1 + 0.6 * (km > {rng.choice([40, 50, 60])})\nlimits = {K}      # fixed before the data was seen"
        sol = "risks = [float(np.mean((km > t) != late)) for t in limits]\nlowest = min(risks)\nbest = limits[risks.index(lowest)]\nworst_case = lowest + float(np.sqrt(np.log(2 * len(limits) / 0.05) / (2 * len(km))))"
        if after(setup, sol, "risks.count(lowest)") == 1: break
    return task("k_best", "Choose a rule and state its limit", "Each number t in `limits` is a rule: \"late if km > t\". Set `best` to the limit with the lowest training risk, `lowest` to this risk, and `worst_case` to the highest true risk that you must expect for the chosen rule, with 95% confidence for the whole list. Do not round.", setup, "best = \nlowest = \nworst_case = ", [["int(best)", after(setup, sol, "best"), "best is wrong."], ["round(float(lowest), 5)", after(setup, sol, "round(lowest, 5)"), "lowest is wrong."], ["round(float(worst_case), 5)", after(setup, sol, "round(worst_case, 5)"), "worst_case is wrong: all rules of the list count."]], "np.mean((km > t) != late) is the training risk; add the gap for len(limits) rules", sol)
@code_t("risk")
def k_fixsim(rng):
    n, K, r, g = rng.choice([50, 80, 100]), rng.choice([10, 20, 40]), rng.choice([.2, .3, .4]), rng.choice([.12, .15]); setup = NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\nwrong = rng.binomial({n}, {r}, (4000, {K}))      # errors on {n} rows: 4000 repeats, {K} rules\ntrue_risk, gap = {r}, {g + .001}"
    bad = f"distance = wrong / {n} - true_risk\nlargest = distance.max(axis=0)\nshare = np.mean(largest > gap)\nlimit = min(1, 2 * np.exp(-2 * {n} * gap ** 2))"; good = f"distance = np.abs(wrong / {n} - true_risk)\nlargest = distance.max(axis=1)\nshare = np.mean(largest > gap)\nlimit = min(1, 2 * {K} * np.exp(-2 * {n} * gap ** 2))"
    return task("k_fixsim", "Repair the simulation", f"`share` should be the share of the 4,000 repeats in which **at least one** of the {K} rules has a training risk more than `gap` away from the true risk, above or below. `limit` should be the limit for this share from Hoeffding's inequality and the union bound (never above 1). The program has three mistakes. Correct them.", setup, bad, [["round(float(share), 6)", after(setup, good, "round(float(share), 6)"), "share is wrong."], ["round(float(limit), 6)", after(setup, good, "round(float(limit), 6)"), "limit is wrong."]], "Think about the sign of the distance, the direction of max, and the number of rules", good)

@code_t("capacity")
def k_count(rng):
    n, K = rng.choice([2, 2, 3, 4, 5]), rng.choice([8, 15, 30]); setup = NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\nrules = rng.normal(size=({K}, 2)).round(2)      # each row: a, b\nx = np.array({sorted(rng.sample(range(-9, 10), n))})"
    sol = "answers = rules[:, [0]] * x + rules[:, [1]] > 0\nseen = {tuple(row) for row in answers.tolist()}\npatterns = len(seen)\nshattered = patterns == 2 ** len(x)"
    return task("k_count", "Count patterns, not rules", "Each row `a, b` of `rules` is a rule: yes if a × x + b > 0. Set `patterns` to the number of **different** yes/no patterns that these rules give to the points in `x`, and `shattered` to `True` if this list of rules shatters the points, otherwise `False`.", setup, "patterns = \nshattered = ", [["int(patterns)", after(setup, sol, "patterns"), "patterns is wrong: count each pattern once."], ["bool(shattered)", after(setup, sol, "bool(shattered)"), "shattered is wrong."]], "Turn the answers of each rule into a tuple and put the tuples into a set", sol)
@code_t("capacity")
def k_interval(rng):
    Q = []
    for i in range(6):
        n = rng.randint(3, 6); x = rng.sample(range(1, 50), n)
        if i % 2: lo, hi = sorted(rng.sample(range(0, 51), 2)); y = [lo <= v <= hi for v in x]
        else: y = [rng.random() < .5 for _ in x]
        Q.append((x, y))
    sol = "def possible(x, yes):\n    inside = [v for v, a in zip(x, yes) if a]\n    if not inside:\n        return True\n    return not any(min(inside) < v < max(inside) for v, a in zip(x, yes) if not a)"
    return task("k_interval", "Can an interval do it?", "Write `possible(x, yes)`. `x` is a list of different numbers in **any order**, and `yes` a list of `True` and `False`. Return `True` if some interval holds exactly the points with `True`, otherwise `False`. A pattern without any `True` is possible.", "", "def possible(x, yes):\n    pass", [[f"[bool(possible(x, yes)) for x, yes in {Q}]", ev("\n" + sol, f"[possible(x, yes) for x, yes in {Q}]"), "possible is wrong."], ["bool(possible([5, 1, 9], [False, True, True]))", False, "A point without yes lies between two with yes."], ["bool(possible([5, 1, 9], [True, True, False]))", True, "The order in the list does not matter."]], "Take the smallest and the largest yes point. Does a no point lie between them?", sol)
@code_t("capacity")
def k_vcneed(rng):
    f, g, D = rng.choice([.01, .05, .1]), rng.choice([.1, .15, .2]), rng.choice([2, 3, 5, 8]); sol = f"n = 100\nwhile math.sqrt(8 / n * math.log(4 * ((2 * n) ** D + 1) / fail)) > target:\n    n += 100"; setup = f"import math\nD, fail, target = {D}, {f}, {g}"
    return task("k_vcneed", "Rows for a VC promise", "One form of the VC bound is gap = √(8 ÷ n × ln(4 × ((2n)^D + 1) ÷ fail)). Try n = 100, 200, 300, ... and set `n` to the first of these for which the gap is **at most** `target`.", setup, "n = ", [["int(n)", after(setup, sol, "n"), "n is wrong."]], "A while loop: raise n by 100 as long as the gap is above the target", sol)
@code_t("capacity")
def k_fixwidth(rng):
    n = rng.choice([20, 25, 30]); s = [5, n, n * 10]; setup = NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\nX, X_new = rng.normal(size=({n}, 3)), rng.normal(size=(200, 3))\ny, y_new = np.sin(2 * X[:, 0]) + X[:, 1], np.sin(2 * X_new[:, 0]) + X_new[:, 1]\nparts = [(rng.normal(size=(3, s)), rng.normal(size=s)) for s in {s}]"
    bad = "errors = []\nfor W, b in parts:\n    F = np.maximum(X @ W + b, 0)\n    F_new = np.maximum(X_new @ W, 0)\n    w = np.linalg.lstsq(F_new, y_new, rcond=None)[0]\n    errors.append(np.mean(F_new @ w - y_new) ** 2)"; good = "errors = []\nfor W, b in parts:\n    F = np.maximum(X @ W + b, 0)\n    F_new = np.maximum(X_new @ W + b, 0)\n    w = np.linalg.lstsq(F, y, rcond=None)[0]\n    errors.append(np.mean((F_new @ w - y_new) ** 2))"
    return task("k_fixwidth", "Repair the width experiment", "For each pair `(W, b)` in `parts`, the program makes bent columns, fits a least-squares model on the training rows, and should store the **mean squared error on the new rows** in `errors`. It has three mistakes. Correct them.", setup, bad, [["[float(f'{e:.4g}') for e in errors][0]", after(setup, good, "[float(f'{e:.4g}') for e in errors][0]"), "The first error is wrong."], ["[round(float(e), 4) for e in errors][2]", after(setup, good, "[round(float(e), 4) for e in errors][2]"), "The last error is wrong."]], "New rows need the same columns as the training rows, and they may not take part in the fit", good)

@code_t("convex")
def k_limit(rng):
    n, d = rng.choice([30, 50, 80]), rng.choice([2, 3, 4]); kind = rng.choice(["squared", "log"]); setup = NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\nX = rng.normal(size=({n}, {d})) * {rng.sample([1, 2, 3, 5, 8], d)}"
    sol = f"A = np.column_stack([np.ones(len(X)), X])\nH = {'2 * A.T @ A / len(X)' if kind == 'squared' else 'A.T @ A / (4 * len(X))'}\nlimit = float(2 / np.linalg.eigvalsh(H).max())"
    return task("k_limit", "The limit of the learning rate", f"A linear model with a **bias** is trained on `X` by gradient descent with all rows. The loss is the mean {'squared' if kind == 'squared' else 'log'} loss. Set `limit` to the {'limit of the learning rate' if kind == 'squared' else 'limit of the learning rate that is guaranteed to be safe'}. Do not round.", setup, "limit = ", [["float(f'{limit:.5g}')", after(setup, sol, "float(f'{limit:.5g}')"), "limit is wrong. Did you include the column of ones?"]], "Build the curvature matrix with a column of ones, then take 2 ÷ its largest eigenvalue. For the log loss, p(1 − p) is at most 0.25", sol)
@code_t("convex")
def k_kappa(rng):
    n = rng.choice([40, 60, 100]); setup = NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\nX = np.column_stack([rng.normal({rng.choice([40, 50, 60])}, 10, {n}), rng.normal({rng.choice([200, 500, 900])}, {rng.choice([50, 80, 100])}, {n})])\nX = np.column_stack([X, 0.1 * X[:, 0] + rng.normal(0, {rng.choice([.2, .5, 1])}, {n})])"
    sol = "def kappa(M):\n    A = np.column_stack([np.ones(len(M)), M])\n    e = np.linalg.eigvalsh(A.T @ A)\n    return float(e.max() / e.min())\nraw = kappa(X)\nscaled = kappa((X - X.mean(axis=0)) / X.std(axis=0))"
    return task("k_kappa", "What does scaling change?", "Set `raw` to the condition number of the curvature matrix of the squared loss for a linear model with a bias on `X`. Set `scaled` to the same number after each column was scaled to mean 0 and standard deviation 1 (`np.std`).", setup, "raw = \nscaled = ", [["float(f'{raw:.3g}')", after(setup, sol, "float(f'{raw:.3g}')"), "raw is wrong."], ["float(f'{scaled:.4g}')", after(setup, sol, "float(f'{scaled:.4g}')"), "scaled is wrong."]], "Add a column of ones, take the eigenvalues of A.T @ A, and divide the largest by the smallest. The factor 2 ÷ n cancels", sol)
@code_t("convex")
def k_chord(rng):
    c, d = rng.choice([1, 2, 3]), rng.choice([2, 3, 4]); setup = NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\ndef bowl(w): return {c} * (w - {d}) ** 2 + 1\ndef waves(w): return 0.1 * w ** 2 + {c} * np.sin({d} * w)\nv, w, q = rng.uniform(-5, 5, 500), rng.uniform(-5, 5, 500), rng.random(500)"
    sol = "def failures(loss):\n    curve = loss(q * v + (1 - q) * w)\n    chord = q * loss(v) + (1 - q) * loss(w)\n    return int(np.sum(curve > chord + 1e-9))"
    return task("k_chord", "Test a loss for convexity", "Write `failures(loss)`: how many of the 500 tests disprove that `loss` is convex. Test number i uses the points `v[i]` and `w[i]` and the share `q[i]` for `v[i]`. Count a test only if the condition is broken by more than 1e-9.", setup, "def failures(loss):\n    pass", [["int(failures(bowl))", 0, "A bowl breaks no test."], ["int(failures(waves))", after(setup, sol, "failures(waves)"), "failures is wrong for the wavy loss."]], "Compare the loss at the mixed point with the mixture of the two losses", sol)
@code_t("convex")
def k_fixgd(rng):
    n = rng.choice([40, 60]); setup = NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\na = rng.normal({rng.choice([30, 50])}, {rng.choice([5, 10])}, {n})\nb = 2 * a + rng.normal(0, {rng.choice([8, 10, 12])}, {n})      # related to a\nX = np.column_stack([np.ones({n}), a, b])\ny = {rng.randint(5, 20)} + {rng.choice([.5, 1.5, 2.5])} * a - 0.5 * b + rng.normal(0, 1, {n})"
    top = f"m, s = X[:, 1:].mean(axis=0), X[:, 1:].std(axis=0)\nA = np.column_stack([np.ones({n}), (X[:, 1:] - m) / s])\n"
    bad = top + f"rate = 2 / np.linalg.eigvalsh(2 * A.T @ A / {n}).min()\nw = np.zeros(3)\nfor _ in range(2000):\n    w = w - rate * 2 * A.T @ (y - A @ w) / {n}\nloss = np.mean((X @ w - y) ** 2)"; good = top + f"rate = 1 / np.linalg.eigvalsh(2 * A.T @ A / {n}).max()\nw = np.zeros(3)\nfor _ in range(2000):\n    w = w - rate * 2 * A.T @ (A @ w - y) / {n}\nloss = np.mean((A @ w - y) ** 2)"
    return task("k_fixgd", "Repair gradient descent", "The program should scale the two columns, choose a safe learning rate from the curvature matrix, run 2,000 steps, and set `loss` to the final mean squared error of the trained model. It should end at the lowest possible loss, but it has three mistakes. Correct them.", setup, bad, [["round(float(loss), 4)", after(setup, good, "round(float(loss), 4)"), "loss is not the lowest possible loss."]], "Which direction limits the rate? Which sign does the error need? Which table belongs to w?", good)

@code_t("sgd")
def k_pass(rng):
    n, B = rng.choice([12, 15, 20]), rng.choice([4, 5, 6]); setup = NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\nx = rng.normal(size={n}).round(2)\ny = ({rng.choice([2, 3, -2])} * x + rng.normal(0, 0.5, {n})).round(2)\norder = rng.permutation({n})\nrate, B = {rng.choice([.05, .1, .2])}, {B}"
    sol = "w = 0.0\nfor i in range(0, len(x), B):\n    r = order[i:i + B]\n    w = w - rate * np.mean(2 * (w * x[r] - y[r]) * x[r])"
    return task("k_pass", "One epoch of mini-batches", "The model is w × x, without a bias, with the mean squared loss. Start with w = 0 and run **one epoch**: take the rows in the given `order`, `B` rows for each step; the last batch may be smaller and uses the mean over its own rows. Leave the final weight in `w`.", setup, "w = 0.0\n", [["round(float(w), 5)", after(setup, sol, "round(float(w), 5)"), "w is wrong after the epoch."]], "for i in range(0, len(x), B): r = order[i:i + B]", sol)
@code_t("sgd")
def k_momentum(rng):
    c = [rng.choice([1, 2]), rng.choice([10, 20, 30])]; setup = NP + f"curvature = np.array({c})      # slope of the loss = curvature * w\nw = np.array([{rng.choice([4.0, 5.0, 8.0])}, {rng.choice([1.0, 2.0])}])\nrate, beta, steps = {rng.choice([.01, .02, .03])}, {rng.choice([.5, .8, .9])}, {rng.choice([5, 10, 20])}"
    sol = "u = np.zeros(2)\nfor _ in range(steps):\n    u = beta * u + curvature * w\n    w = w - rate * u"
    return task("k_momentum", "Run momentum", "Run `steps` steps of gradient descent **with momentum** as in this topic. The memory starts at 0. Leave the final weights in `w` and the final memory in `u`.", setup, "u = np.zeros(2)\n", [["[round(float(v), 5) for v in w]", after(setup, sol, "[round(float(v), 5) for v in w]"), "w is wrong."], ["[round(float(v), 5) for v in u]", after(setup, sol, "[round(float(v), 5) for v in u]"), "u is wrong."]], "First update the memory with the present slope, then move the weights against the memory", sol)
@code_t("sgd")
def k_warm(rng):
    top, W, T = rng.choice([.1, .2, .5, 1.0]), rng.choice([5, 10, 20]), rng.choice([50, 100, 200]); q = [0, W // 2, W - 1, W, (W + T) // 2, T - 1]; sol = "def rate(t, top, warm, total):\n    if t < warm:\n        return top * (t + 1) / warm\n    return top * (total - t) / (total - warm)"
    return task("k_warm", "Warm up, then fall", "Write `rate(t, top, warm, total)` for the steps t = 0, 1, ..., total − 1. In the first `warm` steps the rate rises in equal steps: `top / warm` at t = 0, and `top` at t = warm − 1. Then it falls in equal steps along a straight line: `top` at t = warm, and it would reach 0 at t = total.", "", "def rate(t, top, warm, total):\n    pass", [[f"[round(float(rate(t, {top}, {W}, {T})), 6) for t in {q}]", ev("\n" + sol, f"[round(rate(t, {top}, {W}, {T}), 6) for t in {q}]"), "rate is wrong at one of the steps."]], "Two cases: t < warm, and the rest", sol)
@code_t("sgd")
def k_fixsgd(rng):
    n, B = rng.choice([60, 80]), 10; setup = NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\nx = rng.normal(size={n})\ny = {rng.choice([2, 3, 4])} * x + rng.normal(0, 1, {n})\norders = [rng.permutation({n}) for _ in range(20)]      # one order for each epoch"
    H = "w, u, t = 0.0, 0.0, 0\nfor order in orders:\n    for i in range(0, len(x), 10):\n"; bad = H + "        r = order[i:i + 1]\n        slope = np.mean(2 * (w * x[r] - y[r]) * x[r])\n        u = 0.8 * slope + u\n        w = w - 0.02 / (1 + t / 50) * u\n    t = t + 1"; good = H + "        r = order[i:i + 10]\n        slope = np.mean(2 * (w * x[r] - y[r]) * x[r])\n        u = 0.8 * u + slope\n        w = w - 0.02 / (1 + t / 50) * u\n        t = t + 1"
    return task("k_fixsgd", "Repair the training loop", "The program should train w × x with batches of 10 rows, momentum with beta 0.8 and the rate 0.02 ÷ (1 + t ÷ 50), where t counts the **steps** 0, 1, 2, ... It has three mistakes. Correct them.", setup, bad, [["round(float(w), 5)", after(setup, good, "round(float(w), 5)"), "w is wrong at the end."], ["int(t)", after(setup, good, "t"), "t must count every step."]], "Check the batch, the memory and the place where t grows", good)

@code_t("adam")
def k_slopes(rng):
    k = rng.choice(["squared", "log"]); n = rng.choice([5, 6, 8]); setup = NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\nX = np.column_stack([np.ones({n}), rng.normal(size=({n}, 2)).round(1)])\ny = {'rng.integers(0, 2, ' + str(n) + ')' if k == 'log' else 'rng.integers(1, 9, ' + str(n) + ')'}\nw = np.array([0.5, -1.0, 0.8])"
    sol = "slopes = X.T @ (1 / (1 + np.exp(-(X @ w))) - y) / len(y)" if k == "log" else "slopes = 2 * X.T @ (X @ w - y) / len(y)"
    return task("k_slopes", "Slopes of a loss", f"The first column of `X` belongs to the bias. The model has the scores `X @ w`{', and the sigmoid turns them into chances' if k == 'log' else ', which are its predictions'}. Set `slopes` to the array of the slopes of the **mean {k} loss**, one for each weight.", setup, "slopes = ", [["[round(float(v), 5) for v in slopes]", after(setup, sol, "[round(float(v), 5) for v in slopes]"), "slopes is wrong."]], "Slope for the score, times the column, then the mean over the rows", sol)
@code_t("adam")
def k_adagrad(rng):
    g = [[rng.choice([-6, -4, 3, 5, 8]) for _ in range(rng.randint(4, 7))], [round(rng.choice([-1, 1]) * rng.uniform(.01, .09), 2) for _ in range(5)]]; g[1] = (g[1] * 2)[:len(g[0])]; rms = rng.random() < .5; b = rng.choice([.9, .99]); setup = NP + f"slopes = np.array({g}).T      # one row for each step, one column for each weight\nrate, tiny = {rng.choice([.1, .2])}, 1e-8"
    sol = f"w, s = np.zeros(2), np.zeros(2)\nfor g in slopes:\n    s = {f'{b} * s + {round(1 - b, 2)} * g ** 2' if rms else 's + g ** 2'}\n    w = w - rate * g / (np.sqrt(s) + tiny)"
    return task("k_adagrad", "RMSProp by hand" if rms else "AdaGrad by hand", f"Two weights start at 0, and `slopes` gives their slopes in each step. Move them with **{'RMSProp' if rms else 'AdaGrad'}**{f' (beta2 = {b})' if rms else ''}, `rate` and `tiny`. Leave the final weights in `w` and the memory of the squared slopes in `s`.", setup, "w, s = np.zeros(2), np.zeros(2)\n", [["[round(float(v), 5) for v in w]", after(setup, sol, "[round(float(v), 5) for v in w]"), "w is wrong."], ["[round(float(v), 6) for v in s]", after(setup, sol, "[round(float(v), 6) for v in s]"), "s is wrong."]], "Update s first, with the present slope. Then divide the slope by the root of s", sol)
@code_t("adam")
def k_adam(rng):
    dec = rng.random() < .5; d = rng.choice([.01, .1]); setup = NP + f"curvature = np.array([{rng.choice([1, 2])}.0, {rng.choice([30, 50, 80])}.0])\ndef slope(w): return curvature * w\nw = np.array([{rng.choice([3.0, 5.0])}, {rng.choice([1.0, 2.0])}])\nrate, steps = {rng.choice([.05, .1, .2])}, {rng.choice([5, 10, 25])}"
    sol = f"a, s = np.zeros(2), np.zeros(2)\nfor t in range(1, steps + 1):\n    g = slope(w)\n    a = 0.9 * a + 0.1 * g\n    s = 0.999 * s + 0.001 * g ** 2\n    move = rate * (a / (1 - 0.9 ** t)) / (np.sqrt(s / (1 - 0.999 ** t)) + 1e-8)\n    w = w - move{f' - rate * {d} * w' if dec else ''}"
    return task("k_adam", "AdamW from scratch" if dec else "Adam from scratch", f"Run `steps` steps of **{'AdamW' if dec else 'Adam'}** with the usual settings (beta1 = 0.9, beta2 = 0.999, tiny = 1e-8){f' and decay = {d}; the decay uses the weight from before the step' if dec else ''}. `slope(w)` gives the slopes. Leave the final weights in `w`.", setup, "", [["[round(float(v), 5) for v in w]", after(setup, sol, "[round(float(v), 5) for v in w]"), "w is wrong. Count the steps from 1."]], "Two averages, the correction of the start, then the quotient", sol)
@code_t("adam")
def k_fixfair(rng):
    while True:
        R = [.01, .03, .1, .3, 1]; M = {m: {r: [round(rng.uniform(.3, .6), 3) for _ in range(3)] for r in R} for m in ("sgd", "adam")}; N = {m: {r: [round(rng.uniform(.35, .6), 3) for _ in range(3)] for r in R} for m in M}; mean = lambda v: sum(v) / 3
        if all(sorted(mean(v) for v in M[m].values())[1] - min(mean(v) for v in M[m].values()) > .004 for m in M) and all(min(R, key=lambda r: mean(M[m][r])) != min(R, key=lambda r: min(M[m][r])) for m in M): break
    setup = f"val = {M}      # val[method][rate]: losses of 3 seeds on validation rows\nnew = {N}      # the same on new rows"
    bad = "result = {}\nfor m in val:\n    rate = min(val['sgd'], key=lambda r: min(val[m][r]))\n    result[m] = (rate, min(new[m][rate]))\ngain = result['adam'][1] - result['sgd'][1]"; good = "result = {}\nfor m in val:\n    rate = min(val[m], key=lambda r: sum(val[m][r]) / 3)\n    result[m] = (rate, sum(new[m][rate]) / 3)\ngain = result['sgd'][1] - result['adam'][1]"
    return task("k_fixfair", "Repair the comparison", "For each method, choose the rate with the lowest **mean** validation loss over the seeds. Store `(rate, mean loss on the new rows)` in `result`. `gain` says by how much Adam **lowers** the loss on new rows compared with SGD, so a positive number is good for Adam. The program has three mistakes. Correct them.", setup, bad, [["{m: [float(v[0]), round(float(v[1]), 5)] for m, v in result.items()}", after(setup, good, "{m: [float(v[0]), round(float(v[1]), 5)] for m, v in result.items()}"), "result is wrong."], ["round(float(gain), 5)", after(setup, good, "round(float(gain), 5)"), "gain is wrong."]], "A single lucky seed must not decide, neither for the rate nor for the result", good)

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
