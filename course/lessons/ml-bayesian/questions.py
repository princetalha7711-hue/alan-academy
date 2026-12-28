# Machine Learning lesson 23 (Bayesian machine learning): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m

NP = "import numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
def after(setup, sol, expr): return ev(setup + "\n" + sol, expr)
def near(rng, right, wrong, fmt="{:.2f}"):
    """three wrong numbers, some below and some above the right one, so that its rank changes."""
    r = fmt.format(right); num = lambda s: float(s.strip("%").replace(",", "")); gap = max(abs(right) * .03, 0)
    w = [x for x in dict.fromkeys(fmt.format(v) for v in wrong) if abs(num(x) - num(r)) > gap and x != r]
    lo, hi = [x for x in w if num(x) < num(r)], [x for x in w if num(x) > num(r)]; rng.shuffle(lo); rng.shuffle(hi); ok = [k for k in range(4) if k <= len(lo) and 3 - k <= len(hi)]; k = rng.choice(ok)
    return r, lo[:k] + hi[:3 - k]
def others(o, a): return [x for i, x in enumerate(o) if i != a]
def bug(rng, key, cases, why, q="What is the main mistake in this program?"):
    """cases: (code, short name of the mistake). The wrong options are the other mistakes."""
    a = rng.randrange(len(cases)); return finish(rng, key, q, cases[a][0], cases[a][1], rng.sample([c[1] for i, c in enumerate(cases) if i != a], 3), why[a])
EVENTS = [("parcels", "arrive late"), ("machines", "fail"), ("patients", "miss their appointment"), ("customers", "cancel"), ("invoices", "are paid late"), ("trees", "become ill"), ("lamps", "break"), ("loans", "are not paid back"), ("orders", "come back"), ("flights", "are cancelled")]
GROUPS = [("shop", "shops"), ("ward", "wards"), ("school", "schools"), ("farm", "farms"), ("bank branch", "bank branches"), ("bus line", "bus lines"), ("factory", "factories")]

# ================= belief: multiple choice =================
@mcq_t("belief")
def m_update(rng):
    t, e = rng.choice(EVENTS); a, b = rng.randint(1, 6), rng.randint(5, 30); n = rng.randint(10, 60); s = rng.randint(2, n // 2 - 1); B = lambda x, y: f"Beta({x}, {y})"
    w = [x for x in dict.fromkeys([B(a + s, b + n), B(a + n - s, b + s), B(s, n - s), B(a + s, b + s), B(a + n, b + s)]) if x != B(a + s, b + n - s)]
    return finish(rng, "m_update", f"The prior for the share of {t} that {e} is Beta({a}, {b}). In the new data, this happens for {s} of {n} {t}. What is the posterior?", "", B(a + s, b + n - s), rng.sample(w, 3), f"Add the {s} yes cases to a and the {n - s} no cases to b.")
@mcq_t("belief")
def m_postmean(rng):
    t, e = rng.choice(EVENTS); a, b = rng.randint(1, 8), rng.randint(6, 30); n = rng.choice([10, 15, 20, 30, 40, 60]); s = rng.randint(n // 3, n - 2); p = (a + s) / (a + b + n)
    r, w = near(rng, p, [s / n, a / (a + b), (s / n + a / (a + b)) / 2, (a + s) / (b + n), s / (a + b + n), min(p * 1.4, .98), p * .6, p * .8, min(p * 1.2, .97)], "{:.3f}")
    return finish(rng, "m_postmean", f"Prior Beta({a}, {b}) for the share of {t} that {e}. You then see {s} yes in {n} cases. What is the posterior mean?", "", r, w, f"({a} + {s}) ÷ ({a + b} + {n}) = {p:.3f}. It lies between the prior mean and the share in the data.")
@mcq_t("belief")
def m_weight(rng):
    a, b = rng.randint(1, 10), rng.randint(5, 40); t = a + b; n = rng.choice([10, 20, 40, 60, 80, 100, 150]); p = 100 * t / (t + n)
    r, w = near(rng, p, [100 * n / (t + n), min(100 * t / n, 99), 100 * a / t, 50, 100 * a / (a + n), 100 * b / (b + n), p * 1.3 if p < 75 else p * .5, p * .7, p / 3], "{:.0f}%")
    return finish(rng, "m_weight", f"The prior is Beta({a}, {b}) and the new data has {n} cases. How much weight does the prior mean have in the posterior mean?", "", r, w, f"The prior counts like {a} + {b} = {t} cases: {t} ÷ ({t} + {n}) = {p:.0f}%.")
@mcq_t("belief")
def m_gridpost(rng):
    v = sorted(rng.sample([.1, .2, .3, .4, .5, .6, .7, .8], 3)); pr = rng.choice([[.5, .3, .2], [.2, .5, .3], [.6, .3, .1], [.3, .3, .4], [.25, .5, .25]]); L = [round(rng.uniform(.02, .5), 2) for _ in v]; S = [x * y for x, y in zip(pr, L)]; i = rng.randrange(3); p = S[i] / sum(S)
    r, w = near(rng, p, [S[i], L[i], pr[i], L[i] / sum(L), 1 - p, p * 1.25 if p < .7 else p * .5, p * .75, p / 2, (p + 1) / 2], "{:.2f}")
    return finish(rng, "m_gridpost", f"Three values of a share p are possible. What is the posterior probability of p = {v[i]}?", "p            " + "".join(f"{x:>7}" for x in v) + "\nprior        " + "".join(f"{x:>7}" for x in pr) + "\nlikelihood   " + "".join(f"{x:>7}" for x in L), r, w, f"The scores prior × likelihood are {', '.join(f'{x:.3f}' for x in S)}. Divide {S[i]:.3f} by their sum {sum(S):.3f}.")
@mcq_t("belief")
def m_pseudo(rng):
    t, e = rng.choice(EVENTS); q, k = rng.choice([5, 10, 20, 25, 30, 40]), rng.choice([20, 40, 60, 80, 100]); a = q * k // 100; B = lambda x, y: f"Beta({x}, {y})"
    w = [x for x in dict.fromkeys([B(k - a, a), B(q, 100 - q), B(a, k), B(q, k), B(1, k - 1), B(2 * a, 2 * (k - a))]) if x != B(a, k - a)]
    return finish(rng, "m_pseudo", f"An expert says: “About {q}% of the {t} {e}. My feeling is worth about {k} cases.” Which prior fits this sentence?", "", B(a, k - a), rng.sample(w, 3), f"a + b must be {k}, and a must be {q}% of it: {a}. So b is {k - a}.")
@mcq_t("belief")
def m_beliefbug(rng):
    s = rng.randint(2, 9); n = s + rng.randint(6, 30); k = rng.choice([50, 100, 200]); a, b = rng.randint(1, 5), rng.randint(5, 20); H = NP + f"p = np.linspace(0.01, 0.99, {k})\ns, n = {s}, {n}          # {s} yes in {n} cases\n"
    c = [(H + f"post = np.ones({k}) / {k}\nfor week in range(2):            # the same table in both weeks\n    post = post * p ** s * (1 - p) ** (n - s)\n    post = post / post.sum()", "The same rows are used twice"),
         (H + f"prior = np.ones({k}) / {k}\npost = prior * p ** s * (1 - p) ** (n - s)\nprint('chance that p > 0.5:', post[p > 0.5].sum())", "The scores are not divided by their sum"),
         (f"a, b = {a}, {b}               # prior Beta({a}, {b})\ns, n = {s}, {n}\na, b = a + s, b + n\nprint('posterior mean:', a / (a + b))", "The yes cases are counted among the no cases too"),
         (H + f"prior = np.where(p < 0.3, 1.0, 0.0)      # we believe that p is small\npost = prior * p ** s * (1 - p) ** (n - s)\npost = post / post.sum()", "The prior forbids values for ever")]
    return bug(rng, "m_beliefbug", c, ["Each row may be used once. The curve is now too narrow.", "Only prior × likelihood ÷ sum gives probabilities that add up to 1.", "Add n − s to b, not n.", "A prior of 0 stays 0, whatever the data says. Give such values a small probability instead."])
@mcq_t("belief")
def m_moves(rng):
    n = rng.choice([10, 20, 30, 50]); q = rng.choice([.1, .2, .3]); T = rng.sample([4, 10, 20, 50, 100, 200, 400], 4); N = rng.sample(["Ayesha", "Bilal", "Chen", "Dana", "Emeka", "Farah", "Ines"], 4); up = rng.random() < .5; i = T.index(min(T) if up else max(T))
    P = [f"{x}: Beta({round(q * t * 10) / 10:g}, {round((1 - q) * t * 10) / 10:g})" for x, t in zip(N, T)]
    return finish(rng, "m_moves", f"Four people have priors with the same mean, {q}. All see the same {n} new cases, with a share of {q + .4:.1f}. Whose posterior mean moves the **{'most' if up else 'least'}**?", "\n".join(P), N[i], others(N, i), f"The prior counts like a + b cases. {N[i]} has the {'smallest' if up else 'largest'} a + b, {T[i]}, so the data has the {'most' if up else 'least'} weight there.")

# ================= belief: coding =================
def grid_setup(rng):
    n = rng.randint(8, 30); s = rng.randint(1, n - 1); k = rng.choice([50, 99, 101, 200]); L = rng.choice([.2, .3, .4, .5, .6])
    return n, s, L, NP + f"p = np.linspace(0.005, 0.995, {k})\nprior = np.exp(-(p - {rng.choice([.2, .3, .5])}) ** 2 / {rng.choice([.05, .1, .2])})\nprior = prior / prior.sum()\ns, n = {s}, {n}"
@code_t("belief")
def k_grid(rng):
    n, s, L, setup = grid_setup(rng); sol = f"post = prior * p ** s * (1 - p) ** (n - s)\npost = post / post.sum()\nmean = round(float((p * post).sum()), 4)\nabove = round(float(post[p > {L}].sum()), 4)"
    t, e = rng.choice(EVENTS)
    return task("k_grid", "A posterior on a grid", f"`p` holds possible values for the share of {t} that {e}, and `prior` their probabilities. In the new data it is `s` of `n`. Create `post`, the posterior probabilities of all values. Then set `mean` to the posterior mean and `above` to the posterior probability that the share is above {L}. Round both to 4.", setup, "post = \nmean = \nabove = ", [["round(float(np.sum(post)), 6)", 1.0, "post must add up to 1."], ["float(mean)", after(setup, sol, "mean"), "mean is wrong."], ["float(above)", after(setup, sol, "above"), "above is wrong."]], "prior * p ** s * (1 - p) ** (n - s), then divide by the sum", sol)
@code_t("belief")
def k_batches(rng):
    a, b = rng.randint(1, 5), rng.randint(3, 20); D = [(rng.randint(0, 6), rng.randint(7, 25)) for _ in range(rng.randint(3, 5))]; setup = f"a, b = {a}, {b}           # prior Beta(a, b)\nweeks = {D}      # (yes cases, all cases) of each week"
    sol = "means = []\nfor s, n in weeks:\n    a, b = a + s, b + n - s\n    means.append(round(a / (a + b), 4))\nposterior = [a, b]"
    return task("k_batches", "Week by week", "Start with the prior and update it after each week. Set `means` to the list of the posterior means after each week, rounded to 4, and `posterior` to the list `[a, b]` at the end.", setup, "means = []\nposterior = ", [["[float(v) for v in means]", after(setup, sol, "means"), "means is wrong."], ["[int(v) for v in posterior]", after(setup, sol, "posterior"), "posterior is wrong."]], "The second number is all cases, not the no cases", sol)
@code_t("belief")
def k_needed(rng):
    q = [(rng.randint(1, 6), rng.randint(8, 40), rng.choice([.05, .1, .2, .25])) for _ in range(3)]
    def f(a, b, w):
        n = 0
        while (a + b) / (a + b + n) > w + 1e-12: n += 1
        return n
    return task("k_needed", "When does the prior fade?", "Write `cases(a, b, weight)`: the smallest number n of new cases for which the prior Beta(a, b) has **at most** the given weight in the posterior mean.", "", "def cases(a, b, weight):\n    pass", [[f"[int(cases(*q)) for q in {q}]", [f(*x) for x in q], "cases is wrong."]], "The weight of the prior is t / (t + n) with t = a + b. Raise n in a loop, and allow for rounding with + 1e-12", "def cases(a, b, weight):\n    t, n = a + b, 0\n    while t / (t + n) > weight + 1e-12:\n        n += 1\n    return n")
@code_t("belief")
def k_fixgrid(rng):
    n, s, L, setup = grid_setup(rng); good = "post = prior * p ** s * (1 - p) ** (n - s)\npost = post / post.sum()\nmean = round(float((p * post).sum()), 4)\nbest = round(float(p[post.argmax()]), 4)"; bad = "post = prior + p ** s * (1 - p) ** n\npost = post / post.max()\nmean = round(float((p * post).sum()), 4)\nbest = round(float(post.max()), 4)"
    return task("k_fixgrid", "Repair the update", "The program should calculate the posterior on a grid after `s` yes cases in `n` cases, its mean, and `best`, the value of p with the highest posterior probability. It has four mistakes. Correct them.", setup, bad, [["round(float(np.sum(post)), 6)", 1.0, "post must add up to 1."], ["float(mean)", after(setup, good, "mean"), "mean is wrong."], ["float(best)", after(setup, good, "best"), "best is wrong."]], "Check the operator, the no cases, the number that you divide by, and what argmax gives", good)

# ================= estimate: multiple choice =================
@mcq_t("estimate")
def m_read(rng):
    g, gs = rng.choice(GROUPS); t, e = rng.choice(EVENTS); lo = rng.randint(2, 15); hi = lo + rng.randint(4, 20); L = rng.choice([80, 90, 95])
    right = rng.choice([f"Given model and prior, the rate lies in this range with {L}% probability", f"After the data, {100 - L}% of the probability lies outside this range"])
    w = [f"In {L}% of all months, the share of {t} that {e} will lie between {lo}% and {hi}%", f"The real rates of {L}% of all {gs} of this kind lie between {lo}% and {hi}%", f"The range would be the same with any other prior", f"The rate is proved to lie between {lo}% and {hi}%"]
    return finish(rng, "m_read", f"For one {g}, the {L}% credible interval for the share of {t} that {e} is {lo}% to {hi}%. Which sentence is right?", "", right, rng.sample(w, 3), "A credible interval describes what we know about one unknown value. It depends on the model and the prior.")
@mcq_t("estimate")
def m_alpha(rng):
    s, t = rng.choice([1, 2, 3, 4, 5, 6, 8, 10]), rng.choice([.5, 1, 2, 4, 5]); a = s * s / t / t; r, w = near(rng, a, [s / t, t * t / s / s, s * s * t * t, s * s, s * t, 1 / (t * t), a * 2, a / 2, a * 1.5, a * .7], "{:.4g}")
    return finish(rng, "m_alpha", f"The noise has standard deviation {s}. Each weight has a normal prior with mean 0 and standard deviation {t:g}. Which `alpha` of ridge regression gives the MAP weights?", "", r, w, f"alpha = {s}² ÷ {t:g}² = {a:.4g}.")
@mcq_t("estimate")
def m_borrow(rng):
    g, gs = rng.choice(GROUPS); n = rng.choice([5, 8, 10, 20, 40, 50, 100]); t = rng.choice([10, 20, 30, 40, 60, 100]); mi = rng.choice([.1, .2, .3, .4]); s = rng.randint(0, n); q = s / n
    while abs(q - mi) < .12: s = rng.randint(0, n); q = s / n
    e = (s + t * mi) / (n + t); r, w = near(rng, e, [q, mi, (q + mi) / 2, (t * q + n * mi) / (n + t), s / (n + t), e * 1.2, e * .8, e * .6, e * 1.45], "{:.3f}")
    return finish(rng, "m_borrow", f"One {g} has {s} yes in {n} cases. All {gs} together have a share of {mi}, and the common prior has a strength of {t} cases. What is the borrowed estimate for this {g}?", "", r, w, f"({n} × {q:.3g} + {t} × {mi}) ÷ ({n} + {t}) = {e:.3f}.")
@mcq_t("estimate")
def m_pulled(rng):
    g, gs = rng.choice(GROUPS); mi, t = rng.choice([.2, .3]), rng.choice([20, 40, 50])
    while True:
        n = [rng.choice([5, 10, 20, 50, 100, 200, 400]) for _ in range(4)]; q = [round(mi + rng.choice([-1, 1]) * rng.choice([.05, .1, .15]), 2) for _ in n]; m = [abs(a - mi) * t / (t + b) for a, b in zip(q, n)]; z = sorted(m)
        if len(set(n)) == 4 and z[3] - z[2] > .008 and all(abs(a * b - round(a * b)) < 1e-9 for a, b in zip(q, n)): break
    i = m.index(z[3]); N = "ABCD"
    return finish(rng, "m_pulled", f"All {gs} together have a share of {mi}, and the common prior has the strength of {t} cases. Which {g} moves the furthest from its own share?", f"{g:12} cases   own share\n" + "\n".join(f"{x:12} {a:5}   {b:.2f}" for x, a, b in zip(N, n, q)), N[i], others(list(N), i), "The move is distance to the middle × strength ÷ (strength + cases): " + ", ".join(f"{x} {v:.3f}" for x, v in zip(N, m)) + ".")
@mcq_t("estimate")
def m_priorcheck(rng):
    t, e = rng.choice(EVENTS); n = rng.choice([50, 100, 200]); k = rng.choice([2, 4, 5]); R = lambda a, b: f"{n * a // 100} to {n * b // 100}"
    a = rng.randrange(3); row = [(k, 95 - k), (1, 4 * k), (4 * k + 30, 4 * k + 45)][a]
    o = ["It is too vague: it expects results that nobody believes", "It is reasonable: it covers the experience and leaves some room", "It contradicts the experience: such results were never seen", "Nothing can be said before the real data is there"]
    return finish(rng, "m_priorcheck", f"Experience says: {k}% to {3 * k}% of the {t} {e}. You simulate data for {n} {t} from your prior. What do you conclude about the prior?", f"90% of the simulated counts lie between {R(*row)}\nexperience for {n} cases:                {R(k, 3 * k)}", o[a], others(o, a), "A prior predictive check compares the data that the prior expects with what experts find realistic. It needs no real data.")
@mcq_t("estimate")
def m_pool(rng):
    g, gs = rng.choice(GROUPS); k = rng.choice([30, 50, 80, 120]); n = rng.choice([4, 6, 9, 12]); a = rng.randrange(4)
    q = [f"{k} similar {gs}, most of them with only {n} to {4 * n} cases, and their real rates differ somewhat", f"{k} {gs} with {n * 1000:,} cases each, and you want the rate of each one", f"{k} {gs} with {n} cases each, and earlier years show that their real rates are all practically the same", f"two very different kinds of {gs}, {k} of each, with {n} to {4 * n} cases each"][a]
    o = ["One common prior, and each group is pulled to the middle", "The own share of each group is good enough", "One overall share for all groups", "A separate common prior for each kind"]
    return finish(rng, "m_pool", f"**{q[0].upper() + q[1:]}.** Which estimate fits best?", "", o[a], others(o, a), ["Small, similar groups gain from the others, but keep their own data too.", "With thousands of cases the prior has almost no weight.", "If the rates do not differ, all differences between the shares are luck.", "Only groups that are comparable may share a prior."][a])
@mcq_t("estimate")
def m_map(rng):
    a, b = rng.randint(2, 9), rng.randint(3, 30)
    if a == b: b += 2
    p = (a - 1) / (a + b - 2); r, w = near(rng, p, [a / (a + b), a / (a + b - 2), (a + 1) / (a + b + 2), 1 - p, a / b if a < b else b / a, p * .7, min(p * 1.15, .985), p + (1 - p) * .3, p + (1 - p) * .5, p / 2, p + (1 - p) * .15], "{:.3f}")
    return finish(rng, "m_map", f"The posterior of a share is proportional to p^{a - 1} × (1 − p)^{b - 1}. Its highest point lies at (a − 1) ÷ (a + b − 2), where a and b are the numbers of Beta(a, b). What is the MAP estimate?", "", r, w, f"The exponents are a − 1 and b − 1, so this is Beta({a}, {b}), and the highest point is {a - 1} ÷ {a + b - 2} = {p:.3f}. The mean is {a / (a + b):.3f}.")

# ================= estimate: coding =================
def groups(rng, k=None):
    k = k or rng.randint(5, 7); n = [rng.choice([rng.randint(4, 20), rng.randint(60, 300)]) for _ in range(k)]; y = [rng.randint(0, max(1, v // 3)) for v in n]; return y, n
@code_t("estimate")
def k_cred(rng):
    y, n = groups(rng, 4); a, b = rng.randint(1, 4), rng.randint(2, 30); L = rng.choice([80, 90, 95, 99]); c = (100 - L) / 200; setup = f"from scipy.stats import beta\ngroups = {[list(v) for v in zip(y, n)]}      # [yes cases, all cases]\na, b = {a}, {b}                # prior Beta(a, b)"
    sol = f"ranges = []\nfor s, n in groups:\n    post = beta(a + s, b + n - s)\n    ranges.append([round(float(post.ppf({c:g})), 4), round(float(post.ppf({1 - c:g})), 4)])"
    return task("k_cred", "Credible intervals", f"Set `ranges` to a list with `[low, high]` for each group: the {L}% credible interval of its share, with equal probability left out on both sides. All groups have the prior Beta(a, b). Round to 4.", setup, "ranges = []", [["[[float(v) for v in r] for r in ranges]", after(setup, sol, "ranges"), "ranges is wrong."]], f"beta(...).ppf gives the value below which a given share of the probability lies. Leave out {c:g} on each side", sol)
@code_t("estimate")
def k_borrow(rng):
    y, n = groups(rng); t = rng.choice([10, 20, 40, 60]); setup = NP + f"yes = np.array({y})\nn = np.array({n})\nstrength = {t}"
    sol = "middle = yes.sum() / n.sum()\nguess = (yes + strength * middle) / (n + strength)\nestimates = [round(float(v), 4) for v in guess]\nmoved = int(np.argmax(np.abs(guess - yes / n)))"
    g, gs = rng.choice(GROUPS)
    return task("k_borrow", "Borrow strength", f"`yes` and `n` hold the counts of several {gs}. The middle of the common prior is the overall share (all yes cases ÷ all cases), and its strength is `strength` cases. Set `estimates` to the list of the borrowed estimates, rounded to 4, and `moved` to the number (0, 1, ...) of the {g} whose estimate lies furthest from its own share.", setup, "estimates = \nmoved = ", [["[float(v) for v in estimates]", after(setup, sol, "estimates"), "estimates is wrong."], ["int(moved)", after(setup, sol, "moved"), "moved is wrong."]], "The middle is not the mean of the shares: use the sums of yes and n", sol)
@code_t("estimate")
def k_strength(rng):
    y, n = groups(rng, 7); S = sorted(rng.sample([2, 5, 10, 20, 40, 80, 160, 320], 5)); mi = max(round(sum(y) / sum(n), 3), .02); setup = f"from scipy.stats import betabinom\nyes = {y}\nn = {n}\nmiddle = {mi}\nstrengths = {S}"
    sol = "fit = {t: float(betabinom(n, middle * t, (1 - middle) * t).logpmf(yes).sum()) for t in strengths}\nbest = max(fit, key=fit.get)\nvalue = round(fit[best], 3)"
    return task("k_strength", "How strong is the common prior?", "All groups share the prior Beta(a, b) with mean `middle` and strength a + b. For each value in `strengths`, add up the log probabilities of all the counts with `betabinom(n, a, b).logpmf(yes)`. Set `best` to the strength with the highest sum and `value` to this sum, rounded to 3.", setup, "best = \nvalue = ", [["int(best)", after(setup, sol, "best"), "best is wrong."], ["float(value)", after(setup, sol, "value"), "value is wrong."]], "a and b follow from the mean a / (a + b) and the strength a + b", sol)
@code_t("estimate")
def k_mapgrid(rng):
    x = [rng.randint(1, 9) for _ in range(5)]; b = rng.choice([1.5, 2, 3]); y = [round(b * v + rng.uniform(-4, 4), 1) for v in x]; s, t = rng.choice([2, 3, 4, 6]), rng.choice([.2, .3, .5, 1]); setup = NP + f"x = np.array({x})\ny = np.array({y})\nnoise, spread = {s}, {t}        # sd of the noise, sd of the prior of w (mean 0)\nw = np.linspace(-5, 5, 10001)"
    sol = "sse = ((y[:, None] - np.outer(x, w)) ** 2).sum(axis=0)\nlog_post = -sse / (2 * noise ** 2) - w ** 2 / (2 * spread ** 2)\nbest = round(float(w[log_post.argmax()]), 3)\nalpha = round(noise ** 2 / spread ** 2, 4)"
    return task("k_mapgrid", "The top of the posterior", "The model is y = w × x with normal noise and a normal prior for w. Calculate the log posterior for each value in the grid `w` (a constant does not matter). Set `best` to the value of w with the highest one, rounded to 3, and `alpha` to the penalty of the ridge regression that has the same solution, rounded to 4.", setup, "best = \nalpha = ", [["float(best)", after(setup, sol, "best"), "best is wrong."], ["float(alpha)", after(setup, sol, "alpha"), "alpha is wrong."]], "log posterior = log likelihood + log prior; both are minus a square divided by 2 × variance", sol)
@code_t("estimate")
def k_fixborrow(rng):
    y, n = groups(rng); t = rng.choice([10, 20, 40, 60]); setup = NP + f"yes = np.array({y})\nn = np.array({n})\nstrength = {t}"; good = "middle = yes.sum() / n.sum()\nweight = n / (n + strength)            # weight of the own share\nguess = weight * yes / n + (1 - weight) * middle\nestimates = [round(float(v), 4) for v in guess]"; bad = "middle = (yes / n).mean()\nweight = strength / (n + strength)     # weight of the own share\nguess = weight * yes / n + weight * middle\nestimates = [round(float(v), 4) for v in guess]"
    return task("k_fixborrow", "Repair the pooling", "The program should pull the share of each group towards the overall share of all cases, the small groups the most. It has three mistakes. Correct them, so that `estimates` is right.", setup, bad, [["[float(v) for v in estimates]", after(setup, good, "estimates"), "estimates is wrong."]], "Which cases does the overall share count? Which groups should keep their own share? Do the two weights add up to 1?", good)

# ================= linear: multiple choice =================
def one(rng):
    s, t = rng.choice([1, 2, 3, 4]), rng.choice([.5, 1, 2]); d = rng.choice([1, 2, 3, 5, 6, 8, 12]); xx = d * s * s; b = rng.choice([.5, 1.5, 2, 2.5, 3]); return s, t, xx, xx * b
@mcq_t("linear")
def m_onemean(rng):
    s, t, xx, xy = one(rng); I = xx / s ** 2 + 1 / t ** 2; m = xy / s ** 2 / I; r, w = near(rng, m, [xy / xx, xy / I, (xy / xx) / 2, xy / (xx + 1 / t ** 2 + 5), m * 1.2, m * .8, m * .6, m * 1.4, m / I], "{:.3g}")
    return finish(rng, "m_onemean", f"y = w × x with noise of sd {s}. The prior of w has mean 0 and sd {t:g}. The data gives Σx² = {xx:g} and Σxy = {xy:g}. What is the posterior mean of w?", "", r, w, f"Information: {xx:g} ÷ {s * s} + 1 ÷ {t * t:g} = {I:g}. Mean: ({xy:g} ÷ {s * s}) ÷ {I:g} = {m:.3g}. Least squares gives {xy / xx:.3g}.")
@mcq_t("linear")
def m_onesd(rng):
    d, p = rng.choice([1, 3, 5, 8, 12, 15, 21, 24, 35, 60]), rng.choice([.25, 1, 4]); I = d + p; v = 1 / _m.sqrt(I); r, w = near(rng, v, [1 / I, _m.sqrt(I), 1 / _m.sqrt(d) * 1.3, 1 / d, v * 1.4, v * .7, v * .5, v * 2, 1 / _m.sqrt(d) + 1 / _m.sqrt(p)], "{:.3f}")
    return finish(rng, "m_onesd", f"The data brings an information (1 ÷ variance) of {d} about a weight, and the prior brings {p:g}. What is the posterior standard deviation of the weight?", "", r, w, f"The information adds up to {I:g}. The sd is 1 ÷ √{I:g} = {v:.3f}.")
@mcq_t("linear")
def m_newcase(rng):
    l, s = rng.choice([(3, 4), (6, 8), (5, 12), (9, 12), (8, 15), (12, 16), (7, 24), (10, 24), (15, 20), (20, 21)]); l, s = rng.choice([(l, s), (s, l)]); c = _m.hypot(l, s); u = rng.choice(["euros", "minutes", "kilograms", "litres"])
    r, w = near(rng, c, [l + s, l, s, (l + s) / 2, abs(s - l), c * 1.96, c * 1.15, c * .85, _m.sqrt(l + s)], "{:.1f}")
    return finish(rng, "m_newcase", f"At one place, a Bayesian line has a standard deviation of {l} {u}. The noise of a single case has {s} {u}. What is the standard deviation for one new case?", "", r, w, f"Variances add up: √({l}² + {s}²) = {c:.1f}.")
@mcq_t("linear")
def m_whichrange(rng):
    x, a = rng.choice([("What will the heating of the flat of Mrs. Khan cost?", 1), ("What do flats of 70 m² cost on average?", 0), ("When will this parcel arrive?", 1), ("What is the mean delivery time for 12 km?", 0), ("How much milk will this cow give tomorrow?", 1), ("What is the mean milk yield of cows of this age?", 0), ("How long will this operation last?", 1), ("What is the average length of this kind of operation?", 0), ("How much will this customer spend next month?", 1), ("What do customers of this age spend on average?", 0)])
    l = rng.randint(2, 6); s = rng.randint(9, 20); o = [f"± {1.96 * l:.0f}, from the line alone", f"± {1.96 * _m.hypot(l, s):.0f}, from the line and the noise", f"± {1.96 * max(s - l, 1):.0f}, from the noise minus the line", "± 0, because the mean of the posterior is known"]
    return finish(rng, "m_whichrange", f"The line has sd {l} at this place and a single case has noise with sd {s}. **{x}** Which 95% range do you give?", "", o[a], others(o, a), "A mean is a point on the line. A single case also has its own noise.")
@mcq_t("linear")
def m_limit(rng):
    s = rng.choice([3, 4, 5, 8, 10, 15, 20, 30]); n = rng.choice([100000, 500000, 1000000]); l = round(s * rng.uniform(.3, .6), 1); c = _m.hypot(l, s); r, w = near(rng, s, [0.01 * s, l, c * 1.2, s / 2, s * 1.96, c + l, s / 10, s * 3], "{:.4g}")
    return finish(rng, "m_limit", f"With 30 rows, the line has sd {l} at the mean of x, and the noise has sd {s}. You collect {n:,} rows of the same kind. Near which value does the sd for **one new case** at this place get?", "", r, w, f"The sd of the line goes towards 0. The noise of a single case, {s}, stays.")
@mcq_t("linear")
def m_linbug(rng):
    n = rng.choice([30, 50, 80]); t = rng.choice([.5, 2, 3, 5]); s = rng.choice([3, 5, 8]); H = NP + f"# X: {n} rows, first column ones; y centred; noise sd {s}, prior sd {t}\n"
    c = [(H + f"C = np.linalg.inv(X.T @ X / {s} ** 2 + np.eye(X.shape[1]) / {t} ** 2)\nm = C @ X.T @ y / {s} ** 2\nsd = np.sqrt(x_new @ C @ x_new)\nprint('95% of new cases lie in', x_new @ m - 1.96 * sd, x_new @ m + 1.96 * sd)", "The noise of the new case is missing"),
         (H + f"C = np.linalg.inv(X.T @ X / {s} ** 2 + np.eye(X.shape[1]) * {t} ** 2)     # small sd = strong prior\nm = C @ X.T @ y / {s} ** 2", "The prior sd is used upside down"),
         (f"model = BayesianRidge().fit(X, y)\nprint('sd of the noise:', np.sqrt(model.alpha_))      # {n} rows", "alpha_ is read as a variance"),
         (f"# columns: income in euros, number of rooms, year of building; {n} rows\nC = np.linalg.inv(X.T @ X / {s} ** 2 + np.eye(3) / {t} ** 2)      # one prior sd for all", "The columns have different units")]
    return bug(rng, "m_linbug", c, [f"Add the variance of the noise: x·C·x + {s}².", "The prior brings the information 1 ÷ τ², not τ².", "alpha_ is 1 ÷ variance of the noise, so the sd is 1 ÷ √alpha_.", "One prior sd for all weights makes sense only after scaling."])
@mcq_t("linear")
def m_modelfit(rng):
    n = rng.choice([25, 40, 60]); big = rng.choice([400000, 2000000]); q, a = rng.choice([(f"{n} rows, a linear effect, and each prediction needs a range", 0), (f"{big:,} rows, a linear effect, only the mean is needed, and it must be fast", 1), (f"{n * 100:,} rows with jumps and interactions", 2), (f"ranges that keep their promise although the noise is not normal, and {n * 10} extra rows", 3), (f"only {n} patients, 15 columns and good earlier knowledge about the weights", 0), (f"{big:,} rows, many related columns, no ranges needed", 1), (f"{n * 200:,} rows, sharp rules and many categories", 2), (f"any finished model, {n * 20} calibration rows and a promise of 90%", 3)])
    o = ["Bayesian linear regression", "Ridge regression", "Gradient boosting", "Conformal ranges around a model"]
    return finish(rng, "m_modelfit", f"Which method fits best: **{q}**?", "", o[a], others(o, a), ["Few rows, earlier knowledge and the need for ranges are the reasons for a Bayesian line.", "With so many rows the prior hardly matters, and ridge is the cheapest line.", "A line cannot learn jumps. Trees can.", "Conformal ranges need only new rows, not a normal noise (lesson 15)."][a])

# ================= linear: coding =================
def rows1(rng):
    n = rng.randint(5, 8); x = [rng.randint(-5, 9) for _ in range(n)]; b = rng.choice([-2, 1.5, 2, 3]); y = [round(b * v + rng.uniform(-5, 5), 1) for v in x]
    if not any(x): x[0] = 3
    return x, y, rng.choice([2, 3, 4, 5]), rng.choice([.3, .5, 1, 2])
@code_t("linear")
def k_one(rng):
    x, y, s, t = rows1(rng); setup = NP + f"x = np.array({x})\ny = np.array({y})\nnoise, spread = {s}, {t}        # sd of the noise, sd of the prior of w (mean 0)"; sol = "info = (x ** 2).sum() / noise ** 2 + 1 / spread ** 2\nmean = round(float((x * y).sum() / noise ** 2 / info), 4)\nsd = round(float(1 / np.sqrt(info)), 4)"
    return task("k_one", "One weight with its uncertainty", "The model is y = w × x plus normal noise, without an intercept. Set `mean` and `sd` to the posterior mean and the posterior standard deviation of w. Round to 4.", setup, "mean = \nsd = ", [["float(mean)", after(setup, sol, "mean"), "mean is wrong."], ["float(sd)", after(setup, sol, "sd"), "sd is wrong."]], "Add the information of the data and of the prior first", sol)
def rows2(rng):
    n = rng.randint(8, 14); return NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\nX = np.column_stack([np.ones({n}), rng.normal(size=({n}, 2))])\ny = X @ np.array([{rng.randint(-3, 3)}, {rng.choice([1, 2, 3])}, {rng.choice([-2, -1, 1])}]) + rng.normal(0, {rng.choice([1, 2])}, {n})\nnoise = {rng.choice([1.5, 2, 3])}                     # sd of the noise\nspread = np.array([{rng.choice([10, 50, 100])}, {rng.choice([.5, 1, 2])}, {rng.choice([.5, 1, 2])}])     # prior sd of the three weights (means 0)\nx_new = np.array([1, {round(rng.uniform(-3, 3), 1)}, {round(rng.uniform(-3, 3), 1)}])"
CM = "C = np.linalg.inv(X.T @ X / noise ** 2 + np.diag(1 / spread ** 2))\nm = C @ X.T @ y / noise ** 2\n"
@code_t("linear")
def k_closed(rng):
    setup = rows2(rng); sol = CM + "weights = [round(float(v), 4) for v in m]\nsds = [round(float(v), 4) for v in np.sqrt(np.diag(C))]"
    return task("k_closed", "All weights at once", "`X` has a column of ones and two more columns. Each weight has a normal prior with mean 0 and its own standard deviation in `spread`. Set `weights` to the list of the posterior means and `sds` to the list of the posterior standard deviations. Round to 4.", setup, "weights = \nsds = ", [["[float(v) for v in weights]", after(setup, sol, "weights"), "weights is wrong."], ["[float(v) for v in sds]", after(setup, sol, "sds"), "sds is wrong."]], "The information matrix is data plus prior; np.linalg.inv gives the covariance, with the variances on its diagonal", sol)
@code_t("linear")
def k_ranges(rng):
    z = rng.choice([1.64, 1.96, 2.58]); setup = rows2(rng) + "\n" + CM.strip() + "            # posterior mean and covariance"; sol = f"line = x_new @ C @ x_new\ncentre = x_new @ m\nmean_range = [round(float(centre - {z} * np.sqrt(line)), 3), round(float(centre + {z} * np.sqrt(line)), 3)]\nsd = np.sqrt(line + noise ** 2)\ncase_range = [round(float(centre - {z} * sd), 3), round(float(centre + {z} * sd), 3)]"
    return task("k_ranges", "Two ranges for one place", f"`m` and `C` are the posterior mean and covariance of the weights. For the row `x_new`, set `mean_range` to `[low, high]` for the **average** outcome of such rows, and `case_range` to `[low, high]` for **one new** outcome. Use ± {z} standard deviations and round to 3.", setup, "mean_range = \ncase_range = ", [["[float(v) for v in mean_range]", after(setup, sol, "mean_range"), "mean_range is wrong."], ["[float(v) for v in case_range]", after(setup, sol, "case_range"), "case_range is wrong."]], "The variance of the line is x_new @ C @ x_new. What does a single case have in addition?", sol)
@code_t("linear")
def k_fixline(rng):
    setup = rows2(rng); good = CM + "guess = round(float(x_new @ m), 4)\nsd = round(float(np.sqrt(x_new @ C @ x_new + noise ** 2)), 4)"; bad = "C = np.linalg.inv(X.T @ X / noise ** 2 + np.diag(spread ** 2))\nm = C @ X.T @ y\nguess = round(float(x_new @ m), 4)\nsd = round(float(np.sqrt(x_new @ C @ x_new) + noise), 4)"
    return task("k_fixline", "Repair the Bayesian line", "The program should give the posterior mean `guess` and the standard deviation `sd` for one **new case** `x_new`. `noise` and `spread` are standard deviations. There are three mistakes. Correct them.", setup, bad, [["float(guess)", after(setup, good, "guess"), "guess is wrong."], ["float(sd)", after(setup, good, "sd"), "sd is wrong."]], "Information is 1 ÷ variance, and it is variances that add up", good)
@code_t("linear")
def k_bridge(rng):
    n = rng.choice([30, 40, 50]); setup = NP + f"from sklearn.linear_model import BayesianRidge\nrng = np.random.default_rng({rng.randint(1, 9999)})\nX = rng.normal(size=({n}, 4))\ny = {rng.randint(10, 60)} + X @ rng.normal(0, 2, 4) + rng.normal(0, {rng.choice([2, 3, 4])}, {n})\nX_new = rng.normal(size=(3, 4))"
    sol = "model = BayesianRidge().fit(X, y)\nguess, sd = model.predict(X_new, return_std=True)\nguesses = [round(float(v), 3) for v in guess]\nsds = [round(float(v), 3) for v in sd]\nnoise = round(float(1 / np.sqrt(model.alpha_)), 3)"
    return task("k_bridge", "BayesianRidge with ranges", "Fit `BayesianRidge()` with its default settings on X and y. Set `guesses` and `sds` to the lists of the means and the standard deviations for the rows of `X_new`, and `noise` to the estimated **standard deviation** of the noise. Round to 3.", setup, "guesses = \nsds = \nnoise = ", [["[float(v) for v in guesses]", after(setup, sol, "guesses"), "guesses is wrong."], ["[float(v) for v in sds]", after(setup, sol, "sds"), "sds is wrong."], ["float(noise)", after(setup, sol, "noise"), "noise is wrong."]], "return_std=True; the attribute alpha_ is 1 ÷ variance", sol)

# ================= process: multiple choice =================
@mcq_t("process")
def m_kernel(rng):
    h, l, d = rng.choice([1, 2, 3]), rng.choice([1, 2, 3, 4, 5]), rng.choice([1, 2, 3, 4, 5, 6]); d = min(d, 2 * l); a = rng.randint(0, 9); k = h * h * _m.exp(-d * d / (2 * l * l)); r, w = near(rng, k, [h * h * _m.exp(-d / l), h * _m.exp(-d * d / (2 * l * l)) * .8, h * h * _m.exp(-d * d / (l * l)) * .9, h * h, h * h * (1 - _m.exp(-d * d / (2 * l * l))), k * 1.3, k * .7, k * 1.7, k * .45, h * h * 1.5], "{:.3f}")
    return finish(rng, "m_kernel", f"An RBF kernel has height {h} and length {l}. What is the covariance of the curve at the places {a} and {a + d}?", "", r, w, f"{h}² × exp(−{d}² ÷ (2 × {l}²)) = {k:.3f}.")
@mcq_t("process")
def m_onepoint(rng):
    c = rng.choice([.2, .3, .4, .5, .6, .7, .8, .9]); y = rng.choice([2, 3, 4, 5, 6, 8, 10]); v = rng.choice([.1, .25, .5, 1]); m = c / (1 + v) * y; r, w = near(rng, m, [c * y, y, c * y / v if v < 1 else c * y * 2, (1 - c) * y, y / (1 + v), m * .7, m * 1.35, m / 2, c / (1 + v)], "{:.2f}")
    return finish(rng, "m_onepoint", f"A Gaussian process has mean level 0 and height 1. One measurement is known: {y}, with a noise **variance** of {v}. The kernel between its place and a new place is {c}. What is the mean at the new place?", "", r, w, f"{c} ÷ (1 + {v}) × {y} = {m:.2f}. The known point has the variance height² + noise variance.")
@mcq_t("process")
def m_faraway(rng):
    h, l, L = rng.choice([1.5, 2, 3, 4, 5]), rng.choice([1, 2, 3]), rng.choice([0, 10, 20, 50]); e = rng.choice([10, 12, 20]); y = L + rng.randint(3, 9); f = e + 40 * l
    return finish(rng, "m_faraway", f"A Gaussian process has mean level {L}, height {h:g} and length {l}. The data lies between 0 and {e}, and the last value is {y}. What does it say about the curve at place {f}?", "", f"mean {L}, sd {h:g}", [f"mean {y}, sd {h:g}", f"mean {y}, sd 0", f"mean {L}, sd {h * 10:g}"] if rng.random() < .5 else [f"mean {y}, sd {h:g}", f"mean {L}, sd 0", f"mean {y + 40}, sd {h * 40:g}"], "Far from all data the kernel is almost 0. Only the prior is left: the mean level and the height.")
@mcq_t("process")
def m_length(rng):
    s = rng.choice([2, 3, 4, 5]); T = lambda v: f"{v * rng.uniform(.95, 1.05):.2f}"; a = rng.randrange(3); tr, te = [(T(s * .08), T(s * 2.4)), (T(s * 2.8), T(s * 2.9)), (T(s * .95), T(s * 1.06))][a]
    o = ["The length is too short, or the noise part is missing", "The length is too long for this curve", "The setting is good: what is left is noise", "The data has too many rows for a kernel"]
    return finish(rng, "m_length", f"The noise of the measurements has a standard deviation of {s}. How do you read this result of a Gaussian process?", f"RMSE on training rows   {tr}\nRMSE on new rows        {te}", o[a], others(o, a), ["Almost no error in training and a large one on new rows: the curve follows the noise.", "Both errors are far above the noise: the curve is too stiff.", "Both errors are close to the noise, so there is little left to learn."][a])
@mcq_t("process")
def m_cost(rng):
    k = rng.choice([2, 3, 4, 5, 10]); n = rng.choice([500, 1000, 2000, 3000]); mem = rng.random() < .5; v = k ** 2 if mem else k ** 3; r, w = near(rng, v, [k, k ** 2, k ** 3, k ** 4, 2 * k, 3 * k, k + 2, max(k // 2, 1) if k > 3 else 1, v * 1.5, v * 3], "{:.0f}")
    return finish(rng, "m_cost", f"A Gaussian process is trained on {n:,} rows. You now take {k * n:,} rows. By about which factor does the **{'memory for the matrix' if mem else 'time to solve the system'}** grow?", "", r, w, f"The matrix has n × n numbers, and solving it takes time in proportion to n³. Here n grows by {k}, so the factor is {k}^{2 if mem else 3} = {v}.")
@mcq_t("process")
def m_nextpoint(rng):
    u = rng.choice(["well", "field", "hour", "sensor", "street"]); g = [round(rng.uniform(5, 30), 1) for _ in range(4)]; s = rng.sample([.3, .5, .8, 1.1, 1.5, 2.1, 2.6, 3.2], 4)
    while s.index(max(s)) == g.index(max(g)): rng.shuffle(s)
    N = "ABCD"; i = s.index(max(s))
    return finish(rng, "m_nextpoint", f"You may take one more measurement to learn the map. At which {u} is the present Gaussian process the least sure?", f"{u:8} mean    sd\n" + "\n".join(f"{x:8} {a:<6}  {b}" for x, a, b in zip(N, g, s)), N[i], others(list(N), i), "To learn the map, measure where the sd is largest. The mean says where the values are high, not where knowledge is missing.")
@mcq_t("process")
def m_gpbug(rng):
    l = rng.choice([1, 2, 5]); n = rng.choice([60, 80, 200]); lv = rng.choice([40, 100, 250]); H = "from sklearn.gaussian_process import GaussianProcessRegressor\nfrom sklearn.gaussian_process.kernels import RBF, WhiteKernel\n"
    c = [(H + f"# {n} noisy measurements\ngp = GaussianProcessRegressor(RBF({l}), normalize_y=True).fit(X, y)", "The model has no noise part"),
         (H + f"# y is about {lv}, X_far lies far outside the data\ngp = GaussianProcessRegressor(RBF({l}) + WhiteKernel()).fit(X, y)\nprint(gp.predict(X_far))      # prints values near 0", "The outcome was not centred"),
         (H + f"for length in [0.01, 0.1, {l}, 10]:\n    gp = GaussianProcessRegressor(RBF(length) + WhiteKernel(1.0), optimizer=None, normalize_y=True)\n    print(length, gp.fit(X, y).score(X, y))      # take the length with the best score", "The length is chosen on the training rows"),
         (H + f"# X has {n * 1000:,} rows\ngp = GaussianProcessRegressor(RBF({l}) + WhiteKernel(), normalize_y=True).fit(X, y)", "The matrix is too large for this method")]
    return bug(rng, "m_gpbug", c, ["Without WhiteKernel or alpha, the curve goes through every noisy point.", "Far from the data the model returns to its mean level, 0. Use normalize_y=True or subtract the mean.", "The shortest length always wins on the training rows. Use the evidence or new rows.", "The matrix has n × n numbers, and the time grows with n³. Use another model or a sample."])

# ================= process: coding =================
KER = "def kernel(p, q):\n    return height ** 2 * np.exp(-(p[:, None] - q[None, :]) ** 2 / (2 * length ** 2))\n"
def gpdata(rng):
    n = rng.randint(4, 6); x = sorted(rng.sample(range(0, 15), n)); y = [round(rng.uniform(-4, 4), 1) for _ in x]; new = sorted(rng.sample([v + .5 for v in range(0, 16)], 3))
    return NP + f"x = np.array({[float(v) for v in x]})\ny = np.array({y})             # measured values minus the mean level\nnew = np.array({new})\nheight, length, noise = {rng.choice([1.5, 2.0, 3.0])}, {rng.choice([1.0, 1.5, 2.0, 3.0])}, {rng.choice([.3, .5, .7])}      # noise: a standard deviation"
@code_t("process")
def k_kernel(rng):
    setup = gpdata(rng); sol = KER + "K = kernel(new, x)\nshares = [[round(float(v), 4) for v in row] for row in K]"
    return task("k_kernel", "Write the kernel", "Write `kernel(p, q)`: a table with one row for each place in the array p and one column for each place in the array q. Each cell is the RBF covariance of the two places, with the given `height` and `length`.", setup, "def kernel(p, q):\n    pass", [["np.shape(kernel(new, x))[0]", 3, "one row for each place in p."], ["[[round(float(v), 4) for v in row] for row in kernel(new, x)]", after(setup, sol, "shares"), "kernel is wrong."]], "p[:, None] - q[None, :] gives all differences at once", KER.strip())
@code_t("process")
def k_gp(rng):
    setup = gpdata(rng) + "\n" + KER.strip(); sol = "K = kernel(x, x) + noise ** 2 * np.eye(len(x))\nk = kernel(new, x)\npart = np.linalg.solve(K, k.T).T\nmeans = [round(float(v), 4) for v in part @ y]\nsds = [round(float(v), 4) for v in np.sqrt(height ** 2 - (part * k).sum(axis=1))]"
    return task("k_gp", "A Gaussian process by hand", "Use the finished `kernel`. For the places in `new`, set `means` to the list of the posterior means and `sds` to the list of the posterior standard deviations of the **curve** (without the noise of a new measurement). Round to 4.", setup, "means = \nsds = ", [["[float(v) for v in means]", after(setup, sol, "means"), "means is wrong."], ["[float(v) for v in sds]", after(setup, sol, "sds"), "sds is wrong."]], "Add the noise variance to the diagonal of kernel(x, x), then use np.linalg.solve", sol)
@code_t("process")
def k_fixgp(rng):
    setup = gpdata(rng) + "\n" + KER.strip(); good = "K = kernel(x, x) + noise ** 2 * np.eye(len(x))\nk = kernel(new, x)\nmeans = [round(float(v), 4) for v in k @ np.linalg.solve(K, y)]\nvariance = height ** 2 - (k * np.linalg.solve(K, k.T).T).sum(axis=1)\nsds = [round(float(v), 4) for v in np.sqrt(variance + noise ** 2)]"; bad = "K = kernel(x, x) + noise ** 2\nk = kernel(new, x)\nmeans = [round(float(v), 4) for v in k @ np.linalg.solve(K, y)]\nvariance = height - (k * np.linalg.solve(K, k.T).T).sum(axis=1)\nsds = [round(float(v), 4) for v in np.sqrt(np.abs(variance) + noise)]"
    return task("k_fixgp", "Repair the Gaussian process", "The program should give, for the places in `new`, the posterior means and the standard deviations of a **new measurement** there. `height` and `noise` are standard deviations. It has three mistakes. Correct them.", setup, bad, [["[float(v) for v in means]", after(setup, good, "means"), "means is wrong."], ["[float(v) for v in sds]", after(setup, good, "sds"), "sds is wrong."]], "Which cells of K get noise? Which numbers are variances?", good)
@code_t("process")
def k_evidence(rng):
    setup = gpdata(rng).replace("height, length, noise", "height, _, noise") + f"\nlengths = {sorted(rng.sample([.3, .5, 1.0, 2.0, 3.0, 5.0, 8.0], 4))}\ndef log_evidence(K, y):            # K: kernel table with the noise on its diagonal\n    return -0.5 * y @ np.linalg.solve(K, y) - 0.5 * np.linalg.slogdet(K)[1] - len(y) / 2 * np.log(2 * np.pi)"
    sol = "table = {}\nfor length in lengths:\n    K = height ** 2 * np.exp(-(x[:, None] - x[None, :]) ** 2 / (2 * length ** 2)) + noise ** 2 * np.eye(len(x))\n    table[length] = float(log_evidence(K, y))\nbest = max(table, key=table.get)\nvalue = round(table[best], 3)"
    return task("k_evidence", "Choose the length", "`log_evidence(K, y)` is finished. For each length in `lengths`, build the table K for the places x (RBF kernel with the given height, plus the noise). Set `best` to the length with the best evidence and `value` to its log evidence, rounded to 3.", setup, "best = \nvalue = ", [["float(best)", after(setup, sol, "best"), "best is wrong."], ["float(value)", after(setup, sol, "value"), "value is wrong."]], "The log evidence is higher (less negative) for better settings", sol)
@code_t("process")
def k_skgp(rng):
    h, l, s = rng.choice([1.5, 2.0, 3.0]), rng.choice([1.0, 2.0, 3.0]), rng.choice([.3, .5, 1.0]); n = rng.choice([12, 15, 20]); setup = NP + f"from sklearn.gaussian_process import GaussianProcessRegressor\nfrom sklearn.gaussian_process.kernels import RBF, ConstantKernel\nrng = np.random.default_rng({rng.randint(1, 9999)})\nX = rng.uniform(0, 10, ({n}, 1))\ny = {h} * np.sin(X[:, 0] / {l}) + rng.normal(0, {s}, {n})\nX_new = np.array([[2.5], [{rng.randint(11, 14)}.0]])"
    sol = f"gp = GaussianProcessRegressor(ConstantKernel({h} ** 2) * RBF({l}), alpha={s} ** 2, optimizer=None).fit(X, y)\nmean, sd = gp.predict(X_new, return_std=True)\nmeans = [round(float(v), 3) for v in mean]\nsds = [round(float(v), 3) for v in sd]"
    return task("k_skgp", "The same with scikit-learn", f"Fit a `GaussianProcessRegressor` with an RBF kernel of length {l}, height {h} and measurement noise with standard deviation {s}. Keep these settings fixed (`optimizer=None`). Set `means` and `sds` to the lists of the means and standard deviations for `X_new`, rounded to 3.", setup, "means = \nsds = ", [["[float(v) for v in means]", after(setup, sol, "means"), "means is wrong."], ["[float(v) for v in sds]", after(setup, sol, "sds"), "sds is wrong."]], "ConstantKernel(height ** 2) * RBF(length); the setting alpha is a variance", sol)

# ================= decide: multiple choice =================
@mcq_t("decide")
def m_pays(rng):
    while True:
        p = rng.randint(2, 19) * 5; g, l = rng.choice([200, 500, 1000, 2000, 3000, 5000]), rng.choice([200, 500, 1000, 2000, 4000, 6000]); A, B = (100 - p) * l / 100, p * g / 100
        if abs(A - B) > .15 * max(A, B) and (p > 50) != (B > A): break
        if abs(A - B) > .15 * max(A, B) and rng.random() < .3: break
    w = rng.choice(["a new machine", "a new supplier", "a new price list", "a new form", "a new route plan"]); c = B > A; o = [f"Change: its expected loss is {A:,.0f}, against {B:,.0f}", f"Stay: its expected loss is {B:,.0f}, against {A:,.0f}"]
    act, no = ("Change", "Stay") if c else ("Stay", "Change")
    wrong = [f"{act}: only the possible {'gain' if c else 'loss'} of {(g if c else l):,} euros counts", f"{no}: a chance of {p}% is {'not yet proof' if c else 'above zero, and that is enough'}", f"{no}: its expected loss is {min(A, B):,.0f}, against {max(A, B):,.0f}"]
    return finish(rng, "m_pays", f"A posterior says: {w} is better with a chance of {p}%. If it is better, you gain {g:,} euros. If it is worse, you lose {l:,} euros. Which decision has the right reason?", "", o[0 if c else 1], wrong, f"Changing loses {100 - p}% × {l:,} = {A:,.0f} on average. Staying gives away {p}% × {g:,} = {B:,.0f}.")
@mcq_t("decide")
def m_draws(rng):
    n = 8; a = [round(rng.uniform(.05, .3), 2) for _ in range(n)]; b = [round(rng.uniform(.05, .3), 2) for _ in range(n)]; b = [v if v != u else round(v + .01, 2) for u, v in zip(a, b)]; c = sum(v < u for u, v in zip(a, b))
    if c in (0, n): a[0], b[0] = b[0], a[0]; c = sum(v < u for u, v in zip(a, b))
    r, w = near(rng, c / n, [i / n for i in range(n + 1)], "{:.3f}")
    return finish(rng, "m_draws", "The table shows eight draws from the posteriors of two failure rates. What is the estimated probability that B has the **lower** failure rate?", "draw " + "".join(f"{i + 1:>6}" for i in range(n)) + "\nA    " + "".join(f"{v:>6.2f}" for v in a) + "\nB    " + "".join(f"{v:>6.2f}" for v in b), r, w, f"Compare the two rates draw by draw. B is lower in {c} of {n} draws.")
@mcq_t("decide")
def m_eloss(rng):
    N = rng.sample(["Order 100", "Order 200", "Order 300", "Order 400", "Order 500"], 4)
    N.sort(); p = rng.choice([[.5, .3, .2], [.2, .5, .3], [.3, .4, .3], [.6, .3, .1], [.1, .3, .6]])
    while True:
        T = [[rng.randint(0, 12) * 10 for _ in range(3)] for _ in N]; E = [sum(x * y for x, y in zip(p, t)) for t in T]; z = sorted(E); i = E.index(z[0]); mx = [max(t) for t in T]
        if z[1] - z[0] > 4 and (min(mx) != mx[i] or min(t[p.index(max(p))] for t in T) != T[i][p.index(max(p))]): break
    return finish(rng, "m_eloss", "The table gives the loss in euros for each action, for low, medium and high demand. The last row holds the posterior probabilities. Which action has the lowest expected loss?", "action        low   medium   high\n" + "\n".join(f"{a:12} {t[0]:4} {t[1]:8} {t[2]:6}" for a, t in zip(N, T)) + f"\nprobability  {p[0]:4} {p[1]:8} {p[2]:6}", N[i], others(N, i), "Expected losses: " + ", ".join(f"{a}: {e:.0f}" for a, e in zip(N, E)) + ".")
@mcq_t("decide")
def m_thompson(rng):
    while True:
        s = [rng.randint(1, 40) for _ in range(4)]; n = [v + rng.randint(3, 160) for v in s]; m = [(1 + a) / (2 + b) for a, b in zip(s, n)]; d = [round(min(max(x + rng.gauss(0, 1.3) * _m.sqrt(x * (1 - x) / (b + 3)), .01), .99), 2) for x, b in zip(m, n)]
        if len(set(d)) == 4 and d.index(max(d)) != m.index(max(m)): break
    N = ["A", "B", "C", "D"]; i = d.index(max(d))
    return finish(rng, "m_thompson", "Thompson sampling has drawn one value from the posterior of each offer. Which offer does the next visitor see?", "offer   sales   views   draw\n" + "\n".join(f"{a}      {x:6}  {b:6}   {v:.2f}" for a, x, b, v in zip(N, s, n, d)), N[i], others(N, i), f"Only the draw decides. Offer {N[i]} has the highest one, {d[i]:.2f}, although offer {N[m.index(max(m))]} has the best average so far.")
@mcq_t("decide")
def m_accept(rng):
    o, r_ = rng.choice([.02, .04, .05, .1, .2]), rng.choice([.05, .1, .2, .25, .3, .4, .5, .6, .75, .8, 1.5, 2, 3]); v = min(1, r_); r, w = near(rng, v, [1 - v, o * r_, v / 2, .5, 1, 0, .9, .15, v * 1.5 if v < .6 else v * .6, .35, .7], "{:.3g}")
    return finish(rng, "m_accept", f"A Metropolis walk stands at a value with score {o:g}. It proposes a value with score {o * r_:.3g}. What is the probability that it moves?", "", r, w, f"The ratio is {o * r_:.3g} ÷ {o:g} = {r_:g}. " + ("A higher score is always accepted." if r_ > 1 else "A lower score is accepted with this probability."))
@mcq_t("decide")
def m_chain(rng):
    a = rng.randrange(4); c = rng.choice([.2, .5, 1.5, 4.0]); J = lambda k: "   ".join(f"{c * (1 + rng.uniform(-k, k)):.3f}" for _ in range(4))
    mv, me, rh = [(f"{rng.randint(95, 99)}%", J(.35), f"{rng.uniform(1.4, 2.5):.2f}"), (f"{rng.randint(1, 3)}%", J(.03), f"{rng.uniform(1.05, 1.15):.2f}"), (f"{rng.randint(28, 48)}%", J(.004), "1.00"), (f"{rng.randint(28, 48)}%", "   ".join(f"{v:.3f}" for v in rng.sample([c, c * 1.004, c * .997, c * 2.6], 4)), f"{rng.uniform(1.6, 3):.2f}")][a]
    o = ["The steps are too small to cover the curve", "The steps are too large, so the walk stands still", "The chains agree, and the draws can be used", "One chain is stuck in another region"]
    return finish(rng, "m_chain", "Four Metropolis chains with different starts have finished. What does this result show?", f"steps accepted     {mv}\nmeans of the four  {me}\nR-hat              {rh}", o[a], others(o, a), ["Almost every step is accepted, and the chains still disagree: they move too slowly.", "Nearly all proposals are refused, so there are few different values.", "R-hat is 1.00, the means agree, and a normal part of the steps is accepted.", "Three means agree and one is far away. Do not simply drop this chain; look for a second peak."][a])
@mcq_t("decide")
def m_tool(rng):
    t, e = rng.choice(EVENTS); n = rng.choice([20, 40, 60]); k = rng.choice([12, 25, 40]); a = rng.randrange(4)
    q = [f"the share of {t} that {e}, with a beta prior and {n} cases", f"one unknown rate with an unusual prior that has two peaks, and {n} cases", f"rates of {t} for {k} regions in {k // 4} countries, with common priors for regions and for countries", f"a smooth curve through {n} measurements in one column, with a range at each place"][a]
    o = ["Two additions: the beta formula", "A grid of a few hundred values", "MCMC with a tool such as PyMC or Stan", "A Gaussian process"]
    return finish(rng, "m_tool", f"Which method is the simplest that works for this posterior: **{q}**?", "", o[a], others(o, a), ["Beta prior and yes/no data give a beta posterior.", "For one unknown number, a grid works with every prior.", "Many unknown numbers in groups have no simple formula, and a grid would be far too large.", "It puts a prior on whole smooth curves and gives a mean and an sd at each place."][a])

# ================= decide: coding =================
def ab(rng):
    n1, n2 = rng.choice([100, 200, 400]), rng.choice([40, 60, 100]); s1 = rng.randint(n1 // 10, n1 // 4); s2 = rng.randint(n2 // 12, n2 // 5); return NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\nold = rng.beta({1 + s1}, {1 + n1 - s1}, 5000)      # draws: failure rate of the old machine\nnew = rng.beta({1 + s2}, {1 + n2 - s2}, 5000)      # draws: failure rate of the new machine"
@code_t("decide")
def k_better(rng):
    parts, cost, price = rng.choice([5000, 10000, 20000]), rng.choice([10, 20, 30]), rng.choice([2000, 4000, 6000, 8000]); setup = ab(rng) + f"\nparts, cost, price = {parts}, {cost}, {price}"
    sol = "gain = parts * cost * (old - new) - price\nbetter = round(float((new < old).mean()), 4)\npays = round(float((gain > 0).mean()), 4)\nmean_gain = round(float(gain.mean()), 1)"
    return task("k_better", "Better, and does it pay?", "You make `parts` parts a year, a failed part costs `cost` euros, and the new machine costs `price` euros once. Calculate the gain of the first year for each pair of draws. Set `better` to the probability that the new failure rate is lower, `pays` to the probability that the gain is above 0 (both rounded to 4), and `mean_gain` to the mean gain, rounded to 1.", setup, "better = \npays = \nmean_gain = ", [["float(better)", after(setup, sol, "better"), "better is wrong."], ["float(pays)", after(setup, sol, "pays"), "pays is wrong: subtract the price."], ["float(mean_gain)", after(setup, sol, "mean_gain"), "mean_gain is wrong."]], "The share of draws for which something is true estimates its probability", sol)
@code_t("decide")
def k_action(rng):
    c, m = rng.choice([1, 2, 3]), rng.choice([5, 8, 10]); setup = NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\ndemand = rng.poisson(rng.gamma({rng.randint(20, 40)}, 1.0, 4000)).astype(int)      # draws of tomorrow's demand\nwaste, empty = {c}, {m}         # euros for each portion too many, and for each portion missing\namounts = list(range(10, 71, 5))"
    sol = "def loss(q):\n    return (waste * np.maximum(q - demand, 0) + empty * np.maximum(demand - q, 0)).mean()\nbest = min(amounts, key=loss)\nlowest = round(float(loss(best)), 3)"
    w = rng.choice(["A hospital kitchen cooks meals", "A bakery bakes bread", "A pharmacy orders doses", "A shop orders salads"])
    return task("k_action", "The amount with the lowest expected loss", f"{w} for tomorrow. `demand` holds draws from the posterior. If the amount is too high, each extra portion costs `waste`; if it is too low, each missing portion costs `empty`. Set `best` to the value in `amounts` with the lowest mean loss over all draws, and `lowest` to this mean loss, rounded to 3.", setup, "best = \nlowest = ", [["int(best)", after(setup, sol, "best"), "best is wrong."], ["float(lowest)", after(setup, sol, "lowest"), "lowest is wrong."]], "np.maximum(q - demand, 0) is the number of extra portions in each draw", sol)
@code_t("decide")
def k_thompson(rng):
    T = [round(rng.uniform(.05, .4), 2) for _ in range(3)]; v = rng.choice([100, 200, 300]); setup = NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\nluck = np.random.default_rng({rng.randint(1, 9999)}).random({v})      # one number for each visitor\ntrue = {T}"
    sol = f"yes, no = np.zeros(3), np.zeros(3)\nfor v in range({v}):\n    i = int(np.argmax(rng.beta(1 + yes, 1 + no)))\n    if luck[v] < true[i]:\n        yes[i] += 1\n    else:\n        no[i] += 1\nshown = [int(c) for c in yes + no]\nsales = int(yes.sum())"
    return task("k_thompson", "Thompson sampling", f"Run Thompson sampling for three offers and {v} visitors. Each offer starts with the prior Beta(1, 1). For each visitor v, draw one value for all three offers with a **single** call of `rng.beta` with two arrays (first a, then b), show the offer with the highest draw, and count a sale if `luck[v] < true[i]`. Set `shown` to the list of the views of each offer and `sales` to the number of all sales.", setup, "yes, no = np.zeros(3), np.zeros(3)\nshown = \nsales = ", [["[int(c) for c in shown]", after(setup, sol, "shown"), "shown is wrong."], ["int(sales)", after(setup, sol, "sales"), "sales is wrong."]], "a = 1 + yes and b = 1 + no, updated after every visitor", sol)
def walkdata(rng):
    a, b = rng.randint(2, 9), rng.randint(3, 15); n = rng.choice([200, 400]); return NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\nsteps = rng.normal(0, {rng.choice([.1, .2, .3])}, {n})      # proposed steps\nluck = rng.random({n})                 # one number for each step\ndef score(p):                          # prior x likelihood\n    return p ** {a} * (1 - p) ** {b} if 0 < p < 1 else 0.0\nstart = {rng.choice([.3, .4, .5, .6])}"
WALK = "p, path, moved = start, [], 0\nfor step, u in zip(steps, luck):\n    new = p + step\n    if u < score(new) / score(p):\n        p = new\n        moved += 1\n    path.append(p)\n"
@code_t("decide")
def k_metro(rng):
    setup = walkdata(rng); w = rng.choice([50, 100]); sol = WALK + f"mean = round(float(np.mean(path[{w}:])), 4)"
    return task("k_metro", "A Metropolis walk", f"Walk from `start`. In each step, propose the present value plus the next number of `steps`. Move if the next number of `luck` is **below** the ratio of the two scores. Write the present value into the list `path` after every step, also after a refusal. Set `moved` to the number of accepted steps and `mean` to the mean of `path` without its first {w} values, rounded to 4.", setup, "p, path, moved = start, [], 0\nmean = ", [["len(path)", after(setup, sol, "len(path)"), "path needs one value for each step."], ["int(moved)", after(setup, sol, "moved"), "moved is wrong."], ["float(mean)", after(setup, sol, "mean"), "mean is wrong."]], "The ratio is score(new) / score(p). A ratio above 1 is always above u", sol)
@code_t("decide")
def k_fixmetro(rng):
    setup = walkdata(rng); good = WALK + "mean = round(float(np.mean(path)), 4)"; bad = "p, path, moved = start, [], 0\nfor step, u in zip(steps, luck):\n    new = start + step\n    if score(new) > score(p):\n        p = new\n        moved += 1\n        path.append(p)\nmean = round(float(np.mean(path)), 4)"
    return task("k_fixmetro", "Repair the walk", "The program should draw from the posterior with the Metropolis algorithm, using one number of `steps` and one number of `luck` in each step (move if this number is below the chance to move). It has three mistakes. Correct them. `mean` is the mean of all visited values.", setup, bad, [["len(path)", after(setup, good, "len(path)"), "path is wrong: how many values does a walk have?"], ["int(moved)", after(setup, good, "moved"), "moved is wrong."], ["float(mean)", after(setup, good, "mean"), "mean is wrong."]], "From where does a step start? What happens with a lower score? What do you write down after a refusal?", good)

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
