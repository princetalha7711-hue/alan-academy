# Machine Learning lesson 19 (anomaly detection): question templates. Answers are computed by running Python.
import math, statistics as st
try:
    from qlib import *
except ImportError:
    pass

NP = "import numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
def f3(v): return f"{v:.3f}"
def f2(v): return f"{v:.2f}"
def f1(v): return f"{v:.1f}"
def g(v): return f"{v:g}"
def whole(v): return f"{v:,.0f}"
def near(rng, right, cands, fmt=f3):
    """three wrong numbers, in random order, that differ from the right one and from each other after formatting"""
    cands = list(cands); rng.shuffle(cands); out = []; k = 1
    for c in cands:
        if fmt(c) != fmt(right) and fmt(c) not in out: out.append(fmt(c))
    while len(out) < 3:
        c = right * (1 + .23 * k) + (1 if fmt is whole else .013) * k; k += 1
        if fmt(c) != fmt(right) and fmt(c) not in out: out.append(fmt(c))
    return out[:3]
def others(rng, right, options): return rng.sample([v for v in options if v != right], 3)
def cn(n): return 2 * (math.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n
def mad(x): m = st.median(x); return st.median([abs(v - m) for v in x])
THINGS = [("pump", "pumps", "temperature"), ("meter", "meters", "daily use"), ("lorry", "lorries", "fuel use"), ("fridge", "fridges", "power"), ("cow", "cows", "daily steps"), ("shop", "shops", "refunds per day"), ("lift", "lifts", "vibration"), ("oven", "ovens", "heat loss")]
def values(rng, n, odd=True):
    """n small whole numbers with a MAD above 0, and one extreme value"""
    while True:
        b = rng.randint(15, 90); x = [b + rng.randint(-5, 5) for _ in range(n - odd)] + [b + rng.choice([-1, 1]) * rng.randint(14, 45)] * odd; rng.shuffle(x)
        if mad(x) > 0 and min(x) > 0: return x

# ---------------- multiple choice ----------------
@mcq_t("simple")
def m_mad(rng):
    x = values(rng, 5); r = mad(x); m = st.median(x)
    return finish(rng, "m_mad", f"What is the MAD (median absolute deviation) of {', '.join(map(str, x))}?", "", g(r), near(rng, r, [m, sum(abs(v - m) for v in x) / 5, max(x) - min(x), r / 2, r - 1 if r > 1 else r + 1, .6745 * r], g), f"The median is {m}. The sorted distances are {sorted(abs(v - m) for v in x)}. Take the middle one.")
@mcq_t("simple")
def m_rz(rng):
    m, d = rng.randint(20, 200), rng.choice([1, 2, 3, 4, 5, 8]); x = m + rng.choice([-1, 1]) * round(d * rng.uniform(3, 14)); r = .6745 * (x - m) / d; o, os_, w = rng.choice(THINGS)
    return finish(rng, "m_rz", f"The {w} of {os_} has a median of {m} and a MAD of {d}. One {o} has the value {x}. What is its robust z-score?", "", f1(r), near(rng, r, [(x - m) / d, -r, (x - m) / d / .6745, .6745 * (x - m), r / 2], f1), f"0.6745 × ({x} − {m}) / {d}.")
@mcq_t("simple")
def m_load(rng):
    n, per, p = rng.choice([50, 80, 120, 200, 400]), rng.choice([("minute", 1440), ("hour", 24), ("five minutes", 288), ("ten minutes", 144)]), rng.choice([.0005, .001, .0027, .01]); r = n * per[1] * p; os_ = rng.choice(THINGS)[1]
    return finish(rng, "m_load", f"{n} healthy {os_} send one reading every {per[0]}. The limit flags {p:.2%} of healthy readings. How many false alarms come on a normal day?", "", f1(r), near(rng, r, [n * p, r * 10, r / 24, r * 3, r * 24, r / 2.5], f1), f"{n} × {per[1]:,} readings × {p}.")
@mcq_t("simple")
def m_any(rng):
    m, p = rng.choice([5, 8, 10, 15, 20, 30, 50]), rng.choice([.0005, .0027, .005, .01, .02]); r = 1 - (1 - p) ** m; F = lambda v: f"{v:.2%}"
    return finish(rng, "m_any", f"A machine has {m} independent sensors. Each one passes its limit by chance in {p:.2%} of healthy readings. How likely is it that at least one sensor of a healthy machine passes its limit?", "", F(r), near(rng, r, [p, p ** 2 * m, (1 - p) ** m, p / m, 2 * r], F), f"1 − (1 − {p})^{m}.")
@mcq_t("simple")
def m_ctx(rng):
    k = rng.randrange(3); o, os_, w = rng.choice(THINGS); n = rng.randint(4, 19)
    q = [f"Each {o} has its own usual {w}, and these levels differ a lot. {n} faults were missed by one limit for all", f"The {w} of {os_} is always higher by day than by night. All {n} missed faults happened at night", f"The {w} of {os_} is strongly skewed: many small and a few large values. {n} healthy {os_} ring every day"][k]
    O = [f"Give each {o} its own median and MAD", "Set limits for each hour of the day", "Take the logarithm before setting limits", "Raise the limit for everybody"]
    return finish(rng, "m_ctx", f"{q}. What is the best next step?", "", O[k], [v for i, v in enumerate(O) if i != k], "Compare a value with what is normal for its own group and situation, on a scale where healthy values are roughly bell-shaped.")
@mcq_t("simple")
def m_code(rng):
    k = rng.randrange(4); L = rng.choice([3, 3.5, 4]); w = rng.choice(["temp", "flow", "power", "usage", "pressure"]); nm = rng.choice(["old", "past", "before"])
    body = [f"m, s = {w}.mean(), {w}.std()          # the data contains several faults\nalarm = np.abs({w} - m) / s > {L}", f"m = np.median({w})\nmad = np.median(np.abs({w} - m))      # mad is 0 here\nalarm = 0.6745 * np.abs({w} - m) / mad > {L}",
            f"m = np.median({nm})                 # {nm}: a healthy period\nmad = np.median(np.abs({nm} - m))\nalarm = 0.6745 * ({w} - m) / mad > {L}", f"m = np.median({nm})                 # {nm}: a healthy period\nmad = np.median(np.abs({nm} - m))\nalarm = 0.6745 * np.abs({w} - m) / mad > {L}"][k]
    O = ["The faults inflate the spread and can hide", "It divides by zero", "Values that are far too low never ring", "Nothing: this is a sound robust rule"]
    return finish(rng, "m_code", f"This program looks for values that are far too high **or** far too low. What is true?", body, O[k], [v for i, v in enumerate(O) if i != k], "Check the centre and spread (robust?), the case MAD = 0, and the absolute value.")

@mcq_t("forest")
def m_gap(rng):
    a = sorted(rng.sample(range(0, 12), 4)); b = a[-1] + rng.randint(5, 40); r = (b - a[-1]) / (b - a[0]); F = lambda v: f"{v:.0%}"
    return finish(rng, "m_gap", f"An isolation tree starts with the values {', '.join(map(str, a + [b]))}. How likely is it that the first random cut separates the {b} from all the others?", "", F(r), near(rng, r, [.2, .25, .5, (a[-1] - a[0]) / (b - a[0]), 1 - (1 - r) / 2, 1 - (1 - r) / 4, r * .7], F), f"The last gap is {b - a[-1]} of the {b - a[0]} units between the smallest and the largest value.")
@mcq_t("forest")
def m_score(rng):
    n = rng.choice([64, 128, 256]); h = rng.choice([2, 3, 4, 5, 6, 7, 9, 11, 13]); c = cn(n); r = 2 ** (-h / c)
    return finish(rng, "m_score", f"Each tree uses {n} cases, and c({n}) = {c:.2f}. A case has a mean path length of {h}. What is its isolation score?", "", f2(r), near(rng, r, [h / c if h < c else c / h, 1 - r, 2 ** (-c / h), h / n, r * .72], f2), f"2^(−{h} / {c:.2f}).")
@mcq_t("forest")
def m_order(rng):
    L = rng.sample("ABCDEFGH", 4); s = rng.sample([-.38, -.41, -.44, -.47, -.52, -.57, -.63, -.7, -.78], 4); hi = rng.random() < .5; t = min(s) if hi else max(s); r = L[s.index(t)]
    return finish(rng, "m_order", f"`IsolationForest.score_samples` returns these values. Which machine is the **{'strangest' if hi else 'most normal'}**?", "\n".join(f"machine {a}: {v:.2f}" for a, v in zip(L, s)), r, [v for v in L if v != r], "score_samples has a minus sign: the lowest value is the strangest case.")
@mcq_t("forest")
def m_cont(rng):
    n, c = rng.choice([2000, 5000, 8000, 10000, 20000]), rng.choice([.01, .02, .03, .05]); os_ = rng.choice(THINGS)[1]; k = rng.randrange(3); f = round(n * c * rng.uniform(.2, .45))
    q = ["What does this number tell you about the share of faults?", f"People check all of them and find {f} real faults. What do you know now?", f"You need the {round(n * c / 4)} strangest cases for today's team. What do you do?"][k]
    O = ["Nothing, because you chose it yourself", f"The precision of this list is {f / (n * c):.0%}", "Sort all cases by their score", f"The real share of faults is {c:.0%}", f"Exactly {n - n * c:,.0f} {os_} are healthy"]
    return finish(rng, "m_cont", f"`IsolationForest(contamination={c})` is fitted on {n:,} {os_}, and `predict` flags {n * c:.0f} of them. {q}", "", O[k], [O[3], O[4], ["The forest needs more trees to find the others", f"The recall of this list is {f / (n * c):.0%}", "Take them at random from the flagged cases"][k]], "contamination is your own guess. It only moves the limit. The scores give the order, and checks by people give the precision.")
@mcq_t("forest")
def m_change(rng):
    k = rng.randrange(4); e, m = rng.choice([30, 60, 90, 120]), rng.choice([2, 3, 4]); os_ = rng.choice(THINGS)[1]
    q = [f"{e} columns that have nothing to do with the faults are added to {m} useful ones", "One column is changed from grams to kilograms", f"The forest gets {e * 10} trees instead of 100", f"`contamination` goes from 0.01 to {rng.choice([.02, .05, .1])}"][k]
    O = ["Anomalies become harder to find", "Nothing important changes", "The order depends less on the seed", "More cases are flagged, in the same order"]
    return finish(rng, "m_change", f"An isolation forest scores {os_}. **{q}.** What happens?", "", O[k], [v for i, v in enumerate(O) if i != k], "Cuts on useless columns are wasted, units do not matter, more trees give steadier scores, and contamination only moves the limit.")
@mcq_t("forest")
def m_table(rng):
    o, os_, w = rng.choice(THINGS); k = rng.choice([20, 40, 50]); case = rng.randrange(3); f = round(k * rng.uniform(.5, .7)); b = [round(f * rng.uniform(.2, .4)), f, f + 1][case] if case else round(f * rng.uniform(.15, .4)); s = [round(k * rng.uniform(.8, .95)), round(k * rng.uniform(.8, .95)), round(k * rng.uniform(.1, .25))][case]; b = f if case == 1 else b if case == 0 else round(f * .3)
    O = ["The forest is stable and beats the simple rule", "The simple rule does the same job", "The list depends too much on the seed", "The forest found every fault there is"]
    return finish(rng, "m_table", f"People checked the first {k} {os_} of two lists. What follows from the table?", f"real faults, isolation forest:        {f} of {k}\nreal faults, largest robust z:        {b} of {k}\nsame {os_} in the list, other seed:".ljust(38) + f"{s} of {k}", O[case], [v for i, v in enumerate(O) if i != case], "Look at both questions: does it beat the simple rule, and does the list stay the same with another seed? Nobody checked the rest.")

@mcq_t("local")
def m_lofv(rng):
    k = 3; own = rng.choice([.1, .2, .25, .4, .5]); nb = [round(own * rng.uniform(.9, 5), 2) for _ in range(k)]; r = sum(nb) / k / own
    return finish(rng, "m_lofv", f"A case has a density of {own}. Its three nearest neighbours have the densities {', '.join(map(g, nb))}. What is its LOF?", "", f2(r), near(rng, r, [1 / r, sum(nb) / own, max(nb) / own, sum(nb) / k, min(nb) / own], f2), f"The mean density of the neighbours, {sum(nb) / k:.3f}, divided by {own}.")
@mcq_t("local")
def m_reach(rng):
    d, kd, ka = [round(rng.uniform(.5, 9), 1) for _ in range(3)]
    while len({d, kd, ka, round(d + kd, 1)}) < 4: kd = round(kd + .7, 1); ka = round(ka + 1.1, 1)
    r = max(d, kd)
    return finish(rng, "m_reach", f"The distance between a and its neighbour b is {d}. The distance from b to its k-th neighbour is {kd}, and from a to its k-th neighbour it is {ka}. What is reach(a, b)?", "", g(r), near(rng, r, [min(d, kd), round(d + kd, 1), ka, round((d + kd) / 2, 2)], g), "The larger of the distance and the k-distance of the **neighbour** b.")
@mcq_t("local")
def m_k(rng):
    gsize = rng.randint(8, 28); normal = rng.choice([120, 200, 300]); r = rng.choice([gsize + 7, gsize + 12, gsize + 20]); o, os_, w = rng.choice(THINGS)
    return finish(rng, "m_k", f"Up to {gsize} {os_} can have exactly the same fault at the same time. The smallest normal group has {normal} {os_}. Which k lets LOF show the faults?", "", str(r), (lambda j: [str(v) for v in rng.sample([2, 3, 5, gsize // 2 + 2], j)] + [str(normal * v) for v in rng.sample([2, 3, 4], 3 - j)])(rng.choice([1, 2, 3])), f"k must be larger than the group of faults ({gsize}) and smaller than the smallest normal group ({normal}).") if gsize // 2 + 2 > 5 else m_k(rng)
@mcq_t("local")
def m_kth(rng):
    x = sorted(rng.sample(range(0, 40), 6)); i = rng.randrange(6); k = rng.choice([2, 3]); d = sorted(abs(v - x[i]) for j, v in enumerate(x) if j != i); r = d[k - 1]
    return finish(rng, "m_kth", f"The positions are {', '.join(map(str, x))}. What is the distance from {x[i]} to its nearest neighbour number {k}?", "", str(r), near(rng, r, [d[0], d[k], sum(d[:k]), d[k - 2], max(d)], g), f"The sorted distances to the others are {d}.")
@mcq_t("local")
def m_which(rng):
    k = rng.randrange(3); o, os_, w = rng.choice(THINGS); n = rng.choice([80, 150, 300])
    q = [f"Of {n * 4} {os_}, {n} form a very dense normal group and the rest a thin one. The faults lie just outside the dense group", f"There are 3 million {os_} with 6 useful columns, and faults are extreme in several columns at once", f"There is one column, the {w}. The team wants a rule that it can check with a pencil"][k]
    O = ["Local outlier factor", "Isolation forest", "Robust z-score", "Ordinary z with a limit of 10"]
    return finish(rng, "m_which", f"{q}. What do you try first?", "", O[k], [v for i, v in enumerate(O) if i != k], "LOF compares densities locally, the forest is fast on large tables, and a robust z is the simplest rule for one column.")
@mcq_t("local")
def m_pipe(rng):
    k = rng.randrange(3); n = rng.choice([15, 20, 30]); u = rng.choice([("income in euros", "age"), ("weight in grams", "height in metres"), ("distance in metres", "number of stops"), ("pressure in pascal", "temperature")]); m = rng.randint(n + 5, 90)
    body = [f"# columns: {u[0]}, {u[1]}\nlof = LocalOutlierFactor(n_neighbors={n})\nflag = lof.fit_predict(X)", f"# {m} rows are exact copies of each other\nZ = StandardScaler().fit_transform(X)\nlof = LocalOutlierFactor(n_neighbors={n})\nflag = lof.fit_predict(Z)", f"Z = StandardScaler().fit_transform(X)\nlof = LocalOutlierFactor(n_neighbors={n})\nlof.fit(Z)\ns = lof.negative_outlier_factor_\nfirst = np.argsort(-s)[:{n * 2}]        # the strangest cases"][k]
    O = ["One column decides the distances alone", "Distances of 0 make the density infinite", "It takes the most normal cases", "LOF needs labels for training"]
    return finish(rng, "m_pipe", "What is the main problem in this program?", body, O[k], [v for i, v in enumerate(O) if i != k], "Check the scaling, exact copies, and the sign: negative_outlier_factor_ is lowest for the strangest cases.")

@mcq_t("model")
def m_maha(rng):
    r_ = rng.choice([.5, .6, .8, .9]); a = rng.choice([1, 1.5, 2, 3]); same = rng.random() < .5; b = a if same else -a; r = math.sqrt((a * a - 2 * r_ * a * b + b * b) / (1 - r_ * r_))
    return finish(rng, "m_maha", f"Two scaled columns have mean 0, variance 1 and correlation {r_}. For two such columns, D² = (a² − 2 × r × a × b + b²) / (1 − r²). What is the Mahalanobis distance of the point (a, b) = ({a:g}, {b:g})?", "", f2(r), near(rng, r, [r * r, math.sqrt(2) * a, math.sqrt((a * a + 2 * r_ * a * b + b * b) / (1 - r_ * r_)), 2 * a, r / 2], f2), "Put the numbers in and take the square root. A point that follows the relation has a small distance.")
@mcq_t("model")
def m_rel(rng):
    a, b, lo, hi = rng.choice([("outside temperature", "heating use", "cold", 0), ("distance driven", "fuel used", "", 1), ("number of guests", "water used", "", 1), ("load", "motor current", "", 1), ("sales", "number of receipts", "", 1), ("body weight", "food eaten by a cow", "", 1)])
    r, o = (f"High {a}, low {b}", [f"High {a}, high {b}", f"Low {a}, low {b}"]) if hi else (f"Low {a}, low {b}", [f"High {a}, low {b}", f"Low {a}, high {b}"])
    n = rng.choice([.8, .85, .9, .95])
    return finish(rng, "m_rel", f"**{a.capitalize()}** and **{b}** have a correlation of {n if hi else -n}. All four cases are equally far from the mean in each column. Which one has the largest Mahalanobis distance?", "", r, o + ["All four have the same distance"], "The distance is large for a combination that goes against the usual relation.")
@mcq_t("model")
def m_recon(rng):
    x = [rng.randint(-6, 9), rng.randint(-6, 9)]; v = rng.choice([(.6, .8), (.8, .6), (.6, -.8)]); s = x[0] * v[0] + x[1] * v[1]; b = [s * v[0], s * v[1]]; r = (x[0] - b[0]) ** 2 + (x[1] - b[1]) ** 2
    return finish(rng, "m_recon", f"PCA keeps one direction, ({v[0]}, {v[1]}). A scaled case is ({x[0]}, {x[1]}). What is its reconstruction error (the sum of squared differences)?", "", f2(r), near(rng, r, [s * s, abs(s), x[0] ** 2 + x[1] ** 2, r ** .5, abs(x[0] - b[0]) + abs(x[1] - b[1])], f2), f"The score is {s:.2f}, so the case is built again as ({b[0]:.2f}, {b[1]:.2f}).")
@mcq_t("model")
def m_ocsvm(rng):
    k = rng.randrange(3); nu = rng.choice([.01, .02, .05]); a = lambda v: f"{v:.1%}"; tr = nu * rng.uniform(.9, 1.2); nw = [rng.uniform(.4, .8), nu * rng.uniform(.9, 1.3), nu * rng.uniform(.8, 1.2)][k]; fd = [1, rng.uniform(.8, .95), rng.uniform(0, .05)][k]
    O = ["The border follows single training cases: lower gamma", "The model works as planned", "The border is too simple: raise gamma", "nu must be close to the share of real faults: raise it to 0.5"]
    return finish(rng, "m_ocsvm", f"`OneClassSVM(nu={nu}, gamma=...)` was trained on clean, scaled data. What does this result say?", f"rejected, training data:       {a(tr)}\nrejected, new healthy cases:   {a(nw)}\nfound, planted faults:         {fd:.0%}", O[k], [v for i, v in enumerate(O) if i != k], "Compare new healthy cases with nu, then look at the planted faults.")
@mcq_t("model")
def m_plant(rng):
    L = ["LOF", "isolation forest", "PCA error", "robust z"]; rng.shuffle(L); n = rng.choice([20, 25, 30]); kinds = ["extreme", "relation", "same fault"]; t = [[rng.randint(n // 6, round(n * .6)) for _ in kinds] for _ in L]; j = rng.randrange(3); w = rng.randrange(4); t[w][j] = round(n * .9); w2 = (w + 1) % 4; j2 = (j + 1) % 3; t[w2][j2] = n
    return finish(rng, "m_plant", f"{n} faults of each kind were planted, and the table counts how many each method found among its first {n}. An expert says that real faults are nearly always of the kind **{kinds[j]}**. Which method do you test on real cases first?", f"{'':18}" + "".join(f"{k:>12}" for k in kinds) + "\n" + "\n".join(f"{a:18}" + "".join(f"{v:12}" for v in r) for a, r in zip(L, t)), L[w], [v for v in L if v != L[w]], "Use the column of the kind that matters. Totals over all kinds would mislead.")
@mcq_t("model")
def m_leak(rng):
    k = rng.randrange(3); o, os_, w = rng.choice(THINGS); c = rng.choice([2, 3, 4]); q = rng.choice([.98, .99, .995])
    body = [f"# X: last month, with many faulty {os_}\npca = PCA({c}).fit(StandardScaler().fit_transform(X))", f"# X_ok: a healthy month, X_new: this week\npca = PCA({c}).fit(StandardScaler().fit_transform(X_ok))\nZ = StandardScaler().fit_transform(X_new)\nerror = ((Z - pca.inverse_transform(pca.transform(Z))) ** 2).sum(axis=1)", f"# X_ok: a healthy month, X_new: this week\ns = StandardScaler().fit(X_ok)\npca = PCA({c}).fit(s.transform(X_ok))\nZ = s.transform(X_new)\nerror = ((Z - pca.inverse_transform(pca.transform(Z))) ** 2).sum(axis=1)\nalarm = error > np.quantile(error, {q})"][k]
    O = ["The model learns the faults as normal", "New data is scaled with its own mean", "The limit always flags the same share of new cases", "PCA cannot be used without labels"]
    return finish(rng, "m_leak", f"This program looks for faulty {os_}. What is its main problem?", body, O[k], [v for i, v in enumerate(O) if i != k], "Learn scaling, components and limit from a healthy period, and only apply them to new data.")

@mcq_t("alerts")
def m_events(rng):
    gap = rng.choice([2, 3, 4, 6]); t = [rng.randint(1, 5)]
    for _ in range(rng.randint(4, 7)): t.append(t[-1] + rng.choice([1, 2, gap, gap + 1, gap + 5, 1]))
    r = 1 + sum(b - a > gap for a, b in zip(t, t[1:])); o, _, _ = rng.choice(THINGS)
    return finish(rng, "m_events", f"One {o} rings at the hours {', '.join(map(str, t))}. A new event starts when **more than {gap} hours** have passed since the last alarm. How many events are there?", "", str(r), near(rng, r, [len(t), r + 1, max(1, r - 1), max(1, r - 2), 1 + sum(b - a >= gap for a, b in zip(t, t[1:]))], g), f"The gaps are {[b - a for a, b in zip(t, t[1:])]}. Count those above {gap} and add 1.")
@mcq_t("alerts")
def m_missed(rng):
    N, m, h = rng.choice([2000, 5000, 8000, 12000]), rng.choice([100, 200, 250, 400]), rng.randint(2, 9); r = N * h / m; o, os_, w = rng.choice(THINGS)
    return finish(rng, "m_missed", f"{N:,} {os_} are not on the alarm list. {m} of them are checked at random, and {h} have a real fault. How many faults are missed outside the list, as a best estimate?", "", whole(r), near(rng, r, [h, r * 2, N / m, r / 2, N * h / (m + 100), r * 3.5], whole), f"{h} / {m} × {N:,}.")
@mcq_t("alerts")
def m_kind(rng):
    o, os_, w = rng.choice(THINGS); k = rng.randrange(2); d = rng.choice([14, 30, 60]); s = [f"All {os_} were inspected and repaired, then recorded for {d} days. You judge new readings after that", f"You have one table of {d} days. It surely contains some faults, and you want to find them in the same table"][k]
    c = [f"LocalOutlierFactor(novelty=True), fitted on the {d} days", "LocalOutlierFactor().fit_predict on the table", "LogisticRegression, fitted on the faults", f"LocalOutlierFactor(novelty=True), scoring its own training rows"]
    return finish(rng, "m_kind", f"{s}. Which tool fits?", "", c[k], [v for i, v in enumerate(c) if i != k], "Clean training data and new cases: novelty detection. A mixed table that you search itself: outlier detection.")
@mcq_t("alerts")
def m_group(rng):
    n1, s = rng.choice([4000, 9000, 18000]), rng.choice([.04, .05, .1]); n2 = round(n1 * s); a2 = round(n2 * rng.uniform(.1, .4)); a1 = round(n1 * rng.uniform(.005, .02)); r = a2 / n2 / (a1 / n1); g_ = rng.choice(["night workers", "new customers", "people in one small town", "customers who pay by phone"])
    return finish(rng, "m_group", f"A system flags {a1} of {n1:,} ordinary customers and {a2} of {n2:,} {g_}. How many times higher is the alarm rate of the {g_}?", "", f1(r), near(rng, r, [a2 / a1, a2 / (a1 + a2) * 10, n1 / n2, r / 2, a2 / n2 * 100], f1), f"({a2} / {n2:,}) / ({a1} / {n1:,}). Rates count, not numbers of alarms.")
@mcq_t("alerts")
def m_drift(rng):
    o, os_, w = rng.choice(THINGS); k = rng.randrange(3); wks = rng.choice([6, 8, 10]); d = rng.choice([7, 14, 21])
    q = [f"The {w} of all {os_} rises slowly with the season. The limits are {wks} months old, and alarms climb every week", f"The model is trained again each night on the last {d} days. One {o} got a little worse each day for {wks} weeks, and no alarm came", f"Alarms jumped to {wks} times the usual number on one day, for all {os_} at the same hour"][k]
    O = ["Learn normal again from a recent healthy period", "Also compare with an old, fixed reference", "Look first for a common cause, such as a sensor change", "Delete the cases that cause the alarms"]
    return finish(rng, "m_drift", f"{q}. What is the best step?", "", O[k], [v for i, v in enumerate(O) if i != k], "Old limits go out of date, a moving reference learns slow faults, and a sudden jump everywhere has one common cause.")
@mcq_t("alerts")
def m_judge(rng):
    k = rng.choice([20, 30, 40, 50]); new = rng.randint(round(k * .3), round(k * .5)); case = rng.randrange(3); old = [round(new * .4), round(new * 1.5), round(new * .4)][case]; m = 0 if case == 2 else rng.choice([100, 200]); h = rng.randint(1, 3)
    t = f"checked from the new list:      {k}, real: {new}\nchecked from the present rule:  {k}, real: {old}\nchecked at random elsewhere:    {m}" + (f", real: {h}" if m else "")
    O = ["The new list is better, and some cases are still missed", "The present rule is better", "The new list is better, but nobody knows what is missed", "The new list finds nearly all the real cases"]
    return finish(rng, "m_judge", "A team compared two lists of alarms. What may it conclude?", t, O[case], [v for i, v in enumerate(O) if i != case], "Compare the real cases among the same number of checks. Only a random sample elsewhere shows what is missed.")

# ---------------- coding ----------------
def two(setup, s, items): return [[e, ev(setup + "\n" + s, e), m] for e, m in items]
@code_t("simple")
def k_rz(rng):
    x = values(rng, rng.randint(8, 11)); L = rng.choice([3, 3.5])
    while sorted(x)[len(x) // 2] - min(x) < L * mad(x) / .6745 + .01: x = values(rng, len(x))     # one value must be too low
    setup = NP + f"x = np.array({x})"; s = f"m = np.median(x)\nmad = np.median(np.abs(x - m))\nz = 0.6745 * (x - m) / mad\nscores = [round(float(v), 3) for v in z]\nstrange = np.flatnonzero(np.abs(z) > {L}).tolist()"
    return task("k_rz", "A robust z-score", f"Set `scores` to the list of robust z-scores of `x`, rounded to 3. Set `strange` to the list of positions where the **unrounded** score is above {L} or below −{L}.", setup, "scores = \nstrange = ", two(setup, s, [("[float(v) for v in scores]", "scores is wrong."), ("[int(v) for v in strange]", "strange is wrong: values can be too low as well.")]), "mad = np.median(np.abs(x - np.median(x)))", s)
@code_t("simple")
def k_own(rng):
    names = rng.sample(["A", "B", "C", "D", "E"], 3); rows = []; lv = rng.sample([20, 45, 70, 95], 3)
    for n, b in zip(names, lv): rows += [(n, b + rng.choice([-3, -2, -1, 0, 1, 2, 3])) for _ in range(rng.randint(5, 7))]
    i = rng.randrange(3); rows.append((names[i], lv[i] + rng.randint(14, 22))); rng.shuffle(rows); setup = NP + f"pump = np.array({[r[0] for r in rows]})\ntemp = np.array({[r[1] for r in rows]})"
    s = "distance = np.zeros(len(temp))\nfor p in np.unique(pump):\n    own = pump == p\n    distance[own] = np.abs(temp[own] - np.median(temp[own]))\nworst = int(distance.argmax())\nmiddle = {str(p): float(np.median(temp[pump == p])) for p in np.unique(pump)}"
    return task("k_own", "Normal for this pump", "Every pump has its own usual temperature. Set `middle` to a dictionary from pump to its median temperature. Set `worst` to the position of the reading that is farthest from the median of **its own** pump.", setup, "middle = \nworst = ", two(setup, s, [("{str(k): float(v) for k, v in middle.items()}", "middle is wrong."), ("int(worst)", "worst is wrong: compare each reading with its own pump.")]), "Loop over np.unique(pump) and select with pump == p", s)
@code_t("simple")
def k_any(rng):
    c = [(rng.choice([.001, .0027, .01, .02]), rng.randint(2, 40)) for _ in range(3)]; t = rng.choice([.05, .1, .2]); s = "def any_alarm(p, m):\n    return round(1 - (1 - p) ** m, 4)\n\ndef most_sensors(p, limit):\n    m = 0\n    while 1 - (1 - p) ** (m + 1) <= limit:\n        m += 1\n    return m"
    return task("k_any", "Many sensors, many chances", "Write `any_alarm(p, m)`: the chance that at least one of `m` independent sensors rings by luck, when each rings with chance `p`. Round to 4. Write `most_sensors(p, limit)`: the largest number of sensors for which the unrounded chance is not above `limit` (0 if even one sensor is too many).", "", "def any_alarm(p, m):\n    pass\n\ndef most_sensors(p, limit):\n    pass",
                two("", s, [(f"[float(any_alarm(*c)) for c in {c}]", "any_alarm is wrong."), (f"[int(most_sensors(p, {t})) for p in ({c[0][0]}, 0.005, 0.5)]", "most_sensors is wrong.")]), "1 - (1 - p) ** m", s)
@code_t("simple")
def k_fixmask(rng):
    b = rng.randint(30, 80); past = [b + rng.randint(-4, 4) for _ in range(9)]
    if mad(past) < 1: return k_fixmask(rng)
    new = [b + rng.randint(-3, 3) for _ in range(5)] + [b + rng.randint(25, 40), b - rng.randint(25, 29)]; rng.shuffle(new); setup = NP + f"past = np.array({past})     # a healthy period\nnew = np.array({new})"
    bad = "m, s = new.mean(), new.std()\nz = (new - m) / s\nalarms = np.flatnonzero(z > 3.5).tolist()"; s = "m = np.median(past)\nmad = np.median(np.abs(past - m))\nz = 0.6745 * (new - m) / mad\nalarms = np.flatnonzero(np.abs(z) > 3.5).tolist()"
    return task("k_fixmask", "Repair the hidden alarms", "The program finds nothing, although two new values are clearly strange. Repair it: learn the median and the MAD from `past`, let `z` be the robust z-scores of `new`, and let `alarms` be the list of positions where z is above 3.5 **or** below −3.5.", setup, bad, two(setup, s, [("[round(float(v), 4) for v in z]", "z is wrong: use the median and MAD of past, and the factor 0.6745."), ("[int(v) for v in alarms]", "alarms is wrong.")]), "mad = np.median(np.abs(past - np.median(past)))", s)

@code_t("forest")
def k_score(rng):
    h = [round(rng.uniform(2, 13), 1) for _ in range(rng.randint(5, 8))]; n = rng.choice([64, 128, 256]); setup = NP + f"h = np.array({h})     # mean path lengths\nn = {n}                 # cases for each tree"; s = "c = 2 * (np.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n\nscores = [round(float(v), 3) for v in 2 ** (-h / c)]\nstrangest = int(h.argmin())"
    return task("k_score", "From path to score", "Use c(n) = 2 × (ln(n − 1) + 0.5772156649) − 2 × (n − 1) / n and the score 2^(−h / c(n)). Set `scores` to the list of scores, rounded to 3, and `strangest` to the position of the strangest case.", setup, "scores = \nstrangest = ", two(setup, s, [("[float(v) for v in scores]", "scores is wrong."), ("int(strangest)", "strangest is wrong: a short path is strange.")]), "np.log is the natural logarithm", s)
@code_t("forest")
def k_cuts(rng):
    x = rng.sample(range(5, 60), 7); lo, hi = min(x), max(x); cuts = [round(rng.uniform(lo, hi), 1) + .05 for _ in range(rng.randint(4, 6))]; cuts = [round(c, 2) for c in cuts]; case = rng.choice([lo, hi]); setup = NP + f"x = np.array({x})\ncuts = {cuts}\ncase = {case}"
    s = "def path(x, cuts, case):\n    steps = 0\n    for cut in cuts:\n        if len(x) == 1:\n            break\n        if not x.min() <= cut < x.max():\n            continue\n        x = x[x <= cut] if case <= cut else x[x > cut]\n        steps += 1\n    return steps"
    return task("k_cuts", "Follow one case down a tree", "Write `path(x, cuts, case)`. Go through `cuts` in order. Stop when only one value is left. Skip a cut that does not divide the values that are left (a cut divides them if smallest ≤ cut < largest). Otherwise keep the side of `case` (values ≤ cut, or values > cut) and count one step. Return the number of steps.", setup, "def path(x, cuts, case):\n    pass", two(setup, s, [("int(path(x, cuts, case))", "path is wrong for this case."), (f"[int(path(x, cuts, int(v))) for v in x]", "path is wrong for another case.")]), "x = x[x <= cut] if case <= cut else x[x > cut]", s)
@code_t("forest")
def k_top(rng):
    n, k = rng.choice([200, 300]), rng.choice([5, 8, 10]); sd = rng.randint(0, 999); setup = NP + f"from sklearn.ensemble import IsolationForest\nX = np.random.default_rng({sd}).normal(size=({n}, 3))\nX[:4] += 5"; s = f"forest = IsolationForest(n_estimators=30, random_state=0).fit(X)\nstrange = -forest.score_samples(X)\nfirst = np.argsort(-strange, kind='stable')[:{k}].tolist()\nhighest = round(float(strange.max()), 3)"
    return task("k_top", "The first cases of a forest", f"Fit `IsolationForest(n_estimators=30, random_state=0)` on `X`. Set `first` to the list of the row numbers of the {k} strangest rows, the strangest first. Set `highest` to the largest score, rounded to 3, with the sign turned so that higher means stranger.", setup, "first = \nhighest = ", two(setup, s, [("[int(v) for v in first]", "first is wrong: score_samples is lowest for the strangest rows."), ("float(highest)", "highest is wrong.")]), "strange = -forest.score_samples(X)", s)
@code_t("forest")
def k_fixsign(rng):
    n = rng.randint(8, 11); s0 = rng.sample([round(-.36 - .015 * i, 3) for i in range(28)], n); names = [f"M{i}" for i in range(n)]; k = rng.choice([2, 3]); other = [round(v + rng.uniform(-.03, .03), 3) for v in s0]; setup = NP + f"names = np.array({names})\nseed1 = np.array({s0})   # score_samples of a forest\nseed2 = np.array({other})   # the same with another seed"
    bad = f"first1 = names[np.argsort(-seed1)[:{k}]].tolist()\nfirst2 = names[np.argsort(-seed2)[:{k}]].tolist()\nshared = len(first1 + first2)"; s = f"first1 = names[np.argsort(seed1)[:{k}]].tolist()\nfirst2 = names[np.argsort(seed2)[:{k}]].tolist()\nshared = len(set(first1) & set(first2))"
    if len(set(other)) < n: return k_fixsign(rng)
    return task("k_fixsign", "Repair the stability test", f"`first1` and `first2` should be the names of the {k} **strangest** machines for each seed, the strangest first. `shared` should be the number of machines that are in both lists. Repair the program.", setup, bad, two(setup, s, [("list(first1)", "first1 is wrong: which sign has score_samples?"), ("list(first2)", "first2 is wrong."), ("int(shared)", "shared is wrong: count names that are in both lists.")]), "The lowest score_samples are the strangest; use sets for shared", s)

def points(rng, n):
    while True:
        x = sorted(rng.sample(range(0, 60), n)); ok = True
        for a in x:
            d = [abs(a - b) for b in x if b != a]; ok &= len(set(d)) == len(d)
        if ok: return rng.sample(x, n)
@code_t("local")
def k_kdist(rng):
    x = points(rng, 6); k = rng.choice([2, 3]); setup = NP + f"x = np.array({x})\nk = {k}"; s = "d = np.abs(x[:, None] - x[None])\nkdist = np.sort(d, axis=1)[:, k].tolist()\nloneliest = int(x[np.argmax(kdist)])"
    return task("k_kdist", "Distance to the k-th neighbour", "Set `kdist` to the list of the distances from each value of `x` to its k-th nearest **other** value. Set `loneliest` to the value of `x` with the largest of these distances (the first one, if equal).", setup, "kdist = \nloneliest = ", two(setup, s, [("[int(v) for v in kdist]", "kdist is wrong: a value is not its own neighbour."), ("int(loneliest)", "loneliest is wrong.")]), "np.sort(d, axis=1)[:, k] skips the 0 at the front", s)
@code_t("local")
def k_lof(rng):
    x = points(rng, 6); k = rng.choice([2, 3]); setup = NP + f"x = np.array({[float(v) for v in x]})\nk = {k}"; s = "d = np.abs(x[:, None] - x[None])\nnp.fill_diagonal(d, np.inf)\nnear = np.argsort(d, axis=1)[:, :k]\nkdist = np.sort(d, axis=1)[:, k - 1]\nreach = np.maximum(kdist[near], np.take_along_axis(d, near, axis=1))\nraw = 1 / reach.mean(axis=1)\ndensity = [round(float(v), 4) for v in raw]\nlof = [round(float(v), 3) for v in raw[near].mean(axis=1) / raw]"
    return task("k_lof", "LOF by hand", "`near` holds the k nearest neighbours of each value, and `kdist` the distance to its k-th neighbour. Set `density` to the list of 1 / (mean reach), rounded to 4, where reach(a, b) is the larger of kdist(b) and d(a, b). Set `lof` to the list of LOF values, rounded to 3, from the unrounded densities.", setup + "\nd = np.abs(x[:, None] - x[None])\nnp.fill_diagonal(d, np.inf)\nnear = np.argsort(d, axis=1)[:, :k]\nkdist = np.sort(d, axis=1)[:, k - 1]", "density = \nlof = ", two(setup, s, [("[float(v) for v in density]", "density is wrong: use kdist of the neighbour b."), ("[float(v) for v in lof]", "lof is wrong: neighbours' mean density divided by the own density.")]), "np.take_along_axis(d, near, axis=1) gives the distances to the neighbours", s)
@code_t("local")
def k_scale(rng):
    n = rng.randint(6, 8); a = rng.sample(range(1000, 9000, 50), n); b = [round(rng.uniform(1, 9), 1) for _ in range(n)]; setup = NP + f"X = np.array({[[float(p), q] for p, q in zip(a, b)]})   # euros, hours"
    s = "Z = (X - X.mean(axis=0)) / X.std(axis=0)\ndef nearest(A):\n    d = ((A[:, None] - A[None]) ** 2).sum(axis=2)\n    np.fill_diagonal(d, np.inf)\n    return d.argmin(axis=1).tolist()\nraw, scaled = nearest(X), nearest(Z)\nchanged = sum(p != q for p, q in zip(raw, scaled))"
    return task("k_scale", "What scaling changes", "Set `raw` to the list with the row number of the nearest other row for each row of `X`. Set `scaled` to the same list after each column was scaled to mean 0 and standard deviation 1. Set `changed` to the number of rows whose nearest row is different.", setup, "raw = \nscaled = \nchanged = ", two(setup, s, [("[int(v) for v in raw]", "raw is wrong."), ("[int(v) for v in scaled]", "scaled is wrong."), ("int(changed)", "changed is wrong.")]), "Write a function nearest(A) and call it twice", s)
@code_t("local")
def k_fixlof(rng):
    x = points(rng, 6); setup = NP + f"x = np.array({[float(v) for v in x]})\nk = 2"
    bad = "d = np.abs(x[:, None] - x[None])\nnear = np.argsort(d, axis=1)[:, :k]\nmean_distance = np.take_along_axis(d, near, axis=1).mean(axis=1)\ndensity = 1 / mean_distance\nratio = density / density[near].mean(axis=1)\nstrangest = float(x[ratio.argmax()])"; s = "d = np.abs(x[:, None] - x[None])\nnp.fill_diagonal(d, np.inf)\nnear = np.argsort(d, axis=1)[:, :k]\nmean_distance = np.take_along_axis(d, near, axis=1).mean(axis=1)\ndensity = 1 / mean_distance\nratio = density[near].mean(axis=1) / density\nstrangest = float(x[ratio.argmax()])"
    return task("k_fixlof", "Repair the density ratio", "This simplified LOF uses the plain mean distance to the 2 nearest **other** values. It has two mistakes: a value counts as its own neighbour, and the ratio is upside down. Repair it, so that `ratio` is large for strange values.", setup, bad, two(setup, s, [("[round(float(v), 4) for v in mean_distance]", "mean_distance is wrong: a value is not its own neighbour."), ("[round(float(v), 4) for v in ratio]", "ratio is wrong: neighbours' density divided by the own density."), ("strangest", "strangest is wrong.")]), "np.fill_diagonal(d, np.inf)", s)

def table2(rng, n):
    a = [round(rng.gauss(0, 1), 1) for _ in range(n)]; return [[v, round(.8 * v + rng.gauss(0, .5), 1)] for v in a]
@code_t("model")
def k_maha(rng):
    P = table2(rng, 12); Q = [[1.5, 1.5], [1.5, -1.5], [round(rng.uniform(-2, 2), 1), round(rng.uniform(-2, 2), 1)]]; setup = NP + f"X = np.array({P})      # healthy cases\nnew = np.array({Q})"; s = "diff = new - X.mean(axis=0)\ninverse = np.linalg.inv(np.cov(X.T))\nd = np.sqrt(((diff @ inverse) * diff).sum(axis=1))\ndistance = [round(float(v), 3) for v in d]\nstrangest = int(d.argmax())"
    return task("k_maha", "Mahalanobis distance", "Learn the mean and the covariance matrix (`np.cov`) from `X`. Set `distance` to the list of Mahalanobis distances of the rows of `new`, rounded to 3, and `strangest` to the row number of the largest one.", setup, "distance = \nstrangest = ", two(setup, s, [("[float(v) for v in distance]", "distance is wrong: did you take the square root and the inverse?"), ("int(strangest)", "strangest is wrong.")]), "np.cov wants one column per row: np.cov(X.T)", s)
@code_t("model")
def k_recon(rng):
    v = rng.choice([[.6, .8], [.8, .6], [.6, -.8]]); Z = [[rng.randint(-6, 6), rng.randint(-6, 6)] for _ in range(5)]; setup = NP + f"Z = np.array({Z})      # scaled cases\nv = np.array({v})          # the one component that is kept"; s = "score = Z @ v\nagain = score[:, None] * v\nerror = [round(float(e), 3) for e in ((Z - again) ** 2).sum(axis=1)]\nsensor = [int(j) for j in np.abs(Z - again).argmax(axis=1)]"
    return task("k_recon", "Build again and compare", "Press each row of `Z` into one number with the direction `v`, and build the row again. Set `error` to the list of reconstruction errors (sums of squared differences), rounded to 3. Set `size` to the list of the lengths of the rows of `Z` (the square root of the sum of squares), rounded to 3.", setup, "error = \nsize = ", two(setup, s + "\nsize = [round(float(e), 3) for e in np.sqrt((Z ** 2).sum(axis=1))]", [("[float(e) for e in error]", "error is wrong."), ("[float(e) for e in size]", "size is wrong.")]), "again = (Z @ v)[:, None] * v", s.replace("\nsensor = [int(j) for j in np.abs(Z - again).argmax(axis=1)]", "") + "\nsize = [round(float(e), 3) for e in np.sqrt((Z ** 2).sum(axis=1))]")
@code_t("model")
def k_line(rng):
    a, b = rng.randint(3, 12), rng.choice([.4, .5, .8, 1.5]); f = [rng.randint(20, 80) for _ in range(12)]; p = [round(a + b * v + rng.gauss(0, 1), 1) for v in f]; nf = [rng.randint(20, 80) for _ in range(5)]; np_ = [round(a + b * v + rng.gauss(0, 1), 1) for v in nf]; i = rng.randrange(5); np_[i] = round(np_[i] + rng.choice([-1, 1]) * rng.randint(8, 14), 1)
    setup = NP + f"flow = np.array({f})\npower = np.array({p})\nnew_flow = np.array({nf})\nnew_power = np.array({np_})"; s = "line = np.polyfit(flow, power, 1)\nusual = np.std(power - np.polyval(line, flow))\nmiss = (new_power - np.polyval(line, new_flow)) / usual\nstrange = [round(float(v), 2) for v in miss]\nalarms = np.flatnonzero(np.abs(miss) > 4).tolist()"
    return task("k_line", "Does the power fit the flow?", "Fit a straight line from `flow` to `power` with `np.polyfit`. Take the standard deviation (`np.std`) of its misses, real minus predicted, on these cases as the usual miss. Set `strange` to the list of misses of the new pumps divided by the usual miss, rounded to 2. Set `alarms` to the positions where the unrounded number is above 4 or below −4.", setup, "strange = \nalarms = ", two(setup, s, [("[float(v) for v in strange]", "strange is wrong."), ("[int(v) for v in alarms]", "alarms is wrong.")]), "np.polyval(line, new_flow) predicts the power", s)
@code_t("model")
def k_fixlimit(rng):
    n = rng.randint(20, 26); ok = [round(rng.uniform(.2, 3), 2) for _ in range(n)]; new = [round(rng.uniform(.2, 2.6), 2) for _ in range(7)] + [round(rng.uniform(5, 9), 2) for _ in range(rng.randint(2, 4))]; rng.shuffle(new); q = rng.choice([.9, .95]); setup = NP + f"healthy = np.array({ok})   # errors in a clean period\nnew = np.array({new})"
    bad = f"limit = np.quantile(new, {q})\nalarms = np.flatnonzero(new > limit).tolist()\nfalse_rate = (new > limit).mean()"; s = f"limit = np.quantile(healthy, {q})\nalarms = np.flatnonzero(new > limit).tolist()\nfalse_rate = round(float((healthy > limit).mean()), 4)"
    return task("k_fixlimit", "Repair the limit", f"The program takes its limit from the new cases, so it always flags about the same share of them. Repair it: `limit` is the {q} quantile of the errors in the clean period, `alarms` the positions of the new cases above it, and `false_rate` the share of the **healthy** cases above it, rounded to 4.", setup, bad, two(setup, s, [("round(float(limit), 6)", "limit is wrong."), ("[int(v) for v in alarms]", "alarms is wrong."), ("float(false_rate)", "false_rate is wrong.")]), "np.quantile(healthy, ...)", s)

@code_t("alerts")
def k_events(rng):
    t = [rng.randint(0, 5)]; gap = rng.choice([2, 3, 6])
    for _ in range(rng.randint(6, 9)): t.append(t[-1] + rng.choice([1, 1, 2, gap, gap + 1, gap + 7]))
    s = "def events(hours, gap):\n    out = []\n    for h in hours:\n        if out and h - out[-1][1] <= gap:\n            out[-1][1] = h\n        else:\n            out.append([h, h])\n    return out"
    return task("k_events", "Join alarms into events", "Write `events(hours, gap)`. `hours` is a sorted list of alarm times of one machine. A new event starts when more than `gap` hours have passed since the last alarm. Return a list of pairs [start, end]. No alarms give an empty list.", "", "def events(hours, gap):\n    pass", two("", s, [(f"events({t}, {gap})", "events is wrong."), (f"events({t}, 1)", "events is wrong for another gap."), ("events([], 3)", "An empty list gives no events.")]), "Compare each time with the end of the last event", s)
@code_t("alerts")
def k_missed(rng):
    a = (rng.choice([20, 40, 50]), rng.choice([100, 200, 300]), rng.choice([3000, 8000, 15000])); h, r = rng.randint(5, 18), rng.randint(1, 5); s = "def judge(found, k, hits, sample, outside):\n    precision = round(found / k, 3)\n    if sample == 0:\n        return {'precision': precision, 'missed': None, 'recall': None}\n    missed = hits / sample * outside\n    recall = round(found / (found + missed), 3) if found + missed else None\n    return {'precision': precision, 'missed': round(missed), 'recall': recall}"
    return task("k_missed", "Judge a list without labels", "Write `judge(found, k, hits, sample, outside)`. `found` of the `k` checked cases of the list were real. Of the `outside` other cases, `sample` were checked at random, and `hits` were real. Return a dictionary: `precision` = found / k, rounded to 3; `missed` = the estimated number of real cases outside, rounded to a whole number; `recall` = found / (found + unrounded missed), rounded to 3. If `sample` is 0, `missed` and `recall` are None. If found and missed are both 0, `recall` is None.", "", "def judge(found, k, hits, sample, outside):\n    pass",
                two("", s, [(f"judge({h}, {a[0]}, {r}, {a[1]}, {a[2]})", "judge is wrong."), (f"judge({h}, {a[0]}, 0, 0, {a[2]})", "With no random sample, missed and recall are None."), (f"judge(0, {a[0]}, 0, {a[1]}, 500)", "With nothing found anywhere, recall is None.")]), "missed = hits / sample * outside", s)
@code_t("alerts")
def k_rates(rng):
    G = rng.sample(["day", "night", "weekend", "new", "abroad"], 3); rows = []
    for j, v in enumerate(G): rows += [(v, int(rng.random() < [.15, .5, .3][j])) for _ in range([rng.randint(9, 13), rng.randint(4, 6), rng.randint(4, 7)][j])]
    rows += [(G[0], 1), (G[0], 0), (G[1], 1)]; rng.shuffle(rows); setup = NP + f"group = np.array({[r[0] for r in rows]})\nflag = np.array({[r[1] for r in rows]})"; s = "rate = {str(n): round(float(flag[group == n].mean()), 3) for n in np.unique(group)}\nshare = {str(n): round(float((group[flag == 1] == n).mean()), 3) for n in np.unique(group)}"
    return task("k_rates", "Who gets the alarms?", "Set `rate` to a dictionary from group to the share of **its members** that are flagged. Set `share` to a dictionary from group to its share of **all alarms**. Round to 3.", setup, "rate = \nshare = ", two(setup, s, [("{str(k): float(v) for k, v in rate.items()}", "rate is wrong: divide by the size of the group."), ("{str(k): float(v) for k, v in share.items()}", "share is wrong: divide by the number of alarms.")]), "group[flag == 1] holds the groups of the alarms", s)
@code_t("alerts")
def k_fixdrift(rng):
    b = rng.randint(30, 60); st_ = rng.choice([.5, .6, .8]); v = [b + rng.choice([-1, 0, 1, 1, -1]) for _ in range(12)]; v[:4] = [b - 1, b, b + 1, b + 1]; v += [round(b + st_ * i + rng.choice([-.5, 0, .5]), 1) for i in range(1, 17)]; w = 10; setup = NP + f"heat = np.array({[float(x) for x in v]})   # one value a day, slow wear after day 12"
    bad = f"first = None\nfor day in range({w}, len(heat)):\n    reference = heat[day - {w}:day]\n    middle = np.median(reference)\n    spread = np.median(np.abs(reference - middle)) / 0.6745\n    if (heat[day] - middle) / spread > 4:\n        first = day"
    s = f"first = None\nreference = heat[:{w}]\nmiddle = np.median(reference)\nspread = np.median(np.abs(reference - middle)) / 0.6745\nfor day in range({w}, len(heat)):\n    if (heat[day] - middle) / spread > 4:\n        first = day\n        break"
    if ev(setup + "\n" + s, "float(spread)") == 0 or ev(setup + "\n" + s, "first") is None or ev(setup + "\n" + s, "first") == ev(setup + "\nnp.seterr(all='ignore')\n" + bad, "first"): return k_fixdrift(rng)
    return task("k_fixdrift", "Repair the moving reference", f"The reference moves with the data, so it learns the slow wear as normal. Repair the program: use the first {w} days as a fixed reference for `middle` and `spread`, and let `first` be the **first** day (from day {w} on) with a value above 4 spreads.", setup, bad, two(setup, s, [("first", "first is wrong: use a fixed reference and stop at the first alarm."), ("[float(middle), round(float(spread), 4)]", "middle or spread is wrong.")]), "Calculate the reference once, before the loop, and use break", s)

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
