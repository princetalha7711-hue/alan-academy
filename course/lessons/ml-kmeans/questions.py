# Machine Learning lesson 16 (k-means clustering): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

NP = "import numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
def f3(v): return f"{v:.3f}"
def f2(v): return f"{v:.2f}"
def g(v): return f"{v:g}"
def near(rng, right, cands, fmt=f3):
    """three wrong numbers, in random order, that differ from the right one and from each other after formatting"""
    cands = list(cands); rng.shuffle(cands); out = []; k = 1
    for c in cands:
        if fmt(c) != fmt(right) and fmt(c) not in out: out.append(fmt(c))
    while len(out) < 3:
        c = fmt(right * (1 + .19 * k) + .013 * k); k += 1
        if c != fmt(right) and c not in out: out.append(c)
    return out[:3]
def pick(rng, right, options): return [v for v in rng.sample(options, len(options)) if v != right][:3]
def mean(v): return sum(v) / len(v)
def ss(v): return sum((x - mean(v)) ** 2 for x in v)
def pairs(a, b):
    n = len(a); P = [(i, j) for i in range(n) for j in range(i)]
    return sum((a[i] == a[j]) == (b[i] == b[j]) for i, j in P) / len(P)
ROWS = [("shops", "visitors an hour"), ("homes", "kWh a day"), ("patients", "visits a year"), ("farms", "cows"), ("players", "sprints in a match"), ("buses", "stops on the route"), ("machines", "hours a day"), ("flats", "rooms and halls")]
def points(rng, n, lo=0, hi=12):
    P = []
    while len(P) < n:
        q = [rng.randint(lo, hi), rng.randint(lo, hi)]
        if q not in P: P.append(q)
    return P
def dist2(a, b): return sum((x - y) ** 2 for x, y in zip(a, b))
def labels(rng, n, k):
    v = list(range(k)) + [rng.randrange(k) for _ in range(n - k)]; rng.shuffle(v); return v

# ---------------- multiple choice ----------------
@mcq_t("steps")
def m_wcss(rng):
    c, u = rng.choice(ROWS); a = [rng.randint(1, 12) for _ in range(3)]; b = [rng.randint(20, 32) for _ in range(rng.choice([2, 3]))]; a[2] = a[0] + 3; r = ss(a) + ss(b); al = a + b
    return finish(rng, "m_wcss", f"k-means divides some {c} by one feature ({u}) into the groups {a} and {b}. What is the WCSS?", "", f2(r), near(rng, r, [ss(al), sum(abs(x - mean(a)) for x in a) + sum(abs(x - mean(b)) for x in b), ss(a) / len(a) + ss(b) / len(b), ss(a), r ** .5, r / len(al)], f2), f"The centres are {mean(a):.4g} and {mean(b):.4g}. The groups add {ss(a):.4g} and {ss(b):.4g}.")
@mcq_t("steps")
def m_nearest(rng):
    while True:
        C = points(rng, 4); p = [rng.randint(0, 12), rng.randint(0, 12)]; d = [dist2(p, c) for c in C]; m = [abs(p[0] - c[0]) + abs(p[1] - c[1]) for c in C]
        if len(set(d)) == 4 and 0 not in d and (m.index(min(m)) != d.index(min(d)) or rng.random() < .35): break
    k = d.index(min(d)); S = [f"The centre ({a}, {b})" for a, b in C]
    return finish(rng, "m_nearest", f"To which centre does k-means assign the row ({p[0]}, {p[1]})?", "centres: " + ", ".join(f"({a}, {b})" for a, b in C), S[k], [v for i, v in enumerate(S) if i != k], f"The squared distances, in the order of the list, are {', '.join(map(str, d))}. The smallest wins.")
@mcq_t("steps")
def m_update(rng):
    while True:
        x = sorted(rng.sample(range(1, 30), 6)); c = sorted(rng.sample(range(1, 30), 2)); G = [0 if abs(v - c[0]) < abs(v - c[1]) else 1 for v in x]
        if 2 <= sum(G) <= 4 and all(abs(v - c[0]) != abs(v - c[1]) for v in x): break
    w = rng.randrange(2); q = [v for v, h in zip(x, G) if h == w]; o = [v for v, h in zip(x, G) if h != w]; r = mean(q)
    return finish(rng, "m_update", f"One feature: the rows are {x} and the centres are {c[0]} and {c[1]}. Run one round of k-means (assign, then update). Where is the centre that started at {c[w]} now?", "", f2(r), near(rng, r, [c[w], mean(o), mean(x), (min(q) + max(q)) / 2, (r + c[w]) / 2, mean(x[:3]) if w == 0 else mean(x[3:])], f2), f"Its group is {q}. The mean is {r:.4g}.")
@mcq_t("steps")
def m_shift(rng):
    n, m, e = rng.randint(3, 20), rng.randint(5, 40), rng.choice([-5, -4, -3, -2, 2, 3, 4, 5]); r = n * e * e; F = lambda v: str(int(v))
    return finish(rng, "m_shift", f"A group has {n} values of one feature, with mean {m}. You move its centre from {m} to {m + e}. By how much does the WCSS of this group rise?", "", F(r), near(rng, r, [e * e, n * abs(e), abs(e), n * n * abs(e), 2 * r, (n - 1) * e * e], F), f"n × (m − c)² = {n} × {e * e}.")
@mcq_t("steps")
def m_log(rng):
    c = rng.choice(ROWS)[0]; w = [rng.randint(700, 990)]; k = rng.randrange(3)
    for _ in range(5): w.append(round(w[-1] * rng.uniform(.72, .95)))
    if k == 0: i = rng.choice([2, 3, 4]); w[i] = round(w[i - 1] * rng.uniform(1.06, 1.2)); w[i + 1:] = [round(w[i] * .9 ** (j + 1)) for j in range(5 - i)]
    if k == 1: w[4] = w[5] = w[3]
    O = ["The program has a mistake: the WCSS may never rise", "It has stopped at a grouping that its steps cannot improve", "It was cut off before it had finished"]
    return finish(rng, "m_log", f"Your own k-means program prints the WCSS of {c} after each round. What does this output show?", "\n".join(f"round {i + 1}: {v}" for i, v in enumerate(w)), O[k], [v for i, v in enumerate(O) if i != k] + ["It has proved that this is the best grouping of all"], "Assign and update never raise the WCSS. Equal values mean that it has stopped; falling values mean that more rounds are needed.")
@mcq_t("steps")
def m_cost(rng):
    n, k, d = rng.choice([1, 2, 3, 4, 10]), rng.choice([1, 2, 3, 5]), rng.choice([1, 2, 4]); 
    if n * k * d < 4: n, k = 4, 3
    if n + k + d in (n * k * d, n * k * d + 2): d = 4; k = 3
    r = n * k * d; F = lambda v: f"about {v:g} times"; T = lambda v, w: f"{w} stays the same" if v == 1 else f"{w} becomes {v} times as large"
    return finish(rng, "m_cost", f"In a k-means job, {T(n, 'the number of rows')}, {T(k, 'the number of groups')}, and {T(d, 'the number of columns')}. How much longer does one round take?", "", F(r), near(rng, r, [n + k + d, n * n * k * d if n > 1 else r * 2, n * k + d, max(n, k, d), n * k * k * d if k > 1 else r + 3], F), f"One round costs about n × k × d, so the factors are multiplied: {n} × {k} × {d}.")

@mcq_t("start")
def m_pp(rng):
    x = sorted(rng.sample(range(0, 16), 5)); c = rng.choice(x); o = [v for v in x if v != c]; q = rng.choice(o); s = sum((v - c) ** 2 for v in x); r = (q - c) ** 2 / s
    return finish(rng, "m_pp", f"The rows are {x}. k-means++ has drawn {c} as the first centre. What is the chance that the second centre is {q}?", "", f3(r), near(rng, r, [abs(q - c) / sum(abs(v - c) for v in x), 1 / 5, 1 / 4, 1 - r, q / sum(x) if q else .31, r * .55, r * .8], f3), f"The squared distance is {(q - c) ** 2}, and the sum over all rows is {s}.")
@mcq_t("start")
def m_tries(rng):
    p, s = rng.choice([.1, .2, .25, .3, .4, .5, .6]), rng.randint(2, 8); r = 1 - (1 - p) ** s
    return finish(rng, "m_tries", f"One start of k-means reaches the best known WCSS with a chance of {p:.0%}. You run {s} independent starts and keep the lowest WCSS. What is the chance that you reach it?", "", f3(r), near(rng, r, [(1 - p) ** s, p ** s, min(.999, p * s), p, 1 - p ** s, 1 - (1 - p) ** (s - 1)], f3), f"All {s} starts fail with chance {1 - p:g}^{s} = {(1 - p) ** s:.3f}.")
@mcq_t("start")
def m_need(rng):
    p, t = rng.choice([.1, .15, .2, .25, .3, .35, .4, .5, .6]), rng.choice([.9, .95, .99]); s = 1
    while 1 - (1 - p) ** s < t - 1e-12: s += 1
    return finish(rng, "m_need", f"A single start succeeds with a chance of {p:.0%}. How many starts do you need at least, so that one or more succeed with a chance of {t:.0%} or higher?", "", str(s), near(rng, s, [round(t / p), round(1 / p), s + 4, max(1, s - 2), 2 * s + 1], lambda v: str(int(v))), f"1 − {1 - p:g}^{s} = {1 - (1 - p) ** s:.3f}, and with one start less it is {1 - (1 - p) ** (s - 1):.3f}.")
@mcq_t("start")
def m_keep(rng):
    n = rng.choice([300, 600, 900]); b = rng.randint(400, 900); w = [b] + [round(b * rng.uniform(1.04, 1.5)) for _ in range(3)]; rng.shuffle(w); i = w.index(b); T = []
    for v in w: a = rng.randint(n // 6, n // 3); e = rng.randint(n // 6, n // 3); T.append(sorted([a, e, n - a - e], reverse=True))
    even = min(range(4), key=lambda j: T[j][0] - T[j][2])
    if even == i: j = (i + 1) % 4; T[i], T[j] = T[j], T[i]
    r = [rng.randint(3, 25) for _ in w]; t = "start  rounds  group sizes          WCSS\n" + "\n".join(f"{j + 1:<6} {r[j]:<7} {str(T[j]):20} {w[j]}" for j in range(4))
    return finish(rng, "m_keep", "Four starts of k-means on the same scaled table, all with k = 3. Which result do you keep?", t, f"Start {i + 1}", [f"Start {j + 1}" for j in range(4) if j != i], "For the same data and the same k, the lowest WCSS wins. Equal sizes and few rounds are not the goal.")
@mcq_t("start")
def m_diag(rng):
    k = rng.randrange(3); a, b = rng.choice([(3, 6), (4, 8), (2, 5), (5, 9)]); n = rng.choice([10, 20, 30]); v = rng.choice(ROWS)[0]
    O = ["One start each: luck can decide the comparison", "The two values of k get different numbers of starts", "The two models see different data"]
    C = [f"for k in [{a}, {b}]:\n    m = KMeans(k, init='random', n_init=1).fit(Z)\n    print(k, silhouette_score(Z, m.labels_))", f"m1 = KMeans({a}, n_init={n}, random_state=0).fit(Z)\nm2 = KMeans({b}, n_init=1, random_state=0).fit(Z)\nprint(silhouette_score(Z, m1.labels_), silhouette_score(Z, m2.labels_))", f"m1 = KMeans({a}, n_init={n}, random_state=0).fit(Z[:500])\nm2 = KMeans({b}, n_init={n}, random_state=0).fit(Z[500:])\nprint(silhouette_score(Z[:500], m1.labels_), silhouette_score(Z[500:], m2.labels_))"][k]
    return finish(rng, "m_diag", f"`Z` holds 1,000 scaled rows about {v}. The program compares two numbers of groups. What is the main weakness?", C, O[k], [x for i, x in enumerate(O) if i != k] + ["Silhouettes cannot compare two values of k"], "A fair comparison uses the same rows and the same, large number of starts for every k.")
@mcq_t("start")
def m_next(rng):
    while True:
        x = sorted(rng.sample(range(0, 40), 6)); a, b = rng.sample(x, 2); d = {v: min(abs(v - a), abs(v - b)) for v in x if v not in (a, b)}; s = sorted(d.values())
        if s[-1] > s[-2] and s[0] >= 1: break
    r = max(d, key=d.get); c, u = rng.choice(ROWS)
    return finish(rng, "m_next", f"One feature of six {c} ({u}): {x}. k-means++ has already chosen {a} and {b}. Which row has the largest chance to be the third centre?", "", str(r), [str(v) for v in d if v != r], f"Take the distance to the nearest chosen centre: {', '.join(f'{v}: {e}' for v, e in d.items())}. The largest one has the best chance.")

@mcq_t("count")
def m_elbow(rng):
    e = rng.choice([3, 4, 5]); w = [rng.randint(1500, 6000)]
    for k in range(2, 8): w.append(round(w[-1] * (rng.uniform(.4, .55) if k <= e else rng.uniform(.88, .94))))
    c = rng.choice(ROWS)[0]
    return finish(rng, "m_elbow", f"The table shows the lowest WCSS for each number of groups of {c}. Where is the elbow?", "k   WCSS\n" + "\n".join(f"{i + 1}   {v}" for i, v in enumerate(w)), f"k = {e}", [f"k = {v}" for v in rng.sample([v for v in (2, 3, 4, 5, 6, 7) if v != e], 3)], f"Up to k = {e}, each step removes about half of the WCSS. After it, each step removes only about a tenth.")
@mcq_t("count")
def m_sil(rng):
    while True:
        a, b, c = [round(rng.uniform(1, 9), 1) for _ in range(3)]
        if b < c - .5 and abs(a - b) > .4: break
    r = (b - a) / max(a, b); o = rng.sample([b, c], 2)
    return finish(rng, "m_sil", f"The mean distance from a row to the other rows of its own group is {a}. The mean distances to the two other groups are {o[0]} and {o[1]}. What is its silhouette?", "", f3(r), near(rng, r, [(c - a) / max(a, c), -r, (b - a) / (a + b), a / b, ((b + c) / 2 - a) / max(a, (b + c) / 2), (b - a) / c, (b - a) / (b + c), r - .25], f3), f"b is the nearest other group: {b}. Then ({b} − {a}) / {max(a, b)}.")
@mcq_t("count")
def m_pair(rng):
    n = 5; a = labels(rng, n, 2)
    while True:
        b = labels(rng, n, rng.choice([2, 3])); r = pairs(a, b)
        if 0 < r < 1: break
    F = lambda v: f"{v:.1f}"; same = mean([x == y for x, y in zip(a, b)])
    return finish(rng, "m_pair", f"Two models group the same five rows as {a} and {b}. What is their pair agreement (Rand index)?", "", F(r), near(rng, r, [same, 1 - r, 1.0, 0.0, min(.9, r + .2), max(.1, r - .2)], F), f"There are 10 pairs. In {round(10 * r)} of them, both models put the two rows together or both keep them apart.")
@mcq_t("count")
def m_choose(rng):
    m = rng.choice([3, 4]); K = [2, 3, 4, 6, 8]; ok = m; S = {k: round(rng.uniform(.3, .4), 2) for k in K}; S[ok] = round(rng.uniform(.44, .49), 2); big = rng.choice([6, 8]); S[big] = round(S[ok] + rng.choice([.01, .02]), 2); bad = 2 if m == 3 else 3; S[bad] = round(S[ok] + .05, 2)
    A = {k: (round(rng.uniform(.93, .98), 2), round(.42 + .05 * k, 2)) for k in K}; A[bad] = (round(A[bad][1] + rng.uniform(.01, .04), 2), A[bad][1]); show = [bad, ok, big, [v for v in K if v not in (bad, ok, big)][0]]; what = rng.choice(["letters", "tariffs", "training plans", "menus", "delivery plans"])
    t = "k   silhouette   pair agreement   agreement by luck\n" + "\n".join(f"{k}   {S[k]:<12} {A[k][0]:<16} {A[k][1]}" for k in sorted(show))
    return finish(rng, "m_choose", f"The team can run at most {m} different {what}. Which k do you choose?", t, f"k = {ok}", [f"k = {k}" for k in show if k != ok], f"k = {bad} is hardly more stable than luck, and k = {big} needs more {what} than the team can run. Among the others, k = {ok} has the best silhouette.")
@mcq_t("count")
def m_fall(rng):
    w = [rng.randint(800, 5000)]
    for _ in range(4): w.append(round(w[-1] * rng.uniform(.45, .93)))
    i = rng.randint(1, 4); r = 1 - w[i] / w[i - 1]; F = lambda v: f"{v:.1%}"
    return finish(rng, "m_fall", f"The lowest WCSS for k = 1 to 5 is {', '.join(map(str, w))}. By what share does it fall when k goes from {i} to {i + 1}?", "", F(r), near(rng, r, [w[i] / w[i - 1], (w[i - 1] - w[i]) / w[i], (w[i - 1] - w[i]) / w[0], (w[i - 1] - w[i]) / w[0] / 2, r / 2], F), f"({w[i - 1]} − {w[i]}) / {w[i - 1]}.")
@mcq_t("count")
def m_pick(rng):
    k = rng.randrange(3); m = rng.choice([8, 10, 12, 15, 20]); s = rng.choice([10, 20]); d = rng.choice(ROWS)[0]
    O = ["The WCSS always falls with k, so the largest k wins", "The lowest silhouette is taken, but a high one is good", "Nothing serious: next, check stability and use"]
    e = ["min(ks, key=lambda k: models[k].inertia_)", "min(ks, key=lambda k: silhouette_score(Z, models[k].labels_))", "max(ks, key=lambda k: silhouette_score(Z, models[k].labels_))"][k]
    return finish(rng, "m_pick", f"This program chooses the number of groups for scaled data about {d}. What is wrong with its last line?", f"ks = range(2, {m + 1})\nmodels = {{k: KMeans(k, n_init={s}, random_state=0).fit(Z) for k in ks}}\nbest = {e}", O[k], [v for i, v in enumerate(O) if i != k] + [f"KMeans needs a different random_state for each k"], "A higher silhouette is better, and the WCSS cannot choose k alone, because it falls with every extra group.")

@mcq_t("real")
def m_cloud(rng):
    lo = round(rng.uniform(.25, .4), 2); hi = round(lo + rng.uniform(.04, .09), 2); good = rng.random() < .5; s = round(hi + rng.uniform(.1, .2), 2) if good else round(rng.uniform(lo, hi - .01), 2); c = rng.choice(ROWS)[0]; n = rng.choice([20, 50, 99])
    O = ["The data is not just one normal cloud: look further", "This gives no evidence of groups"]
    return finish(rng, "m_cloud", f"k-means on {c} gives a silhouette of {s:.2f}. The same method on {n} clouds without groups, with the same size and covariance, gives {lo:.2f} to {hi:.2f}. What follows?", "", O[0] if good else O[1], [O[1] if good else O[0], "The groups are natural kinds, as the silhouette is above 0", "Any silhouette must be above 0.7"], "A result inside the range of the clouds shows nothing. A clearly better one is evidence against a single normal cloud, but skewed data can also cause it.")
@mcq_t("real")
def m_cross(rng):
    c, u = rng.choice([("contract", ["month", "year", "none"]), ("region", ["north", "south", "west"]), ("payment", ["card", "cash", "bank"]), ("heating", ["gas", "oil", "wood"])]); n = [rng.randint(80, 200) for _ in u]; k = rng.randrange(2); p = rng.sample(range(3), 3)
    T = [[(n[i] - 2 if p[i] == j else rng.randint(0, 2)) if k == 0 else round(n[i] * [.5, .3, .2][j]) + rng.randint(-3, 3) for j in range(3)] for i in range(3)]
    O = [f"The groups only repeat the column {c}", f"The groups hardly depend on the column {c}"]
    return finish(rng, "m_cross", f"k-means used some numbers and the one-hot columns of `{c}`. The table counts rows for each {c} and group. What does it show?", f"{c:10} group 0  group 1  group 2\n" + "\n".join(f"{v:10} {T[i][0]:7}  {T[i][1]:7}  {T[i][2]:7}" for i, v in enumerate(u)), O[k], [O[1 - k], "k-means needs more starts before anyone can read the table", "The silhouette must be negative"], "If each category lies in one group, these columns decided the distance. If the shares are similar in each row, they did not.")
@mcq_t("real")
def m_sizes(rng):
    k = rng.randrange(2); a = [rng.randint(200, 600) for _ in range(3)]; z = rng.randint(1, 3) if k == 0 else rng.randint(150, 260); s = a + [z]; rng.shuffle(s); c = rng.choice(ROWS)[0]
    O = [f"Look at the {z} rows in the smallest group", "Compare with data without groups"] if k == 0 else ["Compare with data without groups", "Remove the smallest group, since it holds only outliers"]
    return finish(rng, "m_sizes", f"k-means with k = 4 on raw amounts for {c} gives groups of {s[0]}, {s[1]}, {s[2]} and {s[3]} rows. What is the best next step?" if k == 0 else f"k-means with k = 4 on scaled columns without long tails gives groups of {s[0]}, {s[1]}, {s[2]} and {s[3]} {c}. What is the best next step?", "", O[0], ["Give each group a name and an action", "Raise k until all groups have the same size", "Report the sizes as proof" if k == 0 else O[1]], "A group of one to three rows is a list of outliers: errors, or rare cases, and they come first." if k == 0 else "No group is tiny, so outliers are not the first worry. Whether there are groups at all is still open.")
@mcq_t("real")
def m_unit(rng):
    A = [("income in euros", 20000, 60000, 100), ("loan in euros", 2000, 90000, 100), ("mileage in km", 5000, 90000, 100), ("land in m²", 1000, 60000, 100), ("floor area in m²", 40, 180, 1), ("age in years", 20, 80, 1), ("visits a week", 0, 7, 1), ("rent in euros a month", 400, 1900, 10), ("distance in metres", 200, 9000, 10), ("temperature in °C", 5, 30, 1), ("rating from 1 to 5", 1, 5, 1)]
    while True:
        S = rng.sample(A, 4); p = [[rng.randrange(lo, hi + 1, st) for _, lo, hi, st in S] for _ in range(2)]; d = [(a - b) ** 2 for a, b in zip(*p)]; t = sorted(d)
        if t[-1] > 20 * max(t[-2], 1): break
    i = d.index(max(d))
    return finish(rng, "m_unit", "k-means runs on raw columns. Which column decides nearly all of the distance between these two rows?", "\n".join(f"{n[0]:24} {a:8} {b:8}" for n, a, b in zip(S, *p)), S[i][0], [n[0] for j, n in enumerate(S) if j != i], f"Its squared difference is {d[i]:,} of a total of {sum(d):,}. Scale the columns first.")
@mcq_t("real")
def m_shape(rng):
    G = ["four round groups of similar width", "three compact groups, far apart", "two round groups with 300 and 400 rows", "five round clouds that hardly overlap", "three round groups of equal width"]
    B = ["a dense group inside a ring", "two half moons that reach into each other", "two long, thin stripes side by side", "a wide group of 5,000 rows next to a narrow one of 50", "points along a spiral", "two crossing lines of points", "a snake-shaped group around a small round one"]
    good = rng.random() < .5; r = rng.choice(G if good else B); return finish(rng, "m_shape", f"A map shows the positions of {rng.choice(['shops', 'trees', 'bird nests', 'wells', 'phone calls', 'ships', 'accidents', 'schools'])}. For which pattern is k-means most likely to **{'find' if good else 'miss'}** the true groups, with the right k and many starts?", "", r, rng.sample(B if good else G, 3), "k-means draws straight borders halfway between centres. This suits round groups of similar width.")
@mcq_t("real")
def m_prep(rng):
    k = rng.randrange(4); c = rng.choice([("income", "age"), ("turnover", "staff"), ("payment", "visits"), ("rent", "rooms")]); n = rng.choice([3, 4, 5])
    O = [f"{c[0]} decides the distance, because nothing is scaled", "The customer number is used as a feature", "The one-hot columns get too much influence", f"Nothing obvious: now check whether the groups are real"]
    C = [f"X = df[['{c[0]}', '{c[1]}']]\nm = KMeans({n}, n_init=10).fit(X)", f"X = StandardScaler().fit_transform(df[['customer_no', '{c[0]}', '{c[1]}']])\nm = KMeans({n}, n_init=10).fit(X)", f"D = pd.get_dummies(df[['{c[0]}', '{c[1]}', 'city']], columns=['city'])    # 12 cities\nX = StandardScaler().fit_transform(D)\nm = KMeans({n}, n_init=10).fit(X)", f"X = StandardScaler().fit_transform(np.log(df[['{c[0]}', '{c[1]}']]))\nm = KMeans({n}, n_init=10).fit(X)"][k]
    return finish(rng, "m_prep", f"`{c[0]}` is in euros with a long tail, and `{c[1]}` is a small positive number. What is the main problem in this program?", C, O[k], [v for i, v in enumerate(O) if i != k], "Take the logarithm of long tails, scale, and leave out identifiers and scaled yes/no columns.")

@mcq_t("work")
def m_mini(rng):
    c, n = rng.randint(10, 60), rng.choice([4, 9, 19, 24, 49]); e = rng.choice([-20, -10, -5, 5, 10, 20, 30]); r = c + e / (n + 1); F = lambda v: f"{v:.4g}"
    return finish(rng, "m_mini", f"In mini-batch k-means, a centre stands at {c} after {n} rows. The next row has the value {c + e}. Where is the centre now?", "", F(r), near(rng, r, [c + e, c + e / 2, c, c - e / (n + 1), c + e / (n + 1) * 5, c + 2 * e / (n + 1)], F), f"The new row is number {n + 1}: {c} + ({e}) / {n + 1}.")
@mcq_t("work")
def m_bytes(rng):
    h, w = rng.choice([(100, 200), (200, 300), (400, 600), (100, 80), (240, 320), (600, 800)]); b = rng.choice([1, 2, 4, 8]); k = 2 ** b; r = h * w * b // 8 + 3 * k; F = lambda v: f"{v:,.0f}"
    return finish(rng, "m_bytes", f"A picture has {h} × {w} pixels with 3 bytes each. k-means reduces it to {k} colours. Each pixel stores a number with {b} bit{'s' * (b > 1)}, and each colour in the list needs 3 bytes. How many bytes are needed in all?", "", F(r), near(rng, r, [h * w * 3, h * w * b, h * w * 3 / k + 3 * k, h * w * 3 * b / 8, h * w // 8 + 3, h * w * b // 16 + 3 * k, h * w * b // 8 // 3], F), f"{h * w:,} pixels × {b} / 8 = {h * w * b // 8:,} bytes, plus {3 * k} for the colours.")
@mcq_t("work")
def m_drift(rng):
    a = [rng.randint(40, 50), rng.randint(25, 32)]; a.append(100 - sum(a)); k = rng.randrange(3); b = a[:]; far = round(rng.uniform(.6, 1.4), 1); m = rng.choice(["June", "August", "October", "December"])
    if k == 1: d = rng.randint(12, 18); b = [a[0] - d, a[1], a[2] + d]
    elif k == 2: far = rng.randint(18, 40); b = [a[0] - 1, a[1] + 1, a[2]]
    else: b = [a[0] + 1, a[1] - 1, a[2]]
    O = ["Nothing important has changed", "The mix has changed, but the groups still fit", "The rows have moved, and the groups no longer fit"]
    return finish(rng, "m_drift", f"The groups were made in January. The limit is the distance that 1% of the January rows exceeded. What does {m} show?", f"                      January   {m}\n" + "\n".join(f"share of group {i}        {a[i]:3}%      {b[i]:3}%" for i in range(3)) + f"\nbeyond the limit         1%      {far:3}%", O[k], [v for i, v in enumerate(O) if i != k] + ["The number of starts was too small"], "Shares show the mix. The share beyond the limit shows whether rows still lie near the old centres.")
@mcq_t("work")
def m_fair(rng):
    C = rng.sample(["evening use in winter", "night use", "weekend use", "number of rooms", "age of the house", "gas use per person"], 3); O = rng.sample(["later complaints", "energy saved by a letter", "contract ended", "answers to a survey", "later app use", "late payments", "calls next month"], 1)[0]; k = rng.choice([3, 4, 5]); s = rng.sample(C, 3)
    return finish(rng, "m_fair", f"k-means made {k} groups of homes from {C[0]}, {C[1]} and {C[2]}. Which comparison can show that the groups are useful?", "", f"{O[0].upper() + O[1:]}, by group", [f"{v[0].upper() + v[1:]}, by group" for v in s], "The groups were made from the other three columns, so those differ in any case, also in random data.")
@mcq_t("work")
def m_month(rng):
    k = rng.randrange(3); m = rng.choice(["march", "april", "may", "june", "july"]); n = rng.choice([3, 4, 5, 6]); O = ["A new fit: the group numbers can change their meaning", "The new rows are scaled with their own mean", "Nothing: the January scaler and centres are kept"]
    C = [f"labels = KMeans({n}, n_init=10).fit_predict(scaler.transform({m}))", f"labels = model.predict(StandardScaler().fit_transform({m}))", f"labels = model.predict(scaler.transform({m}))"][k]
    return finish(rng, "m_month", "The report must show how homes move between the January groups. What is wrong with the last line?", f"scaler = StandardScaler().fit(january)\nmodel = KMeans({n}, n_init=10, random_state=0).fit(scaler.transform(january))\n{C}", O[k], [v for i, v in enumerate(O) if i != k] + ["`predict` cannot be used with k-means"], "To compare months, keep the scaler and the centres fixed, and only assign the new rows.")
@mcq_t("work")
def m_assign(rng):
    while True:
        mu, sd = [rng.choice([20, 50, 100]), rng.choice([2, 5, 8])], [rng.choice([5, 10, 20]), rng.choice([1, 2])]; C = [[rng.choice([-1.5, -1, 0, 1, 1.5, 2]) for _ in range(2)] for _ in range(4)]; z = [rng.choice([-1, -.5, .5, 1, 2]) for _ in range(2)]; x = [m + s * v for m, s, v in zip(mu, sd, z)]; d = [dist2(z, c) for c in C]; w = [dist2(x, c) for c in C]
        if len(set(d)) == 4 and w.index(min(w)) != d.index(min(d)): break
    k = d.index(min(d))
    return finish(rng, "m_assign", f"The saved scaler has the means {mu[0]} and {mu[1]} and the standard deviations {sd[0]} and {sd[1]}. The centres below are in scaled units. To which group does a new row ({x[0]:g}, {x[1]:g}) belong?", "\n".join(f"group {i}: ({c[0]:g}, {c[1]:g})" for i, c in enumerate(C)), f"Group {k}", [f"Group {i}" for i in range(4) if i != k], f"The scaled row is ({z[0]:g}, {z[1]:g}). Its squared distances to groups 0 to 3 are {', '.join(f'{v:g}' for v in d)}.")

# ---------------- coding ----------------
def chk(setup, sol, exprs): return [[e, ev(setup + "\n" + sol, e), m] for e, m in exprs]
@code_t("steps")
def k_assign(rng):
    while True:
        X, C = points(rng, rng.randint(6, 9)), points(rng, 3)
        if all(len({dist2(x, c) for c in C}) == 3 for x in X) and len({min(range(3), key=lambda j: dist2(x, C[j])) for x in X}) == 3: break
    setup = NP + f"X = np.array({X})      # rows\nC = np.array({C})      # centres"; s = "d2 = ((X[:, None] - C[None]) ** 2).sum(axis=2)\ngroup = d2.argmin(axis=1)\nwcss = d2.min(axis=1).sum()"
    return task("k_assign", "The assign step", "Set `group` to an array with the number of the nearest centre for each row. Set `wcss` to the sum of the squared distances to these centres.", setup, "group = \nwcss = ", chk(setup, s, [("[int(v) for v in group]", "group is wrong."), ("round(float(wcss), 6)", "wcss is wrong.")]), "((X[:, None] - C[None]) ** 2).sum(axis=2) has one row for each row of X and one column for each centre", s)
@code_t("steps")
def k_update(rng):
    n = rng.randint(6, 9); X = points(rng, n); k = 4; e = rng.randrange(k); G = [rng.choice([j for j in range(k) if j != e]) for _ in range(n)]; C = points(rng, k); setup = NP + f"X = np.array({X})\ngroup = np.array({G})\nC = np.array({C}, float)      # the old centres"
    s = "def update(X, group, C):\n    new = C.copy()\n    for j in range(len(C)):\n        if (group == j).any():\n            new[j] = X[group == j].mean(axis=0)\n    return new"
    return task("k_update", "The update step", "Write `update(X, group, C)`: an array with the new centres. Each centre moves to the mean of its rows. A centre **without** rows keeps its old place. Do not change `C` itself.", setup, "def update(X, group, C):\n    pass", chk(setup, s, [("[[round(float(v), 4) for v in r] for r in update(X, group, C)]", "The new centres are wrong."), ("(update(X, group, C), C.tolist())[1]", "The old array C must not change.")]), "new = C.copy(), then loop over the centres", s)
@code_t("steps")
def k_removed(rng):
    n = rng.randint(7, 10); X = points(rng, n, 0, 20); G = labels(rng, n, 3); setup = NP + f"X = np.array({X})\ngroup = np.array({G})"
    s = "wcss = sum(((X[group == j] - X[group == j].mean(axis=0)) ** 2).sum() for j in range(3))\ntotal = ((X - X.mean(axis=0)) ** 2).sum()\nremoved = round(1 - wcss / total, 4)"
    return task("k_removed", "Compare with one group", "Set `wcss` to the within-cluster sum of squares of this grouping, where each centre is the mean of its group. Set `removed` to 1 − wcss / (the WCSS with one single group for all), rounded to 4.", setup, "wcss = \nremoved = ", chk(setup, s, [("round(float(wcss), 6)", "wcss is wrong."), ("float(removed)", "removed is wrong: the baseline is one centre at the mean of all rows.")]), "Loop over the groups and use X[group == j].mean(axis=0)", s)
@code_t("steps")
def k_fixloop(rng):
    while True:
        X = points(rng, 8, 0, 15); C = X[:2]; setup = NP + f"X = np.array({X}, float)\nC = X[:2].copy()"; s = "for _ in range(100):\n    group = ((X[:, None] - C[None]) ** 2).sum(axis=2).argmin(axis=1)\n    new = np.array([X[group == j].mean(axis=0) for j in range(2)])\n    if np.allclose(new, C):\n        break\n    C = new"
        bad = "for _ in range(100):\n    group = (X[:, None] - C[None]).sum(axis=2).argmin(axis=1)\n    new = np.array([X[group == j].mean() for j in range(2)])\n    C = new\n    if np.allclose(new, C):\n        break"
        try:
            late = s.replace("    if np.allclose(new, C):\n        break\n    C = new", "    C = new\n    if np.allclose(new, C):\n        break"); out = "[C.round(6).tolist(), group.tolist()]"
            if ev(setup + "\n" + s, "int(min((group == j).sum() for j in range(2)))") > 0 and ev(setup + "\n" + s, out) != ev(setup + "\n" + late, out): break
        except Exception: pass
    return task("k_fixloop", "Repair the loop", "This k-means program has three mistakes: in the distance, in the mean, and in the place of the stop test. Repair it. At the end, `C` holds the two centres and `group` the group of each row.", setup, bad, chk(setup, s, [("np.shape(C) == (2, 2)", "Each centre needs one value for each column."), ("[int(v) for v in group]", "group is wrong."), ("[[round(float(v), 4) for v in r] for r in C]", "The centres are wrong.")]), "Square the differences, use mean(axis=0), and test before you overwrite C", s)

@code_t("start")
def k_chance(rng):
    X = points(rng, rng.randint(6, 8), 0, 15); r = sorted(rng.sample(range(len(X)), 2)); setup = NP + f"X = np.array({X})\nchosen = {r}      # rows that are already centres"; s = "d2 = ((X[:, None] - X[chosen][None]) ** 2).sum(axis=2).min(axis=1)\nchance = d2 / d2.sum()\nlikely = int(chance.argmax())"
    return task("k_chance", "Chances of k-means++", "Set `chance` to an array with the chance of each row to be the next centre in k-means++ (not rounded). Set `likely` to the number of the row with the largest chance (for ties, the smallest number).", setup, "chance = \nlikely = ", chk(setup, s, [("[round(float(v), 5) for v in chance]", "chance is wrong: squared distance to the nearest chosen row."), ("int(likely)", "likely is wrong.")]), "Take the minimum over the chosen rows, then divide by the sum", s)
@code_t("start")
def k_draw(rng):
    d = [rng.randint(0, 30) for _ in range(rng.randint(5, 8))]; d[rng.randrange(len(d))] = 40; u = [round(rng.uniform(.02, .98), 3) for _ in range(4)]; s = "def draw(d2, u):\n    total, run = sum(d2), 0\n    for i, v in enumerate(d2):\n        run += v\n        if run / total > u:\n            return i"; setup = NP + f"d2 = {d}"
    return task("k_draw", "Draw a row by hand", "Write `draw(d2, u)`. `d2` is a list of squared distances and `u` a random number from 0 up to, but not including, 1. Each row gets the chance d2 / sum. Return the number of the first row at which the running sum of the chances is **greater than** `u`.", setup, "def draw(d2, u):\n    pass", chk(setup, s, [(f"[int(draw(d2, u)) for u in {u}]", "draw is wrong."), ("[int(draw([0, 5, 0, 5], u)) for u in (0.0, 0.49, 0.5, 0.99)]", "Rows with distance 0 must never be drawn, and the limit itself belongs to the next row.")]), "np.cumsum gives running sums", s)
@code_t("start")
def k_best(rng):
    n = rng.randint(7, 10); x = [rng.randint(0, 40) for _ in range(n)]; x[0] += 50
    while True:
        R = [labels(rng, n, 3) for _ in range(4)]; w = [sum(ss([v for v, h in zip(x, q) if h == j]) for j in range(3)) for q in R]
        if sorted(w)[1] - min(w) > 1: break
    setup = NP + f"x = np.array({x})\nresults = np.array({R})      # the groups from four starts"; s = "def wcss(group):\n    return sum(((x[group == j] - x[group == j].mean()) ** 2).sum() for j in np.unique(group))\nscores = [round(float(wcss(r)), 4) for r in results]\nbest = int(np.argmin(scores))"
    return task("k_best", "Keep the best start", "Each row of `results` is the grouping from one start. Set `scores` to the list of their WCSS values, rounded to 4 (each centre is the mean of its group). Set `best` to the number of the start that you keep.", setup, "scores = \nbest = ", chk(setup, s, [("[float(v) for v in scores]", "scores is wrong."), ("int(best)", "best is wrong.")]), "Write a small function for the WCSS of one grouping", s)
@code_t("start")
def k_fixpp(rng):
    s = "def chances(X, rows):\n    d2 = ((X[:, None] - X[rows][None]) ** 2).sum(axis=2)\n    d2 = d2.min(axis=1)\n    return d2 / d2.sum()"; bad = "def chances(X, rows):\n    last = X[rows[-1]]                         # only the newest centre\n    d = np.sqrt(((X - last) ** 2).sum(axis=1))\n    return d / d.sum()"
    X = points(rng, 7, 0, 15); r = rng.sample(range(7), 3); setup = NP + f"X = np.array({X})\nrows = {r}"
    return task("k_fixpp", "Repair k-means++", "`chances(X, rows)` should return the chance of every row to be drawn next, when the rows in the list `rows` are already centres. It looks only at the newest centre, and it forgets the square. Repair it.", setup, bad, chk(setup, s, [("[round(float(v), 5) for v in chances(X, rows)]", "Use the squared distance to the nearest of all chosen centres."), ("[round(float(v), 5) for v in chances(X, rows[:1])]", "It must also work with one centre.")]), "First all distances to X[rows], then the minimum for each row", s)

@code_t("count")
def k_falls(rng):
    while True:
        e = rng.choice([3, 4, 5]); w = [rng.randint(2000, 6000)]
        for k in range(2, 9): w.append(round(w[-1] * (rng.uniform(.45, .7) if k <= e else rng.uniform(.88, .97))))
        if all(abs((1000 * (1 - b / a)) % 1 - .5) > 1e-6 for a, b in zip(w, w[1:])): break     # no rounding ties
    L = 20; setup = f"wcss = {dict(enumerate(w, 1))}      # number of groups: lowest WCSS"; s = f"falls = {{k: round(100 * (1 - wcss[k] / wcss[k - 1]), 1) for k in wcss if k > 1}}\nchoice = max(k for k in falls if falls[k] >= {L})"
    return task("k_falls", "Falls in percent", f"Set `falls` to a dictionary from each k from 2 on to the fall of the WCSS against k − 1, in percent, rounded to 1. Set `choice` to the largest k whose step still removes at least {L}%.", setup, "falls = \nchoice = ", chk(setup, s, [("{int(k): float(v) for k, v in falls.items()}", "falls is wrong."), ("int(choice)", "choice is wrong.")]), "100 * (1 - wcss[k] / wcss[k - 1])", s)
@code_t("count")
def k_sil(rng):
    n = rng.randint(7, 9); X = points(rng, n, 0, 15)
    while True:
        G = labels(rng, n, 3)
        if all(G.count(j) >= 2 for j in range(3)): break
    i = rng.randrange(n); setup = NP + f"X = np.array({X})\ngroup = np.array({G})\ni = {i}"; s = "d = np.sqrt(((X - X[i]) ** 2).sum(axis=1))\nown = group == group[i]\na = d[own].sum() / (own.sum() - 1)\nb = min(d[group == j].mean() for j in range(3) if j != group[i])\ns = (b - a) / max(a, b)"
    return task("k_sil", "The silhouette of one row", "For row `i`, set `a` to the mean distance to the **other** rows of its group, `b` to the smallest mean distance to another group, and `s` to its silhouette. Use the straight-line distance and do not round.", setup, "a = \nb = \ns = ", chk(setup, s, [(f"round(float({v}), 5)", f"{v} is wrong.") for v in "abs"]), "The distance of row i to itself is 0: divide by the size of the group minus 1", s)
@code_t("count")
def k_pairs(rng):
    n = rng.randint(6, 9); a, b = labels(rng, n, 3), labels(rng, n, rng.choice([2, 3])); s = "def agreement(a, b):\n    same = total = 0\n    for i in range(len(a)):\n        for j in range(i):\n            same += (a[i] == a[j]) == (b[i] == b[j])\n            total += 1\n    return round(same / total, 4)"; setup = f"a = {a}\nb = {b}"
    return task("k_pairs", "Do two groupings agree?", "Write `agreement(a, b)`: the share of pairs of rows that both groupings treat alike (both together, or both apart), rounded to 4. Every pair counts once.", setup, "def agreement(a, b):\n    pass", chk(setup, s, [("float(agreement(a, b))", "agreement is wrong."), ("float(agreement([0, 0, 1, 1], [5, 5, 2, 2]))", "Only the pairs count, not the numbers of the groups.")]), "Two loops: i over all rows, j over the rows before i", s)
@code_t("count")
def k_fixsil(rng):
    n = rng.randint(6, 8); x = rng.sample(range(0, 40), n); G = sorted(labels(rng, n - 1, 2)) + [2]
    if min(G.count(0), G.count(1)) < 2: G = [0, 0, 0] + [1] * (n - 4) + [2]
    x = sorted(x); setup = NP + f"x = np.array({x})\ngroup = np.array({G})"
    s = "D = np.abs(x[:, None] - x[None])\nsil = np.zeros(len(x))\nfor i in range(len(x)):\n    own = group == group[i]\n    if own.sum() == 1:\n        continue\n    a = D[i, own].sum() / (own.sum() - 1)\n    b = min(D[i, group == j].mean() for j in np.unique(group) if j != group[i])\n    sil[i] = (b - a) / max(a, b)"
    bad = "D = np.abs(x[:, None] - x[None])\nsil = np.zeros(len(x))\nfor i in range(len(x)):\n    own = group == group[i]\n    a = D[i, own].mean()                 # counts the row itself\n    b = D[i, ~own].mean()                # mixes all other groups\n    sil[i] = (b - a) / max(a, b)"
    return task("k_fixsil", "Repair the silhouette", "The program should give each row its silhouette. Repair three things: `a` must leave out the row itself, `b` belongs to the **nearest** other group, and a row that is alone in its group gets 0.", setup, bad, chk(setup, s, [("[round(float(v), 4) for v in sil]", "sil is wrong.")]), "Divide the sum by own.sum() - 1, and take the minimum over the other groups", s)

@code_t("real")
def k_evidence(rng):
    c = [[round(rng.uniform(.25, .45), 3) for _ in range(rng.choice([9, 19]))] for _ in range(3)]; d = [round(max(c[0]) + .12, 3), round(sorted(c[1])[len(c[1]) // 2], 3), max(c[2])]; s = "def beaten(data, clouds):\n    as_good = sum(c >= data for c in clouds)\n    share = round((as_good + 1) / (len(clouds) + 1), 3)\n    return as_good, share"
    return task("k_evidence", "Data against clouds", "`data` is the silhouette of the real data, and `clouds` is a list with the silhouettes of data without groups. Write `beaten(data, clouds)`. It returns a tuple: how many clouds are **at least as good** as the data, and (this number + 1) / (number of clouds + 1), rounded to 3. The second value estimates how often data without groups does so well.", "", "def beaten(data, clouds):\n    pass", [[f"[float(v) for v in beaten({a}, {b})]", ev(s, f"[float(v) for v in beaten({a}, {b})]"), "beaten is wrong; an equal cloud counts too."] for a, b in zip(d, c)], "sum(c >= data for c in clouds)", s)
@code_t("real")
def k_tiny(rng):
    n = rng.randint(16, 24); k = 4; G = [0] * (n // 2) + [1] * (n - n // 2 - 3) + [2] * rng.choice([1, 2]); G += [3] * (n - len(G)); rng.shuffle(G); L = rng.choice([.1, .15]); setup = NP + f"group = np.array({G})"; s = f"sizes = [int((group == j).sum()) for j in range({k})]\ntiny = [j for j in range({k}) if sizes[j] / len(group) < {L}]\nrows = [int(i) for i in np.flatnonzero(np.isin(group, tiny))]"
    return task("k_tiny", "Find the tiny groups", f"Set `sizes` to the list of the sizes of groups 0 to 3. Set `tiny` to the list of groups that hold **less than** {L:.0%} of all rows. Set `rows` to the sorted list of the row numbers in these groups, so that a person can look at them.", setup, "sizes = \ntiny = \nrows = ", chk(setup, s, [(f"[int(v) for v in {v}]", f"{v} is wrong.") for v in ("sizes", "tiny", "rows")]), "np.isin(group, tiny) marks the rows", s)
@code_t("real")
def k_decides(rng):
    U = rng.sample(["north", "south", "west", "east", "centre"], 3); n = rng.randint(14, 20); R = [U[v] for v in labels(rng, n, 3)]; m = {u: j for j, u in enumerate(U)}; p = rng.choice([.95, .45]); G = [m[r] if rng.random() < p else rng.randrange(3) for r in R]
    setup = f"import pandas as pd\ndf = pd.DataFrame({{'region': {R},\n                   'group': {G}}})"; s = "table = pd.crosstab(df['region'], df['group'])\nlargest = (table.max(axis=1) / table.sum(axis=1)).round(3).to_dict()\ncopied = min(largest.values()) >= 0.9"
    return task("k_decides", "Did one column decide?", "For each region, find the share of its rows that lie in its most frequent group. Set `largest` to a dictionary from region to this share, rounded to 3. Set `copied` to True if every one of these shares is at least 0.9, otherwise to False.", setup, "largest = \ncopied = ", chk(setup, s, [("{str(k): float(v) for k, v in largest.items()}", "largest is wrong."), ("bool(copied)", "copied is wrong.")]), "pd.crosstab(df['region'], df['group']) counts the pairs", s)
@code_t("real")
def k_fixprep(rng):
    n = rng.randint(6, 8); a = [round(2.718281828 ** rng.uniform(2, 8)) for _ in range(n)]; b = [rng.randint(1, 9) for _ in range(n)]; c = rng.randint(2, 9); X = [[u, v, c] for u, v in zip(a, b)]; b[0] != b[1] or X[0].__setitem__(1, b[1] + 1); setup = NP + f"X = np.array({X}, float)      # euros (long tail), visits, a constant column"
    s = "Z = X.copy()\nZ[:, 0] = np.log(Z[:, 0])\nsd = Z.std(axis=0)\nsd[sd == 0] = 1\nZ = (Z - Z.mean(axis=0)) / sd"; bad = "Z = (X - X.mean()) / X.std()      # one mean for the whole table"
    return task("k_fixprep", "Repair the preparation", "Before k-means, this table needs three steps: the natural logarithm of column 0, then for **each column** subtract its mean and divide by its standard deviation (`ddof=0`), where a standard deviation of 0 is replaced by 1. Repair the program so that `Z` is right. Do not change `X`.", setup, bad, chk(setup, s, [("[[round(float(v), 4) + 0.0 for v in r] for r in Z]", "Z is wrong."), ("round(float(X[0, 0]), 4)", "X must not change.")]), "Use axis=0 for the mean and the standard deviation", s)

@code_t("work")
def k_running(rng):
    c, n = rng.randint(5, 30), rng.randint(2, 9); r = [rng.randint(0, 50) for _ in range(rng.randint(3, 6))]; s = "def learn(centre, n, rows):\n    for x in rows:\n        n += 1\n        centre += (x - centre) / n\n    return round(centre, 4), n"; setup = f"rows = {r}"
    return task("k_running", "A centre that learns", "Write `learn(centre, n, rows)` for one feature. The centre has received `n` rows so far. For each new row x, raise n by 1 and move the centre by (x − centre) / n. Return the tuple (centre, n) at the end, with the centre rounded to 4.", setup, "def learn(centre, n, rows):\n    pass", chk(setup, s, [(f"[float(v) for v in learn({c}, {n}, rows)]", "learn is wrong."), ("[float(v) for v in learn(0, 0, [4, 8, 12])]", "Starting with n = 0, the centre must become the mean of the rows."), ("[float(v) for v in learn(7, 3, [])]", "Without new rows nothing changes.")]), "Raise n first, then move the centre", s)
@code_t("work")
def k_palette(rng):
    while True:
        P = [[rng.randrange(0, 256, 5) for _ in range(3)] for _ in range(rng.randint(5, 7))]; C = [[rng.randrange(0, 256, 5) for _ in range(3)] for _ in range(3)]
        if all(len({dist2(p, c) for c in C}) == 3 for p in P): break
    setup = NP + f"pixels = np.array({P})\ncolours = np.array({C})"; s = "d2 = ((pixels[:, None] - colours[None]) ** 2).sum(axis=2)\ncode = d2.argmin(axis=1)\npicture = colours[code]\nerror = round(float(d2.min(axis=1).mean()), 2)"
    return task("k_palette", "A picture with three colours", "Set `code` to the number of the nearest colour for each pixel, and `picture` to the pixels after each one is replaced by that colour. Set `error` to the mean squared distance between old and new pixels, rounded to 2.", setup, "code = \npicture = \nerror = ", chk(setup, s, [("[int(v) for v in code]", "code is wrong."), ("[[int(v) for v in r] for r in picture]", "picture is wrong."), ("float(error)", "error is wrong.")]), "colours[code] looks up all colours at once", s)
@code_t("work")
def k_watch(rng):
    n = rng.randint(8, 12); C = [[0, 0], [10, 0], [0, 10]]; X = [[rng.randint(-3, 14), rng.randint(-3, 14)] for _ in range(n)]
    X = [x if len({dist2(x, c) for c in C}) == 3 else [2, 1] for x in X]; L = rng.choice([3.3, 4.4, 5.2]); setup = NP + f"centres = np.array({C})        # from January\nnew = np.array({X})\nlimit = {L}"
    s = "d = np.sqrt(((new[:, None] - centres[None]) ** 2).sum(axis=2))\ngroup = d.argmin(axis=1)\nshares = [round(float((group == j).mean()), 3) for j in range(3)]\nfar = [int(i) for i in np.flatnonzero(d.min(axis=1) > limit)]"
    return task("k_watch", "Watch the groups", "The centres stay fixed. Set `shares` to the list of the shares of groups 0, 1 and 2 among the new rows, rounded to 3. Set `far` to the list of row numbers whose straight-line distance to the **nearest** centre is above `limit`.", setup, "shares = \nfar = ", chk(setup, s, [("[float(v) for v in shares]", "shares is wrong."), ("[int(v) for v in far]", "far is wrong.")]), "d.min(axis=1) is the distance to the nearest centre", s)
@code_t("work")
def k_fixmonth(rng):
    s = "mean, sd = january.mean(axis=0), january.std(axis=0)\nZ = (june - mean) / sd\ngroup = ((Z[:, None] - centres[None]) ** 2).sum(axis=2).argmin(axis=1)"; bad = "mean, sd = june.mean(axis=0), june.std(axis=0)\nZ = (june - mean) / sd\ngroup = ((Z[:, None] - centres[None]) ** 2).sum(axis=2).argmin(axis=1)"
    while True:
        J = [[rng.randint(5, 25), rng.randint(1, 9)] for _ in range(6)]; N = [[a + rng.randint(4, 12), b] for a, b in rng.sample(J, 5)]; C = [[-1, -.5], [1, -.5], [0, 1.2]]; setup = NP + f"january = np.array({J})\njune = np.array({N})\ncentres = np.array({C})      # in January's scaled units"
        try:
            if ev(setup + "\n" + s, "[int(v) for v in group]") != ev(setup + "\n" + bad, "[int(v) for v in group]"): break
        except Exception: pass
    return task("k_fixmonth", "Repair the monthly report", "The centres were found in January, in January's scaled units. The program assigns the June rows, but it hides the change, because it scales June with its own mean. Repair it, so that `Z` and `group` are right.", setup, bad, chk(setup, s, [("[[round(float(v), 4) for v in r] for r in Z]", "Z is wrong: which month belongs to the centres?"), ("[int(v) for v in group]", "group is wrong.")]), "The scaler belongs to the centres", s)

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
