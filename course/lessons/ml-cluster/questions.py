# Machine Learning lesson 17 (clusters of any shape): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

NP = "import numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
def g(v): return f"{v:.4g}"
def f3(v): return f"{v:.3f}"
def f2(v): return f"{v:.2f}"
def I(v): return f"{v:,.0f}"
def near(rng, right, cands, fmt=g):
    """three wrong numbers, in random order, that differ from the right one and from each other after formatting"""
    cands = list(cands); rng.shuffle(cands); out = []; k = 1
    for c in cands:
        if fmt(c) != fmt(right) and fmt(c) not in out: out.append(fmt(c))
    while len(out) < 3:
        c = fmt(right * (1 + .3 * k) + k); k += 1
        if c != fmt(right) and c not in out: out.append(c)
    return out[:3]
def rest(rng, right, options): return [v for v in rng.sample(options, len(options)) if v != right][:3]
def db(x, eps, m):
    """DBSCAN on a line: types and labels"""
    n = len(x); near_ = [[j for j in range(n) if abs(x[i] - x[j]) <= eps] for i in range(n)]; core = [len(v) >= m for v in near_]; lab = [-1] * n; k = 0
    for s in range(n):
        if not core[s] or lab[s] != -1: continue
        lab[s] = k; todo = [s]
        while todo:
            p = todo.pop()
            if core[p]:
                for j in near_[p]:
                    if lab[j] == -1: lab[j] = k; todo.append(j)
        k += 1
    return ["core" if c else "border" if l >= 0 else "noise" for c, l in zip(core, lab)], lab
def line(rng, n=8):
    x = [rng.randint(0, 40)]
    for _ in range(n - 1): x.append(x[-1] + rng.choice([10, 20, 30, 40, 50, 70, 90, 120]))
    return x
THINGS = ["parcel lockers", "bikes", "accidents", "water leaks", "taxi stops", "broken lamps", "bird nests", "phone masts"]
WHO = ["customers", "patients", "farms", "shops", "machines", "homes", "players", "schools"]

# ---------------- multiple choice ----------------
@mcq_t("tree")
def m_link(rng):
    a = sorted(rng.sample(range(0, 12), 2)); b = sorted(rng.sample(range(14, 34), rng.choice([2, 3]))); D = [y - x for x in a for y in b]; V = {"single": min(D), "complete": max(D), "average": sum(D) / len(D)}; k = rng.choice(list(V))
    return finish(rng, "m_link", f"Group A holds the values {', '.join(map(str, a))} and group B holds {', '.join(map(str, b))}. What is their distance with **{k}** linkage?", "", g(V[k]), near(rng, V[k], [v for n, v in V.items() if n != k] + [b[-1] - b[0], a[1] - a[0], sorted(D)[1], b[-1]]), {"single": f"The nearest pair: {b[0]} − {a[1]}.", "complete": f"The farthest pair: {b[-1]} − {a[0]}.", "average": f"The mean of all {len(D)} distances."}[k])
@mcq_t("tree")
def m_first(rng):
    while True:
        x = sorted(rng.sample(range(1, 60), 5)); d = [b - a for a, b in zip(x, x[1:])]
        if d.count(min(d)) == 1: break
    i = d.index(min(d)); P = [f"{a} and {b}" for a, b in zip(x, x[1:])]; w = rng.choice(["Shops lie at these kilometres of a road", "Patients have these waiting times in days", "Farms have these sizes in hectares"])
    return finish(rng, "m_first", f"{w}: {', '.join(map(str, x))}. Which two does agglomerative clustering join first?", "", P[i], [v for j, v in enumerate(P) if j != i], f"The smallest distance is {min(d)}.")
@mcq_t("tree")
def m_ward(rng):
    a, b, d = rng.choice([2, 3, 4, 6, 10]), rng.choice([2, 5, 6, 8, 12]), rng.randint(2, 6); r = a * b / (a + b) * d * d
    return finish(rng, "m_ward", f"Two groups have {a} and {b} points, and their means are {d} apart. By how much does the within-cluster sum of squares grow if Ward linkage joins them?", "", g(r), near(rng, r, [d * d, a * b / (a + b) * d, a * b * d * d, (a + b) * d * d, (a + b) / 2 * d]), f"{a} × {b} / ({a} + {b}) × {d}².")
@mcq_t("tree")
def m_cut(rng):
    h = sorted(rng.sample(range(2, 60), 6)); k = rng.randint(1, 5); c = h[k] - .5; r = 1 + sum(v > c for v in h)
    return finish(rng, "m_cut", f"Seven {rng.choice(WHO)} are joined at the heights {', '.join(map(str, h))}. You cut the dendrogram at {c}. How many groups do you get?", "", str(r), near(rng, r, [r - 1 if r > 1 else 7, r + 1, sum(v < c for v in h), 7], lambda v: f"{v:.0f}"), f"{sum(v < c for v in h)} joins lie below the cut: 7 − {sum(v < c for v in h)} = {r} groups.")
@mcq_t("tree")
def m_jump(rng):
    w = rng.choice(WHO); mid = rng.randint(6, 14); hi = mid + rng.randint(5, 9); good = rng.random() < .5; v = hi + rng.randint(9, 20) if good else mid + rng.randint(-2, 2); k = rng.randint(2, 5)
    O = ["The groups are clearer than in random points", "This jump is no evidence for groups"]
    return finish(rng, "m_jump", f"You build a Ward tree of {rng.choice([80, 120, 200])} {w}. What can you say?", f"largest jump of the tree:          {v}   (cut into {k} groups)\n200 trees of random points:\n   middle value                    {mid}\n   highest value                   {hi}", O[0] if good else O[1], [O[1] if good else O[0], f"{k} natural kinds of {w} are proven", "The tree must have a mistake, as random points give jumps too"], "Compare the jump with the jumps that chance alone gives. Even a clear result is not a proof.")
@mcq_t("tree")
def m_which(rng):
    k = rng.randrange(4); w = rng.choice(WHO); r = ["single", "complete", "average", "ward"]
    s = [rng.choice(["Pollution follows a long, bent river, and there is empty space beside it", "Trees stand in long bent rows with wide gaps between the rows", "Reports lie along winding roads, and nothing lies between the roads"]), f"No two {w} in one group may differ by more than a fixed limit", f"You have a ready table of distances between {w}, and the distance of two groups should be the mean over all pairs", f"You want round groups of {w} and the smallest growth of the within-cluster sum of squares at each join"][k]
    return finish(rng, "m_which", f"{s}. Which linkage fits best?", "", r[k], [v for v in r if v != r[k]], ["Single linkage follows a shape when no points lie between the groups.", "Complete linkage uses the farthest pair, so the height limits the largest distance in a group.", "This is the definition of average linkage, and it accepts any distance.", "This growth is the cost that Ward uses."][k])
@mcq_t("tree")
def m_treeflaw(rng):
    k = rng.randrange(3); a, b = rng.choice([("income", "children"), ("rainfall_mm", "ph"), ("salary", "years"), ("area_m2", "rooms")]); n = rng.randint(3, 6); O = ["One column decides nearly every distance", "Ward does not fit this kind of distance", "The program has no serious mistake"]
    code = [f"X = df[['{a}', '{b}']].to_numpy()          # raw units\ntree = linkage(X, 'average')\ngroups = fcluster(tree, {n}, 'maxclust')", f"d = pdist(load_curves, 'correlation')\ntree = linkage(d, 'ward')\ngroups = fcluster(tree, {n}, 'maxclust')", f"X = StandardScaler().fit_transform(df[['{a}', '{b}']])\ntree = linkage(X, 'average')\ngroups = fcluster(tree, {n}, 'maxclust')"][k]
    return finish(rng, "m_treeflaw", "What is true about this program?", code, O[k], [v for i, v in enumerate(O) if i != k] + ["fcluster cannot cut such a tree"], ["Raw columns with large numbers outweigh the others. Scale them first.", "Ward needs ordinary (Euclidean) distances. Use average or complete linkage here.", "The columns are scaled, and average linkage may be cut into any number of groups."][k])

@mcq_t("density")
def m_type(rng):
    t = rng.choice(["core", "border", "noise"])
    while True:
        x = line(rng, 7); eps, m = rng.choice([30, 40, 50]), rng.choice([3, 4]); T, _ = db(x, eps, m)
        if t in T: break
    i = rng.choice([j for j in range(7) if T[j] == t]); O = {"core": "a core point", "border": "a border point", "noise": "a noise point"}
    return finish(rng, "m_type", f"Seven {rng.choice(THINGS)} lie along a street at the metres {', '.join(map(str, x))}. With eps = {eps} and min_samples = {m}, what is the one at {x[i]}?", "", O[t], [v for k, v in O.items() if k != t] + ["the centre of a group"], f"{sum(abs(v - x[i]) <= eps for v in x)} points lie within {eps} metres, itself included. " + {"core": "That is enough.", "border": "That is too few, but one of them is a core point.", "noise": "That is too few, and none of them is a core point."}[t])
@mcq_t("density")
def m_groups(rng):
    while True:
        x = line(rng, 9); eps, m = rng.choice([30, 40, 50]), rng.choice([2, 3]); T, L = db(x, eps, m)
        if max(L) >= 0: break
    noise = rng.random() < .5; r = T.count("noise") if noise else max(L) + 1
    return finish(rng, "m_groups", f"Nine points lie on a line at {', '.join(map(str, x))}. DBSCAN uses eps = {eps} and min_samples = {m}. How many {'noise points' if noise else 'groups'} are there?", "", str(r), near(rng, r, [r + 1, r - 1 if r else 3, r + 2, T.count("core")], lambda v: f"{v:.0f}"), f"Labels: {', '.join(map(str, L))}.")
@mcq_t("density")
def m_change(rng):
    e, m = rng.choice([20, 40, 60, 100]), rng.choice([4, 5, 8, 10]); k = rng.randrange(4); w = rng.choice(THINGS)
    s = [f"raise eps from {e} to {e * 2} metres", f"lower eps from {e} to {e // 2} metres", f"raise min_samples from {m} to {m * 2}", f"lower min_samples from {m} to {m // 2}"][k]; O = ["It falls or stays the same", "It rises or stays the same"]; r = O[k in (1, 2)]
    return finish(rng, "m_change", f"DBSCAN groups the positions of {w} with eps = {e} metres and min_samples = {m}. You {s} and change nothing else. What happens to the number of noise points?", "", r, [v for v in O if v != r] + ["It never changes", "It becomes zero"], "A larger eps or a smaller min_samples makes more core points, so fewer points are left outside. The other direction does the opposite.")
@mcq_t("density")
def m_eps(rng):
    e = sorted(rng.sample([20, 30, 40, 60, 80, 120, 160, 240, 300], 4)); p = rng.randrange(4); K = rng.randint(3, 6); rows = []
    for i in range(4): rows.append((rng.randint(0, 1), rng.randint(93, 99) - i, 0, 100) if i < p else (K, rng.randint(22, 32), 0, rng.randint(97, 100)) if i == p else (K - (i > p + 1), rng.randint(9, 15) - i, rng.randint(6, 12), rng.randint(20, 50) - 5 * i))
    return finish(rng, "m_eps", f"You look for dense places among {rng.choice(THINGS)}. The table shows DBSCAN on your data and on random points in the same area. Which eps would you use?", "eps   groups  outside   random groups  random outside\n" + "\n".join(f"{a:<5} {b:<7} {c:>4}%     {d:<14} {f}%" for a, (b, c, d, f) in zip(e, rows)), str(e[p]), [str(v) for i, v in enumerate(e) if i != p], "Take the radius that shows groups in your data and none in random points.")
@mcq_t("density")
def m_degree(rng):
    import math
    L = rng.choice([10, 20, 30, 40, 45, 50, 55, 60, 65, 70]); d = rng.choice([.01, .02, .05]); r = d * 111320 * math.cos(math.radians(L)); F = lambda v: f"{v:,.0f} m"
    return finish(rng, "m_degree", f"One degree of latitude is about 111,320 m. A town lies at latitude {L}°. How long is a step of {d} degrees to the **east**?", "", F(r), near(rng, r, [d * 111320, d * 111320 * math.sin(math.radians(L)) if L != 45 else 300, d * 111320 / math.cos(math.radians(L)), d * 111320 * L / 90, r / 2], F), f"{d} × 111,320 × cos({L}°).")
@mcq_t("density")
def m_diag(rng):
    k = rng.randrange(3); n = rng.choice([400, 900, 2000]); O = ["eps is too large", "eps is too small", "The settings are usable; test them on random points"]
    a = [(rng.randint(1, 2), rng.randint(0, 2), rng.randint(94, 99)), (rng.randint(1, 3), rng.randint(93, 98), rng.randint(40, 60)), (rng.randint(4, 8), rng.randint(12, 28), rng.randint(20, 32))][k]
    return finish(rng, "m_diag", f"DBSCAN ran on {n:,} positions of {rng.choice(THINGS)}. min_samples comes from the task and stays as it is. What do you conclude?", f"groups:                             {a[0]}\npoints in no group:                 {a[1]}%\nlargest group, of all grouped:      {a[2]}%", O[k], rest(rng, O[k], O + ["The number of groups must be set by hand"]), "Nearly all in one group: the radius is too large. Nearly all outside: too small. Between them, chance is the next test.")
@mcq_t("density")
def m_new(rng):
    c = {0: rng.randint(100, 200), 1: rng.randint(400, 500)}; eps = rng.choice([30, 40, 50]); k = rng.randrange(3); x = [c[0] + rng.randint(5, eps - 5), c[1] - rng.randint(5, eps - 5), c[0] + eps + rng.randint(15, 60)][k]; O = ["group 0", "group 1", "no group (−1)"]
    return finish(rng, "m_new", f"DBSCAN with eps = {eps} found two groups on a line. The core point of group 0 nearest to a new point is at {c[0]}, the one of group 1 is at {c[1]}. The new point is at {x}. Which group does the rule of the lesson give?", "", O[k], [v for i, v in enumerate(O) if i != k] + ["both groups"], f"The nearest core point is {min(abs(x - c[0]), abs(x - c[1]))} away. The limit is eps = {eps}.")

@mcq_t("varied")
def m_mutual(rng):
    a, b, d = rng.sample(range(1, 20), 3); r = max(a, b, d)
    return finish(rng, "m_mutual", f"Point a has core distance {a}, point b has core distance {b}, and they are {d} apart. What is their mutual reachability distance?", "", str(r), near(rng, r, [min(a, b, d), sorted((a, b, d))[1], a + b + d, max(a, b) + d, abs(a - b) + d], lambda v: f"{v:.0f}"), f"The largest of {a}, {b} and {d}.")
@mcq_t("varied")
def m_coredist(rng):
    x = sorted(rng.sample(range(0, 50), 6)); i = rng.randrange(6); m = rng.choice([2, 3, 4]); d = sorted(abs(v - x[i]) for v in x); r = d[m - 1]
    return finish(rng, "m_coredist", f"Six {rng.choice(THINGS)} lie at {', '.join(map(str, x))}. min_samples is {m}, and a point counts itself as the first. What is the core distance of the point at {x[i]}?", "", str(r), near(rng, r, [d[m], d[m - 2] if m > 2 else d[-1], d[-1], x[i], d[m] + 1], lambda v: f"{v:.0f}"), f"Sorted distances: {', '.join(map(str, d))}. Take number {m}.")
@mcq_t("varied")
def m_stab(rng):
    n = rng.choice([5, 8, 10, 20, 30]); b, l = rng.choice([(10, 5), (10, 2), (5, 2), (4, 2), (5, 1), (8, 4), (20, 5), (4, 1), (2, 1)]); r = n * (1 / l - 1 / b)
    return finish(rng, "m_stab", f"A group of {n} points appears at distance {b}. All its points leave it at distance {l}. What is its stability in HDBSCAN?", "", g(r), near(rng, r, [n * (b - l), 1 / l - 1 / b, n / l, n * (1 / l + 1 / b), n / b]), f"{n} × (1/{l} − 1/{b}).")
@mcq_t("varied")
def m_keep(rng):
    a, b = round(rng.uniform(.5, 5), 1), round(rng.uniform(.5, 5), 1); up = rng.random() < .5; p = round((a + b) * (rng.uniform(.55, .9) if up else rng.uniform(1.1, 1.6)), 1); O = ["The two parts, not the group", "The large group, not its parts", "Only the stronger part; the other becomes noise", "All three of them"]; r = O[0] if a + b > p else O[1]
    return finish(rng, "m_keep", f"A group of {rng.choice(WHO)} has stability {p}. Its two parts have {a} and {b}, and they do not split further. What does HDBSCAN keep with the method \"eom\"?", "", r, [v for v in O if v != r], f"The parts together have {a + b:.1f}. Compare this with {p}.")
@mcq_t("varied")
def m_fall(rng):
    m = rng.choice([10, 15, 20, 30]); k = rng.randrange(3); a = m + rng.randint(5, 60) if k < 2 else rng.randint(2, m - 2); b = m + rng.randint(1, 40) if k == 0 else rng.randint(1, m - 2); O = ["It splits into two new groups", "It lives on with fewer points", "It ends, and its points fall out"]
    return finish(rng, "m_fall", f"HDBSCAN uses min_cluster_size = {m}. As the radius shrinks, a group of {a + b} points breaks into {a} and {b}. What happens to the group?", "", O[k], [v for i, v in enumerate(O) if i != k] + ["It joins the nearest group"], "Only a break into two parts that both reach the minimum size is a real split. A part that is too small falls out.")
@mcq_t("varied")
def m_chance(rng):
    s = rng.choice([5, 6, 8]) ; good = rng.random() < .5; k = rng.randint(11, 18) if not good else rng.randint(3, 6); R = [rng.randint(10, 20) for _ in range(5)] if not good else [rng.choice([0, 0, 0, 2]) if i else 0 for i in range(5)]; s = s if not good else rng.choice([30, 40, 50]); w = rng.choice(WHO)
    O = ["The groups are no better than chance", "Chance seldom gives groups with these settings"]
    return finish(rng, "m_chance", f"HDBSCAN ran on {w} and on five tables of random points of the same size. What follows?", f"min_cluster_size:            {s}\ngroups of {w + ':':18} {k}\ngroups in random tables:     {', '.join(map(str, R))}", O[good], [O[not good], f"There are exactly {k} kinds of {w}", "HDBSCAN cannot be used here, because random points have no groups"], "If random points give as many groups, the number says nothing. If they give none or few, go on with stability and use.")
@mcq_t("varied")
def m_setting(rng):
    k = rng.randrange(4); n = rng.choice([20, 25, 40, 50]); w = rng.choice(THINGS); O = ["min_cluster_size", "min_samples", "cluster_selection_epsilon", "cluster_selection_method"]
    s = [f"A group with fewer than {n} {w} is of no use to you", f"The groups of {w} are right in size, but too many scattered points are drawn into them, so more points should count as noise", f"Groups of {w} that are less than {n} metres apart should not be separated", f"You want the smallest and most even parts of the tree of {w}, not the ones that live longest"][k]
    return finish(rng, "m_setting", f"{s}. Which setting of HDBSCAN do you change first?", "", O[k], [v for i, v in enumerate(O) if i != k], ["min_cluster_size is the smallest group that counts.", "A higher min_samples makes the method more careful: more points become noise.", "Below this distance groups are not split.", "\"leaf\" takes the smallest parts, \"eom\" the groups that live longest."][k])

@mcq_t("mixture")
def m_resp(rng):
    a, b = rng.choice([.2, .3, .4, .5, .6, .7]), 0; b = round(1 - a, 1); p, q = rng.choice([.01, .02, .04, .05]), rng.choice([.01, .03, .06, .08]); r = a * p / (a * p + b * q)
    return finish(rng, "m_resp", f"Component 1 has share {a}, and its curve has height {p} at x. Component 2 has share {b} and height {q}. What is the membership of x in component 1?", "", f3(r), near(rng, r, [p / (p + q), a, a * p, b * q / (a * p + b * q), a * p + b * q], f3), f"{a} × {p} / ({a} × {p} + {b} × {q}).")
@mcq_t("mixture")
def m_mean(rng):
    x = sorted(rng.sample(range(5, 45), 3)); r = [rng.choice([.9, .8, .7]), rng.choice([.5, .4, .3]), rng.choice([.1, .2])]; v = sum(a * b for a, b in zip(x, r)) / sum(r)
    return finish(rng, "m_mean", f"Three {rng.choice(['visits', 'repairs', 'trips', 'calls'])} last {x[0]}, {x[1]} and {x[2]} minutes. Their memberships in component 1 are {r[0]}, {r[1]} and {r[2]}. What is its new mean after the M step?", "", f2(v), near(rng, v, [sum(x) / 3, sum(a * b for a, b in zip(x, r)) / 3, sum(a * b for a, b in zip(x, r)), x[0], sum(a * (1 - b) for a, b in zip(x, r)) / (3 - sum(r))], f2), f"The weighted sum divided by the sum of the memberships, {sum(r):.1f}.")
@mcq_t("mixture")
def m_free(rng):
    k, d = rng.randint(2, 6), rng.randint(2, 5); full = rng.random() < .6; r = k - 1 + k * d + (k * d * (d + 1) // 2 if full else k)
    return finish(rng, "m_free", f"A Gaussian mixture has {k} components and {d} columns. " + ("Each component has its own full oval." if full else "Each component is a circle or ball with one variance of its own.") + " How many free values does it have?", "", str(r), near(rng, r, [r + 1, k * d, k * d + (k * d * d if full else k * d) + k - 1, k - 1 + d + d * (d + 1) // 2, k * (d + 1) - 1 if full else k * d + 1], lambda v: f"{v:.0f}"), f"{k - 1} shares + {k * d} means + {r - k + 1 - k * d} for the spreads.")
@mcq_t("mixture")
def m_bic(rng):
    t = rng.randrange(4)
    while True:
        n, ln = rng.choice([(100, 4.6), (400, 6.0), (1000, 6.9)]); ps = [2, 5, 8, 11]; L = [-rng.randint(900, 1000)]
        for _ in range(3): L.append(L[-1] + rng.choice([2, 4, 6, 12, 25, 40, 60]))
        B = [-2 * l + p * ln for l, p in zip(L, ps)]
        if sorted(B)[1] - min(B) > 4 and B.index(min(B)) == t: break
    i = B.index(min(B)); w = rng.choice(["waiting times", "repair costs", "trip lengths", "cycle times"])
    return finish(rng, "m_bic", f"Mixtures of {w} were fitted to {n} rows. Use ln({n}) = {ln}. Which k does BIC choose?", "k   log-likelihood   free values\n" + "\n".join(f"{j + 1}   {l:<16} {p}" for j, (l, p) in enumerate(zip(L, ps))), f"k = {i + 1}", [f"k = {j + 1}" for j in range(4) if j != i], f"BIC = −2 × LL + p × ln(n): {', '.join(f'{b:.0f}' for b in B)}. The smallest wins.")
@mcq_t("mixture")
def m_log(rng):
    s = -rng.randint(1500, 1900); a = [s, s + rng.randint(150, 250)]; k = rng.randrange(3); a.append(a[1] + rng.randint(40, 90))
    a += [[a[2] + 8, a[2] + 8.02, a[2] + 8.02], [a[2] - rng.randint(20, 60), a[2] - 10, a[2] + 5], [a[2] + 60, a[2] + 110, a[2] + 155]][k]; O = ["EM has settled; compare it with other starts", "The program has a mistake in a step", "EM is still improving; give it more rounds"]
    return finish(rng, "m_log", f"You wrote EM for {rng.choice(['visit times', 'fuel use', 'machine cycles', 'call lengths'])}. What do the log-likelihoods of the rounds say?", "round   log-likelihood\n" + "\n".join(f"{i + 1}       {v:.2f}" for i, v in enumerate(a)), O[k], [v for i, v in enumerate(O) if i != k] + ["The number of components is right"], "In correct EM the log-likelihood never falls. When it hardly grows any more, EM has settled in a local best solution.")
@mcq_t("mixture")
def m_cov(rng):
    k = rng.randrange(4); O = ["spherical", "diag", "tied", "full"]; w = rng.choice(["soil samples", "engine readings", "blood tests", "shops", "wind and wave measures"]); n = rng.randint(2, 5)
    s = ["Every group is a round cloud, and the clouds have different sizes", "The groups are ovals along the axes: inside a group the columns are not correlated, but they have different spreads", "All groups are tilted ovals, and all have the same size, shape and direction", "Every group is an oval with a size, shape and direction of its own"][k]
    return finish(rng, "m_cov", f"You fit a mixture with {n} components to {w}. {s}. Which `covariance_type` describes this with the fewest free values?", "", f'"{O[k]}"', [f'"{v}"' for v in O if v != O[k]], "Take the simplest type that can still describe the shapes: circles, ovals along the axes, one common oval, or free ovals.")
@mcq_t("mixture")
def m_skew(rng):
    w = rng.choice(["incomes", "repair costs", "hospital stays", "order values", "rainfall amounts", "claim sizes"]); one = rng.random() < .5; base = rng.randint(3800, 5200); raw = [base, base - 140, base - rng.randint(150, 170), base - 128]; lb = rng.randint(800, 1300); lg = [lb, lb + 17, lb + 35, lb + 52] if one else [lb + 160, lb, lb + 18, lb + 36]
    O = ["One skewed group can explain the data", "Two groups remain after the change; test them further"]
    return finish(rng, "m_skew", f"The {w} have a long right tail. BIC was calculated for k = 1 to 4, on the raw values and on their logarithm. What is the best conclusion?", f"k                1      2      3      4\nraw values    {raw[0]}   {raw[1]}   {raw[2]}   {raw[3]}\nlogarithm     {lg[0]:>4}   {lg[1]:>4}   {lg[2]:>4}   {lg[3]:>4}", O[not one], [O[one], "Three groups are proven, because the raw values have their lowest BIC there", "The larger the BIC, the better the number of groups"], "On raw values, extra curves may only copy the tail. The logarithm removes this reason, and smaller BIC is better.")

@mcq_t("choose")
def m_ari(rng):
    while True:
        n = rng.choice([6, 7, 8, 9, 10]); al = n * (n - 1) // 2; A, B = rng.randint(5, al // 2), rng.randint(5, al // 2); both = rng.randint(2, min(A, B)); e = A * B / al; r = (both - e) / ((A + B) / 2 - e)
        if .05 < r < .95: break
    return finish(rng, "m_ari", f"There are {al} pairs of cases. Grouping A puts {A} pairs together, grouping B puts {B} together, and {both} pairs are together in both. What is the adjusted Rand index?", "", f3(r), near(rng, r, [both / ((A + B) / 2), both / al, (both - e) / (al - e), both / (A + B - both), (al - A - B + 2 * both) / al], f3), f"Expected: {A} × {B} / {al} = {e:.2f}. ({both} − {e:.2f}) / ({(A + B) / 2} − {e:.2f}).")
@mcq_t("choose")
def m_pairs(rng):
    s = [rng.randint(2, 9) for _ in range(rng.choice([2, 3]))]; r = sum(v * (v - 1) // 2 for v in s); n = sum(s)
    return finish(rng, "m_pairs", f"A grouping of {n} {rng.choice(WHO)} has groups of {' and '.join([', '.join(map(str, s[:-1])), str(s[-1])])}. How many pairs does it put together?", "", str(r), near(rng, r, [n * (n - 1) // 2, sum(v * v for v in s), n * (n - 1) // 2 - r, sum(v * (v + 1) // 2 for v in s), n], lambda v: f"{v:.0f}"), "Sum of s × (s − 1) / 2 over the groups.")
@mcq_t("choose")
def m_same(rng):
    while True:
        a = [rng.randrange(3) for _ in range(6)]
        if len(set(a)) == 3: break
    p = rng.sample([0, 1, 2], 3)
    while p == [0, 1, 2]: p = rng.sample([0, 1, 2], 3)
    r = [p[v] for v in a]; key = lambda v: tuple(v.index(x) for x in v); W = []
    while len(W) < 3:
        b = list(a if not W else r); i = rng.randrange(6); b[i] = (b[i] + rng.choice([1, 2])) % 3
        if key(b) != key(a) and b not in W: W.append(b)
    return finish(rng, "m_same", f"Which grouping has an adjusted Rand index of 1 with {a}?", "", str(r), [str(w) for w in W], "The names of the groups may change, but the same cases must stay together.")
@mcq_t("choose")
def m_mem(rng):
    n = rng.choice([5, 8, 10, 12, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90, 100, 120, 150, 180]) * 1000; r = n * (n - 1) / 2 * 8 / 1e9; F = lambda v: f"about {v:.2g} GB" if v < 10 else f"about {v:.0f} GB"
    return finish(rng, "m_mem", f"A tree needs the distance of every pair of {n:,} rows, with 8 bytes for each distance. How much memory is this?", "", F(r), near(rng, r, [r / 10, r * 10, n * 8 / 1e9 * 100, r / 4, r * 4], F), f"{n:,} × {n - 1:,} / 2 pairs × 8 bytes.")
@mcq_t("choose")
def m_method(rng):
    k = rng.randrange(5); O = ["k-means", "Average linkage", "DBSCAN", "HDBSCAN", "Gaussian mixture"]; w = rng.choice(THINGS)
    s = [f"There are {rng.choice([2, 5, 8])} million rows of scaled customer data, the groups are round and of similar size, and new customers come every day", f"You have a table of distances between {rng.choice([80, 150, 300])} {rng.choice(['texts', 'gene samples', 'shop profiles'])} and want to see groups inside groups", f"You look for {w} within a fixed walk of {rng.choice([50, 80, 100])} metres. All dense places have a similar density, and many points are scattered", f"The positions of {w} form dense groups in cities and thin groups in the country, and many points are scattered", f"Two kinds of {rng.choice(['visits', 'repairs', 'trips'])} overlap, both follow a bell curve, and you need a chance for each case"][k]
    return finish(rng, "m_method", f"{s}. Which method would you try first?", "", O[k], rest(rng, O[k], O), ["k-means is fast, fits round groups and gives new cases a group.", "A tree works from a table of distances and shows groups at all levels.", "The radius has a meaning, and one density is enough.", "Different densities need more than one radius.", "A mixture gives soft membership for overlapping bell curves."][k])
@mcq_t("choose")
def m_stable(rng):
    k = rng.randrange(3); a = [rng.randint(90, 98), rng.randint(25, 45), rng.randint(88, 96)][k]; b = [rng.randint(5, 30), rng.randint(20, 42), rng.randint(86, 95)][k]; O = ["The groups come back; next, check their use", "The groups change with the sample", "The method gives stable groups even without structure"]; w = rng.choice(WHO)
    return finish(rng, "m_stable", f"You grouped {w} in many pairs of random samples and compared the shared cases. What do you conclude?", f"mean adjusted Rand index\n   {w + ':':14} 0.{a}\n   {'random data:':14} 0.{b:02d}", O[k], [v for i, v in enumerate(O) if i != k] + [f"{a}% of the {w} are in the right group"], "High on your data and low on random data is a good sign. High on both says little. Low means that the groups are not steady.")
@mcq_t("choose")
def m_cmpflaw(rng):
    k = rng.randrange(3); m = rng.choice(["DBSCAN(eps=0.4)", "HDBSCAN(min_cluster_size=20)", "AgglomerativeClustering(4)", "KMeans(4, n_init=10)"]); f = rng.choice([.7, .8, .9]); O = ["The names of the groups are compared", "The two lists describe different cases", "It is a fair comparison"]
    h = f"r = np.random.default_rng({rng.randint(0, 99)})\na = r.random(len(X)) < {f}\nb = r.random(len(X)) < {f}\nla, lb = np.full(len(X), -9), np.full(len(X), -9)\nla[a], lb[b] = {m}.fit_predict(X[a]), {m}.fit_predict(X[b])\nboth = a & b\n"
    code = h + ["print((la[both] == lb[both]).mean())", "k = min(a.sum(), b.sum())\nprint(adjusted_rand_score(la[a][:k], lb[b][:k]))", "print(adjusted_rand_score(la[both], lb[both]))"][k]
    return finish(rng, "m_cmpflaw", "The program should measure how stable a grouping is. What is true about its last lines?", code, O[k], [v for i, v in enumerate(O) if i != k] + ["The samples must not overlap"], ["Group 0 in one run can be group 2 in the other. Use the adjusted Rand index.", "Position 5 in one sample is another case than position 5 in the other. Compare the shared cases.", "It uses the shared cases and a measure that ignores the names."][k])

# ---------------- coding ----------------
def pts(rng, n, lo=0, hi=20): return [[rng.randint(lo, hi), rng.randint(lo, hi)] for _ in range(n)]
@code_t("tree")
def k_dist(rng):
    a, b = pts(rng, 3, 0, 9), pts(rng, rng.choice([2, 4]), 8, 25); setup = NP + f"A = np.array({a})\nB = np.array({b})"; s = "def distance(A, B, kind):\n    D = np.sqrt(((A[:, None] - B[None]) ** 2).sum(axis=2))\n    return {'single': D.min(), 'complete': D.max(), 'average': D.mean()}[kind]"
    return task("k_dist", "The distance between two groups", "Write `distance(A, B, kind)` for two arrays with one point per row. `kind` is `\"single\"`, `\"complete\"` or `\"average\"`. Use the ordinary (Euclidean) distance between points. Do not round.", setup, "def distance(A, B, kind):\n    pass", [[f"round(float(distance(A, B, '{k}')), 5)", ev(setup + "\n" + s, f"round(float(distance(A, B, '{k}')), 5)"), f"The {k} distance is wrong."] for k in ("single", "complete", "average")], "D = np.sqrt(((A[:, None] - B[None]) ** 2).sum(axis=2))", s)
@code_t("tree")
def k_pair(rng):
    while True:
        p = pts(rng, 7); d = sorted((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 for i, a in enumerate(p) for b in p[:i])
        if 0 < d[0] < d[1]: break
    setup = NP + f"X = np.array({p})"; s = "D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(axis=2))\nnp.fill_diagonal(D, np.inf)\ni, j = np.unravel_index(D.argmin(), D.shape)\npair = sorted([int(i), int(j)])\nheight = round(float(D.min()), 3)"
    return task("k_pair", "The first join", f"`X` holds seven {rng.choice(WHO)} with two scaled measures. Set `pair` to the sorted list of the two row numbers that agglomerative clustering joins first. Set `height` to their distance, rounded to 3.", setup, "pair = \nheight = ", [["[int(v) for v in pair]", ev(setup + "\n" + s, "pair"), "pair is wrong."], ["float(height)", ev(setup + "\n" + s, "height"), "height is wrong."]], "Set the diagonal of the distance table to infinity first", s)
@code_t("tree")
def k_cut(rng):
    sd = rng.randint(0, 9999); k = rng.choice(["average", "complete", "ward"]); setup = NP + f"from scipy.cluster.hierarchy import linkage, fcluster\nrng = np.random.default_rng({sd})\nX = np.vstack([rng.normal(c, 1, (12, 2)) for c in {[[0, 0], [rng.randint(6, 9), 0], [0, rng.randint(7, 12)], [rng.randint(10, 14), rng.randint(10, 14)]]}])"; h = rng.choice([4, 6, 9, 15])
    s = f"tree = linkage(X, '{k}')\ngroups = int((tree[:, 2] > {h}).sum()) + 1\nlabel = fcluster(tree, {h}, 'distance')\nsizes = sorted(np.bincount(label.astype(int))[1:].tolist(), reverse=True)"
    return task("k_cut", "Cut the tree at a height", f"Build the tree of `X` with **{k}** linkage from SciPy and cut it at height {h}. Set `groups` to the number of groups and `sizes` to the list of their sizes, largest first.", setup, "groups = \nsizes = ", [["int(groups)", ev(setup + "\n" + s, "groups"), "groups is wrong."], ["[int(v) for v in sizes]", ev(setup + "\n" + s, "sizes"), "sizes is wrong."]], f"fcluster(tree, {h}, 'distance') gives a group number for each row, starting at 1", s)
@code_t("tree")
def k_fixlink(rng):
    x = rng.sample(range(0, 60), 7); q = rng.sample(range(7), 7); a, b = sorted(q[:3]), sorted(q[3:6]); setup = NP + f"x = np.array({x})\nD = np.abs(x[:, None] - x[None])      # table of distances\na, b = {a}, {b}               # row numbers of two groups"
    bad = "single = D.min()\ncomplete = D[a].max()\naverage = D[np.ix_(a, a)].mean()"; s = "part = D[np.ix_(a, b)]\nsingle, complete, average = part.min(), part.max(), part.mean()"
    return task("k_fixlink", "Repair the linkages", "The program should calculate the single, complete and average distance between group `a` and group `b`. It looks at the wrong parts of the table. Repair it. Do not round.", setup, bad, [[f"round(float({v}), 6)", ev(setup + "\n" + s, f"round(float({v}), 6)"), f"{v} is wrong: use only pairs with one point in each group."] for v in ("single", "complete", "average")], "np.ix_(a, b) picks the rows of a and the columns of b", s)

@code_t("density")
def k_types(rng):
    while True:
        x = line(rng, 10); eps, m = rng.choice([30, 40, 50]), rng.choice([3, 4]); T, _ = db(x, eps, m)
        if len(set(T)) == 3: break
    p = rng.sample(range(10), 10); x = [x[i] for i in p]; setup = NP + f"x = np.array({x})      # metres along a street\neps, m = {eps}, {m}"; s = "near = np.abs(x[:, None] - x[None]) <= eps\ncore = near.sum(axis=1) >= m\ntouch = (near & core).any(axis=1)\ntypes = ['core' if c else 'border' if t else 'noise' for c, t in zip(core, touch)]"
    return task("k_types", "Core, border or noise", "Set `types` to a list with `\"core\"`, `\"border\"` or `\"noise\"` for each point of `x`, in the same order. `eps` is the radius and `m` is min_samples, where a point counts itself.", setup, "types = ", [["[str(v) for v in types]", ev(setup + "\n" + s, "types"), "types is wrong."]], "near = np.abs(x[:, None] - x[None]) <= eps", s)
@code_t("density")
def k_curve(rng):
    p = pts(rng, 9, 0, 40); k = rng.choice([3, 4, 5]); setup = NP + f"X = np.array({p})"; s = "def curve(X, k):\n    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(axis=2))\n    return np.sort(np.sort(D, axis=1)[:, k - 1])"
    return task("k_curve", "The k-distance curve", "Write `curve(X, k)`: for each row of `X` take the distance to its k-th nearest point, where the point itself is the first. Return these distances sorted from small to large. Do not round.", setup, "def curve(X, k):\n    pass", [[f"[round(float(v), 4) for v in curve(X, {j})]", ev(setup + "\n" + s, f"[round(float(v), 4) for v in curve(X, {j})]"), f"The curve for k = {j} is wrong."] for j in (k, 2)], "Sort each row of the distance table, then take column k - 1", s)
@code_t("density")
def k_fixcount(rng):
    n = rng.randint(3, 5); L = [j for j in range(n) for _ in range(rng.randint(3, 9))] + [-1] * rng.randint(10, 16); rng.shuffle(L); setup = NP + f"labels = np.array({L})      # from DBSCAN"
    bad = "groups = len(np.unique(labels))\noutside = (labels == 0).mean()\nlargest = max((labels == k).sum() for k in np.unique(labels))"; s = "real = labels[labels >= 0]\ngroups = len(np.unique(real))\noutside = (labels == -1).mean()\nlargest = max((real == k).sum() for k in np.unique(real))"
    return task("k_fixcount", "Repair the summary", "A colleague summarises the labels of DBSCAN: the number of `groups`, the share of points in no group (`outside`) and the size of the `largest` group. All three are wrong, because the meaning of −1 was forgotten. Repair them. Do not round.", setup, bad, [["int(groups)", ev(setup + "\n" + s, "groups"), "groups is wrong."], ["round(float(outside), 6)", ev(setup + "\n" + s, "round(float(outside), 6)"), "outside is wrong."], ["int(largest)", ev(setup + "\n" + s, "int(largest)"), "largest is wrong."]], "real = labels[labels >= 0]", s)
@code_t("density")
def k_assign(rng):
    c = pts(rng, 6, 0, 60); l = [0, 0, 1, 1, 2, 2]; rng.shuffle(l); new = pts(rng, 5, 0, 60) + [[300, 300], c[2]]; e = rng.choice([8, 12, 15]); setup = NP + f"core = np.array({c})      # core points\nlabel = np.array({l})      # their groups"; s = "def assign(new, core, label, eps):\n    out = []\n    for p in new:\n        d = np.sqrt(((core - np.array(p)) ** 2).sum(axis=1))\n        out.append(int(label[d.argmin()]) if d.min() <= eps else -1)\n    return out"
    return task("k_assign", "Groups for new points", "Write `assign(new, core, label, eps)`. `new` is a list of points `[x, y]`. Each one gets the label of its nearest core point if the distance is at most `eps`, otherwise −1. Return a list. For ties take the first core point.", setup, "def assign(new, core, label, eps):\n    pass", [[f"[int(v) for v in assign({new}, core, label, {j})]", ev(setup + "\n" + s, f"assign({new}, core, label, {j})"), f"assign is wrong for eps = {j}."] for j in (e, 1000)], "d.argmin() finds the nearest core point", s)

@code_t("varied")
def k_mutual(rng):
    x = rng.sample(range(0, 60), 6); m = rng.choice([2, 3]); setup = NP + f"x = np.array({x})\nm = {m}      # min_samples"; s = "D = np.abs(x[:, None] - x[None])\ncore = np.sort(D, axis=1)[:, m - 1]\nM = np.maximum(D, np.maximum(core[:, None], core[None]))\nnp.fill_diagonal(M, 0)"
    return task("k_mutual", "Mutual reachability", "Set `core` to the array of core distances of the points in `x`: the distance to the m-th nearest point, where the point itself is the first. Set `M` to the table of mutual reachability distances max(core(a), core(b), d(a, b)), with 0 on the diagonal.", setup, "core = \nM = ", [["[int(v) for v in core]", ev(setup + "\n" + s, "[int(v) for v in core]"), "core is wrong."], ["[[int(v) for v in row] for row in M]", ev(setup + "\n" + s, "[[int(v) for v in row] for row in M]"), "M is wrong."]], "np.maximum(core[:, None], core[None]) gives the larger core distance of each pair", s)
@code_t("varied")
def k_stab(rng):
    b = rng.choice([10, 8, 5]); l = [round(b * rng.uniform(.2, .95), 1) for _ in range(rng.randint(5, 8))]; s = "def stability(birth, leave):\n    return round(sum(1 / d - 1 / birth for d in leave), 3)"
    return task("k_stab", "How long does a group live?", "Write `stability(birth, leave)` for HDBSCAN. `birth` is the distance at which the group appears. `leave` is a list with the distance at which each point leaves it. Lambda is 1 ÷ distance. Round the result to 3.", "", "def stability(birth, leave):\n    pass", [[f"float(stability({b}, {l}))", ev(s, f"stability({b}, {l})"), "stability is wrong."], ["float(stability(4, [4, 4]))", 0.0, "Points that leave at once add nothing."]], "Add 1 / d - 1 / birth over the points", s)
@code_t("varied")
def k_keep(rng):
    c = [[round(rng.uniform(1, 9), 1), [round(rng.uniform(.5, 5), 1) for _ in range(2)]] for _ in range(5)]; c = [q for q in c if abs(sum(q[1]) - q[0]) > 1e-6] + [[4.0, [1.5, 2.5]], [2.0, []]]; s = "def keep(own, parts):\n    if parts and sum(parts) > own:\n        return ['parts', round(sum(parts), 2)]\n    return ['group', round(own, 2)]"
    return task("k_keep", "One group or its parts", "Write `keep(own, parts)`. `own` is the stability of a group and `parts` is the list of the stabilities of its parts. If the parts together have **more** than the group, return `[\"parts\", sum of the parts]`. Otherwise return `[\"group\", own]`. The list can be empty. Round the number to 2.", "", "def keep(own, parts):\n    pass", [[f"[[str(k), float(v)] for k, v in (keep(o, p) for o, p in {c})]", ev(s, f"[[k, float(v)] for k, v in (keep(o, p) for o, p in {c})]"), "keep is wrong."]], "With equal values the large group stays", s)
@code_t("varied")
def k_small(rng):
    n = rng.randint(4, 6); z = [rng.randint(1, 8) for _ in range(n)]; m = sorted(z)[n // 2]; z[rng.randrange(n)] = m + 2; z[0] = max(1, m - 1) if m > 1 else 1; m = max(m, 2); L = [j for j in range(n) for _ in range(z[j])] + [-1] * rng.randint(1, 4); rng.shuffle(L); setup = NP + f"labels = np.array({L})"
    bad = f"clean = labels.copy()\nfor k in np.unique(labels):\n    if (labels == k).sum() <= {m}:\n        clean[labels == k] = 0"; s = f"keep = [k for k in np.unique(labels) if k >= 0 and (labels == k).sum() >= {m}]\nclean = np.full(len(labels), -1)\nfor new, k in enumerate(keep):\n    clean[labels == k] = new"
    return task("k_small", "Repair: drop groups that are too small", f"Groups with fewer than {m} points should become noise (−1). The other groups should get the new numbers 0, 1, 2, ... in the order of their old numbers. Noise stays −1. The program below puts small groups into group 0, uses the wrong limit and does not number again. Repair it so that `clean` is right.", setup, bad, [["[int(v) for v in clean]", ev(setup + "\n" + s, "[int(v) for v in clean]"), "clean is wrong."]], "First make the list of old numbers that stay, then use enumerate", s)

MIX = "def curve(x, m, s): return np.exp(-(x - m) ** 2 / (2 * s ** 2)) / (s * np.sqrt(2 * np.pi))"
@code_t("mixture")
def k_estep(rng):
    x = sorted(rng.sample(range(5, 45), 6)); w = rng.choice([.3, .4, .6, .7]); setup = NP + f"x = np.array({x})\nshare = np.array([{w}, {round(1 - w, 1)}])\nmean = np.array([{rng.randint(8, 16)}, {rng.randint(26, 38)}])\nsd = np.array([{rng.randint(4, 6)}, {rng.randint(6, 9)}])"; s = "p = share * np.exp(-(x[:, None] - mean) ** 2 / (2 * sd ** 2)) / (sd * np.sqrt(2 * np.pi))\nr = p / p.sum(axis=1, keepdims=True)\nLL = round(float(np.log(p.sum(axis=1)).sum()), 3)"
    return task("k_estep", "The E step", "Set `r` to the table of memberships: one row for each value of `x`, one column for each of the two components. The height of a bell curve is exp(−(x − m)² / (2s²)) / (s × √(2π)). Set `LL` to the log-likelihood, rounded to 3. Do not round `r`.", setup, "r = \nLL = ", [["[[round(float(v), 4) for v in row] for row in r]", ev(setup + "\n" + s, "[[round(float(v), 4) for v in row] for row in r]"), "r is wrong."], ["float(LL)", ev(setup + "\n" + s, "LL"), "LL is wrong."]], "x[:, None] - mean gives one column for each component", s)
@code_t("mixture")
def k_mstep(rng):
    n = 6; x = sorted(rng.sample(range(5, 45), n)); a = sorted([round(rng.uniform(.02, .98), 2) for _ in range(n)], reverse=True); setup = NP + f"x = np.array({x})\nr = np.array({[[v, round(1 - v, 2)] for v in a]})      # memberships"; s = "n = r.sum(axis=0)\nshare = n / len(x)\nmean = (r * x[:, None]).sum(axis=0) / n\nsd = np.sqrt((r * (x[:, None] - mean) ** 2).sum(axis=0) / n)"
    return task("k_mstep", "The M step", "From the values `x` and the memberships `r`, set `share`, `mean` and `sd` to arrays with the new share, mean and standard deviation of the two components. Do not round.", setup, "share = \nmean = \nsd = ", [[f"[round(float(v), 4) for v in {k}]", ev(setup + "\n" + s, f"[round(float(v), 4) for v in {k}]"), f"{k} is wrong."] for k in ("share", "mean", "sd")], "n = r.sum(axis=0) is the weighted number of points in each component", s)
@code_t("mixture")
def k_bic(rng):
    n, d = rng.choice([200, 500, 1200]), rng.randint(1, 3); L = [-rng.randint(1800, 2200)]
    for _ in range(4): L.append(L[-1] + rng.choice([5, 15, 40, 90, 150]))
    s = "def best_k(LL, n, d):\n    bic = {}\n    for k, l in enumerate(LL, start=1):\n        p = (k - 1) + k * d + k * d * (d + 1) / 2\n        bic[k] = -2 * l + p * np.log(n)\n    k = min(bic, key=bic.get)\n    return [k, round(float(bic[k]), 1)]"
    return task("k_bic", "Choose k with BIC", "Write `best_k(LL, n, d)`. `LL` is the list of log-likelihoods of full Gaussian mixtures with k = 1, 2, 3, ... components, `n` is the number of rows and `d` the number of columns. Return `[k, BIC]` for the smallest BIC, with BIC rounded to 1. Remember: p = (k − 1) + k × d + k × d × (d + 1) / 2.", NP.strip(), "def best_k(LL, n, d):\n    pass", [[f"[float(v) for v in best_k({L}, {a}, {b})]", ev(NP + s, f"[float(v) for v in best_k({L}, {a}, {b})]"), "best_k is wrong."] for a, b in ((n, d), (n * 10, 1))], "BIC = -2 * LL + p * np.log(n)", s)
@code_t("mixture")
def k_fixem(rng):
    x = sorted(rng.sample(range(5, 45), 6)); p = [[round(rng.uniform(.001, .05), 3) for _ in range(2)] for _ in x]; t = rng.choice([.7, .75, .8]); setup = NP + f"x = np.array({x})\np = np.array({p})      # share × height, one column for each component"
    bad = f"r = p / p.sum(axis=0)\nmean = (r * x[:, None]).mean(axis=0)\ndoubt = np.flatnonzero(r.min(axis=1) < {t})"; s = f"r = p / p.sum(axis=1, keepdims=True)\nmean = (r * x[:, None]).sum(axis=0) / r.sum(axis=0)\ndoubt = np.flatnonzero(r.max(axis=1) < {t})"
    return task("k_fixem", "Repair the EM round", f"The program has three mistakes. In `r` the memberships of each **point** must add up to 1. `mean` must be the weighted mean for each component. `doubt` must hold the row numbers whose **largest** membership is below {t}. Repair all three.", setup, bad, [["[[round(float(v), 4) for v in row] for row in r]", ev(setup + "\n" + s, "[[round(float(v), 4) for v in row] for row in r]"), "r is wrong."], ["[round(float(v), 4) for v in mean]", ev(setup + "\n" + s, "[round(float(v), 4) for v in mean]"), "mean is wrong."], ["[int(v) for v in doubt]", ev(setup + "\n" + s, "[int(v) for v in doubt]"), "doubt is wrong."]], "p.sum(axis=1, keepdims=True) adds up each row", s)

def two(rng, n, k=3):
    a = [rng.randrange(k) for _ in range(n)]; b = [(v + 1) % k if rng.random() < .7 else rng.randrange(k) for v in a]; return a, b
@code_t("choose")
def k_ari(rng):
    a, b = two(rng, 14); s = "import numpy as np\ndef ari(a, b):\n    a, b = np.array(a), np.array(b)\n    n = len(a)\n    first = np.triu(np.ones((n, n), bool), 1)\n    A, B = (a[:, None] == a)[first], (b[:, None] == b)[first]\n    expected = A.sum() * B.sum() / len(A)\n    return round(float(((A & B).sum() - expected) / ((A.sum() + B.sum()) / 2 - expected)), 4)"
    return task("k_ari", "The adjusted Rand index by hand", "Write `ari(a, b)` for two lists of labels, without scikit-learn: (both − expected) / ((A + B) / 2 − expected). A and B are the numbers of pairs that the lists put together, `both` counts the pairs together in both, and expected = A × B / number of all pairs. Round to 4.", NP.strip(), "def ari(a, b):\n    pass", [[f"float(ari({a}, {b}))", ev(s, f"ari({a}, {b})"), "ari is wrong."], [f"float(ari({a}, {[2 - v for v in a]}))", 1.0, "Other names for the same groups must give 1."]], "Go through all pairs i < j and compare a[i] == a[j] and b[i] == b[j]", s)
@code_t("choose")
def k_match(rng):
    a, b = two(rng, 24); setup = f"import pandas as pd\na = pd.Series({a}, name='first')\nb = pd.Series({b}, name='second')"; s = "t = pd.crosstab(a, b)\nshares = (t.max(axis=1) / t.sum(axis=1)).round(3).to_dict()"
    return task("k_match", "Where does each group go?", f"`a` and `b` are two groupings of the same {rng.choice(WHO)}. For each group of `a`, find the share of its cases that lie in its most common group of `b`. Set `shares` to a dictionary from the group of `a` to this share, rounded to 3.", setup, "shares = ", [["{str(k): float(v) for k, v in dict(shares).items()}", ev(setup + "\n" + s, "{str(k): float(v) for k, v in shares.items()}"), "shares is wrong."]], "pd.crosstab(a, b) counts each combination", s)
@code_t("choose")
def k_memory(rng):
    G = [rng.choice([1, 2, 4]), rng.choice([8, 16, 32])]; N = [rng.choice([1000, 5000, 7000]), rng.choice([20000, 45000, 90000])]; s = "def gigabytes(n):\n    return round(n * (n - 1) / 2 * 8 / 1e9, 3)\n\ndef most_rows(gb):\n    n = int((gb * 1e9 / 4) ** 0.5) + 2\n    while n * (n - 1) / 2 * 8 > gb * 1e9:\n        n -= 1\n    return n"
    return task("k_memory", "Does the tree fit into memory?", "A tree needs n × (n − 1) / 2 distances of 8 bytes. Write `gigabytes(n)`: the memory in GB (1 GB = 1e9 bytes), rounded to 3. Write `most_rows(gb)`: the largest whole number of rows whose distances need **at most** `gb` GB, before any rounding.", "", "def gigabytes(n):\n    pass\n\ndef most_rows(gb):\n    pass", [[f"[float(gigabytes(n)) for n in {N}]", ev(s, f"[gigabytes(n) for n in {N}]"), "gigabytes is wrong."], [f"[int(most_rows(v)) for v in {G}]", ev(s, f"[most_rows(v) for v in {G}]"), "most_rows is wrong."]], "Start from the square root of gb * 1e9 / 4 and go down", s)
@code_t("choose")
def k_fixstab(rng):
    n = 16; a, b = two(rng, n); la = [v if rng.random() < .75 else -9 for v in a]; lb = [v if rng.random() < .75 else -9 for v in b]; la[:8] = a[:8]; lb[:8] = b[:8]; la[8] = -9; lb[9] = -9; setup = NP + f"from sklearn.metrics import adjusted_rand_score\nla = np.array({la})      # groups in sample 1, -9: not in this sample\nlb = np.array({lb})      # groups in sample 2"
    bad = "shared = len(la)\nagree = (la == lb).mean()"; s = "both = (la != -9) & (lb != -9)\nshared = int(both.sum())\nagree = adjusted_rand_score(la[both], lb[both])"
    return task("k_fixstab", "Repair the stability test", "The program should compare two samples only on the cases that are in **both** of them. It also compares the names of the groups. Repair it: `shared` is the number of shared cases, and `agree` is the adjusted Rand index on them. Do not round.", setup, bad, [["int(shared)", ev(setup + "\n" + s, "shared"), "shared is wrong."], ["round(float(agree), 6)", ev(setup + "\n" + s, "round(float(agree), 6)"), "agree is wrong."]], "both = (la != -9) & (lb != -9)", s)

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
