# Machine Learning lesson 18 (maps of high-dimensional data): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m

NP = "import numpy as np\n"
def after(setup, sol, expr): return eval(run(setup + "\n" + sol, expr))
def f2(v): return f"{v:.2f}"
def pc(v): return f"{v * 100:.0f}%"
def num(rng, right, cands, fmt=f2):
    """three wrong numbers, different after formatting, with a random number of them below the right one"""
    ok = []
    for c in cands:
        if fmt(c) != fmt(right) and fmt(c) not in [fmt(v) for v in ok]: ok.append(c)
    rng.shuffle(ok); lo, hi = [c for c in ok if c < right], [c for c in ok if c > right]
    k = rng.randint(max(0, 3 - len(hi)), min(3, len(lo))) if len(ok) >= 3 else len(lo); out = lo[:k] + hi[:3 - k]; s = 1
    while len(out) < 3:
        c = right + (abs(right) * .23 + .03) * s * (1 if s % 2 else -1); s += 1
        if c > 0 and fmt(c) not in [fmt(right)] + [fmt(v) for v in out]: out.append(c)
    return [fmt(c) for c in out]
ROW = [("customers", "a shop"), ("patients", "a clinic"), ("pumps", "a factory"), ("fields", "a farm"), ("schools", "a city"), ("players", "a football club"), ("flats", "a housing company"), ("bus routes", "a transport company")]
NEAR = "def nearest(A, k):\n    A = np.asarray(A, float)\n    if A.ndim == 1: A = A[:, None]\n    d = ((A[:, None] - A[None]) ** 2).sum(axis=2)\n    np.fill_diagonal(d, np.inf)\n    return d.argsort(axis=1, kind='stable')[:, :k]\n"
def cloud(rng, n, p=3, lo=0, hi=30):
    """a small table and a map of it as Python text"""
    X = [[rng.randint(lo, hi) for _ in range(p)] for _ in range(n)]; M = [[round(r[0] + rng.uniform(-9, 9), 1), round(r[1] + rng.uniform(-9, 9), 1)] for r in X]
    return X, M

# ---------------- multiple choice ----------------
@mcq_t("need")
def m_chance(rng):
    w, o = rng.choice(ROW); k = rng.choice([5, 10, 15, 20]); n = rng.choice([41, 51, 81, 101, 126, 201, 251, 401, 501]); r = k / (n - 1); F = lambda v: f"{v * 100:.1f}%"
    return finish(rng, "m_chance", f"A map shows {n} {w}. Which share of the {k} nearest neighbours would a map with random places keep on average?", "", F(r), num(rng, r, [1 / k, 2 * r, r / 2, 1 / (n - 1), .5, r * 3, (k + 5) / (n - 1)], F), f"k / (n − 1) = {k} / {n - 1}.")
@mcq_t("need")
def m_overlap(rng):
    k = rng.choice([4, 5]); c = [rng.randint(0, k) for _ in range(4)]; c[0] = max(1, c[0]); r = sum(c) / (4 * k); F = lambda v: f"{v * 100:.1f}%"
    t = "\n".join(f"row {i + 1}: {v} of its {k} nearest rows are also near on the map" for i, v in enumerate(c))
    return finish(rng, "m_overlap", f"What share of the {k} nearest neighbours does this map keep?", t, F(r), num(rng, r, [sum(c) / 4 / 10, sum(c) / (4 * k + 4), max(c) / k, min(c) / k + .01, sum(c) / 40, 1 - r, (sum(c) + 1) / (4 * k), (sum(c) - 1) / (4 * k)], F), f"Average the shares: ({' + '.join(map(str, c))}) / (4 × {k}).")
@mcq_t("need")
def m_equal(rng):
    w, o = rng.choice(ROW); n = rng.randint(5, 40); q = rng.randint(0, 1)
    if q:
        p = rng.randint(4, 60); return finish(rng, "m_equal", f"A table has {p} columns. How many {w} can all have the same distance to each other in it?", "", f"at most {p + 1}", [f"at most {v}" for v in rng.sample(sorted({3, p * 2, p, p - 1, p // 2, p * (p + 1) // 2}), 3)], "p columns have room for p + 1 points with equal distances. A flat map has room for 3.")
    return finish(rng, "m_equal", f"{n} {w} are all equally different from each other. What can a flat map do?", "", rng.choice(["It must make some pairs closer than others", "It cannot keep all distances equal"]), [f"It shows {n} points with equal distances", "It leaves out the ones that do not fit", "It shows all of them on one straight line, in the right order"], "A plane has room for only three points with equal distances.")
@mcq_t("need")
def m_pick(rng):
    w, o = rng.choice(ROW); a, b, c, d = rng.uniform(.5, .65), rng.uniform(.2, .35), rng.uniform(.8, .95), rng.uniform(.4, .65); near = rng.random() < .5
    t = f"map                neighbours kept   order of distances\nPCA                {b:15.2f}   {c:18.2f}\nt-SNE              {a:15.2f}   {d:18.2f}\nrandom places      {rng.uniform(.03, .06):15.2f}   {rng.uniform(-.02, .02):18.2f}"
    ask = rng.choice(["to find the most similar partner for each one", "to see which ones are nearly the same"]) if near else rng.choice(["to see which ones differ most from each other", "to compare large differences"])
    return finish(rng, "m_pick", f"You need a map of {w} **{ask}**. Which one fits best?", t, "t-SNE" if near else "PCA", ["PCA" if near else "t-SNE", "random places", "all three are equally good"], "Near neighbours: look at the share kept. Large differences: look at the order of the distances.")
@mcq_t("need")
def m_pcashare(rng):
    s = sorted([rng.randint(8, 30) for _ in range(4)], reverse=True); r = s[0] + s[1]; F = lambda v: f"{v:.0f}%"
    return finish(rng, "m_pcashare", f"The first four components hold {s[0]}%, {s[1]}%, {s[2]}% and {s[3]}% of the variance. How much does a flat PCA map keep?", "", F(r), num(rng, r, [s[0], sum(s), sum(s[:3]), r / 2, 100 - r, s[2] + s[3]], F), "A flat map shows two components, the first two.")
@mcq_t("need")
def m_needbug(rng):
    a, b = rng.choice([("income", "age"), ("price", "rooms"), ("steps_per_day", "sleep_hours"), ("rain_mm", "ph"), ("salary", "years"), ("distance_m", "stops"), ("weight_g", "sweetness"), ("revenue", "staff")]); p = rng.choice([10, 20, 30, 40]); n = rng.choice([200, 300, 500])
    B = [(f"X = table[['{a}', '{b}']].to_numpy()\nM = TSNE(perplexity={p}).fit_transform(X)", f"`{a}` has values in the thousands, `{b}` is below 100", "The columns are not scaled, so one of them decides the map"),
         (f"d = squareform(pdist(M))\nnear = d.argsort(axis=1)[:, :{p // 2}]", "`near` should hold the nearest other points", "Each point is counted as its own nearest neighbour"),
         (f"M = TSNE(perplexity={p}).fit_transform(X)\nprint(kept(M, M, k={p // 2}))", "The program should say how good the map is", "The map is compared with itself, not with the data"),
         (f"rows = rng.permutation({n})\nM = TSNE(perplexity={p}).fit_transform(X[rows])\nprint(kept(X, M, k={p // 2}))", "The program should say how good the map is", "The rows of the map are in another order than those of X")]
    c, s, r = rng.choice(B); return finish(rng, "m_needbug", f"{s}. What is wrong?", c, r, [x[2] for x in B if x[2] != r], "Scale the columns, exclude the point itself, compare the map with the data, and keep the rows in the same order.")

@mcq_t("tsne")
def m_perp(rng):
    S = rng.choice([[1 / k] * k for k in (2, 3, 4, 5, 8, 10)] + [[.5, .25, .25], [.5, .25, .125, .125], [.7, .3], [.4, .4, .2], [.8, .1, .1], [.6, .2, .2], [.25, .25, .25, .125, .125], [.9, .1], [.5, .3, .2]]); r = 2 ** -sum(v * _m.log2(v) for v in S); H = _m.log2(r)
    return finish(rng, "m_perp", f"One row has these similarities to other rows: {', '.join(f'{v:.3g}' for v in S)}. All others are 0. What is its perplexity?", "", f2(r), num(rng, r, [H, len(S) + 1, 2 * r, r / 2, sum(v * v for v in S), max(S), r + 1, len(S)], f2), f"The entropy is {H:.2f} bits, and 2 to this power is {r:.2f}: the effective number of neighbours.")
@mcq_t("tsne")
def m_tail(rng):
    d = rng.sample([0, 1, 2, 3, 4, 5], 1)[0] + rng.choice([0, .25, .5, .75]); r = 1 / (1 + d * d); F = lambda v: f"{v:.3f}"
    return finish(rng, "m_tail", f"Two points on a t-SNE map are at distance {d:g}. What is their similarity before dividing by the total?", "", F(r), num(rng, r, [_m.exp(-d * d / 2), 1 / (1 + d), 1 / (1 + 2 * d) + .001, r / 2, 1 - r, 1 / (2 + d * d)], F), f"The long tail: 1 / (1 + {d:g}²).")
@mcq_t("tsne")
def m_force(rng):
    p, q = rng.sample([.001, .002, .004, .006, .01, .015, .02, .03, .04], 2); a = ["They are pulled together", "They are pushed apart"]; r = a[p < q]
    return finish(rng, "m_force", f"For one pair of points, the similarity in the data is P = {p} and on the map Q = {q}. What happens in the next step of t-SNE?", "", r, [a[p > q], "Nothing, because both numbers are close to 0", "The perplexity is changed for these two rows"], f"P − Q = {p - q:+.3f}. Plus means that the pair is too far apart on the map, minus that it is too close.")
@mcq_t("tsne")
def m_term(rng):
    p, q = rng.sample([.05, .1, .2, .3, .4, .5], 2); r = p * _m.log(p / q); F = lambda v: f"{v:+.3f}"
    cand = [q * _m.log(q / p), p - q, p * _m.log2(p / q), _m.log(p / q), -r, p * q, r / 2]
    out = [];
    for c in cand:
        if F(c) != F(r) and F(c) not in out: out.append(F(c))
    return finish(rng, "m_term", f"What does a pair with P = {p} and Q = {q} add to the KL cost?", "", F(r), rng.sample(out, 3), f"P × ln(P / Q) = {p} × ln({p / q:.2f}). Single parts can be negative, but the sum over all pairs is not.")
@mcq_t("tsne")
def m_width(rng):
    a, b = rng.choice([("in a crowded centre", "in a thin outer region"), ("among 200 similar rows", "among a few scattered rows"), ("in a dense group", "far from most rows"), ("among very similar customers", "among very different customers")]); p = rng.choice([5, 10, 15, 20, 25, 30, 40, 50]); f = rng.random() < .5
    q, r = (f"which one gets the **{'larger' if f else 'smaller'}** width?", ["The one that lies " + a, "The one that lies " + b][f])
    return finish(rng, "m_width", f"The perplexity is {p}. One row lies {a}, the other {b}. When t-SNE chooses the bell curves, {q}", "", r, ["The one that lies " + (a if f else b), "Both get the same width, because the perplexity is the same", f"Both get the width {p}"], "Each row must look at the same number of neighbours. In a thin region, the curve must be wider to reach them.")
@mcq_t("tsne")
def m_tsnebug(rng):
    s = rng.choice([1, 2, 3, 5]); L = [f"h = np.exp(-d ** 2 / (2 * {s} ** 2))", "h[i] = 0", "p = h / h.sum()", "H = -(p[p > 0] * np.log2(p[p > 0])).sum()", "perplexity = 2 ** H"]
    B = [(1, None, "The row counts itself as its nearest neighbour"), (2, "p = h / h.max()", "The similarities do not add up to 1"), (4, "perplexity = H", "The result is the entropy, not 2 to its power"), (0, f"h = np.exp(d ** 2 / (2 * {s} ** 2))", "Far rows get higher values than near ones"), (3, "H = (p[p > 0] * np.log2(p[p > 0])).sum()", "The entropy has the wrong sign")]
    i, l, r = rng.choice(B); C = [l if j == i else v for j, v in enumerate(L)]
    return finish(rng, "m_tsnebug", f"`d` holds the distances from row i to all rows, also to itself. The program should calculate the perplexity of row i. What is wrong?", "\n".join(v for v in C if v), r, rng.sample([b[2] for b in B if b[2] != r], 3), "Bell curve, own value 0, divide by the sum, entropy with a minus sign, then 2 to the power of it.")

@mcq_t("tune")
def m_costs(rng):
    p = rng.sample([5, 10, 20, 30, 40, 50], 3); k = [round(rng.uniform(.3, .65), 2) for _ in range(3)]
    while len(set(k)) < 3 or sorted(k)[2] - sorted(k)[1] < .03: k = [round(rng.uniform(.3, .65), 2) for _ in range(3)]
    c = [round(1.6 / v ** .5 + rng.uniform(-.02, .02), 2) for v in p]; i = k.index(max(k)); j = c.index(min(c)); t = "perplexity   cost   10 nearest kept\n" + "\n".join(f"{a:10} {b:6.2f} {d:17.2f}" for a, b, d in zip(p, c, k)); o = [f"perplexity {v}" for v in p]
    return finish(rng, "m_costs", "Three maps of the same table. Which one keeps near neighbours best?", t, o[i], [o[x] for x in range(3) if x != i] + ["this table cannot tell"], "Costs with different perplexities have different targets and cannot be compared. The share of neighbours kept can.")
@mcq_t("tune")
def m_seed(rng):
    p = rng.choice([10, 20, 30, 40, 50]); c = sorted(rng.sample([round(.6 + .07 * i, 2) for i in range(12)], 4)); o = list(range(4)); rng.shuffle(o); t = f"perplexity {p}, random start\n" + "\n".join(f"seed {i}: cost {c[o[i]]:.2f}" for i in range(4)); r = o.index(0)
    return finish(rng, "m_seed", "The same table and the same settings, only the seed differs. Which map solves the task of t-SNE best?", t, f"seed {r}", [f"seed {i}" for i in range(4) if i != r], "With equal data and equal perplexity the costs can be compared, and lower is better. Still check whether the groups appear with every seed.")
@mcq_t("tune")
def m_order(rng):
    c = rng.choice([30, 40, 50]); n, p, u = rng.choice([200, 500, 800, 3000]), rng.choice([300, 800, 1500, 4000]), rng.choice(["sensor values in different units", "blood values in different units", "sales columns and ages", "soil values in different units"])
    return finish(rng, "m_order", f"A table has {n} rows and {p} columns with {u}. What is a good order?", "", f"scale, then PCA to about {c} columns, then t-SNE", [f"PCA to about {c} columns, then scale, then t-SNE", "t-SNE, then PCA to 2 columns, then scale", f"scale, then t-SNE to {c} columns, then PCA to 2"], "PCA follows variance, so scale first. PCA shortens the table, and t-SNE draws the map at the end.")
@mcq_t("tune")
def m_time(rng):
    a = rng.choice([500, 1000, 2000, 3000]); f = rng.choice([2, 3, 4, 5, 10]); s = rng.choice([2, 3, 4, 5, 6]); r = s * f * f; F = lambda v: f"about {v:g} seconds"
    return finish(rng, "m_time", f"The exact method of t-SNE needs {s} seconds for {a:,} rows. How long does it need for {a * f:,} rows?", "", F(r), num(rng, r, [s * f, s * f ** 3, s + f, r * 2 + 1, s * f * 1.5, s], F), f"It looks at all pairs: {f} times the rows give {f}² = {f * f} times the work.")
@mcq_t("tune")
def m_problem(rng):
    n = rng.choice([20, 25, 30, 40]); S = [(f"{n} rows and a perplexity of {n + rng.choice([0, 5, 10, 20])}", "The perplexity must be below the number of rows"), (f"{rng.choice([255, 260, 270, 280])} rounds and a thin, pinched strip on the map", "The run was stopped too early"), (f"ten random starts, and the places of the groups change each time", "Use a PCA start and do not read the order of groups"), (f"a perplexity of {rng.choice([2, 3])} for {rng.choice([500, 800, 1000])} rows, and {rng.choice([60, 80, 90])} tiny clumps", "The perplexity is too low to show wide groups"),
         ("one map, chosen from thirty because it fits the story", "The settings were chosen after looking at the result")]
    s, r = rng.choice(S); return finish(rng, "m_problem", f"A colleague reports: **{s}**. What is your main remark?", "", r, rng.sample([x[1] for x in S if x[1] != r], 3), "Each symptom belongs to one setting: perplexity, rounds, start, or the way the map was selected.")
@mcq_t("tune")
def m_goal(rng):
    w, o = rng.choice(ROW); n = rng.choice([300, 500, 800, 1000]); q, r = rng.choice([("small sets of nearly equal", "5"), ("wide groups of about 60 or more", "50")])
    return finish(rng, "m_goal", f"A table has {n} {w}. You look for **{q} {w}**. Which perplexity do you try first?", "", r, [{"5": "50", "50": "5"}[r], str(n + rng.choice([100, 200, 500])), rng.choice(["0.05", "0.5"])], "Low values look at close surroundings, high values at wide ones. Values below 1 or above the number of rows make no sense.")

@mcq_t("read")
def m_claim(rng):
    w, o = rng.choice(ROW); a, b, c = rng.sample("ABCDEF", 3); q, r = rng.choice(["Which statement is fair?", "Which sentence may stand under the map?"]), rng.choice([f"{w.capitalize()} whose dots touch are probably similar", f"The map alone cannot prove that there are kinds of {w}", f"Left, right, top and bottom say nothing about the {w}"])
    bad = [f"Group {a} is twice as wide as {b}, so its {w} vary more", f"Group {a} is far from {c}, so they differ most", f"The {w} on the right have higher values", f"The map shows six groups, so there are six kinds of {w}", f"Group {b} lies between {a} and {c}, so its values are between theirs"]
    return finish(rng, "m_claim", f"Under a t-SNE map of {w} from {o}. {q}", "", r, rng.sample(bad, 3), "t-SNE keeps near neighbours. Sizes, gaps, directions and the number of clumps can come from the method.")
@mcq_t("read")
def m_shuffle(rng):
    base = rng.uniform(.28, .4); lo, hi = base - .02, base + .02; real = rng.random() < .5; v = base + (rng.uniform(.15, .28) if real else rng.uniform(-.015, .015)); A = ["The columns are related", "No sign of a structure in this map"]; n = rng.choice([150, 200, 300, 400])
    return finish(rng, "m_shuffle", f"A map of {n} rows keeps {v:.1%} of the 10 nearest neighbours. Twenty maps of the table with shuffled columns keep {lo:.1%} to {hi:.1%}. What do you conclude?", "", A[not real], [A[real], "The groups on the map are proven to be real", "The shuffled maps were made with the wrong settings"], "Compare with the shuffled range, not with 0. Above it: the columns are related. It is still no proof of groups.")
@mcq_t("read")
def m_batch(rng):
    a, b = rng.choice([("laboratory", "diagnosis"), ("camera", "plant disease"), ("branch", "customer type"), ("day of measurement", "soil type"), ("interviewer", "opinion"), ("sensor model", "machine fault")]); x, y = rng.randint(85, 97), rng.randint(50, 58)
    return finish(rng, "m_batch", f"There are two values of **{a}** and two of **{b}**, all equally common. Of the 10 nearest rows in the data, {x}% have the same {a} and {y}% the same {b}. What do the clumps on the map probably show?", "", f"The {a}", [f"The {b}", f"Both equally", "Only chance, since the shares do not add up to 100%"], f"By chance, about 50% would agree. {x}% is far above it, {y}% is not. This is a batch effect.")
@mcq_t("read")
def m_next(rng):
    w, o = rng.choice(ROW); S = [("shows clumps, and you wonder whether pure chance could do the same", "Map the table again with each column shuffled"), ("shows a clump, and you want to know what is special about it", "Compare its original columns with those of the other rows"), ("shows two clumps, and the data came from two machines", "Colour the dots by machine"), ("shows a clump that you described with these rows, and you want proof", "Look for the same difference in new rows"), ("shows a clump, and you wonder whether it depends on the start", "Repeat the map with other seeds")]
    s, r = rng.choice(S); return finish(rng, "m_next", f"A map of {w} {s}. What is the best next step?", "", r, rng.sample([x[1] for x in S if x[1] != r], 3), "Each doubt has its own check: shuffling for chance, columns for meaning, colours for batch effects, seeds for stability, new rows for proof.")
@mcq_t("read")
def m_measure(rng):
    a, b = round(rng.uniform(1, 2), 1), round(rng.uniform(4, 9), 1); m = round(rng.uniform(5, 6), 1); n = round(m + rng.uniform(-.3, .3), 1); g, h = "BA" if rng.random() < .5 else "AB"; w1, w2 = (a, b) if g == "B" else (b, a); u = rng.choice(["mean distance to the middle", "typical distance to the middle"])
    return finish(rng, "m_measure", f"{u.capitalize()} of two groups. Which sentence is right?", f"          original columns   map\ngroup A   {w1:16.1f}   {m:.1f}\ngroup B   {w2:16.1f}   {n:.1f}", f"{g} varies more than {h}, and the map hides it", ["A and B vary equally, as the map shows", "The map is broken and must be drawn again", f"{h} varies more than {g}, because the map shows the true widths"], "The original columns decide. t-SNE makes dense and thin groups look about equally wide.")
@mcq_t("read")
def m_readbug(rng):
    k = rng.choice([3, 4, 5, 6, 7, 8]); B = [(f"M = TSNE().fit_transform(X)\ng = KMeans({k}).fit_predict(M)\nprint(silhouette_score(M, g))", "The groups are judged on the map that made them"), (f"S = X[rng.permutation(len(X))]\nprint(kept_by_map(X), kept_by_map(S))", "Whole rows are shuffled, so all relations remain"), (f"M = TSNE().fit_transform(X)\nprint(np.linalg.norm(M[g == 0].mean(axis=0) - M[g == {k - 1}].mean(axis=0)))", "A gap on the map is used as a measure of difference"), (f"g = KMeans({k}).fit_predict(X)\nprint(ttest_ind(X[g == 0, 0], X[g == {k - 1}, 0]).pvalue)", "The test uses the same rows and columns that made the groups")]
    c, r = rng.choice(B); return finish(rng, "m_readbug", f"A colleague wants to show that {k} groups are real. What is the main problem?", c, r, [x[1] for x in B if x[1] != r], "Judge groups in the original columns, shuffle every column on its own, and test with new rows.")

@mcq_t("umap")
def m_union(rng):
    a, b = rng.sample([.1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0], 2); r = a + b - a * b
    return finish(rng, "m_union", f"In UMAP, the weight from A to B is {a} and from B to A it is {b}. What is the weight of the pair?", "", f2(r), num(rng, r, rng.sample([(a + b) / 2, a * b, max(a, b), min(a, b), abs(a - b)], rng.randint(1, 4)) + [a + b, 1 - a * b + .01, r + .5 * (1 - r) + .02, r + .13]), f"{a} + {b} − {a} × {b}: the chance that at least one of the two connections exists.")
@mcq_t("umap")
def m_weight(rng):
    r0 = rng.choice([1, 2, 3, 4]); e = rng.choice([0, 1, 2, 3, 4]); s = rng.choice([1, 2, 4]); r = _m.exp(-e / s); d = r0 + e
    return finish(rng, "m_weight", f"In UMAP, the nearest neighbour of a row is at distance {r0}. The width is {s}. What is the weight of the connection to a neighbour at distance {d}?", "", f2(r), num(rng, r, [_m.exp(-d / s), 1 / (1 + d), 1 / (1 + e * e), e / d, r / 2, 1 - r, _m.exp(-e * e / s)]), f"exp(−({d} − {r0}) / {s}). The nearest neighbour always gets the weight 1.")
@mcq_t("umap")
def m_which(rng):
    n = rng.choice([200, 300, 500, 900]); N = rng.choice([200, 400, 700]); S = [(f"axes that can be explained with the original columns, for {n} rows", "PCA"), (f"exactly the same result on every computer, without a seed, for {n} rows", "PCA"), (f"a map of near neighbours for {N},000 rows, and new rows each week; besides UMAP only scikit-learn is installed", "UMAP"), (f"near neighbours of {N},000 rows in 10 new columns; besides UMAP only scikit-learn is installed", "UMAP"), ("proof that the groups are real", "None of the maps"), ("a fair test of a difference between two groups", "None of the maps"), (f"a map of near neighbours for {n} rows, using only scikit-learn", "t-SNE"), (f"neighbour groups of {n} rows with a perplexity that you choose", "t-SNE")]
    s, r = rng.choice(S); return finish(rng, "m_which", f"You need **{s}**. What do you use?", "", r, [v for v in ["PCA", "t-SNE", "UMAP", "None of the maps"] if v != r], "PCA: axes with a meaning. t-SNE and UMAP: near neighbours, UMAP also for large tables and new rows, where the t-SNE of scikit-learn is slow. A map is never a proof.")
@mcq_t("umap")
def m_new(rng):
    w, o = rng.choice(ROW); a = round(rng.uniform(4, 7), 1); odd = rng.random() < .5; b = round(a * (rng.uniform(3, 5) if odd else rng.uniform(.5, .95)), 1); A = ["Report it as unlike the old ones; do not place it", "Place it at the median of its nearest old points"]
    return finish(rng, "m_new", f"For old {w}, the mean distance to the 10 nearest rows is at most {a}. For a new one it is {b}, measured in the same scaled columns. What should the map tool do?", "", A[not odd], [A[odd], "Run t-SNE again with all rows and compare the two maps", "Place it in the centre of the map"], "First check whether the new row resembles the old ones. Only then does a place on the old map say something.")
@mcq_t("umap")
def m_setting(rng):
    v = rng.choice([3, 5, 10, 25, 30, 50, 80, 100]); q = rng.choice([0.0, 0.05, 0.2, 0.3, 0.5, 0.8]); S = [(f"min_dist={q:g} in place of 0.1", "How tightly points may be drawn"), (f"n_neighbors={v} in place of 15", "How wide a surrounding each row looks at"), (f"random_state={v} in place of 0", "The start and the random pairs"), (f"n_components={rng.choice([3, 5, 10])} in place of 2", "The number of new columns")]
    s, r = rng.choice(S); return finish(rng, "m_setting", f"A colleague uses UMAP with `{s.split(' ')[0]}` in place of {s.split(' ')[-1]}. What does this change?", "", r, [x[1] for x in S if x[1] != r], "n_neighbors sets the surroundings, min_dist the look, n_components the number of new columns, and random_state the random part.")
@mcq_t("umap")
def m_caption(rng):
    w, o = rng.choice(ROW); p = rng.choice([10, 20, 30, 40, 50]); k = rng.randint(45, 70)
    good = rng.choice([f"Close {w} are similar; {k}% of near neighbours are kept", f"Sizes, gaps and axes have no meaning (perplexity {p}, seed 0)"])
    return finish(rng, "m_caption", f"Which sentence belongs under a t-SNE map of {w}?", "", good, [f"The {w} at the top have the highest values", f"The gap between the groups shows how different the {w} are", rng.choice([f"The widest group holds the most varied {w}", f"The map proves that there are {rng.randint(3, 8)} kinds of {w}"])], "A caption says what may be read (near dots) and what may not (sizes, gaps, axes, proof).")

# ---------------- coding ----------------
@code_t("need")
def k_near(rng):
    w, o = rng.choice(ROW); n = rng.randint(6, 9); k = rng.randint(2, 3); X, _ = cloud(rng, n, rng.randint(3, 4)); setup = NP + f"X = np.array({X})   # {w} of {o}, one row each"
    sol = f"d = ((X[:, None] - X[None]) ** 2).sum(axis=2).astype(float)\nnp.fill_diagonal(d, np.inf)\nnear = d.argsort(axis=1, kind='stable')[:, :{k}]"
    return task("k_near", "The nearest rows", f"Set `near` to an array with the positions of the {k} nearest other rows for each row of `X`, nearest first (straight-line distance; ties: the smaller position first). No row is its own neighbour.", setup, "near = ", [["[[int(v) for v in r] for r in near]", after(setup, sol, "[[int(v) for v in r] for r in near]"), "near is wrong: is a row its own neighbour?"]], "np.fill_diagonal(d, np.inf) before you sort; argsort(axis=1, kind='stable')", sol)
@code_t("need")
def k_kept(rng):
    n = rng.randint(7, 10); k = rng.randint(2, 4); X, M = cloud(rng, n); setup = NP + f"X = np.array({X})\nM = np.array({M})   # places on the map\n" + NEAR
    sol = f"a, b = nearest(X, {k}), nearest(M, {k})\nshare = [len(set(p.tolist()) & set(q.tolist())) / {k} for p, q in zip(a, b)]\nkept = round(float(np.mean(share)), 3)\nchance = round({k} / (len(X) - 1), 3)"
    return task("k_kept", "Neighbours kept", f"`nearest(A, k)` is given. Set `kept` to the average share of the {k} nearest rows in `X` that are also among the {k} nearest points on the map `M`, and `chance` to the share that a random map keeps on average. Round both to 3.", setup, "kept = \nchance = ", [["float(kept)", after(setup, sol, "kept"), "kept is wrong."], ["float(chance)", after(setup, sol, "chance"), "chance is wrong: a row cannot be its own neighbour."]], "set(a) & set(b) holds the rows in both lists", sol)
@code_t("need")
def k_far(rng):
    n = rng.randint(6, 9); X, M = cloud(rng, n); setup = NP + f"import pandas as pd\nfrom scipy.spatial.distance import pdist\nX = np.array({X})\nM = np.array({M})   # places on the map"
    sol = "a, b = pd.Series(pdist(X)).round(9).rank(), pd.Series(pdist(M)).round(9).rank()\nfar = round(float(np.corrcoef(a, b)[0, 1]), 3)"
    return task("k_far", "The order of the distances", "`pdist(A)` gives the distances of all pairs of rows. Set `far` to the Spearman correlation between the distances in `X` and on the map `M`: round the distances to 9, turn them into ranks (ties get the average rank) and take the correlation of the ranks. Round to 3.", setup, "far = ", [["float(far)", after(setup, sol, "far"), "far is wrong: correlate the ranks, not the distances."]], "pd.Series(...).rank() gives average ranks for ties", sol)
@code_t("need")
def k_fixkept(rng):
    n = rng.randint(7, 10); k = rng.randint(2, 4); X, M = cloud(rng, n); setup = NP + f"X = np.array({X})\nM = np.array({M})   # places on the map"
    sol = f"def nearest(A, k):\n    d = ((A[:, None] - A[None]) ** 2).sum(axis=2).astype(float)\n    np.fill_diagonal(d, np.inf)\n    return d.argsort(axis=1, kind='stable')[:, :k]\npairs = zip(nearest(X, {k}), nearest(M, {k}))\nkept = round(float(np.mean([len(set(a.tolist()) & set(b.tolist())) / {k} for a, b in pairs])), 3)"
    want = after(setup, sol, "kept"); bads = [sol.replace("    np.fill_diagonal(d, np.inf)\n", ""), sol.replace("nearest(X, " + str(k) + ")", "nearest(M, " + str(k) + ")"), sol.replace("[:, :k]", "[:, -k:]"), sol.replace(") & set(", ") | set(")]; bads = [b for b in bads if after(setup, b, "kept") != want]
    return task("k_fixkept", "Repair the measure", f"This program should give the average share of the {k} nearest rows in `X` that are also among the {k} nearest points of the map `M`, rounded to 3. One line is wrong. Repair it.", setup, rng.choice(bads), [["float(kept)", want, "kept is still wrong."]], "Check: the row itself, near or far, data against map, both lists", sol)

@code_t("tsne")
def k_simil(rng):
    n = rng.randint(4, 6); d = sorted(rng.randint(1, 9) for _ in range(n)); rng.shuffle(d); s = rng.choice([1, 1.5, 2, 3]); setup = NP + f"d = np.array({d})   # distances from one row to the others\ns = {s}"
    sol = "h = np.exp(-d ** 2 / (2 * s ** 2))\np = h / h.sum()\nperplexity = round(float(2 ** -(p[p > 0] * np.log2(p[p > 0])).sum()), 3)\np = p.round(3)"
    return task("k_simil", "Similarities of one row", "Set `p` to the similarities of this row: bell curve `exp(−d² / 2s²)`, divided by the sum, rounded to 3. Set `perplexity` to 2 to the power of the entropy (in bits) of the unrounded similarities, rounded to 3.", setup, "p = \nperplexity = ", [["[round(float(v), 3) + 0.0 for v in p]", after(setup, sol, "[round(float(v), 3) + 0.0 for v in p]"), "p is wrong."], ["float(perplexity)", after(setup, sol, "perplexity"), "perplexity is wrong: use base 2 and the unrounded values."]], "entropy = -(p * np.log2(p)).sum()", sol)
@code_t("tsne")
def k_q(rng):
    n = rng.randint(4, 6); Y = [[round(rng.uniform(-4, 4), 1), round(rng.uniform(-4, 4), 1)] for _ in range(n)]; setup = NP + f"Y = np.array({Y})   # places on the map"
    sol = "t = 1 / (1 + ((Y[:, None] - Y[None]) ** 2).sum(axis=2))\nnp.fill_diagonal(t, 0)\nQ = (t / t.sum()).round(4)"
    return task("k_q", "Similarities on the map", "Set `Q` to the table of t-SNE similarities of the points in `Y`: `1 / (1 + D²)` for each pair, 0 on the diagonal, divided by the sum of the whole table. Round to 4.", setup, "Q = ", [["[[round(float(v), 4) for v in r] for r in Q]", after(setup, sol, "[[round(float(v), 4) for v in r] for r in Q]"), "Q is wrong: set the diagonal to 0 before you divide."]], "((Y[:, None] - Y[None]) ** 2).sum(axis=2) gives all squared distances", sol)
@code_t("tsne")
def k_kl(rng):
    n = rng.randint(4, 6); mk = lambda: [rng.randint(1, 9) for _ in range(n)]; a, b, c = mk(), mk(), mk(); setup = NP + f"P = np.array({a}) / {sum(a)}      # similarities of the pairs in the data\nQ1 = np.array({b}) / {sum(b)}     # on map 1\nQ2 = np.array({c}) / {sum(c)}     # on map 2"
    if sorted(b) == sorted(c) and b == c: c[0] += 1; setup = setup.rsplit("\n", 1)[0] + f"\nQ2 = np.array({c}) / {sum(c)}     # on map 2"
    sol = "def cost(Q): return float((P * np.log(P / Q)).sum())\ncosts = [round(cost(Q1), 4), round(cost(Q2), 4)]\npull = [int(i) for i in np.flatnonzero(P > Q1)]"
    return task("k_kl", "Which map fits better?", "Set `costs` to the list of the KL costs of map 1 and map 2, `sum of P × ln(P / Q)`, each rounded to 4. Set `pull` to the list of positions of the pairs that attract each other on map 1.", setup, "costs = []\npull = []", [["[float(v) for v in costs]", after(setup, sol, "costs"), "costs is wrong: ln is np.log."], ["[int(v) for v in pull]", after(setup, sol, "pull"), "pull is wrong: P above Q means attract."]], "np.flatnonzero(P > Q1)", sol)
@code_t("tsne")
def k_step(rng):
    n = rng.randint(4, 5); W = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i): W[i][j] = W[j][i] = rng.randint(1, 9)
    Y = rng.sample(range(-4, 5), n); setup = NP + f"P = np.array({W}); P = P / P.sum()\nY = np.array({[float(v) for v in Y]})   # places on a line"
    sol = "diff = Y[:, None] - Y[None]\nt = 1 / (1 + diff ** 2)\nnp.fill_diagonal(t, 0)\nQ = t / t.sum()\ngrad = 4 * ((P - Q) * t * diff).sum(axis=1)\nY_new = (Y - grad).round(4)"
    want = after(setup, sol, "[round(float(v), 4) for v in Y_new]"); bads = [sol.replace("(P - Q)", "(Q - P)"), sol.replace("np.fill_diagonal(t, 0)\n", ""), sol.replace("1 / (1 + diff ** 2)", "np.exp(-diff ** 2 / 2)"), sol.replace("(P - Q) * t * diff", "(P - Q) * t")]; bads = [b for b in bads if after(setup, b, "[round(float(v), 4) for v in Y_new]") != want]
    return task("k_step", "Repair one step of t-SNE", "The points lie on a line. This program should do one gradient step with rate 1: the gradient of point i is `4 × sum over j of (P − Q) × t × (Yᵢ − Yⱼ)`, with `t = 1 / (1 + D²)`, 0 on the diagonal, and `Q = t / sum of t`. One line is wrong. Repair it.", setup, rng.choice(bads), [["[round(float(v), 4) for v in Y_new]", want, "Y_new is still wrong."]], "Compare every line with the formulas in the task", sol)

@code_t("tune")
def k_width(rng):
    n = rng.randint(7, 11); d = [rng.randint(1, 15) for _ in range(n)]; g = rng.randint(3, n - 3); W = [.25, .5, 1, 2, 4, 8, 16]; setup = NP + f"d = np.array({d})   # distances from one row to the others\nwidths = {W}\ngoal = {g}                  # the perplexity you want\ndef perplexity(p):\n    p = p[p > 0]\n    return 2 ** -(p * np.log2(p)).sum()"
    sol = "found = []\nfor s in widths:\n    h = np.exp(-(d ** 2 - (d ** 2).min()) / (2 * s ** 2))\n    found.append(round(float(perplexity(h / h.sum())), 3))\nbest = widths[int(np.argmin(np.abs(np.array(found) - goal)))]"
    return task("k_width", "Find the width for one row", "`perplexity(p)` is given. For each width s in `widths`, calculate the similarities from `exp(−(d² − m) / 2s²)`, divided by their sum. Here m is the smallest d²; subtracting it changes nothing after dividing, but avoids 0 / 0. Set `found` to the list of perplexities, rounded to 3, and `best` to the width whose rounded perplexity is nearest to `goal` (ties: the smaller width).", setup, "found = []\nbest = ", [["[round(float(v), 3) for v in found]", after(setup, sol, "found"), "found is wrong."], ["float(best)", after(setup, sol, "float(best)"), "best is wrong."]], "np.argmin(abs(found - goal)) gives the first smallest difference", sol)
@code_t("tune")
def k_choose(rng):
    P = rng.sample([5, 10, 20, 30, 50], 3); R = []
    for p in P:
        for s in range(3): R.append((p, s, round(1.7 / p ** .5 + rng.uniform(0, .2), 3)))
    rng.shuffle(R); setup = f"runs = {R}   # (perplexity, seed, cost)"; sol = "best = {}\nfor p, s, c in runs:\n    if p not in best or c < best[p][1]:\n        best[p] = (s, c)\nchosen = {p: s for p, (s, c) in best.items()}"
    if len({c for _, _, c in R}) < 9: return k_choose(rng)
    return task("k_choose", "The best seed for each perplexity", "Costs may be compared only between runs with the same perplexity. Set `chosen` to a dictionary: for each perplexity, the seed with the lowest cost.", setup, "chosen = {}", [["{int(k): int(v) for k, v in chosen.items()}", after(setup, sol, "chosen"), "chosen is wrong: compare only runs with the same perplexity."]], "Keep the best run for each perplexity in a dictionary", sol)
@code_t("tune")
def k_prep(rng):
    n, p = rng.choice([30, 40, 50]), rng.randint(6, 9); s = rng.randint(1, 9999); q = rng.randint(3, 4); setup = NP + f"rng = np.random.default_rng({s})\nX = rng.normal(size=({n}, 3)) @ rng.normal(size=(3, {p})) + rng.normal(size=({n}, {p}))\nX = X * np.geomspace(1, 1000, {p})        # very different units"
    sol = f"Z = (X - X.mean(axis=0)) / X.std(axis=0)\nU, S, W = np.linalg.svd(Z, full_matrices=False)\nshort = Z @ W[:{q}].T\nshare = round(float((S[:{q}] ** 2).sum() / (S ** 2).sum()), 3)"
    return task("k_prep", "Prepare a table for t-SNE", f"Scale each column of `X` to z-scores (divide by the standard deviation with n). Then use `np.linalg.svd` for a PCA. Set `short` to the scores of the first {q} components and `share` to their share of the variance, rounded to 3.", setup, "short = \nshare = ", [["[list(short.shape)] + [round(float(v), 2) for v in short.var(axis=0)]", after(setup, sol, "[list(short.shape)] + [round(float(v), 2) for v in short.var(axis=0)]"), "short is wrong: did you scale first?"], ["float(share)", after(setup, sol, "share"), "share is wrong."]], "U, S, W = np.linalg.svd(Z, full_matrices=False); the rows of W are the directions, S ** 2 the variances", sol)
@code_t("tune")
def k_stable(rng):
    n = rng.randint(7, 9); k = rng.randint(2, 3); X, A = cloud(rng, n); B = [[round(x + rng.uniform(-7, 7), 1), round(y + rng.uniform(-7, 7), 1)] for x, y in A]; setup = NP + f"map1 = np.array({A})   # seed 1\nmap2 = np.array({B})   # seed 2\n" + NEAR
    sol = f"a, b = nearest(map1, {k}), nearest(map2, {k})\nshare = np.array([len(set(p.tolist()) & set(q.tolist())) / {k} for p, q in zip(a, b)])\nstable = round(float(share.mean()), 3)\nunsure = [int(i) for i in np.flatnonzero(share < 0.5)]"
    return task("k_stable", "Do two seeds agree?", f"`nearest(A, k)` is given. For each point, take the share of its {k} nearest points on `map1` that are also among its {k} nearest on `map2`. Set `stable` to the mean share, rounded to 3, and `unsure` to the list of positions with a share below 0.5.", setup, "stable = \nunsure = None", [["float(stable)", after(setup, sol, "stable"), "stable is wrong."], ["[int(v) for v in unsure]", after(setup, sol, "unsure"), "unsure is wrong."]], "np.flatnonzero(share < 0.5)", sol)

@code_t("read")
def k_spread(rng):
    n = rng.randint(4, 5); w = [rng.randint(1, 3), rng.randint(6, 12)]; X = [[round(20 * g + rng.uniform(-w[g], w[g]), 1) for _ in range(3)] for g in (0, 1) for _ in range(n)]; M = [[round(30 * g + rng.uniform(-4, 4), 1) for _ in range(2)] for g in (0, 1) for _ in range(n)]; setup = NP + f"X = np.array({X})   # original columns\nM = np.array({M})   # map\ngroup = np.array({[0] * n + [1] * n})"
    sol = "def width(A, g):\n    B = A[group == g]\n    return np.sqrt(((B - B.mean(axis=0)) ** 2).sum(axis=1)).mean()\ndata_ratio = round(float(width(X, 1) / width(X, 0)), 2)\nmap_ratio = round(float(width(M, 1) / width(M, 0)), 2)"
    return task("k_spread", "How wide are the groups really?", "The width of a group is the mean distance of its rows to the group's mean. Set `data_ratio` to the width of group 1 divided by the width of group 0 in `X`, and `map_ratio` to the same on the map `M`. Round both to 2.", setup, "data_ratio = \nmap_ratio = ", [["float(data_ratio)", after(setup, sol, "data_ratio"), "data_ratio is wrong."], ["float(map_ratio)", after(setup, sol, "map_ratio"), "map_ratio is wrong."]], "np.sqrt(((B - B.mean(axis=0)) ** 2).sum(axis=1)).mean()", sol)
@code_t("read")
def k_shuf(rng):
    n, p = rng.randint(20, 40), rng.randint(3, 5); s = rng.randint(1, 9999); setup = NP + f"rng = np.random.default_rng({s})\nX = rng.normal(size=({n}, 1)) + 0.3 * rng.normal(size=({n}, {p}))   # columns that rise together"
    sol = "S = np.column_stack([rng.permutation(c) for c in X.T])"
    same = "[bool(np.allclose(np.sort(S, axis=0), np.sort(X, axis=0))), bool(np.allclose(S, X))]"
    return task("k_shuf", "Repair the shuffled reference", "`S` should be a copy of `X` in which every column is put in random order **on its own**: the same values in each column, but no relation between the columns. The program shuffles in the wrong way. Repair it, and do not change `X`.", setup, rng.choice(["S = X[rng.permutation(len(X))]", "S = rng.permutation(X, axis=1)", "S = rng.permutation(X)"]), [[same, [True, False], "each column of S must hold the values of the same column of X, in another order."], ["bool(np.abs(np.corrcoef(S.T) - np.eye(S.shape[1])).max() < 0.8)", True, "the columns of S are still related: shuffle each column separately."]], "rng.permutation(column) for each column, then np.column_stack", sol)
@code_t("read")
def k_batch(rng):
    n = rng.randint(7, 10); a = [i % 2 for i in range(n)]; b = [rng.randint(0, 1) for _ in range(n)]; X = [[round(8 * a[i] + rng.uniform(0, 6), 1), round(3 * b[i] + rng.uniform(0, 6), 1), round(rng.uniform(0, 6), 1)] for i in range(n)]; k = rng.randint(2, 3); setup = NP + f"X = np.array({X})\ndevice = np.array({a})\nill = np.array({b})\n" + NEAR
    sol = f"near = nearest(X, {k})\nsame_device = round(float((device[near] == device[:, None]).mean()), 3)\nsame_ill = round(float((ill[near] == ill[:, None]).mean()), 3)"
    return task("k_batch", "Who are the neighbours?", f"`nearest(A, k)` is given. Take the {k} nearest rows of each row in `X`. Set `same_device` to the share of these neighbours that have the same device as the row, and `same_ill` to the share with the same value of `ill`. Round to 3.", setup, "same_device = \nsame_ill = ", [["float(same_device)", after(setup, sol, "same_device"), "same_device is wrong."], ["float(same_ill)", after(setup, sol, "same_ill"), "same_ill is wrong."]], "device[near] has one row per case and one column per neighbour", sol)
@code_t("read")
def k_verdict(rng):
    def go(real, ref): return "above" if real > max(ref) else "inside" if real >= min(ref) else "below"
    ref = [round(rng.uniform(.28, .4), 2) for _ in range(6)]; c = [max(ref), round(max(ref) + .1, 2), min(ref), round(min(ref) - .05, 2), round((max(ref) + min(ref)) / 2, 3)]
    return task("k_verdict", "Compare with the shuffled maps", "Write `verdict(real, shuffled)`. `real` is the share of neighbours kept by the real map, and `shuffled` is a list of shares from shuffled tables. Return \"above\" if `real` is larger than all shuffled shares, \"below\" if it is smaller than all of them, and \"inside\" otherwise. A value equal to the largest or smallest one is inside.", f"shuffled = {ref}", "def verdict(real, shuffled):\n    pass", [[f"[verdict(v, shuffled) for v in {c}]", [go(v, ref) for v in c], "verdict is wrong."], ["verdict(0.5, [0.5])", "inside", "an equal value is inside."]], "Compare with max(shuffled) and min(shuffled)", "def verdict(real, shuffled):\n    if real > max(shuffled): return 'above'\n    if real < min(shuffled): return 'below'\n    return 'inside'")

@code_t("umap")
def k_graph(rng):
    n = rng.randint(4, 6); d = sorted(rng.sample(range(1, 15), n)); rng.shuffle(d); s = rng.choice([.5, 1, 2, 3]); back = [round(rng.uniform(0, 1), 2) for _ in range(n)]; setup = NP + f"d = np.array({d})       # distances from row A to its neighbours\ns = {s}\nback = np.array({back})   # weights from the neighbours to A"
    sol = "w = np.exp(-(d - d.min()) / s)\npair = (w + back - w * back).round(3)\nw = w.round(3)"
    return task("k_graph", "Weights in UMAP", "Set `w` to the weights from A to its neighbours: `exp(−(d − r) / s)`, where r is the smallest distance. Set `pair` to the joined weights `a + b − a × b` of `w` (unrounded) and `back`. Round both to 3 at the end.", setup, "w = \npair = ", [[f"[round(float(v), 3) for v in {x}]", after(setup, sol, f"[round(float(v), 3) for v in {x}]"), f"{x} is wrong."] for x in ("w", "pair")], "d - d.min() is 0 for the nearest neighbour, so its weight is 1", sol)
@code_t("umap")
def k_place(rng):
    n = rng.randint(7, 10); X, M = cloud(rng, n); k = rng.choice([3, 5]); new = [rng.randint(3, 27) for _ in range(3)]; setup = NP + f"X = np.array({X})   # old rows\nM = np.array({M})   # their places on the map\nnew = np.array({new})"
    sol = f"d = np.sqrt(((X - new) ** 2).sum(axis=1))\nnear = d.argsort(kind='stable')[:{k}]\nplace = np.median(M[near], axis=0).round(2)\ndistance = round(float(d[near].mean()), 2)"
    return task("k_place", "A place for a new row", f"Find the {k} nearest old rows of `new` in the original columns (ties: the smaller position). Set `place` to the median of their places on the map, for each axis on its own, rounded to 2. Set `distance` to the mean distance to these {k} rows, rounded to 2.", setup, "place = \ndistance = ", [["[round(float(v), 2) for v in place]", after(setup, sol, "[round(float(v), 2) for v in place]"), "place is wrong."], ["float(distance)", after(setup, sol, "distance"), "distance is wrong."]], "np.median(M[near], axis=0)", sol)
@code_t("umap")
def k_odd(rng):
    n = rng.randint(7, 9); X = [[rng.randint(0, 10) for _ in range(3)] for _ in range(n)]; N = [[rng.randint(0, 10) for _ in range(3)] for _ in range(3)] + [[rng.randint(25, 40) for _ in range(3)]]; rng.shuffle(N); k = rng.randint(2, 3); setup = NP + f"old = np.array({X})\nnew = np.array({N})\ndef dist(A, B): return np.sqrt(((A[:, None] - B[None]) ** 2).sum(axis=2))"
    sol = f"d = dist(old, old)\nnp.fill_diagonal(d, np.inf)\nlimit = round(float(np.sort(d, axis=1)[:, :{k}].mean(axis=1).max()), 3)\nscore = np.sort(dist(new, old), axis=1)[:, :{k}].mean(axis=1)\nstrange = [int(i) for i in np.flatnonzero(score > limit)]"
    return task("k_odd", "Refuse strange rows", f"`dist(A, B)` is given. The score of a row is its mean distance to its {k} nearest old rows. Set `limit` to the largest score of an old row (without itself), rounded to 3, and `strange` to the list of positions of the new rows with a score above `limit`.", setup, "limit = \nstrange = None", [["float(limit)", after(setup, sol, "limit"), "limit is wrong: an old row is not its own neighbour."], ["[int(v) for v in strange]", after(setup, sol, "strange"), "strange is wrong."]], "np.sort(d, axis=1)[:, :k].mean(axis=1)", sol)
@code_t("umap")
def k_fixtool(rng):
    n = rng.randint(7, 9); k = rng.randint(2, 3); X = [[round(rng.uniform(20, 80)), rng.randint(20000, 90000)] for _ in range(n)]; M = [[round(rng.uniform(-20, 20), 1), round(rng.uniform(-20, 20), 1)] for _ in range(n)]; new = [round(rng.uniform(25, 75)), rng.randint(25000, 85000)]; setup = NP + f"old = np.array({X})   # age, income\nM = np.array({M})   # places on the map\nnew = np.array({new})"
    sol = f"mean, sd = old.mean(axis=0), old.std(axis=0)\nZ, z = (old - mean) / sd, (new - mean) / sd\nd = ((Z - z) ** 2).sum(axis=1)\nnear = d.argsort(kind='stable')[:{k}]\nplace = np.median(M[near], axis=0).round(2)"
    ex = "[round(float(v), 2) for v in place]"; want = after(setup, sol, ex); bads = [sol.replace("(new - mean) / sd", "(new - new.mean()) / new.std()"), sol.replace("near = d.argsort(kind='stable')[:", "near = d.argsort(kind='stable')[-"), sol.replace("Z, z = (old - mean) / sd, (new - mean) / sd", "Z, z = old, new"), sol.replace("np.median(M[near], axis=0)", "np.median(Z[near], axis=0)")]; bads[1] = sol.replace(f"[:{k}]", f"[-{k}:]"); bads = [b for b in bads if after(setup, b, ex) != want]
    return task("k_fixtool", "Repair the map tool", f"This program should put a new customer on an old map: scale with the mean and standard deviation of the **old** rows, find the {k} nearest old rows, and take the median of their places. One line is wrong. Repair it.", setup, rng.choice(bads), [[ex, want, "place is still wrong."]], "Which rows give the scale, which rows are near, and what is the median taken of?", sol)

if __name__ == "__main__":
    import json; selfcheck(json.load(open("meta.json"))["subs"])
