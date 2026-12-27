# Machine Learning lesson 7 (k-nearest neighbours): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m

NP = "import numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
PAIRS = [("patient", "sick", "healthy"), ("payment", "fraud", "normal"), ("machine", "faulty", "fine"), ("email", "spam", "wanted"), ("customer", "leaves", "stays"), ("field", "dry", "wet")]
def cloud(rng, n, p=2, q=True):
    """n points with p columns, labels that depend on the first two, and one new case: all values have 1 decimal."""
    X = [[round(rng.uniform(0, 10), 1) for _ in range(p)] for _ in range(n)]; y = [int(a + b + rng.uniform(-3, 3) > 10) for a, b in (r[:2] for r in X)]
    if len(set(y)) == 1: y[0] = 1 - y[0]
    return NP + f"X = np.array({X})\ny = np.array({y})" + (f"\nnew = np.array({[round(rng.uniform(2, 8), 1) for _ in range(p)]})" if q else "")
D = "np.sqrt(((X - new) ** 2).sum(axis=1))"
LOO1 = "(lambda A: float((y[(lambda d: d + np.diag(np.full(len(A), np.inf)))(((A[:, None] - A[None]) ** 2).sum(axis=2)).argmin(axis=1)] == y).mean()))"

# ---------------- multiple choice ----------------
@mcq_t("near")
def m_euclid(rng):
    a, b, c = rng.choice([(3, 4, 5), (6, 8, 10), (5, 12, 13), (8, 15, 17), (9, 12, 15)]); x, y = rng.randint(1, 9), rng.randint(1, 9)
    return finish(rng, "m_euclid", f"What is the Euclidean distance between ({x}, {y}) and ({x + a}, {y + b})?", "", f"{c}", [f"{a + b}", f"{c * c}", f"{(a + b) / 2:g}"], f"√({a}² + {b}²) = √{c * c} = {c}.")
@mcq_t("near")
def m_vote(rng):
    t, p, n = rng.choice(PAIRS); k = rng.choice([3, 5]); maj = rng.choice([p, n]); oth = n if maj == p else p
    first = [maj] * (k // 2 + 1) + [oth] * (k // 2); rng.shuffle(first); rest = [oth] * 4 + [maj]; rng.shuffle(rest)
    return finish(rng, "m_vote", f"The labels of the known cases, from nearest to farthest, are: {', '.join(first + rest)}. What does k-NN with k = {k} predict for the new {t}?", "", maj.capitalize(),
                  [oth.capitalize(), "It is a tie", "It cannot be decided"], f"Only the first {k} count: {first.count(maj)} of them are “{maj}”.")
@mcq_t("near")
def m_share(rng):
    t, p, n = rng.choice(PAIRS); k = rng.choice([10, 20, 25]); m = rng.randint(6, 12) * k // 20; s = m / k; up = rng.random() < .5; th = round(s - .1 if up else s + .15, 2)
    a, b = f"Flagged: the share {s:.2f} reaches the threshold", f"Not flagged: the share {s:.2f} is below the threshold"
    return finish(rng, "m_share", f"With k = {k}, {m} neighbours of a new {t} are “{p}”. A case is flagged when the share is at least {th}. What happens?", "", a if up else b,
                  [b if up else a, "Not flagged, since fewer than half of the neighbours agree" if up else "Flagged, since at least one of the neighbours has this label", f"It cannot be decided, because k-NN gives a label but no share"], f"The share is {m} / {k} = {s:.2f}. Compare it with {th}.")
@mcq_t("near")
def m_lazy(rng):
    n = rng.randrange(2000, 90000, 1000); p = rng.randint(4, 30)
    return finish(rng, "m_lazy", f"You fit k-NN on {n:,} rows with {p} features. What has the model learned after `fit`?", "", rng.choice(["No weights: it has stored the rows", "Nothing new: the rows are simply kept"]),
                  [f"One weight for each of the {p} features", "The best number of neighbours for this data", "A straight border between the classes"], "k-NN is a lazy learner: it keeps the cases and works at prediction time. k is chosen by you.")
@mcq_t("distance")
def m_manh(rng):
    g = [rng.randint(1, 9) for _ in range(3)]; s = [rng.choice([-1, 1]) for _ in g]; a = [rng.randint(10, 20) for _ in g]; b = [x + i * j for x, i, j in zip(a, g, s)]
    return finish(rng, "m_manh", f"What is the Manhattan distance between ({a[0]}, {a[1]}, {a[2]}) and ({b[0]}, {b[1]}, {b[2]})?", "", f"{sum(g)}", [f"{_m.sqrt(sum(x * x for x in g)):.2f}", f"{sum(x * x for x in g)}", f"{sum(g) + max(g)}"], f"Add the absolute gaps: {g[0]} + {g[1]} + {g[2]}.")
@mcq_t("distance")
def m_scale(rng):
    big, sb, small, ss = rng.choice([("income in euros", 15000, "age in years", 12), ("engine speed in rpm", 400, "vibration in mm/s", 0.5), ("distance in metres", 3000, "number of rooms", 1.2), ("weight in grams", 9000, "height in metres", 0.1)])
    return finish(rng, "m_scale", f"A table has {big} (standard deviation {sb:,}) and {small} (standard deviation {ss}). You run k-NN without scaling. What happens?", "", f"The {big.split(' in')[0]} decides almost alone",
                  ["Both features count about equally, since k-NN weights them", f"The {small.split(' in')[0]} decides almost alone", "The model stops with an error"], "The feature with the largest spread makes up nearly all of the distance.")
@mcq_t("distance")
def m_cos(rng):
    a = rng.sample(range(1, 7), 3); f = rng.choice([3, 5, 10]); b = [f * x for x in a]; w = rng.choice(["baskets", "word counts", "playlists"])
    return finish(rng, "m_cos", f"Two {w} are {a} and {b}. What is their cosine distance?", "", "0", ["1", f"{1 - 1 / f:.2f}", f"{_m.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))):.2f}"], f"The second is {f} times the first. Same proportions, same direction, distance 0.")
@mcq_t("distance")
def m_mixed(rng):
    r = rng.choice([10, 20, 50]); g = rng.choice([.1, .2, .4, .6]); c = [rng.random() < .5 for _ in range(3)]
    if len(set(c)) == 1: c[0] = not c[0]
    d = (g + sum(c)) / 4; nm = ["fuel type", "colour", "gearbox"]
    return finish(rng, "m_mixed", f"Two cars differ by {g * r:g} in age, and the range of age in the table is {r}. " + ", ".join(f"{a}: {'different' if x else 'equal'}" for a, x in zip(nm, c)) + ". What is the Gower distance (the mean of the four gaps)?", "",
                  f"{d:.3f}", [f"{(g * r + sum(c)) / 4:.3f}", f"{g + sum(c):.3f}", f"{(g + 3 - sum(c)) / 4:.3f}"], f"({g:g} + {sum(c)}) / 4 = {d:.3f}. A number gives gap ÷ range, a category gives 0 or 1.")
@mcq_t("distance")
def m_leak(rng):
    s, w = rng.choice([("the scaler", "mean and spread"), ("a min-max scaler", "minimum and maximum"), ("a robust scaler", "median and quartiles")])
    return finish(rng, "m_leak", f"Where should {s} get its {w} for a k-NN model?", "", "From the training rows", ["From all rows, so that both sets have exactly the same scale", "From the test rows", "From each new case on its own"], "Anything learned from data belongs to the training rows. New rows are changed with the same numbers.")
@mcq_t("k")
def m_k1(rng):
    v = rng.randint(68, 84); w = rng.choice(["a loan model", "a crop model", "a triage model"])
    return finish(rng, "m_k1", f"For {w}, k-NN with k = 1 is right for 100% of the training rows and {v}% of the validation rows. What is the best explanation?", "", "Each training row finds itself",
                  ["The validation rows contain more wrong labels than usual", "The model underfits, so k has to be made smaller", "The features were scaled twice"], "The nearest neighbour of a training row is the row itself. This says nothing about new rows.")
@mcq_t("k")
def m_kbig(rng):
    a = rng.randrange(120, 400, 10); b = rng.randrange(30, 110, 10); t, p, n = rng.choice(PAIRS); d = rng.choice([True, False]); A, B = (p, n) if d else (n, p)
    return finish(rng, "m_kbig", f"The training data has {a} cases labelled “{A}” and {b} labelled “{B}”. What does k-NN with k = {a + b} and equal votes predict?", "", f"“{A}” for every case", [f"“{B}” for every case", f"“{A}” for about {b / (a + b):.0%} of the cases", "The label of the nearest case"], "All cases vote each time, so the larger class always wins.")
@mcq_t("k")
def m_pick(rng):
    b = round(rng.uniform(.74, .88), 2); ks = rng.choice([(1, 15, 201), (1, 25, 301), (3, 21, 251)]); s = [(1.0 if ks[0] == 1 else round(b + .09, 2), round(b - .07, 2)), (round(b + .02, 2), b), (round(b - .07, 2), round(b - .08, 2))]
    return finish(rng, "m_pick", "Accuracy (training, validation): " + "; ".join(f"k = {k}: {x:.2f}, {y:.2f}" for k, (x, y) in zip(ks, s)) + ". Which k do you choose?", "", f"k = {ks[1]}", [f"k = {ks[0]}", f"k = {ks[2]}", "Any of them"], "Compare the validation scores. The training score rewards a small k that copies noise.")
@mcq_t("k")
def m_weight(rng):
    d = rng.choice([1, 2]); f = rng.choice([1.5, 3, 4]); e = d * f; t, p, n = rng.choice(PAIRS); near, far = 1 / d, 2 / e; win = p if near > far else n
    return finish(rng, "m_weight", f"Three neighbours: “{p}” at distance {d}, “{n}” at {e:g} and “{n}” at {e:g}. Votes have weight 1 ÷ distance. What is the result of the weighted vote?", "", f"“{win}”, by {max(near, far):.2f} to {min(near, far):.2f}",
                  [f"“{n if win == p else p}”, by {max(near, far):.2f} to {min(near, far):.2f}", "Neither, because the weights are equal", f"“{n}”, by 2 votes to 1"], f"“{p}” has 1/{d} = {near:.2f}. “{n}” has 2 × 1/{e:g} = {far:.2f}.")
@mcq_t("space")
def m_side(rng):
    p = rng.choice([2, 3, 5, 10, 20]); s = rng.choice([.01, .05, .1]); v = s ** (1 / p)
    return finish(rng, "m_side", f"Cases are spread evenly over {p} features from 0 to 1. A box should hold {s:.0%} of them. How long is its side?", "", f"{v:.2f}", [f"{s / p:.4f}", f"{min(s * p, .97) + (.01 if abs(min(s * p, .97) - v) < .006 else 0):.2f}", f"{1 - v + (.03 if abs(1 - 2 * v) < .006 else 0):.3f}"], f"The side is {s} to the power 1/{p} = {v:.2f}.")
@mcq_t("space")
def m_noise(rng):
    m = rng.choice([30, 60, 100, 200]); w = rng.choice(["random sensor values", "columns of random numbers", "codes that have nothing to do with the outcome"])
    return finish(rng, "m_noise", f"Someone adds {m} scaled columns to 4 useful ones. The new columns are {w}. What do you expect from k-NN?", "", "Its accuracy on new cases falls", ["Its accuracy stays the same, since useless columns get weight zero", "Its accuracy rises with each column", "It ignores columns that do not help"], "k-NN has no weights. Every scaled column counts fully in the distance.")
@mcq_t("space")
def m_contrast(rng):
    a, b = rng.choice([(2, .02), (3, .05)]), rng.choice([(60, .62), (100, .7), (200, .77)])
    return finish(rng, "m_contrast", f"Nearest distance ÷ farthest distance is {a[1]} for table A and {b[1]} for table B. Where are the neighbours more informative?", "", "Table A: some cases are really near", ["Table B: the ratio is higher, so the cases are more similar", "Equally in both tables", "Table B: its nearest case is farther"], "In B all cases are about equally far, so the nearest is hardly more similar than the rest.")
@mcq_t("space")
def m_select(rng):
    m = rng.choice([5, 8, 10]); f = rng.choice([5, 10])
    return finish(rng, "m_select", f"You want to keep the {m} most useful columns for k-NN and to check the result with {f}-fold cross-validation. When do you select them?", "", "Inside each fold, on its training part", ["Once before the folds, with all rows and all their labels", "After the test, with the test rows", f"Once, on the fold with the best score"], "Selection uses the labels, so it is part of the training and belongs in the pipeline.")
@mcq_t("work")
def m_reg(rng):
    k = 3; v = [rng.randrange(120, 400, 10) for _ in range(5)]
    while len({round(sum(v[:3]) / 3, 1), round(sum(v) / 5, 1), sorted(v[:3])[1], v[0]}) < 4: v = [rng.randrange(120, 400, 10) for _ in range(5)]
    return finish(rng, "m_reg", f"The prices of the nearest homes, from near to far, are {', '.join(map(str, v))}. What does k-NN regression with k = 3 and equal weights give?", "", f"{sum(v[:3]) / 3:.1f}", [f"{sum(v) / 5:.1f}", f"{sorted(v[:3])[1]:.1f}", f"{v[0]:.1f}"], f"The mean of the first three: ({v[0]} + {v[1]} + {v[2]}) / 3.")
@mcq_t("work")
def m_extra(rng):
    lo, hi = rng.choice([(40, 180), (25, 210), (60, 320)]); q = hi * rng.choice([2, 3, 4])
    return finish(rng, "m_extra", f"In the training data the outcome lies between {lo} and {hi}. Can k-NN regression ever predict {q}?", "", f"No, never more than {hi}", ["Yes, if the new case is far enough from the others", "Yes, but only with distance weights", f"No, never more than {(lo + hi) // 2}"], "An average of known values, weighted or not, stays between the lowest and the highest.")
@mcq_t("work")
def m_mem(rng):
    n, p = rng.choice([1, 2, 5, 10]), rng.choice([50, 100, 200]); mb = n * p * 8
    return finish(rng, "m_mem", f"A k-NN model stores {n} million rows with {p} features, 8 bytes for each number. How much memory do the features need?", "", f"{mb:,} MB", [f"{mb // 8:,} MB", f"{mb * 10:,} MB", f"{p * 8 // 100 + 1:,} MB"], f"{n},000,000 × {p} × 8 bytes = {mb:,} million bytes.")
@mcq_t("work")
def m_method(rng):
    q, a = rng.choice([("20,000 homes with 3 features, exact answers", "A KD-tree"), ("60 million embeddings of 384 numbers, 95% recall is enough", "Approximate search in cells"), ("800 rows with 90 independent features, exact answers", "Brute force")])
    return finish(rng, "m_method", f"Which search fits best: **{q}**?", "", a, [x for x in ["A KD-tree", "Approximate search in cells", "Brute force", "A search with k = 1 on the test rows"] if x != a], "Trees help with few features. Brute force is fine for small tables. Huge tables with many columns need approximate search.")
@mcq_t("work")
def m_privacy(rng):
    a, b = rng.choice([("A clinic", "a partner clinic"), ("A bank", "a software supplier"), ("A school", "a research group")])
    return finish(rng, "m_privacy", f"{a} wants to send a fitted k-NN model to {b}. What must it know?", "", "The file contains the training rows", ["The file holds only weights, so no person can be recognised", "The file works only with k = 1", "The file must be trained again before each use"], "k-NN stores its training cases, so sharing the model shares the data.")

# ---------------- coding ----------------
@code_t("near")
def k_dist(rng):
    n = rng.randint(5, 7); nm = rng.sample(["Ana", "Ben", "Cem", "Dia", "Eve", "Fay", "Gus", "Hana"], n); setup = cloud(rng, n) + f"\nnames = {nm}"
    return task("k_dist", "Distances to a new case", "Set `d` to a list with the Euclidean distance from `new` to each row of `X`, rounded to 2. Set `nearest` to the name of the nearest person. `names` is in the order of the rows.", setup, "d = \nnearest = ",
                [["[float(v) for v in d]", ev(setup, f"[float(v) for v in {D}.round(2)]"), "d is wrong."], ["str(nearest)", ev(setup, f"names[int({D}.argmin())]"), "nearest is wrong."]], "np.sqrt(((X - new) ** 2).sum(axis=1))", "dist = np.sqrt(((X - new) ** 2).sum(axis=1))\nd = dist.round(2).tolist()\nnearest = names[dist.argmin()]")
@code_t("near")
def k_vote(rng):
    k = rng.choice([3, 5, 7]); th = rng.choice([.3, .4, .5]); setup = cloud(rng, 14)
    e = f"y[np.argsort({D}, kind='stable')[:{k}]].mean()"
    return task("k_vote", "The share of the neighbours", f"Find the {k} nearest rows to `new` (Euclidean distance; on equal distances the earlier row first). Set `share` to the share of them with label 1, rounded to 3, and `flag` to True if the share is at least {th}.", setup, "share = \nflag = ",
                [["float(share)", ev(setup, f"float(round({e}, 3))"), "share is wrong."], ["bool(flag)", ev(setup, f"bool({e} >= {th})"), "flag is wrong."]], "np.argsort(d, kind='stable')[:k]", f"d = np.sqrt(((X - new) ** 2).sum(axis=1))\nnear = np.argsort(d, kind='stable')[:{k}]\nshare = round(float(y[near].mean()), 3)\nflag = bool(y[near].mean() >= {th})")
@code_t("near")
def k_fit(rng):
    k = rng.choice([3, 5, 9, 15]); s = rng.randint(1, 9999); cut = rng.choice([70, 80])
    setup = NP + f"from sklearn.neighbors import KNeighborsClassifier\nrng = np.random.default_rng({s})\nX = rng.normal(size=(120, 2))\ny = (X[:, 0] * X[:, 1] + rng.normal(0, 0.3, 120) > 0).astype(int)"
    m = f"KNeighborsClassifier({k}).fit(X[:{cut}], y[:{cut}]).score(X[{cut}:], y[{cut}:])"; b = f"(y[{cut}:] == int(y[:{cut}].mean() > 0.5)).mean()"
    return task("k_fit", "Neighbours against a baseline", f"Fit a `KNeighborsClassifier` with {k} neighbours on the first {cut} rows. Set `acc` to its accuracy on the other rows. Set `base` to the accuracy on the other rows of always predicting 1 if more than half of the training labels are 1, and 0 otherwise. Round both to 3.", setup, "acc = \nbase = ",
                [["float(acc)", ev(setup, f"float(round({m}, 3))"), "acc is wrong."], ["float(base)", ev(setup, f"float(round({b}, 3))"), "base is wrong: the common label comes from the training rows."]], f"KNeighborsClassifier(n_neighbors={k}).fit(X[:{cut}], y[:{cut}])",
                f"model = KNeighborsClassifier(n_neighbors={k}).fit(X[:{cut}], y[:{cut}])\nacc = round(float(model.score(X[{cut}:], y[{cut}:])), 3)\ncommon = int(y[:{cut}].mean() > 0.5)\nbase = round(float((y[{cut}:] == common).mean()), 3)")
@code_t("distance")
def k_scale(rng):
    n = rng.randint(8, 11); a = [rng.randrange(18000, 90000, 100) for _ in range(n)]; b = [rng.randint(20, 75) for _ in range(n)]
    setup = NP + f"X = np.array({[list(t) for t in zip(a, b)]})      # income, age\nnew = np.array([{rng.randrange(30000, 70000, 100)}, {rng.randint(25, 70)}])"
    e = "np.sqrt((((X - new) / X.std(axis=0)) ** 2).sum(axis=1))"
    return task("k_scale", "Before and after scaling", "Set `raw` to the position of the row nearest to `new` with the raw values. Set `fair` to the position of the nearest row after every column is divided by its standard deviation in `X` (`np.std` default), and `d_fair` to that distance, rounded to 3. On equal distances take the earlier row.", setup, "raw = \nfair = \nd_fair = ",
                [["int(raw)", ev(setup, f"int({D}.argmin())"), "raw is wrong."], ["int(fair)", ev(setup, f"int({e}.argmin())"), "fair is wrong."], ["float(d_fair)", ev(setup, f"float(round({e}.min(), 3))"), "d_fair is wrong."]], "((X - new) / X.std(axis=0)) ** 2",
                "raw = int(np.sqrt(((X - new) ** 2).sum(axis=1)).argmin())\nd = np.sqrt((((X - new) / X.std(axis=0)) ** 2).sum(axis=1))\nfair = int(d.argmin())\nd_fair = round(float(d.min()), 3)")
@code_t("distance")
def k_metrics(rng):
    n = 4; a = [rng.randint(1, 6) for _ in range(n)]; b = [x * rng.choice([4, 5]) + rng.randint(0, 3) for x in a]; c = [max(0, x + rng.randint(-3, 3)) for x in a]; c[0] += 1
    setup = NP + f"goods = ['bread', 'milk', 'fruit', 'fish']\na = np.array({a})\nb = np.array({b})\nc = np.array({c})"
    f = "(lambda u, v: float(round(1 - u @ v / np.sqrt((u @ u) * (v @ v)), 4)) + 0.0)"
    return task("k_metrics", "Size or taste?", "Three customers' baskets are `a`, `b` and `c`. Set `manhattan` to the list of the Manhattan distances a–b and a–c. Set `cosine` to the list of the cosine distances a–b and a–c, rounded to 4.", setup, "manhattan = \ncosine = ",
                [["[int(v) for v in manhattan]", ev(setup, "[int(abs(a - b).sum()), int(abs(a - c).sum())]"), "manhattan is wrong."], ["[abs(float(v)) for v in cosine]", ev(setup, f"[abs({f}(a, b)), abs({f}(a, c))]"), "cosine is wrong."]], "1 - u @ v / np.sqrt((u @ u) * (v @ v))",
                "manhattan = [int(np.abs(a - o).sum()) for o in (b, c)]\ncosine = [round(float(1 - a @ o / np.sqrt((a @ a) * (o @ o))), 4) for o in (b, c)]")
@code_t("distance")
def k_mixed(rng):
    n = rng.randint(5, 7); km = rng.sample(range(10, 200), n); age = rng.sample(range(1, 14), n); fu = [rng.choice(["petrol", "diesel", "electric"]) for _ in range(n)]
    setup = NP + f"import pandas as pd\ncars = pd.DataFrame({{'km': {km}, 'age': {age}, 'fuel': {fu}}})\nnew = {{'km': {rng.randint(min(km), max(km))}, 'age': {rng.randint(min(age), max(age))}, 'fuel': '{rng.choice(fu)}'}}"
    e = "((cars.km - new['km']).abs() / (cars.km.max() - cars.km.min()) + (cars.age - new['age']).abs() / (cars.age.max() - cars.age.min()) + (cars.fuel != new['fuel'])) / 3"
    return task("k_mixed", "Numbers and categories together", "For each car, calculate three gaps to `new`: for `km` and `age` the absolute difference ÷ the range of the column in `cars`, and for `fuel` 0 if equal and 1 if different. Set `d` to the list of the means of the three gaps, rounded to 3, and `nearest` to the index of the smallest one (before rounding; the earlier car on a tie).", setup, "d = \nnearest = ",
                [["[float(v) for v in d]", ev(setup, f"[float(v) for v in ({e}).round(3)]"), "d is wrong."], ["int(nearest)", ev(setup, f"int(({e}).idxmin())"), "nearest is wrong."]], "(cars['fuel'] != new['fuel']).astype(float)",
                "gaps = (cars['fuel'] != new['fuel']).astype(float)\nfor c in ['km', 'age']:\n    gaps = gaps + (cars[c] - new[c]).abs() / (cars[c].max() - cars[c].min())\nmean = gaps / 3\nd = mean.round(3).tolist()\nnearest = int(mean.idxmin())")
@code_t("k")
def k_choose(rng):
    ks = rng.sample([1, 3, 5, 9, 15, 25, 45, 85], 5); v = [round(rng.uniform(.70, .85), 3) for _ in ks]; i, j = rng.sample(range(5), 2); v[i] = v[j] = .861
    setup = f"scores = {dict(zip(ks, v))}      # k: validation accuracy"
    return task("k_choose", "Choose k and break the tie", "Set `best` to the k with the highest validation accuracy. If several are equal, take the **largest** k, because it gives the smoother border. Set `close` to the sorted list of every k whose accuracy is within 0.03 of the best one (use the difference rounded to 3).", setup, "best = \nclose = ",
                [["int(best)", max(ks[i], ks[j]), "best is wrong."], ["[int(k) for k in close]", sorted(k for k, s in zip(ks, v) if round(.861 - s, 3) <= .03), "close is wrong."]], "max(scores, key=lambda k: (scores[k], k))",
                "best = max(scores, key=lambda k: (scores[k], k))\nclose = sorted(k for k, s in scores.items() if round(scores[best] - s, 3) <= 0.03)")
@code_t("k")
def k_weighted(rng):
    k = rng.choice([3, 5]); setup = cloud(rng, 10)
    setup += f"\nd = np.sqrt(((X - new) ** 2).sum(axis=1)) + 0.05      # already calculated, never zero\nk = {k}"
    e = "(lambda i: float(round((y[i] / d[i]).sum() / (1 / d[i]).sum(), 3)))(np.argsort(d, kind='stable')[:k])"
    return task("k_weighted", "Near neighbours count more", "Take the `k` nearest rows (use `np.argsort(d, kind='stable')`). Set `plain` to the share of label 1 among them and `weighted` to the share with weights 1 ÷ distance. Round both to 3.", setup, "plain = \nweighted = ",
                [["float(plain)", ev(setup, "float(round(y[np.argsort(d, kind='stable')[:k]].mean(), 3))"), "plain is wrong."], ["float(weighted)", ev(setup, e), "weighted is wrong."]], "(w * y[i]).sum() / w.sum()", "i = np.argsort(d, kind='stable')[:k]\nw = 1 / d[i]\nplain = round(float(y[i].mean()), 3)\nweighted = round(float((w * y[i]).sum() / w.sum()), 3)")
@code_t("k")
def k_loo(rng):
    setup = cloud(rng, rng.randint(10, 14), q=False)
    return task("k_loo", "Leave one out with k = 1", "For each row, find its nearest **other** row (Euclidean; the earlier row on a tie) and compare the labels. Set `acc` to the share of rows whose nearest other row has the same label, rounded to 3. Set `wrong` to the list of positions where the labels differ.", setup, "acc = \nwrong = ",
                [["float(acc)", ev(setup, f"round({LOO1}(X), 3)"), "acc is wrong: a row must not find itself."], ["[int(i) for i in wrong]", ev(setup, "[i for i in range(len(X)) if y[min((j for j in range(len(X)) if j != i), key=lambda j: (((X[i] - X[j]) ** 2).sum(), j))] != y[i]]"), "wrong is wrong."]],
                "d[i] = np.inf hides the row from itself", "wrong = []\nfor i in range(len(X)):\n    d = ((X - X[i]) ** 2).sum(axis=1)\n    d[i] = np.inf\n    if y[d.argmin()] != y[i]:\n        wrong.append(i)\nacc = round(1 - len(wrong) / len(X), 3)")
@code_t("space")
def k_side(rng):
    ps = sorted(rng.sample([1, 2, 3, 4, 5, 8, 10, 15, 20, 30, 50], 4)); s = rng.choice([.01, .02, .05, .1]); lim = rng.choice([.3, .4, .5])
    return task("k_side", "How large is the neighbourhood?", f"Cases are spread evenly from 0 to 1 in every feature. Set `sides` to a dictionary from each number of features p in `ps` to the side of a box that holds the share `s` of the cases, s^(1/p), rounded to 3. Set `limit` to the largest p in `ps` whose side, before rounding, is below {lim}, or `None` if there is none.", f"ps = {ps}\ns = {s}", "sides = \nlimit = 0",
                [["{str(k): float(v) for k, v in sides.items()}", {str(p): round(s ** (1 / p), 3) for p in ps}, "sides is wrong."], ["limit", max((p for p in ps if s ** (1 / p) < lim), default=None), "limit is wrong."]], "s ** (1 / p)", f"sides = {{p: round(s ** (1 / p), 3) for p in ps}}\nlimit = max((p for p in ps if s ** (1 / p) < {lim}), default=None)")
@code_t("space")
def k_ratio(rng):
    a, b = rng.choice([2, 3]), rng.choice([40, 80, 150]); s = rng.randint(1, 9999)
    setup = NP + f"rng = np.random.default_rng({s})\nfew, q_few = rng.random((300, {a})), rng.random({a})\nmany, q_many = rng.random((300, {b})), rng.random({b})"
    f = "(lambda X, q: (lambda d: float(round(d.min() / d.max(), 3)))(np.sqrt(((X - q) ** 2).sum(axis=1))))"
    return task("k_ratio", "Is anybody near?", "Write `contrast(X, q)`: return the smallest Euclidean distance from `q` to a row of `X`, divided by the largest one, rounded to 3. Then set `r_few` and `r_many` for the two tables.", setup, "def contrast(X, q):\n    pass\n\nr_few = contrast(few, q_few)\nr_many = contrast(many, q_many)",
                [["float(r_few)", ev(setup, f"{f}(few, q_few)"), "r_few is wrong."], ["float(r_many)", ev(setup, f"{f}(many, q_many)"), "r_many is wrong."], ["float(contrast(np.array([[0, 3], [4, 0], [0, 10]]), np.array([0, 0])))", .3, "contrast is wrong on a small table."]], "d.min() / d.max()",
                "def contrast(X, q):\n    d = np.sqrt(((X - q) ** 2).sum(axis=1))\n    return round(float(d.min() / d.max()), 3)\n\nr_few = contrast(few, q_few)\nr_many = contrast(many, q_many)")
@code_t("space")
def k_drop(rng):
    s = rng.randint(1, 9999); p = rng.choice([4, 5])
    setup = NP + f"rng = np.random.default_rng({s})\nX = rng.normal(size=(60, {p}))\nX[:, {rng.randrange(p)}] *= 3\ny = (X[:, 0] + X[:, 1] > 0).astype(int)\ndef acc(A):                      # k = 1, leaving each row out in turn\n    d = ((A[:, None] - A[None]) ** 2).sum(axis=2)\n    np.fill_diagonal(d, np.inf)\n    return float((y[d.argmin(axis=1)] == y).mean())"
    e = f"[acc(np.delete(X, j, axis=1)) for j in range({p})]"
    return task("k_drop", "Which column should go?", "`acc(A)` gives the accuracy of one neighbour on the table `A`. Set `scores` to the list of accuracies after leaving out each column of `X` in turn, rounded to 3. Set `drop` to the position of the column whose removal gives the best accuracy (the first one on a tie), or to -1 if no removal beats `acc(X)`.", setup, "scores = \ndrop = ",
                [["[float(v) for v in scores]", ev(setup, f"[round(v, 3) for v in {e}]"), "scores is wrong."], ["int(drop)", ev(setup, f"(lambda v: int(np.argmax(v)) if max(v) > acc(X) else -1)({e})"), "drop is wrong."]], "np.delete(X, j, axis=1)",
                "raw = [acc(np.delete(X, j, axis=1)) for j in range(X.shape[1])]\nscores = [round(v, 3) for v in raw]\ndrop = int(np.argmax(raw)) if max(raw) > acc(X) else -1")
@code_t("work")
def k_reg(rng):
    n = 9; size = rng.sample(range(35, 140), n); price = [round(60 + 3 * s + rng.randint(-25, 25)) for s in size]; qs = [rng.randint(45, 120) for _ in range(3)]; k = rng.choice([2, 3, 4]); real = [round(60 + 3 * q + rng.randint(-25, 25)) for q in qs]
    setup = NP + f"size = np.array({size})\nprice = np.array({price})\nnew_sizes = {qs}\nreal_prices = {real}"
    g = f"[float(price[np.argsort(abs(size - q), kind='stable')[:{k}]].mean()) for q in new_sizes]"
    return task("k_reg", "Prices from similar homes", f"For each value in `new_sizes`, predict the mean price of the {k} homes with the nearest size (the earlier home on a tie). Set `pred` to the list of predictions, rounded to 1, and `mae` to the mean absolute error against `real_prices`, from the unrounded predictions, rounded to 2.", setup, "pred = \nmae = ",
                [["[float(v) for v in pred]", ev(setup, f"[round(v, 1) for v in {g}]"), "pred is wrong."], ["float(mae)", ev(setup, f"round(float(np.mean([abs(a - b) for a, b in zip({g}, real_prices)])), 2)"), "mae is wrong."]], f"np.argsort(np.abs(size - q), kind='stable')[:{k}]",
                f"raw = [float(price[np.argsort(np.abs(size - q), kind='stable')[:{k}]].mean()) for q in new_sizes]\npred = [round(v, 1) for v in raw]\nmae = round(float(np.mean([abs(a - b) for a, b in zip(raw, real_prices)])), 2)")
@code_t("work")
def k_search(rng):
    t = rng.sample(["reset password", "change address", "refund rules", "delivery times", "cancel order", "gift cards", "opening hours", "size guide"], 6); V = [[round(rng.uniform(-1, 1), 2) for _ in range(3)] for _ in t]; k = rng.choice([2, 3])
    setup = NP + f"titles = {t}\nV = np.array({V})      # one invented embedding for each article\nq = np.array({[round(rng.uniform(-1, 1) or .3, 2) or .3 for _ in range(3)]})"
    e = "(V @ q / np.sqrt((V ** 2).sum(axis=1) * (q @ q)))"
    return task("k_search", "Find the right help article", f"Set `similarity` to the list of cosine similarities between the question `q` and each row of `V`: the sum of products ÷ the product of the two lengths, rounded to 3. Set `top` to the titles of the {k} most similar articles, best first.", setup, "similarity = \ntop = ",
                [["[float(v) + 0.0 for v in similarity]", ev(setup, f"[float(v) + 0.0 for v in {e}.round(3)]"), "similarity is wrong."], ["list(top)", ev(setup, f"[titles[i] for i in np.argsort(-{e})[:{k}]]"), "top is wrong."]], "np.sqrt((V ** 2).sum(axis=1)) gives the length of each row",
                f"s = V @ q / (np.sqrt((V ** 2).sum(axis=1)) * np.sqrt(q @ q))\nsimilarity = s.round(3).tolist()\ntop = [titles[i] for i in np.argsort(-s)[:{k}]]")
@code_t("work")
def k_recall(rng):
    k = rng.choice([5, 8, 10]); ids = rng.sample(range(100, 999), 30); T, F = [], []
    for i in range(3): true = rng.sample(ids, k); m = rng.randint(k // 2, k); T.append(true); F.append(rng.sample(true[:m] + [x for x in ids if x not in true][:k - m], k))
    n = rng.choice([100000, 500000]); w = [rng.randrange(2000, 30000, 100) for _ in range(3)]
    setup = f"true = {T}\nfound = {F}\nn = {n}                       # rows in the table\ncompared = {w}     # rows compared for each question"
    r = sum(len(set(a) & set(b)) for a, b in zip(T, F)) / (3 * k)
    return task("k_recall", "How good is the fast search?", f"For three questions, `true` holds the {k} real nearest rows and `found` the rows that an approximate search returned. Set `recall` to the share of all true neighbours that were found, rounded to 3. Set `work` to the mean of `compared` as a percentage of `n`, rounded to 2.", setup, "recall = \nwork = ",
                [["float(recall)", round(r, 3), "recall is wrong."], ["float(work)", round(sum(w) / 3 / n * 100, 2), "work is wrong."]], "len(set(a) & set(b))", "hits = sum(len(set(a) & set(b)) for a, b in zip(true, found))\nrecall = round(hits / sum(len(a) for a in true), 3)\nwork = round(sum(compared) / len(compared) / n * 100, 2)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
