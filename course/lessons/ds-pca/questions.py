# Data Science lesson 9 (principal component analysis): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
NP = "import numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
PAIRS = [("weight", "waist"), ("systolic", "diastolic"), ("height", "arm length"), ("visits", "orders"), ("rooms", "floor area")]
def cloud(rng, p=2, n=None):
    """Whole-number columns that share one hidden fact, so the first component is clear."""
    n = n or rng.randint(7, 9); t = rng.sample(range(-9, 10), n); sg = [1] + [rng.choice([1, 1, -1]) for _ in range(p - 1)]
    base = [rng.choice([50, 60, 80, 100]) for _ in range(p)]; k = [rng.choice([1, 2, 3]) for _ in range(p)]
    return [[base[j] + sg[j] * k[j] * t[i] + rng.randint(-3 - j, 3 + j) for j in range(p)] for i in range(n)]
def arr(X, name="X"): return f"{name} = np.array({X})"
FIT = "Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)\nvalues, V = np.linalg.eigh(np.cov(Z, rowvar=False))\nvalues, V = values[::-1], V[:, ::-1]\nV = V * np.sign(V[np.abs(V).argmax(axis=0), range(V.shape[1])])\n"
def shares(rng, p):
    """Eigenvalue shares in whole percent, falling, adding to 100."""
    while True:
        w = sorted((rng.randint(2, 60) for _ in range(p)), reverse=True); s = sum(w); q = [round(100 * x / s) for x in w]
        if sum(q) == 100 and len(set(q)) == p: return q

# ---------------- multiple choice ----------------
@mcq_t("cov")
def m_sign(rng):
    a, b = rng.choice(PAIRS); up = rng.random() < 0.5
    return finish(rng, "m_sign", f"When {a} is above its average, {b} is usually {'above' if up else 'below'} its own average. What is the covariance?", "", "Positive" if up else "Negative", ["Negative" if up else "Positive", "Exactly zero", "Always between −1 and 1"], "The products of the two deviations are mostly " + ("positive." if up else "negative."))
@mcq_t("cov")
def m_units(rng):
    s = rng.choice([("age in years", "income in rupees", "Income"), ("height in metres", "steps per day", "Steps per day"), ("temperature in °C", "blood cells per litre", "The blood cell count")]); a, b, r = s
    o = {"Income": "Age", "Steps per day": "Height", "The blood cell count": "Temperature"}[r]
    return finish(rng, "m_units", f"PCA is run on {a} and {b}, without standardising. What decides the first component?", "", r, [o, "Both equally", "Neither: PCA ignores units"], "The column with the largest variance in raw units wins. Standardise first.")
@mcq_t("cov")
def m_diag(rng):
    a, b = rng.choice(PAIRS); va, vb = rng.sample(range(4, 40), 2); c = rng.randint(1, 3)
    return finish(rng, "m_diag", f"In this covariance matrix, what is the variance of {b}?", f"            {a}  {b}\n{a:11} {va}  {c}\n{b:11} {c}  {vb}", f"{vb}", [f"{va}", f"{c}", f"{va + vb}"], "Variances are on the diagonal, in the same order as the columns.")
@mcq_t("cov")
def m_corr(rng):
    sa, sb = rng.choice([(2, 5), (4, 5), (3, 10), (2, 10)]); r = rng.choice([0.5, 0.6, 0.8, -0.4]); c = round(r * sa * sb, 2)
    return finish(rng, "m_corr", f"Two columns have standard deviations {sa} and {sb} and covariance {c:g}. What is their correlation?", "", f"{c / (sa * sb):g}", [f"{c / (sa + sb):.3g}", f"{c / (sa * sb) ** 2:.3g}", f"{c:g}"], "Divide the covariance by both standard deviations.")
@mcq_t("directions")
def m_score(rng):
    x, y = rng.sample(range(-4, 6), 2); a, b = rng.choice([(0.6, 0.8), (0.8, 0.6), (0.6, -0.8), (0.8, -0.6)]); f = lambda v: f"{round(v, 2):g}"; r = f(x * a + y * b)
    w = [f(x * b + y * a), f(x + y), f(x * a - y * b), f((x + y) * (a + b)), f(x * a)]
    return finish(rng, "m_score", f"A centred point is ({x}, {y}) and the direction is ({a}, {b}). What is its score?", "", r, [v for v in w if v != r], "Multiply each value by its weight and add.")
@mcq_t("directions")
def m_first(rng):
    n = rng.choice([5, 12, 30])
    return finish(rng, "m_first", f"With {n} columns, what is the first principal component?", "", "The direction along which the data varies most", [f"The most variable of the {n} original columns", "The column that best predicts the outcome", "The direction that passes through most of the points"], "It is a direction, a mix of all columns, chosen for the largest variance.")
@mcq_t("directions")
def m_total(rng):
    a, b = rng.randint(4, 9), rng.randint(1, 3); f = round(rng.uniform(a + 0.2, a + b - 0.2), 1)
    return finish(rng, "m_total", f"Two columns have variances {a} and {b}. The first component has variance {f}. What does the second have?", "", f"{a + b - f:.1f}", [f"{b}", f"{f - b:.1f}", f"{a + b}"], "The components' variances add up to the total variance of the columns.")
@mcq_t("directions")
def m_unc(rng):
    i, j = sorted(rng.sample([1, 2, 3, 4], 2))
    return finish(rng, "m_unc", f"What is the correlation between the scores on component {i} and component {j}, in the data used to fit them?", "", "0", ["1", "−1", "It depends on the units"], "Scores on different components are uncorrelated.")
@mcq_t("compute")
def m_eig2(rng):
    r = rng.choice([0.2, 0.4, 0.6, 0.7, 0.9])
    return finish(rng, "m_eig2", f"Two standardised columns have correlation {r}. What share of the variation does the first component hold?", "", f"{(1 + r) / 2:.0%}", [f"{r:.0%}", f"{(1 - r) / 2:.0%}", "100%"], f"The eigenvalues are {1 + r:.1f} and {1 - r:.1f}, which add to 2.")
@mcq_t("compute")
def m_eigh(rng):
    v = sorted(rng.sample([0.1, 0.2, 0.4, 0.5, 0.7, 0.9], 2)); v.append(round(3 - sum(v), 1)); i = rng.choice(["values, vectors = np.linalg.eigh(C)"])
    return finish(rng, "m_eigh", f"`values` is {v}. Which expression gives the first principal component?", i, "vectors[:, 2]", ["vectors[:, 0]", "vectors[2]", "vectors[0]"], "eigh sorts smallest first, and eigenvectors are columns.")
@mcq_t("compute")
def m_flip(rng):
    a, b = rng.choice([(0.8, -0.6), (0.6, 0.8), (0.28, 0.96)])
    return finish(rng, "m_flip", f"One program gives the first component as ({a}, {b}), another as ({-a}, {-b}). What is going on?", "", "Both are right: the sign is arbitrary", ["The second program did not centre the data", "The second program sorted the components wrongly", "The two used data with opposite correlations"], "A direction and its opposite are the same line.")
@mcq_t("compute")
def m_sk(rng):
    return finish(rng, "m_sk", "What does scikit-learn's `PCA` do to the columns by itself?", "pca = PCA(n_components=%d).fit(X)" % rng.choice([2, 3, 5]), "Centres them, but does not scale them", ["Centres and scales them", "Scales them, but does not centre them", "Leaves them exactly as they are"], "Use StandardScaler first when the columns have different units.")
@mcq_t("choose")
def m_need(rng):
    q = shares(rng, 5); t = rng.choice([70, 80, 90]); c = [sum(q[:i + 1]) for i in range(5)]; k = next(i for i, x in enumerate(c) if x >= t) + 1
    return finish(rng, "m_need", f"Components explain {', '.join(f'{x}%' for x in q)}. How many are needed to keep at least {t}%?", "", f"{k}", [str(x) for x in (k - 1, k + 1, k + 2, k - 2) if 1 <= x <= 5] + ["6", "7"], f"The running totals are {', '.join(f'{x}%' for x in c)}.")
@mcq_t("choose")
def m_kaiser(rng):
    v = rng.choice([[2.4, 1.4, 0.6, 0.4, 0.2], [2.9, 0.9, 0.6, 0.4, 0.2], [1.9, 1.3, 1.1, 0.5, 0.2], [3.0, 0.8, 0.7, 0.3, 0.2], [2.2, 1.6, 0.5, 0.4, 0.3], [1.6, 1.3, 1.2, 0.6, 0.3]]); k = sum(x > 1 for x in v)
    return finish(rng, "m_kaiser", f"PCA on standardised data gives eigenvalues {', '.join(map(str, v))}. How many does the Kaiser rule keep?", "", f"{k}", [str(x) for x in (1, 2, 3, 4, 5) if x != k], "Keep eigenvalues above 1, the variance of one standardised column.")
@mcq_t("choose")
def m_lost(rng):
    s = rng.choice([72, 80, 85, 93]); k, p = rng.choice([(2, 8), (3, 10), (4, 20)])
    return finish(rng, "m_lost", f"The first {k} of {p} components explain {s}%. You rebuild the data from them. What share of the squared variation is lost?", "", f"{100 - s}%", [f"{s}%", f"{round(100 * (p - k) / p)}%" if round(100 * (p - k) / p) not in (s, 100 - s) else "50%", "0%"], "What is not explained is exactly what is lost.")
@mcq_t("choose")
def m_ratio(rng):
    v = rng.sample([5, 4, 3, 2, 1], 3); v.sort(reverse=True); s = sum(v)
    return finish(rng, "m_ratio", f"The eigenvalues are {v[0]}, {v[1]} and {v[2]}. What is the explained variance ratio of the second component?", "", f"{v[1] / s:.2f}", [f"{v[1] / v[0]:.2f}", f"{(v[0] + v[1]) / s:.2f}", f"{v[1]:.2f}"], f"{v[1]} divided by the sum, {s}.")
@mcq_t("read")
def m_weights(rng):
    a, b, c = rng.choice([("income", "savings", "debt"), ("exercise", "sleep", "smoking"), ("rating", "repeat orders", "complaints")])
    return finish(rng, "m_weights", f"A component has weights +0.6 on {a}, +0.5 on {b} and −0.6 on {c}. Who gets a high score?", "", f"High {a} and {b}, low {c}", [f"High {a}, {b} and {c}", f"Low {a} and {b}, high {c}", "Average on all three"], "A negative weight rewards low values.")
@mcq_t("read")
def m_loading(rng):
    l = rng.choice([0.5, 0.6, 0.7, 0.8, 0.9])
    return finish(rng, "m_loading", f"A standardised column has correlation {l} with the first component. What share of its variance does the component capture?", "", f"{l * l:.0%}", [f"{l:.0%}", f"{1 - l * l:.0%}" if l != 0.7 else "30%", f"{l / 2:.0%}" if l != 0.5 else "50%"], "Square the correlation.")
@mcq_t("read")
def m_new(rng):
    w = rng.choice(["patients", "customers", "sensors"])
    return finish(rng, "m_new", f"New {w} need scores from an existing PCA. How do you standardise them?", "", "With the original data's means and standard deviations", ["With the new data's own means and standard deviations", "Not at all, since the directions already include the scale", "With the means and deviations of both sets joined"], "Everyone must be measured with the same ruler.")
@mcq_t("read")
def m_biplot(rng):
    how, a = rng.choice([("in the same direction", "They are positively correlated"), ("in opposite directions", "They are negatively correlated"), ("at a right angle", "They are nearly uncorrelated")])
    return finish(rng, "m_biplot", f"In a biplot that shows most of the variation, two arrows point {how}. What does this suggest about the columns?", "", a, [x for x in ["They are positively correlated", "They are negatively correlated", "They are nearly uncorrelated", "One causes the other"] if x != a], "The angle between arrows reflects the correlation.")
@mcq_t("read")
def m_when(rng):
    case, a = rng.choice([("The columns are almost uncorrelated", "There is little to compress"), ("Doctors must know which measurement drives the result", "Each component mixes all columns"), ("The goal is to predict an outcome", "PCA never looks at the outcome"), ("The columns are categories coded 1, 2, 3", "The variance of codes has no meaning")])
    return finish(rng, "m_when", f"{case}. Why may PCA be a poor choice?", "", a, [x for x in ["There is little to compress", "Each component mixes all columns", "PCA never looks at the outcome", "The variance of codes has no meaning"] if x != a], "PCA summarises straight-line variation in numeric columns, and nothing else.")

# ---------------- coding ----------------
@code_t("cov")
def k_cov(rng):
    x = [rng.randint(1, 20) for _ in range(6)]; y = [v + rng.randint(-6, 6) for v in x]; s = NP + arr(x, "x") + "\n" + arr(y, "y")
    return task("k_cov", "Covariance by hand", "Set `c` to the covariance of x and y (divide by n − 1) and `r` to their correlation, both rounded to 3.", s, "c = \nr = ", [["float(c)", ev(s, "float(round(np.cov(x, y)[0, 1], 3))"), "c is wrong."], ["float(r)", ev(s, "float(round(np.corrcoef(x, y)[0, 1], 3))"), "r is wrong."]],
                "((x - x.mean()) * (y - y.mean())).sum() / (len(x) - 1)", "c = round(((x - x.mean()) * (y - y.mean())).sum() / (len(x) - 1), 3)\nr = round(np.corrcoef(x, y)[0, 1], 3)")
@code_t("cov")
def k_std(rng):
    s = NP + arr(cloud(rng, 3)); e = "(X - X.mean(axis=0)) / X.std(axis=0, ddof=1)"
    return task("k_std", "Standardise the columns", "Set `Z` to X with every **column** standardised (mean 0, standard deviation 1, ddof=1), and `C` to the covariance matrix of Z.", s, "Z = \nC = ", [["np.round(Z, 6).tolist()", ev(s, f"np.round({e}, 6).tolist()"), "Z is wrong."], ["np.round(C, 6).tolist()", ev(s, f"np.round(np.cov({e}, rowvar=False), 6).tolist()"), "C is wrong. Columns are variables: rowvar=False."]],
                "X.mean(axis=0), X.std(axis=0, ddof=1), np.cov(Z, rowvar=False)", f"Z = {e}\nC = np.cov(Z, rowvar=False)")
@code_t("directions")
def k_proj(rng):
    a, b = rng.choice([(0.6, 0.8), (0.8, 0.6), (0.6, -0.8), (0.28, 0.96)]); s = NP + arr(cloud(rng)) + f"\nd = np.array([{a}, {b}])"
    return task("k_proj", "Scores along a direction", "Centre the columns of X (no scaling). Set `scores` to the positions along `d`, and `v` to their variance (ddof=1) rounded to 3.", s, "scores = \nv = ", [["np.round(scores, 6).tolist()", ev(s, "np.round((X - X.mean(axis=0)) @ d, 6).tolist()"), "scores is wrong."], ["float(v)", ev(s, "float(round(((X - X.mean(axis=0)) @ d).var(ddof=1), 3))"), "v is wrong."]],
                "(X - X.mean(axis=0)) @ d", "scores = (X - X.mean(axis=0)) @ d\nv = round(scores.var(ddof=1), 3)")
@code_t("directions")
def k_unit(rng):
    a, b = rng.choice([(3, 4), (4, 3), (6, 8), (5, 12), (2, 1), (1, 3)]); s = NP + f"w = np.array([{a}, {b}])"
    return task("k_unit", "Make a direction", "Set `u` to `w` divided by its length, so that it has length 1, and `p` to a unit vector at a right angle to it (either sign).", s, "u = \np = ", [["np.round(u, 6).tolist()", ev(s, "np.round(w / np.sqrt((w ** 2).sum()), 6).tolist()"), "u is wrong."], ["bool(abs(p @ w) < 1e-9 and abs(p @ p - 1) < 1e-9)", True, "p must be at a right angle to w and have length 1."]],
                "w / np.sqrt((w ** 2).sum()); swap the two values and change one sign for p", "u = w / np.sqrt((w ** 2).sum())\np = np.array([-u[1], u[0]])")
@code_t("directions")
def k_angle(rng):
    s = NP + arr(cloud(rng)); e = "max(range(180), key=lambda a: ((X - X.mean(axis=0)) @ [np.cos(np.radians(a)), np.sin(np.radians(a))]).var(ddof=1))"
    return task("k_angle", "Search for the best angle", "Centre the columns of X (no scaling). Among the whole angles 0 to 179 degrees, set `best` to the one whose direction (cos, sin) gives the scores with the largest variance.", s, "best = ", [["int(best)", ev(s, e), "best is wrong."]],
                "Loop over range(180), project, and compare .var(ddof=1)", f"best = {e}")
@code_t("compute")
def k_pca(rng):
    s = NP + arr(cloud(rng, 3))
    return task("k_pca", "Eigenvalues and shares", "Standardise the columns (ddof=1). Set `values` to the eigenvalues of the covariance matrix, **largest first**, and `ratio` to the share of variance each explains.", s, "values = \nratio = ", [["np.round(values, 5).tolist()", ev(s + "\n" + FIT, "np.round(values, 5).tolist()"), "values is wrong."], ["np.round(ratio, 5).tolist()", ev(s + "\n" + FIT, "np.round(values / values.sum(), 5).tolist()"), "ratio is wrong."]],
                "np.linalg.eigvalsh(C)[::-1]", "Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)\nvalues = np.linalg.eigvalsh(np.cov(Z, rowvar=False))[::-1]\nratio = values / values.sum()")
@code_t("compute")
def k_vec(rng):
    s = NP + arr(cloud(rng, 3))
    return task("k_vec", "The first component", "Standardise the columns (ddof=1). Set `v` to the first principal component, with its sign chosen so that the weight with the largest absolute value is positive, and `scores` to every row's score on it.", s, "v = \nscores = ", [["np.round(v, 5).tolist()", ev(s + "\n" + FIT, "np.round(V[:, 0], 5).tolist()"), "v is wrong."], ["np.round(scores, 5).tolist()", ev(s + "\n" + FIT, "np.round(Z @ V[:, 0], 5).tolist()"), "scores is wrong."]],
                "values, V = np.linalg.eigh(C); v = V[:, -1]; v = v * np.sign(v[np.abs(v).argmax()])", "Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)\nv = np.linalg.eigh(np.cov(Z, rowvar=False))[1][:, -1]\nv = v * np.sign(v[np.abs(v).argmax()])\nscores = Z @ v")
@code_t("compute")
def k_check(rng):
    r = rng.choice([0.3, 0.5, 0.7, 0.9]); s = NP + f"C = np.array([[1, {r}], [{r}, 1]])\ncandidates = {{'a': np.array([1.0, 0.0]), 'b': np.array([0.6, 0.6]), 'c': np.array([1.0, 0.5]), 'd': np.array([-2.0, 2.0])}}"
    return task("k_check", "Which are eigenvectors?", "Set `found` to a dictionary from the name of each candidate that **is** an eigenvector of C to its eigenvalue, rounded to 3. A vector v is one if C @ v equals λ v.", s, "found = ", [["{k: float(x) for k, x in found.items()}", {"b": round(1 + r, 3), "d": round(1 - r, 3)}, "found is wrong."]],
                "λ = (v @ C @ v) / (v @ v), then test np.allclose(C @ v, λ * v)", "found = {}\nfor name, v in candidates.items():\n    lam = (v @ C @ v) / (v @ v)\n    if np.allclose(C @ v, lam * v):\n        found[name] = round(lam, 3)")
@code_t("choose")
def k_k(rng):
    q = shares(rng, 6); t = rng.choice([0.7, 0.8, 0.9, 0.95]); c = 0; k = 0
    while c < round(t * 100): c += q[k]; k += 1
    s = NP + f"values = np.array({[round(x * 0.06, 2) for x in q]})\nshare = {t}"
    return task("k_k", "How many to keep", "Set `k` to the smallest number of components that together explain at least `share` (allow 1e-9 for rounding), and `kaiser` to how many eigenvalues are above 1.", s, "k = \nkaiser = ", [["int(k)", k, "k is wrong."], ["int(kaiser)", sum(round(x * 0.06, 2) > 1 for x in q), "kaiser is wrong."]],
                "np.argmax(np.cumsum(ratio) >= share - 1e-9) + 1", "ratio = values / values.sum()\nk = int(np.argmax(np.cumsum(ratio) >= share - 1e-9)) + 1\nkaiser = int((values > 1).sum())")
@code_t("choose")
def k_rebuild(rng):
    s = NP + arr(cloud(rng, 3)) + "\n" + FIT; k = rng.choice([1, 2])
    return task("k_rebuild", "Rebuild and measure the loss", f"`Z` (standardised data) and `V` (components in columns) are ready. Set `R` to Z rebuilt from the first {k} component{'s' if k > 1 else ''}, and `lost` to the squared error divided by the total of Z², rounded to 4.", s, "R = \nlost = ", [["np.round(R, 5).tolist()", ev(s, f"np.round(Z @ V[:, :{k}] @ V[:, :{k}].T, 5).tolist()"), "R is wrong."], ["float(lost)", ev(s, f"float(round(((Z - Z @ V[:, :{k}] @ V[:, :{k}].T) ** 2).sum() / (Z ** 2).sum(), 4))"), "lost is wrong."]],
                "scores = Z @ V[:, :k]; R = scores @ V[:, :k].T", f"R = Z @ V[:, :{k}] @ V[:, :{k}].T\nlost = round(((Z - R) ** 2).sum() / (Z ** 2).sum(), 4)")
@code_t("read")
def k_load(rng):
    s = NP + arr(cloud(rng, 3)) + "\n" + FIT
    return task("k_load", "Loadings", "`Z`, `values` (largest first) and `V` (components in columns) are ready. Set `loadings` to the loadings on the first component (weight × √eigenvalue), and `worst` to the index of the column that this component represents worst.", s, "loadings = \nworst = ", [["np.round(loadings, 5).tolist()", ev(s, "np.round(V[:, 0] * np.sqrt(values[0]), 5).tolist()"), "loadings is wrong."], ["int(worst)", ev(s, "int(np.abs(V[:, 0]).argmin())"), "worst is wrong."]],
                "V[:, 0] * np.sqrt(values[0]); the smallest absolute loading", "loadings = V[:, 0] * np.sqrt(values[0])\nworst = np.abs(loadings).argmin()")
@code_t("read")
def k_new(rng):
    X = cloud(rng); s = NP + arr(X) + "\n" + arr([[X[0][0] + rng.randint(1, 9), X[1][1] + rng.randint(1, 9)], [X[2][0], X[3][1]]], "new") + "\nZ = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)\nv = np.linalg.eigh(np.cov(Z, rowvar=False))[1][:, -1]\nv = v * np.sign(v[0])"
    return task("k_new", "Score new people", "`v` is the first component, fitted on `X`. Set `scores` to the scores of the rows of `new`.", s, "scores = ", [["np.round(scores, 5).tolist()", ev(s, "np.round((new - X.mean(axis=0)) / X.std(axis=0, ddof=1) @ v, 5).tolist()"), "scores is wrong. Use the means and deviations of X."]],
                "(new - X.mean(axis=0)) / X.std(axis=0, ddof=1) @ v", "scores = (new - X.mean(axis=0)) / X.std(axis=0, ddof=1) @ v")
@code_t("read")
def k_name(rng):
    cols = rng.sample(["weight", "waist", "pulse", "sleep", "steps", "glucose", "age"], 4); w = rng.sample([0.71, -0.62, 0.55, -0.48, 0.33, -0.21, 0.12, 0.05], 4)
    order = sorted(range(4), key=lambda i: -abs(w[i]))
    return task("k_name", "Name the drivers", "`weights` belongs to the columns in `names`. Set `top` to the two names with the largest **absolute** weights, largest first, and `lowers` to the sorted list of names where a higher value **lowers** the score.", NP + f"names = {cols}\nweights = np.array({w})", "top = \nlowers = ", [["list(top)", [cols[i] for i in order[:2]], "top is wrong."], ["list(lowers)", sorted(cols[i] for i in range(4) if w[i] < 0), "lowers is wrong."]],
                "np.argsort(-np.abs(weights))[:2]", "top = [names[i] for i in np.argsort(-np.abs(weights))[:2]]\nlowers = sorted(n for n, w in zip(names, weights) if w < 0)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
