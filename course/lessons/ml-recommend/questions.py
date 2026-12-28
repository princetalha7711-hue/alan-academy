# Machine Learning lesson 20 (recommender systems): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math

NP = "import numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
def f3(v): return f"{v:.3f}"
def f2(v): return f"{v:.2f}"
def near(rng, right, cands, fmt=f3):
    """three wrong numbers, in random order, that differ from the right one and from each other after formatting"""
    cands = list(cands); rng.shuffle(cands); out = []; k = 1
    for c in cands:
        if fmt(c) != fmt(right) and fmt(c) not in out: out.append(fmt(c))
    while len(out) < 3:
        c = fmt(right * (1 + .19 * k) + .013 * k); k += 1
        if c != fmt(right) and c not in out: out.append(c)
    return out[:3]
def rest(rng, right, options): return [v for v in rng.sample(options, len(options)) if v != right][:3]
def ndcg(h, m):
    d = [1 / math.log2(i + 2) for i in range(len(h))]; return sum(a * b for a, b in zip(h, d)) / sum(d[:min(m, len(h))])
def ap(h, m):
    s = c = 0
    for i, v in enumerate(h, 1):
        c += v; s += v * c / i
    return s / min(m, len(h))
PAIRS = [("customers", "products", "purchase"), ("readers", "books", "loan"), ("nurses", "courses", "enrolment"), ("listeners", "songs", "play"), ("cooks", "recipes", "saved recipe"), ("visitors", "museum tours", "booking"), ("farmers", "seed types", "order")]
ITEMS = [["Atlas", "Bread", "Chess", "Dogs", "Energy", "Fables"], ["tent", "bag", "stove", "lamp", "boots", "map"], ["soup", "curry", "salad", "pasta", "stew", "rice"], ["yoga", "chess", "piano", "sewing", "coding", "drawing"]]
def hitlist(rng, k, h):
    v = [1] * h + [0] * (k - h); rng.shuffle(v); return v

# ---------------- multiple choice ----------------
@mcq_t("table")
def m_sparse(rng):
    u, i = rng.choice([200, 400, 500, 1000, 2000]), rng.choice([40, 50, 80, 100, 250]); s = rng.choice([.02, .03, .05, .08, .1, .15]); n = round(u * i * s); a, b, c = rng.choice(PAIRS); ask = rng.random() < .7; r = 1 - s if ask else s
    return finish(rng, "m_sparse", f"There are {u:,} {a}, {i} {b} and {n:,} different known pairs. What is the **{'sparsity' if ask else 'share of known cells'}** of the table?", "", f3(r), near(rng, r, [1 - r, n / (u * i) / 2, min(.999, s * 10), n / (u + i) / 100, 1 - s / 10, 1 - 2 * s]), f"{n:,} / ({u:,} × {i}) = {s:g} of the cells are known, so {1 - s:g} are empty.")
@mcq_t("table")
def m_damp(rng):
    n, m, s, mu = rng.randint(2, 15), rng.choice([1.5, 2, 2.5, 4.5, 4.8, 5]), rng.choice([5, 8, 10, 20]), rng.choice([3.2, 3.4, 3.5, 3.6, 3.8]); r = (n * m + s * mu) / (n + s)
    return finish(rng, "m_damp", f"An item has {n} ratings with a mean of {m}. The mean of all ratings is {mu}, and the strength is {s}. What is the damped mean?", "", f2(r), near(rng, r, [m, mu, (m + mu) / 2, (s * m + n * mu) / (n + s), n * m / (n + s)], f2), f"({n} × {m} + {s} × {mu}) / ({n} + {s}).")
@mcq_t("table")
def m_kind(rng):
    E = ["gives a book four stars", "writes that a recipe was too salty", "presses the thumb-down button", "answers 'yes, I would recommend it'", "ranks three courses from best to worst", "marks a song as 'not for me'"]
    I = ["buys the same tea every month", "listens to a song to the end", "borrows a travel guide", "opens a product page twice", "watches a film for two hours", "leaves a course after one lesson", "saves a recipe for later"]
    ex = rng.random() < .5; A, B = (E, I) if ex else (I, E); w = rng.choice(["person", "user", "member"])
    return finish(rng, "m_kind", f"Which of these is **{'explicit' if ex else 'implicit'}** feedback?", "", f"A {w} {rng.choice(A)}", [f"A {w} {v}" for v in rng.sample(B, 3)], "Explicit feedback is a stated opinion. Implicit feedback is behaviour that only suggests one.")
@mcq_t("table")
def m_gap(rng):
    a, b, c = rng.choice(PAIRS); star = rng.random() < .5; n = rng.randint(2, 30)
    if star: q = f"A table holds stars from 1 to 5 that {a} gave to {b}. One of the {a} has {n} ratings, and all other cells are empty. How should a model treat the empty cells?"; r, o = "Leave them out of the loss, as unknown", ["Fill them with 0 stars, as these users did not like the items", "Fill them with 5 stars", "Delete every row with a gap"]
    else: q = f"One of the {a} has no {c} for a certain one of the {b}, but {n} for others. What does this show?"; r, o = "Not much: this person may never have seen it", ["A clear dislike, as the person knows the item and did not take it", "A mistake in the data", "A dislike as strong as a rating of one star"]
    return finish(rng, "m_gap", q, "", r, o, "A gap means unknown. It is neither a bad mark nor a good one.")
@mcq_t("table")
def m_base(rng):
    k = rng.randrange(4); w = rng.choice(["person", "user", "reader"]); n = rng.choice([5, 8, 10, 12])
    S = [f"A news site shows {n} articles, and most articles are read within two days", f"A shop in {rng.choice(['twelve', 'nine', 'six'])} countries shows {n} products, and tastes differ clearly between countries", f"A library shows {n} books that a {w} has not read yet; old and new books are borrowed about equally", f"A recipe site sorts {n * 30} recipes by stars, and many of them have only one or two ratings"]
    O = ["Most used items of the last day", "Most used items per country", "Most used items, without those already used", "Damped mean of the stars"]
    return finish(rng, "m_base", f"{S[k]}. Which simple baseline fits this best?", "", O[k], [v for i, v in enumerate(O) if i != k], "A baseline should be simple, but it should respect the main fact of the task: time, place, what is already used, or small counts.")
@mcq_t("table")
def m_top(rng):
    N = rng.sample(rng.choice(ITEMS), 4); mu, s = 3.5, rng.choice([10, 20])
    while True:
        T = [(rng.randint(1, 3), round(rng.uniform(4.7, 5), 1)), (rng.randint(30, 60), round(rng.uniform(4.0, 4.6), 1)), (rng.randint(90, 300), round(rng.uniform(3.7, 4.4), 1)), (rng.randint(8, 15), round(rng.uniform(3.9, 4.8), 1))]; rng.shuffle(T); d = [(n * m + s * mu) / (n + s) for n, m in T]
        if sorted(d)[-1] - sorted(d)[-2] > .06: break
    i = d.index(max(d))
    return finish(rng, "m_top", f"The mean of all ratings is {mu}. Items are ordered by the damped mean with strength {s}. Which item comes first?", "item      ratings   mean\n" + "\n".join(f"{a:9} {n:7} {m:6}" for a, (n, m) in zip(N, T)), N[i], [v for j, v in enumerate(N) if j != i], "Damped means: " + ", ".join(f"{a} {v:.2f}" for a, v in zip(N, d)) + ".")
@mcq_t("table")
def m_fill(rng):
    k = rng.randrange(3); a, b, c = rng.choice(PAIRS); t = rng.choice([5, 10]); O = ["Gaps are counted as ratings of 0", "Means of one rating can lead the list", "Nothing: gaps are skipped and small counts are damped", "The table must first be filled with random numbers"]
    code = ["score = stars.fillna(0).mean()", "score = stars.mean()          # gaps are skipped", f"n, mu = stars.count(), stars.stack().mean()\nscore = (stars.sum() + {t} * mu) / (n + {t})     # gaps are skipped"][k]
    return finish(rng, "m_fill", f"`stars` is a DataFrame with {a} as rows, {b} as columns and gaps as NaN. This program orders the {b}. What is its main problem?", code + f"\nprint(score.sort_values(ascending=False).head({t}))", O[k], [v for j, v in enumerate(O) if j != k], "Skip the gaps, and pull means that rest on few ratings towards the overall mean.")

@mcq_t("similar")
def m_cos(rng):
    a, b = rng.choice([(20, 45), (16, 25), (40, 90), (18, 50), (30, 120), (50, 98), (9, 64), (36, 100), (12, 75), (25, 81), (32, 72)]); c = rng.randint(max(2, a // 4), a - 2); r = c / (a * b) ** .5; p, q, w = rng.choice(PAIRS)
    if rng.random() < .5: a, b = b, a
    return finish(rng, "m_cos", f"{a} {p} have item A, {b} have item B, and {c} have both. What is the cosine similarity of A and B?", "", f3(r), near(rng, r, rng.sample([c / min(a, b), (c / min(a, b)) ** .5, max(r + .07, 1 - r)], rng.randint(0, 2)) + [c / max(a, b), c / (a + b - c), c / (a + b), min(1, r * 1.4)]), f"{c} / √({a} × {b}) = {c} / {(a * b) ** .5:.4g}.")
@mcq_t("similar")
def m_shr(rng):
    s, n, t = rng.choice([1.0, .9, .8, .75, .6, .5]), rng.choice([1, 2, 3, 5, 8, 10, 20, 40]), rng.choice([5, 10, 15, 20]); r = s * n / (n + t)
    return finish(rng, "m_shr", f"Two items have a similarity of {s}, based on {n} common user{'s' * (n > 1)}. The strength is {t}. What is the shrunk similarity?", "", f3(r), near(rng, r, [s, s * t / (n + t), s / (n + t), s * n / t if n < t else s / 2, s - n / (n + t) if s > n / (n + t) else s / t]), f"{s} × {n} / ({n} + {t}).")
@mcq_t("similar")
def m_cent(rng):
    it = rng.sample(rng.choice(ITEMS), 4); v = [rng.randint(1, 5) for _ in range(4)]
    while len(set(v)) < 3: v = [rng.randint(1, 5) for _ in range(4)]
    m = sum(v) / 4; i = rng.randrange(4); F = lambda x: f"{x:+.2f}"; r = v[i] - m; c = [v[i] - 3, m - v[i], v[i] - max(v), v[i] - min(v), v[i] - 2.5]
    return finish(rng, "m_cent", f"One user gave these stars; other items are gaps. What is the **centred** rating of {it[i]}?", "\n".join(f"{a:9} {b}" for a, b in zip(it, v)), F(r), near(rng, r, c, F), f"The user's own mean is {m:g}, so {v[i]} − {m:g}.")
@mcq_t("similar")
def m_pred(rng):
    mu = rng.choice([3.0, 3.2, 3.5, 3.8, 4.0]); s1, s2 = rng.choice([.9, .8, .6]), rng.choice([.5, .4, .3]); m1, m2 = rng.choice([2.0, 2.5, 3.0, 3.5]), rng.choice([2.5, 3.0, 4.0]); r1, r2 = rng.randint(1, 5), rng.randint(1, 5); a, b = r1 - m1, r2 - m2; r = mu + (s1 * a + s2 * b) / (s1 + s2)
    return finish(rng, "m_pred", f"Ana's mean rating is {mu}. Two neighbours rated the item that she does not know. What does the centred prediction from neighbours give?", f"neighbour  similarity  own mean  rating of the item\nBen        {s1:<11} {m1:<9} {r1}\nCem        {s2:<11} {m2:<9} {r2}", f2(r), near(rng, r, [(s1 * r1 + s2 * r2) / (s1 + s2), (r1 + r2) / 2, mu + s1 * a + s2 * b, mu + (a + b) / 2, mu], f2), f"{mu} + ({s1} × {a:+g} + {s2} × {b:+g}) / ({s1} + {s2}).")
@mcq_t("similar")
def m_next(rng):
    N = rng.sample(rng.choice(ITEMS), 6); have, new = N[:2], N[2:]
    while True:
        S = [[rng.randint(0, 9) / 10 for _ in range(2)] for _ in range(4)]; t = [round(sum(v), 1) for v in S]; mx = [max(v) for v in S]
        if sorted(t)[-1] > sorted(t)[-2] and mx.index(max(mx)) != t.index(max(t)): break
    i = t.index(max(t))
    return finish(rng, "m_next", f"A user has {have[0]} and {have[1]}. The table shows similarities. The score of a new item is the sum of its similarities to the user's items. What is shown first?", f"{'':9} {have[0]:>8} {have[1]:>8}\n" + "\n".join(f"{n:9} {v[0]:8} {v[1]:8}" for n, v in zip(new, S)), new[i], [v for j, v in enumerate(new) if j != i], "Sums: " + ", ".join(f"{a} {b}" for a, b in zip(new, t)) + ".")
@mcq_t("similar")
def m_side(rng):
    a, b, c = rng.choice(PAIRS); big, small = rng.choice([200, 500, 800, 3000]) * 1000, rng.choice([2, 4, 5, 8, 9]) * 1000; it = rng.random() < .5; U, I = (big, small) if it else (small, big); g = small ** 2 // 10 ** 6; o = lambda s, n: f"{s}, {n:,} million cells"
    return finish(rng, "m_side", f"A service has {U:,} {a} and {I:,} {b}. You want to store one full table of similarities. Which one is far smaller, and how many cells does it have?", "", o("Item-item" if it else "User-user", g), [o("User-user" if it else "Item-item", g), o("Item-item" if it else "User-user", small ** 2 // 2 // 10 ** 6), o("User-user" if it else "Item-item", big ** 2 // 10 ** 6)], f"{small:,} × {small:,} is {g} million cells. The other table would have {big:,} × {big:,}.")
@mcq_t("similar")
def m_bug(rng):
    k = rng.randrange(4); n = rng.choice([5, 8, 10]); O = ["Best-sellers look similar to everything", "Each item is most similar to itself", "Items that the user already has can be shown", "Nothing is wrong here"]
    L = ["both = X.T @ X", "size = np.sqrt(np.diag(both))", "sim = both / np.outer(size, size)", "np.fill_diagonal(sim, 0)", "score = X[user] @ sim", "score[X[user] == 1] = -np.inf", f"show = np.argsort(-score)[:{n}]"]
    if k == 0: L[2] = "sim = both.astype(float)"; L.pop(1)
    if k == 1: L.pop(3); L[-2:] = [f"best = np.argsort(-sim[item])[:{n}]     # the most similar items to `item`"]; L.pop(3)
    if k == 2: L.pop(5)
    return finish(rng, "m_bug", f"`X` holds 0/1 purchases as decimal numbers, one row per {rng.choice(['customer', 'reader', 'member', 'user'])}, one column per item. What is the main problem of this program?", "\n".join(L), O[k], [v for j, v in enumerate(O) if j != k], "Check three lines: the division by the size of both groups, the diagonal, and the removal of items that the user has.")

@mcq_t("factors")
def m_hat(rng):
    mu, bu, bi = rng.choice([3.2, 3.4, 3.5, 3.6]), rng.choice([-.6, -.3, .2, .4]), rng.choice([-.4, -.2, .3, .5]); p, q = [rng.choice([-1, -.5, .5, 1]) for _ in range(2)], [rng.choice([-.6, -.2, .4, .8]) for _ in range(2)]; d = p[0] * q[0] + p[1] * q[1]; r = mu + bu + bi + d
    return finish(rng, "m_hat", f"A model has μ = {mu}, b_u = {bu}, b_i = {bi}, p_u = ({p[0]}, {p[1]}) and q_i = ({q[0]}, {q[1]}). What does it predict?", "", f2(r), near(rng, r, [mu + bu + bi, mu + d, mu + bu + bi - d, mu + bu + bi + sum(p) * sum(q), mu + bu + bi + sum(p) + sum(q), bu + bi + d], f2), f"{mu} + ({bu}) + ({bi}) + ({d:.2f}).")
@mcq_t("factors")
def m_step(rng):
    p, q, e = rng.choice([.4, .6, .8, 1.0, 1.2]), rng.choice([-1.0, -.5, .5, 1.0, 1.5]), rng.choice([-1.5, -1, -.5, .5, 1, 2]); eta, lam = rng.choice([.1, .05, .2]), rng.choice([.1, .2, .5]); r = p + eta * (e * q - lam * p)
    return finish(rng, "m_step", f"One factor: p = {p}, q = {q}. The error is e = r − r̂ = {e}, η = {eta} and λ = {lam}. What is p after one gradient step?", "", f3(r), near(rng, r, [p - eta * (e * q - lam * p), p + eta * e * q, p + e * q - lam * p, p + eta * (e * q + lam * p), p + eta * (e * p - lam * q)]), f"{p} + {eta} × ({e} × {q} − {lam} × {p}).")
@mcq_t("factors")
def m_off(rng):
    mu, u, i = rng.choice([3.4, 3.5, 3.6, 3.7]), rng.choice([-.7, -.4, .3, .6]), rng.choice([-.5, -.2, .4, .5, .8]); s = lambda v: f"{abs(v)} {'more' if v > 0 else 'less'}"; r = mu + u + i; a, b = rng.choice([("reader", "book"), ("guest", "hotel"), ("patient", "clinic app"), ("cook", "recipe")])
    return finish(rng, "m_off", f"The mean of all ratings is {mu}. This {a} gives {s(u)} than the mean, and this {b} gets {s(i)} than the mean. What does the baseline with offsets predict?", "", f2(r), near(rng, r, [mu + u - i, mu - u + i, mu + (u + i) / 2, mu, mu + u, mu + i], f2), f"{mu} + ({u}) + ({i}).")
@mcq_t("factors")
def m_size(rng):
    U, I, k = rng.choice([500, 1000, 2000, 6000]), rng.choice([80, 100, 300, 500]), rng.choice([2, 5, 10, 20]); off = rng.random() < .5; r = k * (U + I) + off * (U + I); F = lambda v: f"{int(v):,}"
    return finish(rng, "m_size", f"A matrix factorisation has {U:,} users, {I} items and {k} factors{', and one offset for each user and item' if off else ', without offsets'}. How many numbers describe the users and items?", "", F(r), near(rng, r, [U * I, U * I * k, k * (U + I) + (not off) * (U + I), k * U + I, (U + I) * k * 2], F), f"{k} × ({U:,} + {I})" + (f" + ({U:,} + {I})." if off else "."))
@mcq_t("factors")
def m_pick(rng):
    K = [0, 2, 5, 10, 30]; b = rng.choice([1, 2, 3]); base = rng.uniform(.95, 1.1); tr = [base - .02]; va = [base]
    for j in range(1, 5): tr.append(tr[-1] * rng.uniform(.78, .88)); va.append(va[-1] * rng.uniform(.85, .93) if j <= b else va[-1] * rng.uniform(1.03, 1.08))
    i = va.index(min(va)); F = lambda v: f"{v} factors"
    return finish(rng, "m_pick", "The table shows the RMSE of a matrix factorisation. Which setting do you choose for the final test?", "factors   training   validation\n" + "\n".join(f"{k:<9} {a:.3f}      {c:.3f}" for k, a, c in zip(K, tr, va)), F(K[i]), [F(30)] * (i != 4) + [F(k) for j, k in enumerate(K[:4]) if j != i], "Take the lowest validation error. The training error always prefers the largest model.")
@mcq_t("factors")
def m_sgd(rng):
    k = rng.randrange(4); lr = rng.choice([.01, .02, .05]); f = rng.choice([2, 5, 8, 10]); O = ["The gaps are learned as ratings of 0", "The factors stay at zero and can never move", "The factors are pushed the wrong way", "Nothing is wrong here"]
    a = f"P, Q = {'np.zeros' if k == 1 else 'rng.normal'}({'' if k == 1 else '0, 0.1, '}(U, {f})), {'np.zeros' if k == 1 else 'rng.normal'}({'' if k == 1 else '0, 0.1, '}(I, {f}))"
    c = "cells = [(u, i) for u in range(U) for i in range(I)]     # R has 0 in the gaps" if k == 0 else "cells = np.argwhere(known)                               # known: True where a rating exists"
    s = "-" if k == 2 else "+"
    return finish(rng, "m_sgd", "This program should learn the factors of a table of stars. What is its main problem?", f"{a}\n{c}\nfor u, i in rng.permutation(cells):\n    e = R[u, i] - P[u] @ Q[i]\n    old = P[u].copy()\n    P[u] {s}= {lr} * (e * Q[i] - lam * P[u])\n    Q[i] {s}= {lr} * (e * old - lam * Q[i])", O[k], [v for j, v in enumerate(O) if j != k], "Use known cells only, start with small random numbers, and with e = r − r̂ add the push.")
@mcq_t("factors")
def m_lam(rng):
    up = rng.random() < .5; w, k = rng.choice([("size of the factors", 0), ("training error", 1), ("difference between a user's prediction and the overall mean", 0)]); a, b = rng.choice([(1, 10), (.02, .5), (3, 40), (.1, 2), (5, 60)]); a, b = (a, b) if up else (b, a); r = ["It gets smaller", "It gets larger"][k if up else 1 - k]
    return finish(rng, "m_lam", f"In a matrix factorisation with {rng.choice([5, 10, 20])} factors, you change λ from {a} to {b} and train to the end. What usually happens to the **{w}**?", "", r, [v for v in ["It gets smaller", "It gets larger", "It stays exactly the same", "It becomes exactly zero"] if v != r], "A larger λ makes large numbers more expensive: smaller factors, predictions closer to the mean, and a higher training error.")

@mcq_t("rank")
def m_pr(rng):
    k, m = rng.choice([5, 8, 10, 20]), rng.choice([4, 6, 12, 15, 16]); h = rng.randint(1, min(k, m) - 1); w = rng.random() < .5; r = h / k if w else h / m; a, b, c = rng.choice(PAIRS)
    return finish(rng, "m_pr", f"A list shows {k} {b}. {h} of them {'was' if h == 1 else 'were'} chosen later. In all, this user chose {m} new {b} later. What is the **{'precision' if w else 'recall'} at {k}**?", "", f3(r), near(rng, r, [h / k, h / m, h / (k + m), h / (k + m - h), 1 - r, m / (k + m)]), f"{h} hits / {k} places." if w else f"{h} hits / {m} relevant items.")
@mcq_t("rank")
def m_ndcg(rng):
    k = rng.choice([4, 5]); h = hitlist(rng, k, rng.randint(1, 3)); m = sum(h) + rng.randint(0, 2); r = ndcg(h, m); c = sum(a / math.log2(i + 2) for i, a in enumerate(h))
    if r > .999: h = h[::-1]; r = ndcg(h, m); c = sum(a / math.log2(i + 2) for i, a in enumerate(h))
    return finish(rng, "m_ndcg", f"A list of {k} gives the hits below, from place 1 to {k}. The user has {m} relevant item{'s' * (m > 1)}. What is the NDCG at {k}?", f"hits = {h}\nvalue of the places 1 to 5: 1, 0.631, 0.5, 0.431, 0.387", f2(r), near(rng, r, [c if c <= 1 else c / k, sum(h) / k, sum(h) / m, ap(h, m), c / m, r * .8], f2), f"DCG = {c:.3f}. The best list would have {c / r:.3f}. {c:.3f} / {c / r:.3f} = {r:.2f}.")
@mcq_t("rank")
def m_ap(rng):
    k = rng.choice([4, 5, 6]); h = hitlist(rng, k, rng.randint(2, 3)); m = sum(h) + rng.randint(0, 2); r = ap(h, m); t = " + ".join(f"{sum(h[:i + 1])}/{i + 1}" for i in range(k) if h[i])
    return finish(rng, "m_ap", f"A list of {k} gives these hits, from place 1 on. The user has {m} relevant items. What is the average precision at {k}?", f"hits = {h}", f3(r), near(rng, r, [sum(h) / k, sum(h) / m, r * m / k if m != k else r / 2, sum(sum(h[:i + 1]) / (i + 1) for i in range(k)) / k, ndcg(h, m)]), f"({t}) / {min(m, k)}.")
@mcq_t("rank")
def m_which(rng):
    k = rng.choice([4, 5, 6]); n = rng.randint(1, k - 2); a = [1] * n + [0] * (k - n); b = hitlist(rng, k, n)
    while b == a: b = hitlist(rng, k, n)
    more = rng.random() < .4; m = n + rng.randint(1, 3)
    if more: b = [1] * (n + 1) + [0] * (k - n - 1); m += 1
    X, Y = (a, b) if rng.random() < .5 else (b, a); L1, L2 = "Only the NDCG", "Precision, recall and NDCG"; r = L2 if more else L1
    return finish(rng, "m_which", f"Two lists for the same user are compared at {k}. The user has {m} relevant items. Which measures differ between the lists?", f"list 1: {X}\nlist 2: {Y}      # 1 = hit, place 1 first", r, [L1 if more else L2, "Only precision and recall", "None of the three"], "Precision and recall count hits. NDCG also looks at their places.")
@mcq_t("rank")
def m_time(rng):
    k = rng.randrange(3); a, b, c = rng.choice(PAIRS); d = rng.choice([60, 80, 90, 120]); O = ["The split mixes past and future at random", "Popularity is counted on the test rows too", "Nothing: only the past is used for learning", "The test rows are too new to be used"]
    code = [f"train = df.sample(frac=0.8, random_state=0)\ntest = df.drop(train.index)\nbest = train['item'].value_counts()", f"train, test = df[df.day < {d}], df[df.day >= {d}]\nbest = df['item'].value_counts()", f"train, test = df[df.day < {d}], df[df.day >= {d}]\nbest = train['item'].value_counts()"][k]
    return finish(rng, "m_time", f"`df` has one row per {c}, with user, item and day. The model will be used for **next month**. What is the main problem in this test?", code + "\nprint(recall_at_k(best.index[:5], test))", O[k], [v for j, v in enumerate(O) if j != k], "Choose a date. Everything that is learned, also popularity, must come from before it.")
@mcq_t("rank")
def m_gain(rng):
    p = rng.uniform(.12, .3); se = rng.choice([.002, .003, .004, .006]); t = rng.choice([-3.5, -2.8, .4, .7, 1.1, 1.4, 3, 3.6, 4.5]); d = round(se * t, 4); r = "Test the model with users" if t > 2 else "The gain is within the noise of the test" if t > 0 else "The model is worse than popularity"
    return finish(rng, "m_gain", f"Both methods were tested on the same {rng.choice([400, 900, 2500, 6000]):,} users, after a split by time. What follows?", f"NDCG at 5, popularity:         {p:.4f}\nNDCG at 5, model:              {p + d:.4f}\nmean difference per user:      {d:+.4f}\nstandard error of difference:  {se:.4f}", r, [v for v in ["Test the model with users", "The gain is within the noise of the test", "The model is worse than popularity", "Both are useless, because an NDCG must be near 1"] if v != r], f"The difference is {t:+.1f} standard errors. Beyond about 2 in the good direction, a test with real users is worth it.")
@mcq_t("rank")
def m_rmse(rng):
    N = rng.sample(rng.choice(ITEMS), 4); real = rng.sample([5, 4, 3, 2], 4); s = rng.choice([1.2, 1.4, 1.6, 1.8]); B = [round(v - s + rng.uniform(-.2, .2), 1) for v in real]; top = real.index(5); w = rng.choice([i for i in range(4) if real[i] in (2, 3)]); A = [round(3.4 + (v - 3.5) * .3 + rng.uniform(-.05, .05), 1) for v in real]; A[w] = round(max(A) + .2, 1); e = lambda M: (sum((x - y) ** 2 for x, y in zip(real, M)) / 4) ** .5
    if rng.random() < .5: L = [("model 1", A), ("model 2", B)]; r = "Model 2"
    else: L = [("model 1", B), ("model 2", A)]; r = "Model 1"
    o = "Model 1" if r == "Model 2" else "Model 2"
    return finish(rng, "m_rmse", "Only the **first** place of the list is shown to the user. Which model is better for this?", f"{'':9}{'real':>5}{'model 1':>9}{'model 2':>9}\n" + "\n".join(f"{n:9}{v:5}{x:9}{y:9}" for n, v, x, y in zip(N, real, L[0][1], L[1][1])) + f"\nRMSE          {e(L[0][1]):9.2f}{e(L[1][1]):9.2f}", r, [o, "Both, as they show the same item first", "Neither, as no prediction is exact"], f"The better model puts {N[top]} first, the item with 5 stars. Its numbers are too low, but its order is right.")

@mcq_t("real")
def m_cold(rng):
    k = rng.randrange(4); a, b, c = rng.choice(PAIRS); d = rng.choice(["today", "this morning", "yesterday"]); O = ["Compare the features of items with user profiles", "Show popular items and ask for interests", "Use similar items from past behaviour", "Let experts choose the first lists"]
    S = [f"40 new {b} arrived {d}. Their descriptions are known, and the {a} have long histories. How can you place the new {b} in personal lists?", f"A new user joined {d} on a site with many active {a}. Nothing is known about this person. What fits best?", f"A user has {rng.randint(25, 90)} past actions, and all {b} have been used by hundreds of {a}. What is a sensible first personal method?", f"A completely new service starts {d}. It has {rng.randint(100, 900)} {b} and no users yet. What fits best?"]
    return finish(rng, "m_cold", S[k], "", O[k], [v for j, v in enumerate(O) if j != k], "Ask what is known: behaviour, features, other users, or nothing at all.")
@mcq_t("real")
def m_vary(rng):
    N = rng.sample(rng.choice(ITEMS), 5); w = rng.choice([.5, 1.0])
    while True:
        S = [round(rng.uniform(.4, .95), 2) for _ in range(4)]; T = [round(rng.uniform(0, .95), 1) for _ in range(4)]; v = [round(s - w * t, 3) for s, t in zip(S, T)]
        if sorted(v)[-1] - sorted(v)[-2] > .03 and v.index(max(v)) != S.index(max(S)) and len(set(S)) == 4: break
    i = v.index(max(v))
    return finish(rng, "m_vary", f"The list already holds {N[0]}. The value of the next item is score − {w} × (largest similarity to the list). What comes next?", f"item      score   similarity to {N[0]}\n" + "\n".join(f"{n:9} {s:.2f}    {t}" for n, s, t in zip(N[1:], S, T)), N[1 + i], [n for j, n in enumerate(N[1:]) if j != i], "Values: " + ", ".join(f"{n} {x:.2f}" for n, x in zip(N[1:], v)) + ".")
@mcq_t("real")
def m_cover(rng):
    n = rng.choice([40, 50, 80, 200]); L = [rng.sample(range(1, 9), 3) for _ in range(4)]; r = len({v for l in L for v in l}) / n
    return finish(rng, "m_cover", f"A shop has {n} items. These are the lists of all four users. What is the coverage?", "\n".join(f"user {i + 1}: items {', '.join(map(str, sorted(l)))}" for i, l in enumerate(L)), f3(r), near(rng, r, [12 / n, 3 / n, 4 / n, 1 - r, r / 4]), f"{round(r * n)} different items appear, divided by {n}.")
@mcq_t("real")
def m_views(rng):
    N = rng.sample(rng.choice(ITEMS), 4)
    while True:
        V = [rng.choice([9000, 12000, 15000]), rng.choice([600, 800, 1000]), rng.choice([1500, 2000, 2500]), rng.choice([4000, 5000, 6000])]; R = [rng.choice([.02, .03]), rng.choice([.08, .1, .12]), rng.choice([.04, .05]), rng.choice([.01, .025, .035])]; C = [round(v * r) for v, r in zip(V, R)]
        if C.index(max(C)) != 1: break
    o = rng.sample(range(4), 4); i = 1
    return finish(rng, "m_views", "A site wants to know which item people like most **when they see it**. All items were shown at the same place. Which one is it?", "item      times shown   clicks\n" + "\n".join(f"{N[j]:9} {V[j]:11} {C[j]:8}" for j in o), N[i], [N[j] for j in range(4) if j != i], "Clicks per view: " + ", ".join(f"{N[j]} {C[j] / V[j]:.1%}" for j in o) + ". The number of clicks alone rewards items that were shown often.")
@mcq_t("real")
def m_abtest(rng):
    k = rng.randrange(4); g = rng.choice(["shop", "library", "music service", "training site"]); d = rng.choice([2, 3]); w = rng.choice([4, 5, 6])
    S = [f"A {g} shows the new list to people who chose to try it, and the old list to all others. It compares both groups after {w} weeks.", f"A {g} assigns users by chance, runs the test for {d} days in a holiday week and then decides.", f"A {g} assigns users by chance for {w} weeks. It measures clicks only, although it wants people to stay as customers.", f"A {g} assigns each user by chance to one list for {w} whole weeks. One measure and its limits were fixed before the start."]
    O = ["The two groups differ from the start", "The test is too short and unusual", "The measure does not fit the goal", "No clear problem in this plan"]
    return finish(rng, "m_abtest", f"{S[k]} What is the main problem?", "", O[k], [v for j, v in enumerate(O) if j != k], "Check three things: chance decides the group, whole normal weeks, and a measure that stands for the real goal.")
@mcq_t("real")
def m_priv(rng):
    a, b = rng.choice([("library", "loans"), ("pharmacy", "purchases"), ("video site", "views"), ("bookshop", "orders")]); n = rng.choice([2000, 5000, 20000]); good = rng.random() < .5
    if good: q = f"A {a} wants to share facts about the {b} of {n:,} people with the public. Which plan exposes single people least?"; r = "Totals per month and subject, with small counts left out"; o = [f"All {b} per person, with the names replaced by numbers", f"All {b} per person, without the names", f"All {b} per person, with the date but no address"]
    else: q = f"A {a} removes the names of {n:,} people and publishes all their {b}, one row per person. What is the main risk?"; r = f"A few known {b} can point to one person"; o = ["No risk, because the names are gone", f"The {b} lose their value for research", "The table is too large to be read by anyone"]
    return finish(rng, "m_priv", q, "", r, o, "A combination of a few actions is often unique. Totals over many people hide single persons better.")
@mcq_t("real")
def m_loop(rng):
    n, s = rng.choice([(50, 10), (40, 8), (80, 10), (60, 6)]); d = rng.choice([200, 300, 400]); ran = rng.random() < .5; e = rng.randint(2, 3)
    r = "Almost every item gets some data, but leaders stay ahead" if ran else "The first leaders keep the screen, although all are equal"
    O = ["Almost every item gets some data, but leaders stay ahead", "The first leaders keep the screen, although all are equal", f"All {n} items end with about the same clicks, because all are equally good", "The best items win, because clicks show quality"]
    return finish(rng, "m_loop", f"{n} items are all equally good. Each day a site shows {s} items: " + (f"the {s - e} most clicked ones and {e} chosen by chance" if ran else f"always the {s} most clicked ones so far") + f". What do you expect after {d} days?", "", r, [v for v in O if v != r], "Only shown items can get clicks. Some places by chance give data on all items, but the leaders are still shown every day.")

# ---------------- coding ----------------
def rows(rng, users, items, n):
    P = [(u, i) for u in users for i in items]; return rng.sample(P, n)
USERS = ["Ana", "Ben", "Cem", "Dua", "Eli", "Fay"]
@code_t("table")
def k_sparse(rng):
    it = rng.choice(ITEMS); P = rows(rng, USERS[:5], it, rng.randint(11, 16)); P += rng.sample(P, 3); rng.shuffle(P); setup = f"import pandas as pd\ndf = pd.DataFrame({P}, columns=['user', 'item'])"
    s = "known = df.drop_duplicates()\nsparsity = round(1 - len(known) / (df['user'].nunique() * df['item'].nunique()), 4)\nusers_per_item = known['item'].value_counts().to_dict()"
    return task("k_sparse", "How empty is the table?", "Each row of `df` is one purchase; some are repeated. Set `sparsity` to the share of empty cells in the user-item table (all users and items in `df`), rounded to 4. Set `users_per_item` to a dictionary from each item to its number of **different** users.", setup, "sparsity = \nusers_per_item = ", [["float(sparsity)", ev(setup + "\n" + s, "float(sparsity)"), "sparsity is wrong: count each pair once."], ["{k: int(v) for k, v in users_per_item.items()}", ev(setup + "\n" + s, "{k: int(v) for k, v in users_per_item.items()}"), "users_per_item is wrong."]], "known = df.drop_duplicates()", s)
@code_t("table")
def k_damped(rng):
    it = rng.sample(rng.choice(ITEMS), 5); s0 = rng.choice([5, 10, 20])
    while True:
        n = [rng.choice([1, 2, 4, 15, 40, 90, 150]) for _ in it]; m = [round(rng.uniform(2.5, 5), 1) for _ in it]; setup = NP + f"items = {it}\nn = np.array({n})        # number of ratings\nm = np.array({m})   # their mean"; s = f"mu = (n * m).sum() / n.sum()\ndamped = (n * m + {s0} * mu) / (n + {s0})\nbest = items[int(np.argmax(damped))]\nscores = [round(float(v), 4) for v in damped]"; v = sorted(ev(setup + "\n" + s, "scores"))
        if v[-1] - v[-2] > .01: break
    return task("k_damped", "Damped means", f"Set `scores` to the list of damped means (n × m + s × μ) / (n + s) with s = {s0}, rounded to 4. μ is the mean of **all ratings**, not the mean of the five means. Set `best` to the name of the item with the highest score.", setup, "scores = \nbest = ", [["[float(v) for v in scores]", ev(setup + "\n" + s, "scores"), "scores is wrong: check μ."], ["str(best)", ev(setup + "\n" + s, "best"), "best is wrong."]], "mu = (n * m).sum() / n.sum()", s)
@code_t("table")
def k_popular(rng):
    it = rng.sample(rng.choice(ITEMS), 5); X = [[int(rng.random() < .5) for _ in it] for _ in range(6)]; u = rng.randrange(6); X[u] = [1, 0, 0, 1, 0] if rng.random() < .5 else [0, 1, 0, 0, 0]; setup = NP + f"items = {it}\nX = np.array({X})     # rows: users, columns: items"
    s = "def popular(X, items, user, k):\n    count = X.sum(axis=0)\n    order = sorted(range(len(items)), key=lambda j: (-count[j], items[j]))\n    return [items[j] for j in order if X[user, j] == 0][:k]"
    return task("k_popular", "The popularity baseline", "Write `popular(X, items, user, k)`: the names of at most `k` items that this user does **not** have, with the most used item first. For equal counts, use alphabetical order.", setup, "def popular(X, items, user, k):\n    pass", [[f"list(popular(X, items, {u}, 2))", ev(setup + "\n" + s, f"popular(X, items, {u}, 2)"), "The list is wrong."], [f"list(popular(X, items, {u}, 9))", ev(setup + "\n" + s, f"popular(X, items, {u}, 9)"), "With a large k, all items that the user does not have should come."], ["list(popular(np.ones((2, 5), int), items, 0, 3))", [], "A user with everything gets an empty list."]], "Sort the column numbers with key=lambda j: (-count[j], items[j])", s)
@code_t("table")
def k_fixzero(rng):
    n = 4; R = [[rng.choice([0, 0, 1, 2, 3, 4, 5]) for _ in range(n)] for _ in range(5)]
    for j in range(n): R[j][j] = rng.randint(1, 5); R[j + 1][j] = 0
    setup = NP + f"R = np.array({R}, float)     # 0 = no rating"; bad = "item_mean = R.mean(axis=0).round(4)\nall_mean = round(R.mean(), 4)"
    s = "known = R > 0\nitem_mean = (R.sum(axis=0) / known.sum(axis=0)).round(4)\nall_mean = round(R[known].mean(), 4)"
    return task("k_fixzero", "Repair the means", "In this table of stars (1 to 5), a 0 marks a **gap**. The program counts gaps as ratings. Repair it: `item_mean` is the mean of the known ratings of each item, and `all_mean` the mean of all known ratings. Round to 4.", setup, bad, [["[float(v) for v in item_mean]", ev(setup + "\n" + s, "[float(v) for v in item_mean]"), "item_mean is wrong."], ["float(all_mean)", ev(setup + "\n" + s, "float(all_mean)"), "all_mean is wrong."]], "known = R > 0", s)

def buys(rng, U, I):
    while True:
        X = [[int(rng.random() < .45) for _ in range(I)] for _ in range(U)]
        if all(1 <= sum(c) for c in zip(*X)) and all(1 <= sum(r) < I for r in X): return X
@code_t("similar")
def k_cos(rng):
    X = buys(rng, 7, 5); i = rng.randrange(5); setup = NP + f"X = np.array({X})     # rows: users, columns: items"; s = f"both = X.T @ X\nsize = np.sqrt(np.diag(both))\nsim = both / np.outer(size, size)\nnp.fill_diagonal(sim, 0)\nrow = [round(float(v), 4) for v in sim[{i}]]"
    return task("k_cos", "Item similarities", f"Set `sim` to the 5 × 5 table of cosine similarities between the items, with 0 on the diagonal (not rounded). Set `row` to the similarities of item {i} to all items, as a list rounded to 4.", setup, "sim = \nrow = ", [["[float(v) for v in row]", ev(setup + "\n" + s, "row"), "row is wrong."], ["round(float(sim.sum()), 4)", ev(setup + "\n" + s, "round(float(sim.sum()), 4)"), "sim is wrong: check the diagonal."]], "both = X.T @ X holds the common users, and its diagonal the users of each item", s)
@code_t("similar")
def k_neigh(rng):
    while True:
        R = [[rng.randint(1, 5) for _ in range(5)] for _ in range(3)]
        if all(len(set(r)) > 2 for r in R) and all(len(set(r[:4])) > 2 for r in R): break
    setup = NP + f"R = np.array({R}, float)     # stars of Ana, Ben and Cem for 5 dishes"; s = "C = R - R.mean(axis=1, keepdims=True)\ndef cosine(a, b): return float(a @ b / np.sqrt((a @ a) * (b @ b)))\nab, ac = round(cosine(C[0], C[1]), 4), round(cosine(C[0], C[2]), 4)\ncentred = [round(float(v), 4) for v in C[0]]"
    return task("k_neigh", "Centre, then compare", "Set `centred` to Ana's ratings minus her own mean, as a list rounded to 4. Set `ab` and `ac` to the cosine similarity of the **centred** ratings of Ana and Ben, and of Ana and Cem, rounded to 4.", setup, "centred = \nab = \nac = ", [["[float(v) for v in centred]", ev(setup + "\n" + s, "centred"), "centred is wrong."], ["float(ab)", ev(setup + "\n" + s, "ab"), "ab is wrong."], ["float(ac)", ev(setup + "\n" + s, "ac"), "ac is wrong."]], "R.mean(axis=1, keepdims=True) is each person's own mean", s)
@code_t("similar")
def k_show(rng):
    while True:
        n = 6; S = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i): S[i][j] = S[j][i] = rng.randint(0, 90) / 100
        have = rng.sample(range(n), 2); t = [round(sum(S[i][j] for j in have), 2) for i in range(n) if i not in have]
        if len(set(t)) == 4 and min(t) > 0: break
    x = [int(i in have) for i in range(n)]; setup = NP + f"sim = np.array({S})\nx = np.array({x})     # 1 = the user has this item"; s = "def recommend(sim, x, k):\n    score = np.where(x == 1, -np.inf, sim @ x)\n    order = np.argsort(-score)\n    return [int(i) for i in order if x[i] == 0][:k]"
    return task("k_show", "From similarities to a list", "Write `recommend(sim, x, k)`: the numbers of at most `k` items that the user does not have, best first. The score of an item is the sum of its similarities to the items that the user has.", setup, "def recommend(sim, x, k):\n    pass", [["[int(v) for v in recommend(sim, x, 3)]", ev(setup + "\n" + s, "recommend(sim, x, 3)"), "The list is wrong."], ["[int(v) for v in recommend(sim, x, 10)]", ev(setup + "\n" + s, "recommend(sim, x, 10)"), "Never show an item that the user has, also when k is large."]], "score = sim @ x", s)
@code_t("similar")
def k_fixshrink(rng):
    n = 5; t = rng.choice([5, 10, 20]); sim = [1.0, .9] + [round(rng.uniform(.4, .75), 2) for _ in range(n - 2)]; c = [rng.randint(1, 2), rng.randint(2, 3)] + rng.sample(range(20, 80), n - 2); o = rng.sample(range(n), n); sim, c = [sim[i] for i in o], [c[i] for i in o]; setup = NP + f"sim = np.array({sim})\ncommon = np.array({c})     # common users of each pair"; bad = f"shrunk = sim * {t} / (common + {t})\nbest = int(np.argmax(shrunk))\nshrunk = shrunk.round(4)"; s = f"shrunk = sim * common / (common + {t})\nbest = int(np.argmax(shrunk))\nshrunk = shrunk.round(4)"
    return task("k_fixshrink", "Repair the shrinking", f"Pairs with few common users should be pulled towards 0, with strength {t}. This program does the opposite: pairs with **many** common users are pulled down. Repair the formula. `best` is the number of the strongest pair after shrinking.", setup, bad, [["[float(v) for v in shrunk]", ev(setup + "\n" + s, "[float(v) for v in shrunk]"), "shrunk is wrong: sim × n / (n + s)."], ["int(best)", ev(setup + "\n" + s, "best"), "best is wrong."]], "The factor must be near 1 when there are many common users", s)

def stars(rng, U, I, gaps):
    while True:
        R = [[rng.randint(1, 5) for _ in range(I)] for _ in range(U)]
        for u, i in rng.sample([(u, i) for u in range(U) for i in range(I)], gaps): R[u][i] = None
        if all(sum(v is not None for v in r) > 1 for r in R) and all(sum(v is not None for v in c) > 1 for c in zip(*R)): return "[" + ", ".join("[" + ", ".join("np.nan" if v is None else str(v) for v in r) + "]" for r in R) + "]"
@code_t("factors")
def k_offsets(rng):
    setup = NP + f"R = np.array({stars(rng, 5, 4, 5)})"; u, i = rng.randrange(5), rng.randrange(4); s = f"mu = np.nanmean(R)\nbu = np.nanmean(R, axis=1) - mu\nbi = np.nanmean(R - bu[:, None], axis=0) - mu\nguess = round(float(mu + bu[{u}] + bi[{i}]), 4)\nbu, bi = [round(float(v), 4) for v in bu], [round(float(v), 4) for v in bi]"
    return task("k_offsets", "Simple offsets", f"Gaps are NaN. `mu` is the mean of all known stars. `bu`: for each user, the mean of the known stars minus μ. `bi`: for each item, the mean of (stars − μ − offset of the user) over the known stars. Set `guess` to μ + b_u + b_i for user {u} and item {i}. Lists `bu` and `bi` and the number `guess` are rounded to 4 at the end.", setup, "mu = \nbu = \nbi = \nguess = ", [["[float(v) for v in bu]", ev(setup + "\n" + s, "bu"), "bu is wrong."], ["[float(v) for v in bi]", ev(setup + "\n" + s, "bi"), "bi is wrong: first take away the offset of the user."], ["float(guess)", ev(setup + "\n" + s, "guess"), "guess is wrong."]], "np.nanmean(R - bu[:, None], axis=0) - mu", s)
@code_t("factors")
def k_step(rng):
    F = lambda: [round(rng.uniform(-1.2, 1.2), 1) for _ in range(3)]; p, q = F(), F(); r = rng.choice([-1.5, -1, 1, 1.5, 2]); eta, lam = rng.choice([.05, .1, .2]), rng.choice([.05, .1, .3]); setup = NP + f"p, q = np.array({p}), np.array({q})"
    s = "def step(p, q, r, eta, lam):\n    e = r - p @ q\n    return p + eta * (e * q - lam * p), q + eta * (e * p - lam * q)"; x = f"[[round(float(v), 5) for v in a] for a in step(p, q, {r}, {eta}, {lam})]"
    return task("k_step", "One gradient step", "Write `step(p, q, r, eta, lam)` for one rating `r` (offsets are already taken away). With e = r − p · q, return the new p and the new q: p + η(e × q − λ × p) and q + η(e × p − λ × q). Use the **old** p for the new q, and do not change the inputs.", setup, "def step(p, q, r, eta, lam):\n    pass", [[x, ev(setup + "\n" + s, x), "The new factors are wrong."], ["[p.tolist(), q.tolist()]", [p, q], "Do not change the inputs p and q."]], "e = r - p @ q, then calculate both new vectors before you store them", s)
@code_t("factors")
def k_loss(rng):
    M = lambda n: [[round(rng.uniform(-1, 1), 1) for _ in range(2)] for _ in range(n)]; lam = rng.choice([.1, .5, 1, 2]); setup = NP + f"R = np.array({stars(rng, 4, 3, 4)})\nP = np.array({M(4)})\nQ = np.array({M(3)})\nmu = 3.0"; s = f"known = ~np.isnan(R)\nE = (R - mu - P @ Q.T)[known]\nrmse = round(float(np.sqrt((E ** 2).mean())), 4)\nloss = round(float((E ** 2).sum() + {lam} * ((P ** 2).sum() + (Q ** 2).sum())), 4)"
    return task("k_loss", "Only the known cells", f"A model without offsets predicts μ + p_u · q_i. Set `rmse` to its RMSE over the known cells (gaps are NaN). Set `loss` to the sum of the squared errors over the known cells plus {lam} × the sum of all squared numbers in `P` and `Q`. Round both to 4.", setup, "rmse = \nloss = ", [["float(rmse)", ev(setup + "\n" + s, "rmse"), "rmse is wrong."], ["float(loss)", ev(setup + "\n" + s, "loss"), "loss is wrong."]], "E = (R - mu - P @ Q.T)[~np.isnan(R)]", s)
@code_t("factors")
def k_fixsgd(rng):
    setup = NP + f"R = np.array({stars(rng, 4, 4, 4)}) - 3        # stars minus 3, gaps are NaN\nrng = np.random.default_rng({rng.randint(0, 99)})\nP, Q = rng.normal(0, 0.1, (4, 2)), rng.normal(0, 0.1, (4, 2))"; n = rng.choice([20, 30, 40])
    body = lambda c, a: f"for _ in range({n}):\n    for u in range(4):\n        for i in range(4):\n{c}            e = R[u, i] - P[u] @ Q[i]\n            old = P[u].copy()\n            P[u] {a}= 0.05 * (e * Q[i] - 0.1 * P[u])\n            Q[i] {a}= 0.05 * (e * old - 0.1 * Q[i])\nerror = round(float(np.nanmean((R - P @ Q.T) ** 2)), 4)"
    s = body("            if np.isnan(R[u, i]): continue\n", "+"); bad = body("", "-")
    return task("k_fixsgd", "Repair the training loop", "This loop should learn two factors with gradient steps. It has two mistakes: it also uses the gaps (NaN), and it moves the factors the wrong way. Repair both. Keep the order of the loops, the learning rate of 0.05 and λ = 0.1.", setup, bad, [["bool(np.isfinite(P).all() and np.isfinite(Q).all())", True, "There are NaN values in the factors: skip the gaps."], ["float(error)", ev(setup + "\n" + s, "error"), "error is wrong: does each step lower the error?"]], "if np.isnan(R[u, i]): continue", s)

@code_t("rank")
def k_atk(rng):
    it = rng.sample(range(10, 60), 12); L = it[:6]; T = sorted(rng.sample(L, rng.randint(1, 3)) + it[6:6 + rng.randint(2, 4)]); k = rng.choice([3, 4, 5]); setup = f"shown = {L}       # best first\nchosen = {T}     # what the user chose later"; s = "def at_k(shown, chosen, k):\n    if not chosen: return None\n    hits = len(set(shown[:k]) & set(chosen))\n    return [round(hits / k, 4), round(hits / len(chosen), 4)]"
    return task("k_atk", "Precision and recall at k", "Write `at_k(shown, chosen, k)`: the list `[precision, recall]` for the first `k` places, each rounded to 4. If the user chose nothing, return `None`.", setup, "def at_k(shown, chosen, k):\n    return 0", [[f"at_k(shown, chosen, {k})", ev(setup + "\n" + s, f"at_k(shown, chosen, {k})"), "The result is wrong."], ["at_k(shown, chosen, 6)", ev(setup + "\n" + s, "at_k(shown, chosen, 6)"), "The result is wrong for k = 6."], ["at_k(shown, [], 3)", None, "Without a later choice there is no result: return None."]], "hits = len(set(shown[:k]) & set(chosen))", s)
@code_t("rank")
def k_ndcg(rng):
    k = 5; H = [hitlist(rng, k, rng.randint(1, 3)) for _ in range(3)]; M = [sum(h) + rng.randint(0, 4) for h in H]; setup = NP + f"hits = {H}       # one list per user, place 1 first\nrelevant = {M}                 # all relevant items of each user"
    s = "def ndcg(h, m):\n    value = 1 / np.log2(np.arange(len(h)) + 2)\n    return float((np.array(h) * value).sum() / value[:min(m, len(h))].sum())\neach = [round(ndcg(h, m), 4) for h, m in zip(hits, relevant)]\nmean = round(float(np.mean([ndcg(h, m) for h, m in zip(hits, relevant)])), 4)"
    return task("k_ndcg", "NDCG for three users", "Set `each` to the list of the NDCG at 5 of the three users, rounded to 4. The best list has min(m, 5) hits at the top, where m is the number of relevant items. Set `mean` to the mean of the three **unrounded** values, rounded to 4.", setup, "each = \nmean = ", [["[float(v) for v in each]", ev(setup + "\n" + s, "each"), "each is wrong."], ["float(mean)", ev(setup + "\n" + s, "mean"), "mean is wrong."]], "value = 1 / np.log2(np.arange(5) + 2)", s)
@code_t("rank")
def k_ap(rng):
    H = [hitlist(rng, rng.choice([5, 6, 7]), rng.randint(2, 3)) for _ in range(2)]; M = [len(H[0]) + rng.randint(1, 4), sum(H[1]) + rng.randint(0, 2)]; s = "def average_precision(hits, m):\n    found, total = 0, 0\n    for place, h in enumerate(hits, 1):\n        if h:\n            found += 1\n            total += found / place\n    return round(total / min(m, len(hits)), 4)"
    return task("k_ap", "Average precision", "Write `average_precision(hits, m)`. `hits` is a list of 0 and 1, place 1 first, and `m` is the number of relevant items. Add up the precision at every place with a hit, divide by the smaller of `m` and the length of the list, and round to 4.", "", "def average_precision(hits, m):\n    pass", [[f"[float(average_precision(h, m)) for h, m in zip({H}, {M})]", ev(s, f"[average_precision(h, m) for h, m in zip({H}, {M})]"), "average_precision is wrong."], ["float(average_precision([0, 0, 0], 2))", 0.0, "Without a hit the result is 0."]], "for place, h in enumerate(hits, 1):", s)
@code_t("rank")
def k_fixtime(rng):
    it = rng.sample(rng.choice(ITEMS), 5)
    while True:
        D = [(rng.choice(USERS), rng.choice(it), d) for d in range(1, 25)]; cut = rng.randint(15, 18); setup = f"import pandas as pd\ndf = pd.DataFrame({D}, columns=['user', 'item', 'day'])"; bad = "test = df.sample(frac=0.3, random_state=0)\ntrain = df.drop(test.index)\ncount = df['item'].value_counts()\ntop = sorted(count.index, key=lambda i: (-count[i], i))[:2]\nhits = int(test['item'].isin(top).sum())"
        s = f"train, test = df[df['day'] < {cut}], df[df['day'] >= {cut}]\ncount = train['item'].value_counts()\ntop = sorted(count.index, key=lambda i: (-count[i], i))[:2]\nhits = int(test['item'].isin(top).sum())"
        if ev(setup + "\n" + s, "top") != ev(setup + "\n" + bad, "top"): break
    return task("k_fixtime", "Repair the split", f"The test should copy real use: `train` holds the rows before day {cut}, `test` the rows from day {cut} on, and the two most popular items in `top` come from the training rows only. Repair the program. `hits` counts the test rows whose item is in `top`.", setup, bad, [["sorted(int(v) for v in test['day'])", list(range(cut, 25)), "test must hold the last days."], ["int(train['day'].max())", cut - 1, "train must end before the test starts."], ["list(top)", ev(setup + "\n" + s, "top"), "top is wrong: count only training rows."], ["int(hits)", ev(setup + "\n" + s, "hits"), "hits is wrong."]], "df[df['day'] < day] and df[df['day'] >= day]", s)

@code_t("real")
def k_cover(rng):
    n = rng.choice([20, 25, 40, 50]); L = {u: rng.sample(range(1, 13), 3) for u in USERS}; setup = f"lists = {L}\nn_items = {n}"; s = "from collections import Counter\ncount = Counter(i for l in lists.values() for i in l)\ncoverage = round(len(count) / n_items, 4)\nonce = sorted(i for i, c in count.items() if c == 1)"
    return task("k_cover", "How much is shown?", "`lists` holds the items shown to each user. Set `coverage` to the share of all `n_items` items that appear in at least one list, rounded to 4. Set `once` to the sorted list of the items that appear in exactly one list.", setup, "coverage = \nonce = ", [["float(coverage)", ev(setup + "\n" + s, "coverage"), "coverage is wrong."], ["[int(v) for v in once]", ev(setup + "\n" + s, "once"), "once is wrong."]], "Counter from collections counts how often each item appears", s)
@code_t("real")
def k_vary(rng):
    n, w, k = 6, rng.choice([.5, 1.0]), 4; s = "def varied(score, sim, k, w):\n    chosen = [int(np.argmax(score))]\n    while len(chosen) < k:\n        value = score - w * sim[:, chosen].max(axis=1)\n        value[chosen] = -np.inf\n        chosen.append(int(np.argmax(value)))\n    return chosen"
    while True:
        sc = [v / 100 for v in rng.sample(range(40, 99), n)]; S = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        for i in range(n):
            for j in range(i): S[i][j] = S[j][i] = rng.choice([.05, .1, .3, .6, .8, .9])
        setup = NP + f"score = np.array({sc})\nsim = np.array({S})"; a = ev(setup + "\n" + s, f"varied(score, sim, {k}, {w})"); b = ev(setup, "[int(v) for v in np.argsort(-score)[:4]]")
        c, ok = [a[0]], True
        for x in a[1:]:
            v = sorted((sc[i] - w * max(S[i][j] for j in c) for i in range(n) if i not in c), reverse=True); ok &= v[0] - v[1] > 1e-6; c.append(x)
        if ok and a != b and a != ev(setup + "\n" + s.replace(".max(axis=1)", ".mean(axis=1)"), f"varied(score, sim, {k}, {w})"): break
    return task("k_vary", "A list with variety", "Write `varied(score, sim, k, w)`: a list of `k` item numbers. The first is the item with the highest score. Then add, one at a time, the item with the highest value of score − w × (largest similarity to an item already in the list). No item twice.", setup, "def varied(score, sim, k, w):\n    pass", [[f"[int(v) for v in varied(score, sim, {k}, {w})]", a, "The list is wrong."], ["[int(v) for v in varied(score, sim, 4, 0)]", b, "With w = 0 this is the plain order of the scores."]], "sim[:, chosen].max(axis=1)", s)
@code_t("real")
def k_profile(rng):
    while True:
        A = [[int(rng.random() < .45) for _ in range(4)] for _ in range(8)]
        for i, r in enumerate(A): r[i % 4] = 1
        t = rng.sample(range(5), 3); setup = NP + f"F = np.array({A})     # items x subjects\ntaken = {t}          # items 5, 6 and 7 are new"; s = "profile = F[taken].mean(axis=0)\nnew = F[5:]\nscore = new @ profile / np.sqrt((new ** 2).sum(axis=1) * (profile ** 2).sum())\nbest = 5 + int(np.argmax(score))\nprofile = [round(float(v), 4) for v in profile]"; v = sorted(ev(setup + "\n" + s, "[float(v) for v in score]"))
        if v[-1] - v[-2] > 1e-6 and ev(setup + "\n" + s, "5 + int(np.argmax(new @ F[taken].mean(axis=0))) != best"): break     # the plain product must fail
    return task("k_profile", "A new item for a known user", "Set `profile` to the mean of the subject rows of the items in `taken`, as a list rounded to 4. Set `best` to the number of the **new** item (5, 6 or 7) with the highest cosine similarity to the unrounded profile.", setup, "profile = \nbest = ", [["[float(v) for v in profile]", ev(setup + "\n" + s, "profile"), "profile is wrong."], ["int(best)", ev(setup + "\n" + s, "best"), "best is wrong: use the cosine, and the number in the full table."]], "Cosine: the product divided by the lengths of both vectors", s)
@code_t("real")
def k_fixviews(rng):
    it = rng.sample(rng.choice(ITEMS), 5); t = rng.choice([50, 100, 200])
    while True:
        V = [rng.choice([5, 8]), rng.randint(300, 900), rng.randint(300, 900), rng.randint(2000, 5000), rng.randint(6000, 9000)]; R = [.4, .12, .05, .04, .03]; C = [max(1, round(v * r * rng.uniform(.8, 1.2))) for v, r in zip(V, R)]; o = rng.sample(range(5), 5); setup = NP + f"items = {[it[i] for i in o]}\nshown = np.array({[V[i] for i in o]})\nclicks = np.array({[C[i] for i in o]})"
        bad = "rate = clicks / clicks.sum()\norder = [items[i] for i in np.argsort(-rate)]\nrate = rate.round(4)"; s = f"overall = clicks.sum() / shown.sum()\nrate = (clicks + {t} * overall) / (shown + {t})\norder = [items[i] for i in np.argsort(-rate)]\nrate = rate.round(4)"
        if ev(setup + "\n" + s, "order") != ev(setup + "\n" + bad, "order") and len(set(ev(setup + "\n" + s, "rate.tolist()"))) == 5: break
    return task("k_fixviews", "Repair the ranking", f"The program orders items by their share of all clicks, so items that were shown often win. Repair `rate`: the clicks **per view**, damped with strength {t}: (clicks + {t} × overall rate) / (shown + {t}). The overall rate is all clicks divided by all views. `order` holds the names, best first.", setup, bad, [["[float(v) for v in rate]", ev(setup + "\n" + s, "rate.tolist()"), "rate is wrong."], ["list(order)", ev(setup + "\n" + s, "order"), "order is wrong."]], "overall = clicks.sum() / shown.sum()", s)

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
