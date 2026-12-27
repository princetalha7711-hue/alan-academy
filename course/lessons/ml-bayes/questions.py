# Machine Learning lesson 8 (naive Bayes): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m

NP = "import numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
WORDS = {"outage": ["power", "dark", "fuse", "lights", "cut"], "billing": ["bill", "refund", "charge", "amount", "paid"], "moving": ["address", "keys", "flat", "contract", "tenant"]}
CASES = [("messages", "spam", "normal", "the word “prize”"), ("bus trips", "late", "on time", "heavy rain"), ("card payments", "fraud", "genuine", "a foreign address"),
         ("bottles", "faulty", "good", "a scratched label"), ("tomato plants", "infected", "healthy", "brown spots"), ("bookings", "cancelled", "kept", "a change of date")]
def table(rng, n=None, k=3):
    """0/1 clues X and class y (0 or 1); every class has at least 4 rows."""
    n = n or rng.choice([12, 14, 16]); a = rng.randint(4, n - 5); y = [1] * a + [0] * (n - a); rng.shuffle(y)
    hi, lo = [rng.choice([.6, .7, .8]) for _ in range(k)], [rng.choice([.2, .3, .4]) for _ in range(k)]
    return y, [[int(rng.random() < (hi if c else lo)[j]) for j in range(k)] for c in y]
def message(rng, team, n=4):
    return " ".join(rng.choice(WORDS[team]) if rng.random() < .7 else rng.choice(["please", "help", "meter", "today"]) for _ in range(n))
def inbox(rng, per=3):
    teams = rng.sample(list(WORDS), 2); rows = [(message(rng, t), t) for t in teams for _ in range(per + rng.randint(0, 1))]; rng.shuffle(rows)
    return sorted(teams), [t for t, _ in rows], [c for _, c in rows]

# ---------------- multiple choice ----------------
@mcq_t("rule")
def m_post(rng):
    what, a, b, clue = rng.choice(CASES); na, nb = rng.choice([100, 200, 300]), rng.choice([600, 800, 900]); ca, cb = na * rng.choice([3, 4, 6]) // 10, nb * rng.choice([1, 2, 3]) // 20; r = ca / (ca + cb)
    return finish(rng, "m_post", f"There are {na} {a} and {nb} {b} {what}. The clue “{clue}” appears in {ca} of the {a} ones and {cb} of the {b} ones. A new case has it. What is the posterior of “{a}”?", "", f"{r:.1%}",
                  [f"{ca / na:.1%}", f"{ca / (na + nb):.1%}", f"{ca / na / (ca / na + cb / nb):.1%}", f"{cb / (ca + cb):.1%}", f"{na / (na + nb):.1%}"], f"Look only at the cases with the clue: {ca} / ({ca} + {cb}). Forgetting that “{a}” is rare gives a number that is too high.")
@mcq_t("rule")
def m_scores(rng):
    s = rng.sample([2, 3, 5, 6, 8, 12], 3); t = sum(s)
    return finish(rng, "m_scores", f"Prior × likelihood gives the scores {s[0] / 100:g}, {s[1] / 100:g} and {s[2] / 100:g} for three classes. What is the posterior of the first class?", "", f"{s[0] / t:.3f}",
                  [f"{s[0] / 100:.3f}", f"{1 - (s[1] + s[2]) / 100:.3f}", f"{s[0] / (s[1] + s[2]) + .001:.3f}"], f"Divide by the sum of all scores: {s[0]} / {t}.")
@mcq_t("rule")
def m_shift(rng):
    what, a, b, clue = rng.choice(CASES); ratio = rng.choice([4, 5, 10, 20]); q = rng.choice([1, 2, 5, 10]); p = ratio * q / (ratio * q + 100 - q)
    return finish(rng, "m_shift", f"The clue “{clue}” is {ratio} times as common in {a} {what} as in {b} ones. Only {q}% of all {what} are {a}. What is the posterior of “{a}” for a case with this clue?", "", f"{p:.1%}",
                  [f"{ratio / (ratio + 1):.1%}", f"{ratio * q / 100:.1%}" if ratio * q < 100 else "95.0%", f"{1 - p:.1%}", f"{q / 100:.1%}", f"{p / 2:.1%}"], f"Scores in proportion: {ratio} × {q} against 1 × {100 - q}. A rare class needs strong evidence.")
@mcq_t("rule")
def m_name(rng):
    what, a, b, clue = rng.choice(CASES); p = rng.choice([15, 25, 35, 45]); names = ["the prior", "the likelihood", "the posterior", "the sum of the scores"]
    text, right = rng.choice([(f"{p}% of all {what} are {a}", names[0]), (f"{p}% of the {a} {what} have {clue}", names[1]), (f"{p}% of the {what} with {clue} are {a}", names[2])])
    return finish(rng, "m_name", f"You want to know whether a case is **{a}**. Which part of Bayes' rule is this: “{text}”?", "", right, [n for n in names if n != right], "Prior: the class before the clue. Likelihood: the clue inside the class. Posterior: the class among cases with the clue.")
@mcq_t("naive")
def m_params(rng):
    k, n = rng.choice([2, 3, 4]), rng.randint(8, 20)
    return finish(rng, "m_params", f"A naive Bayes model has {n} yes/no clues and {k} classes. How many shares P(clue given class) must it estimate?", "", f"{n * k:,}", [f"{2 ** n * k:,}", f"{2 ** n:,}", f"{n + k:,}"], f"One share per clue and class: {n} × {k}. A full table of combinations would need 2^{n} rows for each class.")
@mcq_t("naive")
def m_absent(rng):
    pr = rng.choice([.2, .3, .4]); a, b = rng.choice([.6, .7, .8]), rng.choice([.4, .9]); s = pr * a * (1 - b); f = lambda v: f"{v:.3f}"
    return finish(rng, "m_absent", f"For the class “late”, the prior is {pr}. The share of rain is {a} and the share of road works is {b}. Today it rains and there are no road works. What is the score of “late”?", "", f(s), [f(pr * a * b), f(pr * a), f(pr * (1 - a) * (1 - b)), f(a * (1 - b))], f"An absent clue uses 1 − share: {pr} × {a} × {1 - b:.1f}.")
@mcq_t("naive")
def m_logwin(rng):
    base = rng.randint(200, 900); names = rng.sample(["billing", "outage", "moving", "sales"], 3); d = rng.sample(range(1, 40), 3); v = [-(base + x) for x in d]; w = names[v.index(max(v))]; l = names[v.index(min(v))]; m = [n for n in names if n not in (w, l)][0]
    return finish(rng, "m_logwin", f"The log scores are {names[0]} {v[0]}, {names[1]} {v[1]} and {names[2]} {v[2]}.".replace("-", "−") + " Which class does naive Bayes choose?", "", f"{w}", [f"{l}", f"{m}", "none, as probabilities are never negative"], "The highest log score wins, and that is the one closest to zero.")
@mcq_t("naive")
def m_copies(rng):
    a, b = rng.choice([(.6, .2), (.8, .4), (.6, .3), (.9, .3)]); k = rng.choice([2, 3]); r = a / b; one, p = r / (r + 1), r ** k / (r ** k + 1)
    return finish(rng, "m_copies", f"Two classes are equally common. A clue has share {a} in class A and {b} in class B. The same clue is stored in {k} columns. What does naive Bayes give for A when the clue is present?", "", f"{p:.1%}", [f"{one:.1%}", f"{one / k:.1%}", f"{min(k * one, .999):.1%}" if k * one < 1 else "99.9%"], f"It multiplies the clue {k} times: {a}^{k} against {b}^{k}. The honest answer is {one:.1%}.")
@mcq_t("smooth")
def m_share(rng):
    c, t, v = rng.randint(0, 6), rng.choice([20, 30, 40, 60]), rng.choice([10, 25, 50])
    while c * v == t: c = rng.randint(0, 6)   # the plain share would be the same number
    return finish(rng, "m_share", f"A class has {t} words in total, and the count of “refund” is {c}. The vocabulary has {v} words. What is the smoothed share with α = 1?", "", f"{c + 1} / {t + v}", [f"{c} / {t}", f"{c + 1} / {t + 1}", f"{c} / {t + v}"], "Add 1 to the count, and 1 for every vocabulary word to the total.")
@mcq_t("smooth")
def m_yesno(rng):
    n, a = rng.choice([5, 8, 10, 12]), rng.choice([.5, 1, 2]); c = rng.randint(0, n - 1)
    return finish(rng, "m_yesno", f"{c} of the {n} late trips had fog. Fog is a yes/no clue. What is its smoothed share with α = {a:g}?", "", f"{c + a:g} / {n + 2 * a:g}", [f"{c + a:g} / {n + a:g}", f"{c + a:g} / {n:g}", f"{c:g} / {n + 2 * a:g}"], f"There are two possible values, yes and no, so the total grows by 2 × {a:g}.")
@mcq_t("smooth")
def m_zero(rng):
    team = rng.choice(list(WORDS)); w = rng.choice([x for t in WORDS if t != team for x in WORDS[t]]); k = rng.randint(3, 9)
    return finish(rng, "m_zero", f"No “{team}” message in the training data has the word “{w}”. A new message has {k} typical {team} words and also “{w}”. What happens without smoothing?", "", f"The score of “{team}” becomes exactly zero", [f"The {k} typical words still win", f"The word “{w}” is skipped, because its count is zero", "The score is divided by the number of words"], "One factor of zero makes the whole product zero, however strong the other words are.")
@mcq_t("smooth")
def m_alpha(rng):
    big = rng.random() < .5; n = rng.choice([50, 80, 120]); a = rng.choice([5000, 20000]) if big else rng.choice([.00001, .000001])
    A, B = "The word shares become almost equal in all classes", "Rare words that were seen once decide too much"
    return finish(rng, "m_alpha", f"A text model learns from {n} messages with α = {a:f}".rstrip("0").rstrip(".") + ". What is the likely problem?", "", A if big else B, [B if big else A, "The priors of the classes become zero", "The model can no longer handle words that it has never seen"], "A huge α drowns the counts. A tiny α leaves almost zero shares for words that a class never used.")
@mcq_t("text")
def m_bag(rng):
    w = rng.sample(["bill", "power", "meter", "refund", "street"], 3); k = rng.randint(2, 4); seq = [w[0]] * k + [w[1]] * rng.randint(1, 3) + [w[2]]; rng.shuffle(seq); c = lambda t: str([t.count(x) for x in sorted(w)]); alt = [sorted(w)[i] for i in (2, 0, 1)]
    right = c(seq); wr = [str([1, 1, 1]), str([seq.count(x) for x in alt]), str([seq.count(x) + 1 for x in sorted(w)]), str([seq.count(x) for x in reversed(sorted(w))])]
    return finish(rng, "m_bag", f"The vocabulary is {', '.join(sorted(w))}. What is the bag-of-words row for “{' '.join(seq)}”?", "", right, [x for x in wr if x != right] + [str([0, 0, 1])], "One cell for each vocabulary word, in the order of the vocabulary, with the number of times it appears.")
@mcq_t("text")
def m_missing(rng):
    team = rng.choice(list(WORDS)); w = rng.choice(WORDS[team]); p = rng.choice([.6, .7, .8])
    return finish(rng, "m_missing", f"“{w}” is in {p:.0%} of the {team} messages. A new message does **not** contain it. How do the two text models use this?", "", f"Bernoulli multiplies by {1 - p:.1f}, multinomial ignores it", [f"Multinomial multiplies by {1 - p:.1f}, Bernoulli ignores it", f"Both multiply the score by {1 - p:.1f}", "Neither uses it, because a model can only learn from words that are present"], "For Bernoulli a missing word is evidence. Multinomial looks only at the words in the message.")
@mcq_t("text")
def m_unknown(rng):
    a, b = rng.choice([(60, 40), (70, 30), (55, 45), (80, 20)]); t = rng.sample(list(WORDS), 2)
    return finish(rng, "m_unknown", f"{a}% of the training messages are {t[0]} and {b}% are {t[1]}. A new message has no word from the vocabulary. What does `predict_proba` give for {t[0]}?", "", f"{a / 100:.2f}", ["0.50", "0.00", "an error, as there is nothing to count"], "Unknown words are skipped. Without evidence the posterior equals the prior.")
@mcq_t("text")
def m_row(rng):
    a, b, c = rng.randint(40, 90), rng.randint(3, 12), rng.randint(13, 25); n = a + b + c; col = rng.randint(100, 150)
    return finish(rng, "m_row", f"In a confusion matrix, the row of the real “outage” messages is: billing {b}, moving {c}, outage {a}. In total {a + col} messages were predicted as “outage”. Which share of the real outages reached the right team?", "", f"{a / n:.1%}", [f"{a / (a + col):.1%}", f"{(b + c) / n:.1%}", f"{a / (n + col):.1%}", f"{c / n:.1%}"], f"Stay in the row of real outages: {a} / ({b} + {c} + {a}).")
@mcq_t("gauss")
def m_which(rng):
    data, right = rng.choice([("temperature, pressure and vibration of a pump", "GaussianNB"), ("how often each of 5,000 words appears in a complaint", "MultinomialNB"), ("twelve yes/no answers on a form", "BernoulliNB"), ("colour, shape and material codes (0, 1, 2, ...) of a product", "CategoricalNB"), ("height, weight and age of a player", "GaussianNB"), ("counts of each item in a shopping basket", "MultinomialNB")])
    return finish(rng, "m_which", f"The columns are **{data}**. Which version of naive Bayes fits best?", "", right, [x for x in ["GaussianNB", "MultinomialNB", "BernoulliNB", "CategoricalNB"] if x != right], "Bell curves for measurements, multinomial for counts, Bernoulli for yes/no, categorical for codes.")
@mcq_t("gauss")
def m_stream(rng):
    c, d, k = rng.choice([2, 3, 4]), rng.choice([50, 200, 1000]), rng.choice([10_000, 500_000])
    return finish(rng, "m_stream", f"`MultinomialNB` has seen {k:,} rows with {d:,} columns and {c} classes through `partial_fit`. How many word counts does it keep?", "", f"{c * d:,}", [f"{k * d:,}", f"{k:,}", f"{d:,}"], f"One count per class and column: {c} × {d:,}. The rows themselves are not needed.")
@mcq_t("gauss")
def m_sure(rng):
    s, h = rng.choice([97, 98, 99]), rng.choice([70, 74, 78]); d = rng.choice(["ten sensors that measure the same heat", "eight columns that repeat the customer's income", "six near copies of one blood value"])
    return finish(rng, "m_sure", f"Naive Bayes says {s}% on average, but is right in {h}% of cases. The data has {d}. What is the best explanation?", "", "The same evidence was multiplied several times", ["The model has too few columns", f"The test is wrong, because the model knows that it is {s}% sure", "Smoothing was too strong, which always makes a model more certain"], "Columns that repeat each other are treated as new evidence each time.")
@mcq_t("gauss")
def m_density(rng):
    m1, s1, s2 = rng.randint(20, 60), rng.choice([1, 2]), rng.choice([5, 6]); x = m1 + 4 * s1; m2 = x + 4
    return finish(rng, "m_density", f"Two classes are equally common. Class A has mean {m1} and standard deviation {s1}. Class B has mean {m2} and standard deviation {s2}. Which class fits the value {x} better?", "", f"B, as {x} is less than one deviation from its mean", [f"A, as its mean is only {x - m1} away" if x - m1 != 4 else "A, as its curve is narrower and taller", "Neither, as the value is not a mean", f"A, as a small standard deviation always gives the greater height, at {x} and everywhere else"], f"{x} is 4 deviations from A's mean, where A's narrow curve is almost zero.")
@mcq_t("gauss")
def m_win(rng):
    s, a = rng.choice([(f"{rng.randint(40, 90)} labelled messages and a first model by tonight", "Naive Bayes"), (f"{rng.randint(2, 9)} million rows with strongly related columns, and accuracy is all that counts", "Logistic regression or boosting")])
    return finish(rng, "m_win", f"What is a sensible first choice for: **{s}**?", "", a, [x for x in ["Naive Bayes", "Logistic regression or boosting"] if x != a] + ["Always the class with the smallest prior", "No model, only the vocabulary"], "Naive Bayes needs little data. With many rows and related columns, models that weigh columns together go further.")

# ---------------- coding ----------------
@code_t("rule")
def k_post(rng):
    k = rng.choice([3, 4]); names = rng.sample(["dry soil", "fungus", "low nitrogen", "insects", "frost"], k); w = [rng.randint(1, 9) for _ in names]; p = [round(v / sum(w), 2) for v in w]; p[-1] = round(1 - sum(p[:-1]), 2); l = rng.sample([.05, .1, .2, .35, .5, .75, .9], k)
    setup = NP + f"causes = {names}\nprior = np.array({p})\nlikelihood = np.array({l})"
    return task("k_post", "From priors to posteriors", "Set `posterior` to the list of posteriors of all causes, rounded to 3, and `winner` to the name of the most probable cause.", setup, "posterior = \nwinner = ",
                [["[float(v) for v in posterior]", ev(setup, "[float(v) for v in (prior * likelihood / (prior * likelihood).sum()).round(3)]"), "posterior is wrong."], ["str(winner)", ev(setup, "causes[int((prior * likelihood).argmax())]"), "winner is wrong."]], "score = prior * likelihood, then divide by score.sum()",
                "score = prior * likelihood\nposterior = (score / score.sum()).round(3).tolist()\nwinner = causes[score.argmax()]")
@code_t("rule")
def k_prior(rng):
    a, b, n = rng.choice([30, 40, 60]), rng.choice([2, 4, 5]), rng.choice([2, 5, 10]); setup = f"in_spam = {a / 100}      # P(word given spam)\nin_normal = {b / 100}    # P(word given normal)"
    f = lambda p: round(p * a / (p * a + (1 - p) * b), 3); q = [n / 100, .2, .5]
    return task("k_prior", "The same word in other inboxes", "Write `posterior(prior)`: the probability that a message with the word is spam, when `prior` is the share of spam. Round to 3.", setup, "def posterior(prior):\n    pass",
                [[f"[float(posterior(p)) for p in {q}]", [f(p) for p in q], "posterior is wrong."]], "The prior of normal is 1 - prior.", "def posterior(prior):\n    spam = prior * in_spam\n    normal = (1 - prior) * in_normal\n    return round(spam / (spam + normal), 3)")
@code_t("rule")
def k_count(rng):
    n = rng.choice([12, 15]); rows = [("spam", 1), ("spam", 0), ("normal", 1), ("normal", 0)] + [(rng.choice(["spam", "normal", "normal"]), rng.randint(0, 1)) for _ in range(n)]; rng.shuffle(rows)
    setup = f"import pandas as pd\ndf = pd.DataFrame({rows}, columns=['kind', 'prize'])   # 1 = has the word"
    return task("k_count", "Three shares from one table", "Set `prior` to the share of spam, `likelihood` to the share of spam messages with the word, and `posterior` to the share of messages with the word that are spam. Round each to 3.", setup, "prior = \nlikelihood = \nposterior = ",
                [["[float(prior), float(likelihood)]", ev(setup, "[float(round((df.kind == 'spam').mean(), 3)), float(round(df.prize[df.kind == 'spam'].mean(), 3))]"), "prior or likelihood is wrong."], ["float(posterior)", ev(setup, "float(round((df.kind[df.prize == 1] == 'spam').mean(), 3))"), "posterior is wrong: look only at messages with the word."]],
                "df.loc[df['kind'] == 'spam', 'prize'].mean()", "spam = df['kind'] == 'spam'\nprior = round(spam.mean(), 3)\nlikelihood = round(df.loc[spam, 'prize'].mean(), 3)\nposterior = round(spam[df['prize'] == 1].mean(), 3)")
@code_t("naive")
def k_shares(rng):
    y, X = table(rng); setup = NP + f"X = np.array({X})   # rain, rush hour, road works\ny = np.array({y})   # 1 = late"
    return task("k_shares", "Count the clues in each class", "Set `prior` to the share of late trips, rounded to 3. Set `late` and `on_time` to lists with the share of each clue in that class, rounded to 3.", setup, "prior = \nlate = \non_time = ",
                [["float(prior)", ev(setup, "float(round(y.mean(), 3))"), "prior is wrong."], ["[[float(v) for v in late], [float(v) for v in on_time]]", ev(setup, "[[float(v) for v in X[y == c].mean(axis=0).round(3)] for c in (1, 0)]"), "late or on_time is wrong."]],
                "X[y == 1].mean(axis=0)", "prior = round(y.mean(), 3)\nlate = X[y == 1].mean(axis=0).round(3).tolist()\non_time = X[y == 0].mean(axis=0).round(3).tolist()")
@code_t("naive")
def k_product(rng):
    k = 4; a, b = [rng.choice([.5, .6, .7, .8, .9]) for _ in range(k)], [rng.choice([.1, .2, .3, .4]) for _ in range(k)]; t = [1, 0] + [rng.randint(0, 1) for _ in range(k - 2)]; rng.shuffle(t); p = rng.choice([.1, .2, .3])
    setup = NP + f"prior = {p}                      # share of late trips\nlate = np.array({a})      # share of each clue, late trips\non_time = np.array({b})   # the same for trips on time\ntoday = np.array({t})     # 1 = clue present"
    return task("k_product", "Will this trip be late?", "Combine all clues. Use 1 − share for a clue that is absent. Set `p_late` to the posterior of late, rounded to 4.", setup, "p_late = ",
                [["float(p_late)", ev(setup, "(lambda a, b: float(round(a / (a + b), 4)))(prior * np.prod(np.where(today == 1, late, 1 - late)), (1 - prior) * np.prod(np.where(today == 1, on_time, 1 - on_time)))"), "p_late is wrong."]], "np.where(today == 1, late, 1 - late)",
                "a = prior * np.prod(np.where(today == 1, late, 1 - late))\nb = (1 - prior) * np.prod(np.where(today == 1, on_time, 1 - on_time))\np_late = round(a / (a + b), 4)")
@code_t("naive")
def k_logs(rng):
    base = rng.randint(1500, 9000); v = [-(base + round(rng.uniform(0, 4), 2)) for _ in range(3)]; setup = NP + f"logs = np.array({v})   # log scores of three classes"
    return task("k_logs", "From log scores to probabilities", "`np.exp(logs)` gives only zeros. Subtract the largest log score first. Set `p` to the list of probabilities, rounded to 3.", setup, "p = ",
                [["[float(v) for v in p]", ev(setup, "(lambda e: [float(v) for v in (e / e.sum()).round(3)])(np.exp(logs - logs.max()))"), "p is wrong."]], "np.exp(logs - logs.max())", "e = np.exp(logs - logs.max())\np = (e / e.sum()).round(3).tolist()")
@code_t("smooth")
def k_smooth(rng):
    V = rng.sample([w for t in WORDS.values() for w in t], 5); c = [0] + [rng.randint(0, 12) for _ in range(3)] + [rng.randint(1, 9)]; rng.shuffle(c); d = [rng.randint(0, 9) for _ in range(4)] + [0]; al = rng.choice([.1, .5, 2])
    f = lambda cs, a: [round((x + a) / (sum(cs) + a * len(cs)), 4) for x in cs]; setup = NP + f"words = {V}\ncounts = np.array({c})   # word counts in one class"
    return task("k_smooth", "Smoothed word shares", "Write `smooth(counts, alpha)`: the list of smoothed shares of all words, rounded to 4. `counts` holds one count for every word of the vocabulary.", setup, "def smooth(counts, alpha):\n    pass",
                [["[float(v) for v in smooth(counts, 1)]", f(c, 1), "alpha = 1 is wrong."], [f"[float(v) for v in smooth(np.array({d}), {al})]", f(d, al), f"alpha = {al} is wrong."]], "The total grows by alpha * len(counts).", "def smooth(counts, alpha):\n    return ((counts + alpha) / (counts.sum() + alpha * len(counts))).round(4).tolist()")
@code_t("smooth")
def k_bern(rng):
    y, X = table(rng); a = rng.choice([.5, 1, 2]); setup = NP + f"X = np.array({X})   # yes/no clues\ny = np.array({y})   # 1 = late\nalpha = {a}"
    return task("k_bern", "Smoothing for yes/no clues", "Set `late` to the list of smoothed shares of the three clues among late trips: (count + alpha) / (rows + 2 × alpha), rounded to 4. Set `change` to the largest absolute difference from the unsmoothed shares, taken before rounding and then rounded to 4.", setup, "late = \nchange = ",
                [["[float(v) for v in late]", ev(setup, "[float(v) for v in ((X[y == 1].sum(axis=0) + alpha) / ((y == 1).sum() + 2 * alpha)).round(4)]"), "late is wrong."], ["float(change)", ev(setup, "float(round(np.abs((X[y == 1].sum(axis=0) + alpha) / ((y == 1).sum() + 2 * alpha) - X[y == 1].mean(axis=0)).max(), 4))"), "change is wrong."]],
                "rows = X[y == 1]; (rows.sum(axis=0) + alpha) / (len(rows) + 2 * alpha)", "rows = X[y == 1]\ns = (rows.sum(axis=0) + alpha) / (len(rows) + 2 * alpha)\nlate = s.round(4).tolist()\nchange = round(np.abs(s - rows.mean(axis=0)).max(), 4)")
@code_t("smooth")
def k_alpha(rng):
    al = rng.sample([.01, .1, .5, 1, 5, 20], 4); d = {a: [round(rng.uniform(.05, .98), 2) for _ in range(6)] for a in al}; setup = NP + f"# alpha -> probability that the model gave to the TRUE class of six validation messages\np_true = {d}"
    e = "{a: float(round(-np.log(p).mean(), 3)) for a, p in p_true.items()}"
    return task("k_alpha", "Choose alpha on validation data", "The log loss is the mean of −log(probability of the true class). Set `loss` to a dictionary from alpha to its log loss, rounded to 3, and `best` to the alpha with the lowest log loss.", setup, "loss = \nbest = ",
                [["{k: float(v) for k, v in loss.items()}", ev(setup, e), "loss is wrong."], ["float(best)", ev(setup, "float(min(p_true, key=lambda a: -np.log(p_true[a]).mean()))"), "best is wrong."]], "-np.log(p).mean()", "raw = {a: -np.log(p).mean() for a, p in p_true.items()}\nloss = {a: round(float(v), 3) for a, v in raw.items()}\nbest = min(raw, key=raw.get)")
@code_t("text")
def k_bag(rng):
    _, texts, _ = inbox(rng, 2); new = message(rng, rng.choice(list(WORDS)), 5) + " " + rng.choice(["Stromausfall", "xylophone"]); setup = f"texts = {texts}\nnew = {new!r}"
    v = sorted({w for t in texts for w in t.split()})
    return task("k_bag", "Build a bag of words by hand", "Split texts with `.split()`. Set `vocab` to the sorted list of all different words in `texts`. Set `row` to the list of counts of each vocabulary word in `new`, and `unknown` to the number of words in `new` that are not in the vocabulary.", setup, "vocab = \nrow = \nunknown = ",
                [["list(vocab)", v, "vocab is wrong."], ["[int(v) for v in row]", [new.split().count(w) for w in v], "row is wrong."], ["int(unknown)", sum(w not in v for w in new.split()), "unknown is wrong."]], "[new.split().count(w) for w in vocab]",
                "vocab = sorted({w for t in texts for w in t.split()})\nwords = new.split()\nrow = [words.count(w) for w in vocab]\nunknown = sum(w not in vocab for w in words)")
@code_t("text")
def k_multi(rng):
    X = [[rng.randint(0, 3) for _ in range(4)] for _ in range(7)]; y = [0, 1, 0, 1] + [rng.randint(0, 1) for _ in range(3)]; new = [rng.randint(0, 2) for _ in range(3)] + [1]
    setup = NP + f"X = np.array({X})   # word counts: rows are messages\ny = np.array({y})\nnew = np.array({new})"
    e = "[float(round(np.log((y == c).mean()) + (new * np.log((X[y == c].sum(axis=0) + 1) / (X[y == c].sum() + X.shape[1]))).sum(), 3)) for c in (0, 1)]"
    return task("k_multi", "Multinomial naive Bayes by hand", "Set `logs` to the list of log scores of class 0 and class 1 for `new`: natural log of the prior plus the sum of count × log(share), with smoothing α = 1. Round to 3.", setup, "logs = ",
                [["[float(v) for v in logs]", ev(setup, e), "logs is wrong."]], "share = (count + 1) / (count.sum() + X.shape[1])", "logs = []\nfor c in (0, 1):\n    count = X[y == c].sum(axis=0)\n    share = (count + 1) / (count.sum() + X.shape[1])\n    logs.append(round(np.log((y == c).mean()) + (new * np.log(share)).sum(), 3))")
@code_t("text")
def k_sk(rng):
    teams, texts, y = inbox(rng, 4); new = [message(rng, t, 4) for t in teams]; a = rng.choice([.2, .5, 1])
    setup = f"from sklearn.feature_extraction.text import CountVectorizer\nfrom sklearn.naive_bayes import MultinomialNB\ntexts = {texts}\nteams = {y}\nnew = {new}"
    e = f"(lambda cv: [float(v) for v in MultinomialNB(alpha={a}).fit(cv.fit_transform(texts), teams).predict_proba(cv.transform(new))[:, 0].round(3)])(CountVectorizer())"
    return task("k_sk", "The sorter with scikit-learn", f"Learn the vocabulary from `texts` with `CountVectorizer`, then train `MultinomialNB(alpha={a})`. Set `p` to the probabilities of the **first** class ({teams[0]}) for the messages in `new`, as a list rounded to 3.", setup, "p = ",
                [["[float(v) for v in p]", ev(setup, e), "p is wrong: use fit_transform for texts and only transform for new."]], "model.predict_proba(counter.transform(new))[:, 0]", f"counter = CountVectorizer()\nmodel = MultinomialNB(alpha={a}).fit(counter.fit_transform(texts), teams)\np = model.predict_proba(counter.transform(new))[:, 0].round(3).tolist()")
@code_t("gauss")
def k_curves(rng):
    n, m = rng.randint(4, 7), rng.randint(4, 7); c = rng.randint(20, 60); g = [round(rng.gauss(c, 2), 1) for _ in range(n)]; b = [round(rng.gauss(c + 6, 3), 1) for _ in range(m)]; x = round(c + rng.uniform(1, 5), 1)
    setup = NP + f"good = np.array({g})   # pump temperature, healthy pumps\nfaulty = np.array({b})\nx = {x}"
    f = "(lambda v: len(v) * np.exp(-0.5 * ((x - v.mean()) / v.std()) ** 2) / (v.std() * np.sqrt(2 * np.pi)))"
    return task("k_curves", "Gaussian naive Bayes for one sensor", "Give each class a bell curve with its mean and `.std()`. The prior is the class's share of all pumps. Set `p_faulty` to the posterior of faulty at `x`, rounded to 3.", setup, "p_faulty = ",
                [["float(p_faulty)", ev(setup, f"float(round({f}(faulty) / ({f}(faulty) + {f}(good)), 3))"), "p_faulty is wrong."]], "np.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))",
                "def score(v):\n    d = np.exp(-0.5 * ((x - v.mean()) / v.std()) ** 2) / (v.std() * np.sqrt(2 * np.pi))\n    return len(v) / (len(good) + len(faulty)) * d\np_faulty = round(score(faulty) / (score(faulty) + score(good)), 3)")
@code_t("gauss")
def k_batches(rng):
    d = 4; b = [([[rng.randint(0, 5) for _ in range(d)] for _ in range(4)], [0, 1] + [rng.randint(0, 1) for _ in range(2)]) for _ in range(3)]
    setup = NP + f"batches = {b}\n# each batch: (word counts of 4 messages, their classes)"
    X = [r for x, _ in b for r in x]; y = [c for _, v in b for c in v]; cnt = [[sum(r[j] for r, c in zip(X, y) if c == k) for j in range(d)] for k in (0, 1)]
    return task("k_batches", "Learn from a stream by adding counts", "Go through `batches` one at a time. Set `counts` to a 2 × 4 table (class × word) with all word counts added up, and `rows` to the number of messages in class 0 and class 1.", setup, "counts = \nrows = ",
                [["[[int(v) for v in r] for r in counts]", cnt, "counts is wrong."], ["[int(v) for v in rows]", [y.count(0), y.count(1)], "rows is wrong."]], "Start with np.zeros((2, 4), int) and add X[y == c].sum(axis=0).",
                "counts = np.zeros((2, 4), int)\nrows = [0, 0]\nfor X, y in batches:\n    X, y = np.array(X), np.array(y)\n    for c in (0, 1):\n        counts[c] += X[y == c].sum(axis=0)\n        rows[c] += int((y == c).sum())")
@code_t("gauss")
def k_trust(rng):
    n = 14; p = [round(rng.uniform(.51, .89), 2) for _ in range(6)] + [round(rng.uniform(.91, .99), 2) for _ in range(n - 6)]; ok = [int(rng.random() < .7) for _ in range(n)]; o = list(range(n)); rng.shuffle(o); p, ok = [p[i] for i in o], [ok[i] for i in o]
    setup = NP + f"sure = np.array({p})   # highest probability per case\nright = np.array({ok})   # 1 = the prediction was right"
    return task("k_trust", "How honest are the probabilities?", "Look only at cases where `sure` is above 0.9. Set `says` to the mean of `sure`, `is_right` to the share of right predictions, and `gap` to says − is_right, taken before rounding. Round all three to 3.", setup, "says = \nis_right = \ngap = ",
                [["[float(says), float(is_right)]", ev(setup, "[float(round(sure[sure > .9].mean(), 3)), float(round(right[sure > .9].mean(), 3))]"), "says or is_right is wrong."], ["float(gap)", ev(setup, "float(round(sure[sure > .9].mean() - right[sure > .9].mean(), 3))"), "gap is wrong."]], "top = sure > 0.9", "top = sure > 0.9\na, b = sure[top].mean(), right[top].mean()\nsays, is_right, gap = round(a, 3), round(b, 3), round(a - b, 3)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
