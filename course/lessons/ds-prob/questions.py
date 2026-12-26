# Data Science lesson 5 (descriptive statistics and probability): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m

PD = "import pandas as pd\nimport numpy as np\n"
def ev(setup, expr): return eval(run(setup, expr))
def nums(rng, n=None, lo=1, hi=20): return [rng.randint(lo, hi) for _ in range(n or rng.randint(5, 8))]
def ppv(se, sp, pr): return se * pr / (se * pr + (1 - sp) * (1 - pr))

# ---------------- multiple choice ----------------
@mcq_t("center")
def m_which(rng):
    q, a = rng.choice([("planning how many beds are needed next month (total bed-days)", "the mean"), ("telling a patient how long a typical stay is, when a few stays are very long", "the median"),
                       ("reporting the most common blood type", "the mode"), ("the typical house price in a city with a few mansions", "the median"), ("the most common number of items in a basket", "the mode")])
    return finish(rng, "m_which", f"Which centre fits best: {q}?", "", a, [x for x in ["the mean", "the median", "the mode", "the maximum"] if x != a],
                  "Mean: totals and symmetric data. Median: typical case of skewed data. Mode: most common value or category.")
@mcq_t("center")
def m_mean(rng):
    xs = nums(rng); xs.append(rng.randint(40, 90)); setup = f"import statistics as st\nxs = {xs}"
    me = round(sum(xs) / len(xs), 2); md = ev(setup, "st.median(xs)")
    return finish(rng, "m_mean", "What are the mean (rounded to 2) and the median of `xs`?", setup + "\n(round(st.mean(xs), 2), st.median(xs))", f"mean {me}, median {md}",
                  [f"mean {md}, median {me}", f"mean {me}, median {sorted(xs)[len(xs) // 2 - 1]}" if sorted(xs)[len(xs) // 2 - 1] != md else f"mean {me}, median {md + 1}", f"mean {round(me - 3, 2)}, median {md}"],
                  "The large value pulls the mean up but not the median.")
@mcq_t("center")
def m_weighted(rng):
    g = [(round(rng.uniform(6.5, 9.5), 1), rng.choice([10, 50, 200, 1000])) for _ in range(3)]
    w = round(sum(m * n for m, n in g) / sum(n for _, n in g), 2); s = round(sum(m for m, _ in g) / 3, 2)
    if w == s: g[0] = (g[0][0], g[0][1] + 7); w = round(sum(m * n for m, n in g) / sum(n for _, n in g), 2)
    return finish(rng, "m_weighted", f"Three clinics have (mean HbA1c, patients) = {g}. What is the average patient's HbA1c, rounded to 2?", "", str(w),
                  [str(s), str(max(m for m, _ in g)), str(round(sum(m for m, _ in g), 2))], "Weight each clinic's mean by its patients: Σ(mean × n) / Σn.")
@mcq_t("spread")
def m_sd(rng):
    m = rng.randint(20, 40); d = rng.choice([[-2, 0, 2], [-4, 0, 4], [-3, -1, 1, 3], [-5, -1, 1, 5]]); xs = [m + x for x in d]
    v = sum(x * x for x in d) / (len(d) - 1)
    return finish(rng, "m_sd", f"What is the sample variance (divide by n − 1) of {xs}?", "", f"{v:g}", [f"{sum(x * x for x in d) / len(d):g}", f"{round(_m.sqrt(v), 2):g}", f"{sum(abs(x) for x in d) / len(d):g}"],
                  f"Mean {m}; squared deviations sum to {sum(x * x for x in d)}; divide by n − 1 = {len(d) - 1}.")
@mcq_t("spread")
def m_ddof(rng):
    return finish(rng, "m_ddof", "`np.std(x)` and `pd.Series(x).std()` give different answers. Why?", "", "NumPy divides by n, pandas by n − 1",
                  ["pandas divides by n, NumPy by n − 1", "One of them rounds the data first", "pandas ignores the largest value"], "NumPy's default is ddof=0, pandas' is ddof=1.")
@mcq_t("spread")
def m_cv(rng):
    a = (rng.choice([10000, 20000]), rng.choice([400, 500, 800])); b = (rng.choice([800, 1000]), rng.choice([150, 200, 250]))
    ca, cb = a[1] / a[0], b[1] / b[0]
    return finish(rng, "m_cv", f"Shop A: mean {a[0]:,}, std {a[1]}. Shop B: mean {b[0]:,}, std {b[1]}. Which varies more relative to its size?", "",
                  f"B: CV {cb:.0%} against {ca:.0%}", [f"A: CV {ca:.0%} against {cb:.0%}", "They vary the same", f"A, because {a[1]} is bigger than {b[1]}"], "CV = std / mean.")
@mcq_t("spread")
def m_z(rng):
    m, s = rng.choice([(120, 15), (70, 10), (5.2, 0.8)]); k = rng.choice([-2, -1, 1, 2, 3]); x = round(m + k * s, 1)
    return finish(rng, "m_z", f"Mean {m}, standard deviation {s}. What is the z-score of {x}?", "", f"{k:g}", [f"{-k:g}", f"{round(x / s, 1):g}", f"{k * s:g}"], f"(x − mean) / std = ({x} − {m}) / {s} = {k}.")
@mcq_t("prob")
def m_or(rng):
    a, b = rng.choice([0.2, 0.3, 0.4]), rng.choice([0.1, 0.2, 0.25]); both = round(rng.choice([0.05, 0.1]), 2)
    return finish(rng, "m_or", f"P(smoker) = {a}, P(diabetic) = {b}, P(both) = {both}. What is P(smoker or diabetic)?", "", f"{round(a + b - both, 2):g}",
                  [f"{round(a + b, 2):g}", f"{round(a * b, 3):g}", f"{both:g}"], "Addition rule: P(A) + P(B) − P(A and B).")
@mcq_t("prob")
def m_cond(rng):
    n = rng.choice([200, 400]); k = rng.choice([40, 50, 80]); j = rng.randint(10, k - 10)
    return finish(rng, "m_cond", f"Of {n} users, {k} skipped onboarding and {j} of those cancelled. What is P(cancel | skipped)?", "", f"{j / k:.2f}",
                  [f"{j / n:.2f}", f"{k / n:.2f}", f"{(k - j) / k:.2f}"], f"Only the {k} who skipped count: {j} / {k}.")
@mcq_t("prob")
def m_indep(rng):
    return finish(rng, "m_indep", "When may you compute P(A and B) as P(A) × P(B)?", "", "Only when A and B are independent",
                  ["Always", "When both are below 0.5", "When A and B are the same size"], "Multiplying is valid only if knowing one event does not change the chance of the other.")
@mcq_t("prob")
def m_comp(rng):
    p = round(rng.uniform(0.05, 0.3), 2)
    return finish(rng, "m_comp", f"P(no-show) = {p}. What is P(attends)?", "", f"{round(1 - p, 2):g}", [f"{p:g}", f"{round(1 / p, 2):g}", "1"], "Complement rule: 1 − P(A).")
@mcq_t("bayes")
def m_ppv(rng):
    se, sp, pr = rng.choice([0.9, 0.95, 0.99]), rng.choice([0.95, 0.99]), rng.choice([0.001, 0.01, 0.05])
    v = ppv(se, sp, pr)
    return finish(rng, "m_ppv", f"Sensitivity {se:.0%}, specificity {sp:.0%}, prevalence {pr:.1%}. Roughly what is P(sick | positive)?", "", f"{v:.1%}",
                  [f"{se:.1%}", f"{sp:.1%}", f"{min(0.999, v * 3):.1%}"], "Count in natural frequencies: true positives / (true positives + false positives).")
@mcq_t("bayes")
def m_base(rng):
    return finish(rng, "m_base", "Why does the same test give a higher P(sick | positive) in a specialist clinic than in general screening?", "", "The base rate is much higher there",
                  ["The test works better there", "Doctors read results more carefully", "Positive results are rounded up"], "A higher prior means more of the positives are true positives.")
@mcq_t("bayes")
def m_fallacy(rng):
    return finish(rng, "m_fallacy", "P(evidence | innocent) is 1 in 100,000. What does that tell you about P(innocent | evidence) on its own?", "", "Nothing: it depends on the base rate",
                  ["It is also 1 in 100,000", "It is exactly 99,999 in 100,000", "It is always above one half"], "Reversing a conditional needs Bayes' rule and a base rate; this is the prosecutor's fallacy.")
@mcq_t("bayes")
def m_fp(rng):
    n = 100_000; pr = rng.choice([0.001, 0.002, 0.005]); sp = rng.choice([0.99, 0.995]); fp = round((n - n * pr) * (1 - sp))
    return finish(rng, "m_fp", f"In {n:,} people with prevalence {pr:.1%} and specificity {sp:.1%}, how many healthy people test positive?", "", f"{fp:,}",
                  [f"{round(n * pr):,}", f"{round(n * (1 - sp)):,}" if round(n * (1 - sp)) != fp else f"{fp + 100:,}", f"{round(n * pr * sp):,}"], "Healthy people × (1 − specificity).")
@mcq_t("expect")
def m_ev(rng):
    c = rng.choice([2, 5, 10]); p = rng.choice([0.1, 0.2, 0.25]); g = rng.choice([40, 60, 100])
    return finish(rng, "m_ev", f"A campaign costs {c} per customer. It works for {p:.0%} of customers, who then spend {g} more. Expected value per customer?", "", f"{p * g - c:+g}",
                  [f"{p * g:+g}", f"{g - c:+g}", f"{-c:+g}"], f"{p} × {g} − {c} = {p * g - c:g}.")
@mcq_t("expect")
def m_risk(rng):
    return finish(rng, "m_risk", "Two projects have the same expected profit, but one has a much larger standard deviation. What does that mean?", "", "Its results vary more around the same average",
                  ["It is sure to earn more", "The expected values must be wrong", "Both are equally risky"], "Same average, bigger spread: bigger wins and bigger losses.")
@mcq_t("expect")
def m_sim(rng):
    return finish(rng, "m_sim", "Why simulate a probability you can compute by hand?", "", "To check the formula and handle harder cases",
                  ["Simulations are always exact", "Formulas only work for dice", "Simulation needs no assumptions"], "Simulation is an independent check and works where formulas are hard.")

# ---------------- coding ----------------
@code_t("center")
def k_centres(rng):
    base = rng.sample(range(1, 9), 6); base[5] = rng.randint(20, 40); xs = base + [base[0], base[0]]; rng.shuffle(xs)
    setup = f"import statistics as st\nstays = {xs}"
    return task("k_centres", "Three centres", "Set `mean` (rounded to 2), `median` and `mode` of `stays`, and `bed_days` to mean × number of stays rounded to a whole number.",
                setup, "mean = \nmedian = \nmode = \nbed_days = ", [["mean", round(sum(xs) / len(xs), 2), "mean is wrong."], ["median", ev(setup, "st.median(stays)"), "median is wrong."], ["mode", ev(setup, "st.mode(stays)"), "mode is wrong."], ["bed_days", sum(xs), "bed_days should equal the total of the stays."]],
                "st.mean, st.median, st.mode", "mean = round(st.mean(stays), 2)\nmedian = st.median(stays)\nmode = st.mode(stays)\nbed_days = round(mean * len(stays))")
@code_t("center")
def k_weighted(rng):
    g = {k: (round(rng.uniform(6.5, 9.5), 1), rng.choice([10, 40, 150, 600, 1200])) for k in rng.sample(["north", "south", "rural", "east"], 3)}
    return task("k_weighted", "Average of averages vs weighted", "`clinics` maps each clinic to (mean, patients). Set `simple` to the plain average of the means and `weighted` to the mean weighted by patients, both rounded to 2.",
                f"clinics = {g!r}", "simple = \nweighted = ", [["simple", round(sum(m for m, _ in g.values()) / 3, 2), "simple is wrong."], ["weighted", round(sum(m * n for m, n in g.values()) / sum(n for _, n in g.values()), 2), "weighted is wrong."]],
                "sum(m * n for m, n in clinics.values()) / sum(n for m, n in clinics.values())", "simple = round(sum(m for m, n in clinics.values()) / len(clinics), 2)\nweighted = round(sum(m * n for m, n in clinics.values()) / sum(n for m, n in clinics.values()), 2)")
@code_t("spread")
def k_sd(rng):
    xs = nums(rng, rng.randint(5, 7), 20, 40)
    var = sum((x - sum(xs) / len(xs)) ** 2 for x in xs) / (len(xs) - 1)
    return task("k_sd", "Standard deviation by hand", "Without libraries, set `dev` to each value minus the mean, `var` to the sample variance (divide by n − 1) and `sd` to its square root, var and sd rounded to 3.",
                f"waits = {xs}", "mean = sum(waits) / len(waits)\ndev = \nvar = \nsd = ", [["[round(d, 6) for d in dev]", [round(x - sum(xs) / len(xs), 6) for x in xs], "dev is wrong."], ["var", round(var, 3), "var is wrong: divide by n − 1."], ["sd", round(_m.sqrt(var), 3), "sd is wrong."]],
                "dev = [w - mean for w in waits]; sum(d ** 2 for d in dev) / (len(waits) - 1)", "mean = sum(waits) / len(waits)\ndev = [w - mean for w in waits]\nv = sum(d ** 2 for d in dev) / (len(waits) - 1)\nvar = round(v, 3)\nsd = round(v ** 0.5, 3)")
@code_t("spread")
def k_ddof(rng):
    xs = nums(rng, 6, 10, 50); setup = PD + f"x = {xs}"
    return task("k_ddof", "Make NumPy and pandas agree", "Set `np_default` to `np.std(x)`, `pd_default` to `pd.Series(x).std()`, and `np_sample` to NumPy's std with the sample formula, all rounded to 3.",
                setup, "np_default = \npd_default = \nnp_sample = ", [["float(np_default)", ev(setup, "float(round(np.std(x), 3))"), "np_default is wrong."], ["float(pd_default)", ev(setup, "float(round(pd.Series(x).std(), 3))"), "pd_default is wrong."], ["float(np_sample)", ev(setup, "float(round(np.std(x, ddof=1), 3))"), "np_sample is wrong: use ddof=1."]],
                "np.std(x, ddof=1)", "np_default = round(np.std(x), 3)\npd_default = round(pd.Series(x).std(), 3)\nnp_sample = round(np.std(x, ddof=1), 3)")
@code_t("spread")
def k_z(rng):
    d = {"systolic": nums(rng, 5, 110, 170), "cholesterol": [round(rng.uniform(4, 7.5), 1) for _ in range(5)]}; setup = PD + f"p = pd.DataFrame({d!r})"
    return task("k_z", "Standardise columns", "Set `z` to every column of `p` standardised, `(p - p.mean()) / p.std()`, rounded to 2. Set `top` to the row index (0 to 4) with the highest sum of z-scores.",
                setup, "z = \ntop = ", [["z.values.tolist()", ev(setup, "((p - p.mean()) / p.std()).round(2).values.tolist()"), "z is wrong."], ["int(top)", ev(setup, "int(((p - p.mean()) / p.std()).round(2).sum(axis=1).idxmax())"), "top is wrong."]],
                "((p - p.mean()) / p.std()).round(2); z.sum(axis=1).idxmax()", "z = ((p - p.mean()) / p.std()).round(2)\ntop = z.sum(axis=1).idxmax()")
@code_t("prob")
def k_rules(rng):
    n = 10; s = [rng.random() < 0.4 for _ in range(n)]; d = [rng.random() < 0.3 for _ in range(n)]; s[0] = d[0] = True; s[1] = d[1] = False
    setup = PD + f"p = pd.DataFrame({{'smoker': {s}, 'diabetic': {d}}})"
    return task("k_rules", "The addition rule", "Set `pa`, `pb` and `both` to P(smoker), P(diabetic) and P(both), and `either` to P(smoker or diabetic) using the addition rule, all rounded to 2.",
                setup, "pa = \npb = \nboth = \neither = ", [["[pa, pb, both]", [round(sum(s) / n, 2), round(sum(d) / n, 2), round(sum(a and b for a, b in zip(s, d)) / n, 2)], "pa, pb or both is wrong."], ["either", round(sum(a or b for a, b in zip(s, d)) / n, 2), "either is wrong: subtract both."]],
                "pa + pb - both", "pa = round(p['smoker'].mean(), 2)\npb = round(p['diabetic'].mean(), 2)\nboth = round((p['smoker'] & p['diabetic']).mean(), 2)\neither = round(pa + pb - both, 2)")
@code_t("prob")
def k_cond(rng):
    np_, no = rng.choice([30, 40, 50]), rng.choice([50, 60, 70]); mp, mo = rng.randint(6, np_ // 2), rng.randint(2, no // 6)
    b = ["phone"] * np_ + ["online"] * no; m = [True] * mp + [False] * (np_ - mp) + [True] * mo + [False] * (no - mo)
    return task("k_cond", "Conditional probabilities", "Set `p_phone` to P(missed | phone), `p_online` to P(missed | online) and `p_all` to P(missed), all rounded to 3.",
                PD + f"a = pd.DataFrame({{'booked': {b!r}, 'missed': {m!r}}})", "p_phone = \np_online = \np_all = ", [["[float(p_phone), float(p_online), float(p_all)]", ev(PD + f"a = pd.DataFrame({{'booked': {b!r}, 'missed': {m!r}}})", "[float(round(a.loc[a['booked'] == 'phone', 'missed'].mean(), 3)), float(round(a.loc[a['booked'] == 'online', 'missed'].mean(), 3)), float(round(a['missed'].mean(), 3))]"), "one of the probabilities is wrong."]],
                "a.loc[a['booked'] == 'phone', 'missed'].mean()", "p_phone = round(a.loc[a['booked'] == 'phone', 'missed'].mean(), 3)\np_online = round(a.loc[a['booked'] == 'online', 'missed'].mean(), 3)\np_all = round(a['missed'].mean(), 3)")
@code_t("prob")
def k_indep(rng):
    np_, no = 40, 60; mp, mo = rng.randint(4, 16), rng.randint(3, 15)
    b = ["phone"] * np_ + ["online"] * no; m = [True] * mp + [False] * (np_ - mp) + [True] * mo + [False] * (no - mo)
    ind = round(0.4 * (mp + mo) / 100, 3); act = round(mp / 100, 3)
    return task("k_indep", "Are they independent?", "Set `if_indep` to P(phone) × P(missed), `actual` to P(phone and missed), both rounded to 3, and `independent` to True if they differ by less than 0.01.",
                PD + f"a = pd.DataFrame({{'booked': {b!r}, 'missed': {m!r}}})", "if_indep = \nactual = \nindependent = ", [["[if_indep, actual]", [ind, act], "if_indep or actual is wrong."], ["independent", abs(ind - act) < 0.01, "independent is wrong."]],
                "((a['booked'] == 'phone') & a['missed']).mean()", "if_indep = round((a['booked'] == 'phone').mean() * a['missed'].mean(), 3)\nactual = round(((a['booked'] == 'phone') & a['missed']).mean(), 3)\nindependent = abs(if_indep - actual) < 0.01")
@code_t("bayes")
def k_ppv(rng):
    se, sp, pr = rng.choice([0.9, 0.95, 0.99]), rng.choice([0.95, 0.99, 0.999]), rng.choice([0.001, 0.005, 0.01, 0.05])
    n = 100_000; tp = n * pr * se; fp = (n - n * pr) * (1 - sp)
    return task("k_ppv", "Bayes with natural frequencies", "For 100,000 people, set `tp` (true positives) and `fp` (false positives) rounded to whole numbers, and `ppv`, P(sick | positive) = tp / (tp + fp), rounded to 3.",
                f"sens, spec, prev = {se}, {sp}, {pr}\npeople = 100_000", "tp = \nfp = \nppv = ", [["[tp, fp]", [round(tp), round(fp)], "tp or fp is wrong."], ["ppv", round(round(tp) / (round(tp) + round(fp)), 3), "ppv is wrong."]],
                "tp = people * prev * sens; fp = people * (1 - prev) * (1 - spec)", "tp = round(people * prev * sens)\nfp = round(people * (1 - prev) * (1 - spec))\nppv = round(tp / (tp + fp), 3)")
@code_t("bayes")
def k_prev(rng):
    se, sp = rng.choice([0.95, 0.99]), rng.choice([0.99, 0.995]); prevs = sorted(rng.sample([0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.2], 4))
    vals = [round(ppv(se, sp, p), 3) for p in prevs]; lim = rng.choice([0.5, 0.8])
    return task("k_prev", "PPV across base rates", f"Set `ppvs` to a list of P(sick | positive) for each prevalence in `prevs` (rounded to 3), and `first_ok` to the first prevalence where it reaches at least {lim}, or None.",
                f"sens, spec = {se}, {sp}\nprevs = {prevs}", "ppvs = \nfirst_ok = ", [["ppvs", vals, "ppvs is wrong."], ["first_ok", next((p for p, v in zip(prevs, vals) if v >= lim), None), "first_ok is wrong."]],
                "sens * p / (sens * p + (1 - spec) * (1 - p))", f"ppvs = [round(sens * p / (sens * p + (1 - spec) * (1 - p)), 3) for p in prevs]\nfirst_ok = next((p for p, v in zip(prevs, ppvs) if v >= {lim}), None)")
@code_t("expect")
def k_ev(rng):
    lose, win = -rng.choice([60, 80, 100]), rng.choice([100, 120, 150]); p0 = rng.choice([0.1, 0.12, 0.15]); p1 = round(p0 - rng.choice([0.02, 0.03, 0.04]), 2); c = rng.choice([1, 2, 3])
    e0 = lose * p0 + win * (1 - p0); e1 = lose * p1 + win * (1 - p1) - c
    return task("k_ev", "Is the reminder worth it?", "Set `ev_now` to the expected value per appointment now, `ev_reminder` with the reminder (lower no-show rate, minus its cost), both rounded to 2, and `send` to True if the reminder raises the expected value.",
                f"value_noshow = {lose}\nvalue_attend = {win}\np_now = {p0}\np_reminder = {p1}\ncost = {c}", "ev_now = \nev_reminder = \nsend = ", [["[ev_now, ev_reminder]", [round(e0, 2), round(e1, 2)], "one of the expected values is wrong."], ["send", e1 > e0, "send is wrong."]],
                "value_noshow * p + value_attend * (1 - p)", "ev_now = round(value_noshow * p_now + value_attend * (1 - p_now), 2)\nev_reminder = round(value_noshow * p_reminder + value_attend * (1 - p_reminder) - cost, 2)\nsend = ev_reminder > ev_now")
@code_t("expect")
def k_evsd(rng):
    o = [(rng.randint(-50, 0), 0.3), (rng.randint(50, 150), 0.5), (rng.randint(200, 400), 0.2)]
    e = sum(v * p for v, p in o); s = _m.sqrt(sum(p * (v - e) ** 2 for v, p in o))
    return task("k_evsd", "Expected value and its spread", "Set `ev` to the expected value of `outcomes` and `sd` to its standard deviation, sqrt(Σ p × (value − ev)²), both rounded to 2.",
                f"import math\noutcomes = {o}", "ev = \nsd = ", [["ev", round(e, 2), "ev is wrong."], ["sd", round(s, 2), "sd is wrong."]],
                "ev = sum(v * p for v, p in outcomes)", "e = sum(v * p for v, p in outcomes)\nev = round(e, 2)\nsd = round(math.sqrt(sum(p * (v - e) ** 2 for v, p in outcomes)), 2)")
@code_t("expect")
def k_sim(rng):
    seed = rng.randint(1, 999); n = rng.choice([30, 40, 50]); p = rng.choice([0.1, 0.12, 0.15]); k = rng.choice([6, 7, 8, 9])
    setup = PD + f"rng = np.random.default_rng({seed})\nn_patients, p_noshow, limit = {n}, {p}, {k}"
    return task("k_sim", "Simulate no-show days", "Simulate 10,000 clinic days with `rng.binomial(n=n_patients, p=p_noshow, size=10_000)`. Set `avg` to the average no-shows per day (rounded to 2) and `bad` to the share of days with at least `limit` no-shows (rounded to 3).",
                setup, "days = \navg = \nbad = ", [["[float(avg), float(bad)]", ev(setup, f"(lambda d: [float(round(d.mean(), 2)), float(round((d >= limit).mean(), 3))])(rng.binomial(n=n_patients, p=p_noshow, size=10_000))"), "avg or bad is wrong (draw once, with this rng)."]],
                "days = rng.binomial(n=n_patients, p=p_noshow, size=10_000)", "days = rng.binomial(n=n_patients, p=p_noshow, size=10_000)\navg = round(days.mean(), 2)\nbad = round((days >= limit).mean(), 3)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
