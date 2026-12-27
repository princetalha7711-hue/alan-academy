# Data Science lesson 20 (advanced experimentation): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m

PD = "import numpy as np\nimport pandas as pd\nfrom scipy import stats\n"
def ev(setup, expr): return eval(run(setup, expr))
def six(rng, n=None):
    """a small test with the metric before and during it, as a DataFrame with the columns group, before, spend."""
    n = n or rng.choice([10, 12, 14]); b = [rng.randint(10, 90) for _ in range(n)]; g = ["old", "new"] * (n // 2); e = rng.choice([4, 6, 9, -5]); k = rng.choice([0.6, 0.8, 1.1])
    return PD + f"df = pd.DataFrame({{'group': {g}, 'before': {b}, 'spend': {[round(20 + k * x + (e if t == 'new' else 0) + rng.randint(-8, 8)) for x, t in zip(b, g)]}}})"
FALL = {3: [3.47, 2.45, 2.0], 4: [4.05, 2.86, 2.34, 2.02], 5: [4.56, 3.23, 2.63, 2.28, 2.04]}   # O'Brien-Fleming, 5% two-sided
CONST = {3: 2.004, 4: 2.024, 5: 2.04}

# ---------------- multiple choice ----------------
@mcq_t("variance")
def m_left(rng):
    r = rng.choice([0.3, 0.4, 0.5, 0.6, 0.8, 0.9]); left = 1 - r * r
    return finish(rng, "m_left", f"Last month's value has a correlation of {r} with the metric. What share of the variance is left after CUPED?", "", f"{left:.0%}", [f"{x:.0%}" for x in [r * r, 1 - r, r, 1 - r * r / 2]], f"1 − ρ² = 1 − {r}² = {left:.2f}.")
@mcq_t("variance")
def m_need(rng):
    r = rng.choice([0.5, 0.6, 0.7, 0.8]); n = rng.randrange(20_000, 90_000, 10_000); a = n * (1 - r * r)
    return finish(rng, "m_need", f"A test needs {n:,} customers. CUPED uses a column with correlation {r}. About how many customers are needed now?", "", f"{a:,.0f}", [f"{x:,.0f}" for x in [n * r * r + 100, n * (1 - r), n * _m.sqrt(1 - r * r), n]], f"The number falls like the variance: {n:,} × (1 − {r}²).")
@mcq_t("variance")
def m_covar(rng):
    t, good, bad = rng.choice([("a new menu page", "orders in the month before the test", ["minutes on the menu page in the test", "orders in the first week of the test", "rating given after the first order in the test"]),
                               ("a reminder message for a clinic", "missed visits in the year before", ["whether the message was opened", "calls to the clinic during the test", "how useful patients say the message was"]),
                               ("a new search box", "purchases in the four weeks before", ["searches made during the test", "clicks on the new search box", "purchases on the first day of the test"])])
    return finish(rng, "m_covar", f"You test {t}. Which column may you adjust for?", "", good, bad, "Adjust only for what was fixed before the test. The change itself may move the others.")
@mcq_t("variance")
def m_adj(rng):
    th = rng.choice([0.5, 0.8, 1.2]); mean = rng.choice([40, 50, 60]); d = rng.choice([-20, -10, 10, 20]); y = rng.randint(50, 90); a = y - th * d
    return finish(rng, "m_adj", f"θ is {th} and customers spent {mean} on average before the test. One customer spent {mean + d} before and {y} during the test. What is the adjusted value?", "", f"{a:g}", [f"{y + th * d:g}", f"{y - d:g}", f"{y - th * (mean + d):g}", f"{y:g}"], f"{y} − {th} × ({mean + d} − {mean}).")
@mcq_t("sequential")
def m_looks(rng):
    a, b = rng.choice([(1, 5), (2, 10), (3, 20), (4, 15)])
    return finish(rng, "m_looks", f"Team A looks {a} time{'s' if a > 1 else ''} at its test, team B {b} times. Both use the limit 1.96 and stop at a win. The change does nothing. Who finds a false winner more often?", "", "Team B, because luck gets more chances to win", ["Team A, because it uses less data for each decision", "Both, since the limit is the same", "Neither, since there is no effect"], "The z-score wanders. Each look is one more chance to catch it outside the limit.")
@mcq_t("sequential")
def m_limit(rng):
    K = rng.choice([3, 4, 5]); L = FALL[K]; k = rng.randrange(1, K); up = rng.random() < .5; z = round(L[k - 1] + (rng.uniform(.1, .5) if up else -rng.uniform(.1, min(.6, L[k - 1] - 2.05))), 2)
    o = ["Stop: it is past the limit for this look", "Continue: it is below the limit for this look", "Continue: a planned test can never stop before the last look", "Stop: there is no effect"]; a = o[0] if up else o[1]
    return finish(rng, "m_limit", f"A test has {K} planned looks with the limits {', '.join(f'{v:.2f}' for v in L)}. At look {k} the z-score is {z:.2f}. What follows?", "", a, [x for x in o if x != a], f"The limit that counts is the one for look {k}: {L[k - 1]:.2f}.")
@mcq_t("sequential")
def m_curse(rng):
    p = rng.randint(6, 15); k = rng.choice(["first", "second"])
    return finish(rng, "m_curse", f"A test stops at the {k} of five looks with a measured lift of {p}%. What is the best forecast for the lift after launch?", "", f"Positive, but probably below {p}%", [f"Exactly {p}%", f"Above {p}%, because the test could end so early", "Zero, because early results are always false"], "Tests that stop early were selected for a high result, and part of that height is luck.")
@mcq_t("sequential")
def m_method(rng):
    c, a = rng.choice([("one answer on a fixed date", "One look with the limit 1.96"), ("four planned chances to stop early", "Group sequential limits"), ("a live dashboard that managers check at any time", "An always-valid limit")])
    o = ["One look with the limit 1.96", "Group sequential limits", "An always-valid limit", "The limit 1.96 at every look"]
    return finish(rng, "m_method", f"Which method fits this wish: **{c}**?", "", a, [x for x in o if x != a], "Use the least strict limit that still covers all the looks you will make.")
@mcq_t("ratio")
def m_unit(rng):
    u, r, n, k = rng.choice([("customers", "orders", 2000, 9000), ("patients", "visits", 1200, 5000), ("users", "page views", 5000, 80_000), ("clinics", "patients", 60, 7000), ("schools", "pupils", 40, 16_000)])
    n = n * rng.choice([1, 2, 3]); k = k * 3 + rng.randrange(100, 900, 100)
    return finish(rng, "m_unit", f"A test randomises {n:,} {u}, who bring {k:,} {r}. How many independent units does the analysis have?", "", f"{n:,}", [f"{k:,}", f"{n + k:,}", f"{k // n:,}"], f"The randomised unit counts. {r.capitalize()} that belong to the same unit are related.")
@mcq_t("ratio")
def m_leftover(rng):
    r, x = rng.choice([12, 15, 20, 25]), rng.randint(2, 6); d = rng.choice([-15, -10, 5, 10, 20]); y = r * x + d
    return finish(rng, "m_leftover", f"The ratio is {r} euros per order. A customer placed {x} orders and spent {y} euros. What is the leftover value in the delta method?", "", f"{d}", [f"{-d}", f"{y - r}", f"{y + r * x}"], f"{y} − {r} × {x} = {d}.")
@mcq_t("ratio")
def m_parts(rng):
    top, bot, n = rng.choice([("spend", "order", "customer"), ("clicks", "search", "user"), ("minutes", "session", "user")]); o0, o1 = rng.choice([(4, 3), (5, 4), (6, 4)]); v0 = rng.choice([10, 20, 30]); v1 = v0 + rng.choice([1, 2])
    return finish(rng, "m_parts", f"{top.capitalize()} per {bot} went from {v0} to {v1}, but each {n} now makes {o1} {bot}s instead of {o0}{'' if bot != 'search' else ' (searches)'}. What happened to {top} per {n}?".replace("searchs", "searches").replace(" (searches)", ""), "", f"It fell from {v0 * o0} to {v1 * o1}", [f"It rose from {v0} to {v1}", f"It rose from {v0 * o1} to {v1 * o0}", "It stayed exactly the same"], f"{v0} × {o0} = {v0 * o0} and {v1} × {o1} = {v1 * o1}. The bottom of the ratio fell.")
@mcq_t("ratio")
def m_boot(rng):
    u, r, m = rng.choice([("customers", "orders", "spend per order"), ("users", "page views", "clicks per page view"), ("clinics", "patients", "waiting time per patient")])
    return finish(rng, "m_boot", f"A test randomised {u}. How should you bootstrap **{m}**?", "", f"Draw {u}, each with all their {r}", [f"Draw single {r}", f"Draw days, and mix the {u} inside each day", f"Draw only the {u} that have the largest number of {r}"], "Draw again what was randomised, and keep everything that belongs to it together.")
@mcq_t("interference")
def m_dir(rng):
    c, a = rng.choice([("both groups share the same couriers on a busy evening", "Too large"), ("both groups buy from the same small stock", "Too large"), ("both groups compete for the same advertising budget", "Too large"),
                       ("patients with the health advice pass it on to the others", "Too small"), ("users with the new chat feature make their friends more active too", "Too small"), ("trained nurses show the new method to untrained colleagues", "Too small")])
    return finish(rng, "m_dir", f"In a test, {c}. The new version helps those who get it. How will the measured effect compare with a full launch?", "", a, [x for x in ["Too large", "Too small", "Exactly right", "Always zero"] if x != a], "If one group takes from the other, the gap is too large. If the other group profits as well, the gap is too small.")
@mcq_t("interference")
def m_full(rng):
    n = rng.choice([400, 600, 1000]); cap = round(n * 2 * rng.choice([0.4, 0.45, 0.52, 0.54, 0.56])); d = max(0, cap - n)
    return finish(rng, "m_full", f"Half of {2 * n:,} customers get a new page. 50% of the old group and 60% of the new group want a delivery, but only {cap:,} deliveries are possible. What is the true effect of a full launch on deliveries?", "", f"+{d}" if d else "No change", [x for x in [f"+{round(cap * 6 / 11) - round(cap * 5 / 11)}", f"+{round(n * .1)}", f"+{round(2 * n * .1)}", "No change"] if x != (f"+{d}" if d else "No change")][:3 if not d else 4], f"Old page for everyone: the smaller of {n:,} wanted and {cap:,} possible. New page for everyone: the smaller of {round(1.2 * n):,} and {cap:,}.")
@mcq_t("interference")
def m_design(rng):
    c, a = rng.choice([("a new font on the payment page of a web shop", "Split customers"), ("a new courier plan in 60 separate cities", "Split cities"), ("a new way to share out couriers in one single city", "Switch over time"), ("a new colour for the save button in a notes app", "Split customers"), ("a new price rule for taxis in one single town", "Switch over time"), ("a new class timetable in 50 schools", "Split schools")])
    pool = ["Split customers", "Split cities", "Switch over time", "Split single orders"] if a != "Split schools" else ["Split pupils", "Switch each hour", "Split single lessons"]
    return finish(rng, "m_design", f"Which design fits **{c}**?", "", a, [x for x in pool if x != a], "Use the smallest unit that keeps the effects inside: people, then clusters, then time blocks if there is only one system.")
@mcq_t("interference")
def m_carry(rng):
    b, c = rng.choice([(4, 1), (6, 2), (3, 1), (8, 2)]); d = rng.choice([14, 28]); n = d * 24 // b
    return finish(rng, "m_carry", f"A switchback test runs for {d} days in blocks of {b} hours. The old effects need {c} hour{'s' if c > 1 else ''} to disappear. How many blocks are there, and how many hours of each do you use?", "", f"{n} blocks, {b - c} hours each", [f"{n} blocks, {b} hours each", f"{d} blocks, {b - c} hours each", f"{d * 24} blocks, {c} hour{'s' if c > 1 else ''} each"], f"{d} × 24 ÷ {b} = {n}. Leave out the first {c} hour{'s' if c > 1 else ''} because of carryover.")
@mcq_t("platform")
def m_srm(rng):
    p = rng.choice(["0.00001", "0.0002", "0.00004"]); l = rng.randint(4, 15)
    return finish(rng, "m_srm", f"A 50/50 test shows a lift of {l}%, and the check of the group sizes gives p = {p}. What do you do first?", "", "Look for the cause of the uneven groups", [f"Launch, because a lift of {l}% is large", "Remove customers from the larger group until both are equal", "Wait until the groups become equal"], "The groups are not comparable, so the lift means nothing until the cause is found.")
@mcq_t("platform")
def m_novel(rng):
    e = [rng.randint(10, 16), rng.randint(5, 8), 2, 2]; e[2] = e[3] = rng.choice([1, 2, 3])
    return finish(rng, "m_novel", f"A change gives +{e[0]}%, +{e[1]}%, +{e[2]}% and +{e[3]}% clicks in weeks 1 to 4. Which effect should you plan with?", "", f"+{e[3]}%", [f"+{e[0]}%", f"+{sum(e) / 4:g}%", f"+{e[1]}%"], "The first weeks contain a novelty effect. The later weeks show what remains.")
@mcq_t("platform")
def m_sub(rng):
    a, b = rng.choice([("the app", "the website"), ("women", "men"), ("new customers", "old customers")]); p1, p2 = rng.choice([0.01, 0.02, 0.04]), rng.choice([0.08, 0.12, 0.2])
    return finish(rng, "m_sub", f"The effect has p = {p1} for {a} and p = {p2} for {b}. Someone says it works only for {a}. What is missing?", "", "A test of the difference between the two effects", ["Nothing, since only one p-value is below 0.05", f"A larger limit for {b}, so that both groups can become significant", "A new p-value for all customers"], "Two p-values cannot be compared like this. The two effects may be almost equal.")
@mcq_t("platform")
def m_band(rng):
    c, a = rng.choice([("choosing one of eight headlines for today", "Bandit"), ("choosing the best of six banners for a two-day sale", "Bandit"), ("measuring the exact effect of a new price system on yearly profit", "Fixed test"), ("checking whether a new booking system harms patients over three months", "Fixed test")])
    return finish(rng, "m_band", f"What fits best for **{c}**?", "", a, [x for x in ["Bandit", "Fixed test", "A/A test", "Customer survey"] if x != a], "A bandit is good for many short-lived options. A fixed test is good for knowing an effect with its interval.")
@mcq_t("platform")
def m_aa(rng):
    n = rng.choice([200, 400, 1000]); w = round(n * rng.choice([0.18, 0.22, 0.27]))
    return finish(rng, "m_aa", f"A team runs {n:,} A/A tests at the 5% level, and {w} show a winner. What is the best conclusion?", "", "The method understates the noise", ["The method works as it should", "The page has a small but real effect on some customers", "The team needs more A/A tests"], f"About {n * 5 // 100} false winners are expected. {w} is far too many, for example because orders were counted as independent.")

# ---------------- coding ----------------
@code_t("variance")
def k_theta(rng):
    setup = six(rng); th = "(df.before.cov(df.spend) / df.before.var())"; adj = f"(df.spend - {th} * (df.before - df.before.mean()))"
    return task("k_theta", "CUPED by hand", "Set `theta` to the covariance of `before` and `spend` ÷ the variance of `before`, over all rows (rounded to 3). Set `effect` to the mean of the adjusted spend of the new group minus that of the old group, using the unrounded theta (rounded to 2).", setup, "theta = \neffect = ",
                [["float(theta)", ev(setup, f"float(round({th}, 3))"), "theta is wrong."], ["float(effect)", ev(setup, f"float(round({adj}[df.group == 'new'].mean() - {adj}[df.group == 'old'].mean(), 2))"), "effect is wrong."]], "adjusted = df.spend - t * (df.before - df.before.mean())",
                "t = df.before.cov(df.spend) / df.before.var()\nadjusted = df.spend - t * (df.before - df.before.mean())\ntheta = round(t, 3)\neffect = round(adjusted[df.group == 'new'].mean() - adjusted[df.group == 'old'].mean(), 2)")
@code_t("variance")
def k_save(rng):
    n = rng.randrange(10_000, 90_000, 5000); setup = six(rng) + f"\nplanned = {n}"
    return task("k_save", "How many customers do you save?", "Set `left` to the share of the variance that is left, 1 − ρ², where ρ is the correlation of `before` and `spend` (rounded to 3). Set `needed` to `planned` × the unrounded share, rounded up to a whole number.", setup, "left = \nneeded = ",
                [["float(left)", ev(setup, "float(round(1 - df.before.corr(df.spend) ** 2, 3))"), "left is wrong."], ["int(needed)", ev(setup, "int(np.ceil(planned * (1 - df.before.corr(df.spend) ** 2)))"), "needed is wrong."]], "df.before.corr(df.spend) gives the correlation; np.ceil rounds up", "share = 1 - df.before.corr(df.spend) ** 2\nleft = round(share, 3)\nneeded = int(np.ceil(planned * share))")
@code_t("variance")
def k_reg(rng):
    setup = six(rng); X = "np.column_stack([np.ones(len(df)), (df.group == 'new').astype(float), df.before])"
    return task("k_reg", "Adjustment with a regression", "Fit `spend` on a column of ones, a 0/1 column for the new group, and `before`, in this order. Set `effect` to the coefficient of the 0/1 column. Set `plain` to the simple difference of the group means, new − old. Round both to 2.", setup, "effect = \nplain = ",
                [["float(effect)", ev(setup, f"float(round(np.linalg.lstsq({X}, df.spend, rcond=None)[0][1], 2))"), "effect is wrong."], ["float(plain)", ev(setup, "float(round(df.spend[df.group == 'new'].mean() - df.spend[df.group == 'old'].mean(), 2))"), "plain is wrong."]], "np.column_stack([np.ones(len(df)), new, df.before])",
                "new = (df.group == 'new').astype(float)\nX = np.column_stack([np.ones(len(df)), new, df.before])\neffect = round(np.linalg.lstsq(X, df.spend, rcond=None)[0][1], 2)\nplain = round(df.spend[new == 1].mean() - df.spend[new == 0].mean(), 2)")
@code_t("sequential")
def k_path(rng):
    K = rng.choice([4, 5]); s = [round(rng.uniform(-1.5, 2.4), 1) for _ in range(K)]; setup = PD + f"steps = np.array({s})   # z-score of each new batch alone"
    return task("k_path", "The z-score at each look", "Set `z` to the list of z-scores after each look: the running total of `steps` ÷ √(number of batches so far), rounded to 2. Set `ever` to True if any unrounded z-score is above 1.96 or below −1.96.", setup, "z = \never = ",
                [["[float(v) + 0 for v in z]", ev(setup, f"[float(v) + 0 for v in (steps.cumsum() / np.sqrt(np.arange(1, {K + 1}))).round(2)]"), "z is wrong."], ["bool(ever)", ev(setup, f"bool((np.abs(steps.cumsum() / np.sqrt(np.arange(1, {K + 1}))) > 1.96).any())"), "ever is wrong."]], "steps.cumsum() / np.sqrt(np.arange(1, len(steps) + 1))",
                "path = steps.cumsum() / np.sqrt(np.arange(1, len(steps) + 1))\nz = path.round(2).tolist()\never = bool((np.abs(path) > 1.96).any())")
@code_t("sequential")
def k_first(rng):
    K = rng.choice([3, 4, 5]); c = CONST[K]; L = [c * _m.sqrt(K / k) for k in range(1, K + 1)]; tests = []
    for hit in [None, K, rng.randint(2, K)]: tests.append([round(L[i] + rng.uniform(.1, .5), 2) * rng.choice([1, -1]) if hit and i + 1 >= hit else round(rng.uniform(.3, L[i] - .1), 2) * rng.choice([1, -1]) for i in range(K)])
    rng.shuffle(tests)
    def f(zs): return next((i for i, z in enumerate(zs, 1) if abs(z) > L[i - 1]), None)
    return task("k_first", "Stop at the right look", f"Write `first_stop(zs)`. `zs` holds the z-scores at looks 1 to {K}. The limit at look k is {c} × √({K} ÷ k). Return the number of the first look where the z-score is outside ± the limit, or `None` if there is no such look.", "import math", "def first_stop(zs):\n    pass",
                [[f"[first_stop(z) for z in {tests}]", [f(z) for z in tests], "first_stop is wrong."]], f"limit = {c} * math.sqrt({K} / k), with k from 1", f"def first_stop(zs):\n    for k, z in enumerate(zs, 1):\n        if abs(z) > {c} * math.sqrt({K} / k):\n            return k\n    return None")
@code_t("sequential")
def k_spend(rng):
    K = rng.choice([3, 4, 5]); seed = rng.randint(1, 9999); lim = rng.choice([1.96, 2.2, 2.41])
    setup = PD + f"rng = np.random.default_rng({seed})\nz = rng.normal(size=(5000, {K})).cumsum(axis=1) / np.sqrt(np.arange(1, {K + 1}))   # one row per useless test"
    e = f"[float(v) for v in ((np.abs(z) > {lim}).cumsum(axis=1) > 0).mean(axis=0).round(3)]"
    return task("k_spend", "How much error is spent?", f"Each row of `z` is a test with no effect, and each column is a look. The limit is {lim} at every look. Set `spent` to a list with the share of tests that crossed ±{lim} at look 1, by look 2, and so on (so far, not only at that look). Round to 3.", setup, "spent = ",
                [["[float(v) for v in spent]", ev(setup, e), "spent is wrong: a test that crossed once stays counted."]], "np.maximum.accumulate(np.abs(z) > limit, axis=1)", f"crossed = np.maximum.accumulate(np.abs(z) > {lim}, axis=1)\nspent = crossed.mean(axis=0).round(3).tolist()")
def orders(rng, n):
    x = [rng.randint(1, 6) for _ in range(n)]; r = rng.choice([15, 20, 30]); return x, [r * v + rng.randint(-12, 12) for v in x]
@code_t("ratio")
def k_delta(rng):
    x, y = orders(rng, rng.randint(7, 11)); setup = PD + f"orders = np.array({x})\nspend = np.array({y})"
    r = "(spend.sum() / orders.sum())"; se = f"((spend - {r} * orders).std(ddof=1) / np.sqrt(len(orders)) / orders.mean())"
    return task("k_delta", "The standard error of a ratio", "Each position is one customer. Set `r` to total spend ÷ total orders (rounded to 3). Set `se` to its delta-method standard error: standard deviation (ddof=1) of spend − r × orders, ÷ √n, ÷ average orders. Use the unrounded r, and round to 3.", setup, "r = \nse = ",
                [["float(r)", ev(setup, f"float(round({r}, 3))"), "r is wrong."], ["float(se)", ev(setup, f"float(round({se}, 3))"), "se is wrong."]], "left = spend - ratio * orders", "ratio = spend.sum() / orders.sum()\nleft = spend - ratio * orders\nse = round(left.std(ddof=1) / np.sqrt(len(orders)) / orders.mean(), 3)\nr = round(ratio, 3)")
@code_t("ratio")
def k_parts(rng):
    n0, n1 = rng.randrange(1000, 3000, 100), rng.randrange(1000, 3000, 100); o0, o1 = round(n0 * rng.uniform(2.6, 3.4)), round(n1 * rng.uniform(1.8, 3.4)); s0, s1 = round(o0 * rng.uniform(20, 25), 0), round(o1 * rng.uniform(22, 29), 0)
    setup = PD + f"t = pd.DataFrame({{'customers': [{n0}, {n1}], 'orders': [{o0}, {o1}], 'spend': [{s0:.0f}, {s1:.0f}]}}, index=['old', 'new'])"
    e = lambda b: ev(setup, f"float(round((t.loc['new', 'spend'] / t.loc['new', '{b}'] / (t.loc['old', 'spend'] / t.loc['old', '{b}']) - 1) * 100, 1))"); a, b = e("orders"), e("customers")
    return task("k_parts", "Look below the ratio", "Set `per_order` and `per_customer` to the change of spend per order and of spend per customer, new against old, in percent (rounded to 1). Set `warning` to True if per_order is above 0 and per_customer is below 0.", setup, "per_order = \nper_customer = \nwarning = ",
                [["float(per_order)", a, "per_order is wrong."], ["float(per_customer)", b, "per_customer is wrong."], ["bool(warning)", a > 0 and b < 0, "warning is wrong."]], "v = t['spend'] / t['orders']; (v['new'] / v['old'] - 1) * 100", "v = t['spend'] / t['orders']\nw = t['spend'] / t['customers']\nper_order = round((v['new'] / v['old'] - 1) * 100, 1)\nper_customer = round((w['new'] / w['old'] - 1) * 100, 1)\nwarning = bool(per_order > 0 and per_customer < 0)")
@code_t("ratio")
def k_boot(rng):
    n = rng.randint(8, 12); x, y = orders(rng, n); seed = rng.randint(1, 9999)
    setup = PD + f"orders = np.array({x})\nspend = np.array({y})\nrng = np.random.default_rng({seed})\npick = rng.integers(0, {n}, (1000, {n}))   # each row: the customers of one new sample"
    b = "(spend[pick].sum(axis=1) / orders[pick].sum(axis=1))"
    return task("k_boot", "Bootstrap whole customers", "Each row of `pick` lists the positions of the customers in one bootstrap sample. Set `se` to the standard deviation (`np.std`, default settings) of the 1,000 ratios total spend ÷ total orders (rounded to 3). Set `ci` to their 2.5 and 97.5 percentiles as a list, rounded to 2.", setup, "se = \nci = ",
                [["float(se)", ev(setup, f"float(round({b}.std(), 3))"), "se is wrong."], ["[float(v) for v in ci]", ev(setup, f"[float(v) for v in np.percentile({b}, [2.5, 97.5]).round(2)]"), "ci is wrong."]], "spend[pick].sum(axis=1) adds the spend in each sample", "ratios = spend[pick].sum(axis=1) / orders[pick].sum(axis=1)\nse = round(np.std(ratios), 3)\nci = np.percentile(ratios, [2.5, 97.5]).round(2).tolist()")
@code_t("interference")
def k_market(rng):
    n = rng.randrange(200, 900, 100); a, b = rng.choice([(0.5, 0.6), (0.4, 0.5), (0.3, 0.45)]); caps = [int(n * 2 * a * .8), int(n * 2 * (a + b) / 2), int(n * 2 * b * 1.2)]; rng.shuffle(caps)
    def f(c): return round(float(min(2 * n * b, c) - min(2 * n * a, c)), 1)
    return task("k_market", "What would a full launch do?", f"A town has {2 * n:,} customers. With the old page {a:.0%} of them want a delivery, with the new page {b:.0%}. At most `capacity` deliveries are possible. Write `launch_effect(capacity)`: deliveries with the new page for everyone minus deliveries with the old page for everyone, rounded to 1.", "", "def launch_effect(capacity):\n    pass",
                [[f"[float(launch_effect(c)) for c in {caps}]", [f(c) for c in caps], "launch_effect is wrong."]], "deliveries = min(wanted, capacity)", f"def launch_effect(capacity):\n    return round(min({2 * n} * {b}, capacity) - min({2 * n} * {a}, capacity), 1)")
@code_t("interference")
def k_cluster(rng):
    k = rng.choice([6, 8, 10]); names = [f"C{i}" for i in range(k)]; arm = ["old", "new"] * (k // 2); rng.shuffle(arm); rows = []
    for c, g in zip(names, arm):
        base = rng.randint(30, 60) + (8 if g == "new" else 0); rows += [(c, g, base + rng.randint(-6, 6)) for _ in range(rng.randint(2, 5))]
    setup = PD + f"df = pd.DataFrame({rows}, columns=['city', 'group', 'orders'])"; m = "df.groupby(['group', 'city'])['orders'].mean()"
    return task("k_cluster", "One number per city", "Cities were randomised. First take the mean of `orders` in each city. Set `effect` to the mean of the new cities minus the mean of the old cities. Set `se` to √(variance ÷ number of cities, added over both groups), with ddof=1 variances of the city means. Round both to 2.", setup, "effect = \nse = ",
                [["float(effect)", ev(setup, f"(lambda m: float(round(m['new'].mean() - m['old'].mean(), 2)))({m})"), "effect is wrong."], ["float(se)", ev(setup, f"(lambda m: float(round(np.sqrt(m['new'].var() / len(m['new']) + m['old'].var() / len(m['old'])), 2)))({m})"), "se is wrong."]], "m = df.groupby(['group', 'city'])['orders'].mean(); then m['new'] and m['old']",
                "m = df.groupby(['group', 'city'])['orders'].mean()\na, b = m['old'], m['new']\neffect = round(b.mean() - a.mean(), 2)\nse = round(np.sqrt(a.var() / len(a) + b.var() / len(b)), 2)")
@code_t("interference")
def k_switch(rng):
    p, h, d = rng.randint(5, 8), rng.choice([3, 4]), rng.choice([1, 2]); d = min(d, h - 1); base = [rng.randint(10, 60) for _ in range(p)]; e = rng.randint(4, 9)
    o = [[b + (e // 2 if j < d else 0) + rng.randint(-3, 3) for j in range(h)] for b in base]; n = [[b + (0 if j < d else e) + rng.randint(-3, 3) for j in range(h)] for b in base]
    setup = PD + f"old = np.array({o})\nnew = np.array({n})   # one row per pair of blocks, one column per hour"; D = f"(new[:, {d}:].mean(axis=1) - old[:, {d}:].mean(axis=1))"
    return task("k_switch", "Read a switchback test", f"Row i of `old` and row i of `new` are a pair: the same hours on two days. Leave out the first {d} hour{'s' if d > 1 else ''} of each block. Take the block means and the difference new − old for each pair. Set `effect` to the mean difference and `se` to its standard error (ddof=1), both rounded to 2.", setup, "effect = \nse = ",
                [["float(effect)", ev(setup, f"float(round({D}.mean(), 2))"), "effect is wrong."], ["float(se)", ev(setup, f"float(round({D}.std(ddof=1) / np.sqrt({p}), 2))"), "se is wrong: the pairs are the units."]], f"new[:, {d}:].mean(axis=1)", f"diff = new[:, {d}:].mean(axis=1) - old[:, {d}:].mean(axis=1)\neffect = round(diff.mean(), 2)\nse = round(diff.std(ddof=1) / np.sqrt(len(diff)), 2)")
@code_t("platform")
def k_srm(rng):
    s = rng.choice([0.5, 0.5, 0.2, 0.1]); N = rng.randrange(20_000, 90_000, 1000); sd = _m.sqrt(N * s * (1 - s)); n = round(N * s + rng.choice([-5, -4.5, -1, .5, 1.5, 4.5, 5]) * sd)
    setup = PD + f"n_old, n_new = {N - n}, {n}\nshare_new = {s}"; e = "float(stats.chisquare([n_old, n_new], [(n_old + n_new) * (1 - share_new), (n_old + n_new) * share_new]).pvalue)"
    return task("k_srm", "Is the split healthy?", "`share_new` is the planned share of the new group. Set `p` to the p-value of the chi-square test of the two counts against the plan (rounded to 4). Set `broken` to True if the unrounded p-value is below 0.001.", setup, "p = \nbroken = ",
                [["float(p)", ev(setup, f"round({e}, 4)"), "p is wrong: check the expected counts."], ["bool(broken)", ev(setup, f"{e} < 0.001"), "broken is wrong."]], "stats.chisquare(counts, expected).pvalue", "n = n_old + n_new\nvalue = stats.chisquare([n_old, n_new], [n * (1 - share_new), n * share_new]).pvalue\np = round(float(value), 4)\nbroken = bool(value < 0.001)")
@code_t("platform")
def k_gap(rng):
    a, b = round(rng.uniform(2, 6), 1), round(rng.uniform(-1, 3), 1); sa, sb = round(rng.uniform(.6, 1.6), 1), round(rng.uniform(.6, 1.6), 1); setup = f"import math\napp, se_app = {a}, {sa}\nweb, se_web = {b}, {sb}"
    return task("k_gap", "Do the two effects really differ?", "Set `gap` to the app's effect minus the website's effect (rounded to 1). Set `z` to the unrounded gap ÷ its standard error √(se_app² + se_web²), rounded to 2. Set `differ` to True if the unrounded z is above 1.96 or below −1.96.", setup, "gap = \nz = \ndiffer = ",
                [["[float(gap), float(z)]", [round(a - b, 1), round((a - b) / _m.hypot(sa, sb), 2)], "gap or z is wrong."], ["bool(differ)", abs((a - b) / _m.hypot(sa, sb)) > 1.96, "differ is wrong."]], "math.hypot(se_app, se_web)", "d = app - web\nvalue = d / math.hypot(se_app, se_web)\ngap, z = round(d, 1), round(value, 2)\ndiffer = abs(value) > 1.96")
@code_t("platform")
def k_thompson(rng):
    k = rng.choice([2, 3, 4]); yes = [rng.randint(2, 12) for _ in range(k)]; no = [rng.randint(40, 120) for _ in range(k)]; seed = rng.randint(1, 9999)
    setup = PD + f"yes = np.array({yes})\nno = np.array({no})\nrng = np.random.default_rng({seed})\ndraws = rng.beta(1 + yes, 1 + no, (1000, {k}))   # one row per visitor, one column per version"
    return task("k_thompson", "Who sees what?", "Each row of `draws` holds one plausible rate for each version. Thompson sampling shows a visitor the version with the highest draw. Set `shown` to the list of how many of the 1,000 visitors see each version, and `best` to the position of the version with the highest **measured** rate, yes ÷ (yes + no).", setup, "shown = \nbest = ",
                [["[int(v) for v in shown]", ev(setup, f"[int(v) for v in np.bincount(draws.argmax(axis=1), minlength={k})]"), "shown is wrong."], ["int(best)", ev(setup, "int((yes / (yes + no)).argmax())"), "best is wrong."]], "draws.argmax(axis=1), then np.bincount(..., minlength=len(yes))", "shown = np.bincount(draws.argmax(axis=1), minlength=len(yes)).tolist()\nbest = int((yes / (yes + no)).argmax())")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
