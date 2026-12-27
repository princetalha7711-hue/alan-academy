# Data Science lesson 22 (capstone): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m

PD = "import math\nimport numpy as np\nimport pandas as pd\n"
def ev(setup, expr): return eval(run(setup, expr))
CASES = [("a reminder call", "missed visit", 2, 40), ("a reminder letter", "missed visit", 1.5, 50), ("a check before shipping", "return", 0.8, 16), ("a welcome call", "lost customer", 3, 75), ("a second scan at packing", "wrong parcel", 0.6, 12)]
def strata(rng, k=2):
    """counts by part and action: harder cases get the action more often."""
    rows = []; e = rng.choice([.04, .06, .08])
    for i, part in enumerate(["short", "long", "very long"][:k]):
        n1, n0 = [(100, 400), (300, 200), (400, 100)][i]; n1 += rng.randrange(0, 80, 20); n0 += rng.randrange(0, 80, 20); r = [.10, .25, .40][i] + rng.choice([0, .02, .04])
        rows += [(part, True, n1, round(n1 * (r - e))), (part, False, n0, round(n0 * r))]
    return PD + f"df = pd.DataFrame({rows}, columns=['wait', 'called', 'n', 'missed'])"
FX = "(lambda t: (lambda w, r: float(round(((r[False] - r[True]) * w).sum() * 100, 2)))(t.groupby('wait').n.sum() / t.n.sum(), t.set_index(['wait', 'called']).pipe(lambda q: q.missed / q.n).unstack()))(df)"

# ---------------- multiple choice ----------------
@mcq_t("frame")
def m_ready(rng):
    good, bad = rng.choice([("Does a text the day before cut missed visits by at least 1 point?", ["Why are patients so unreliable?", "Is our reminder system modern?", "What can we learn from all the data about our patients and clinics?"]),
                            ("Does free delivery raise the repeat rate of new buyers by 2 points?", ["Do customers love our brand?", "What is wrong with the web shop?", "What does all of the data that we have say about how people shop?"]),
                            ("Does a second nurse at night cut the wait by at least 10 minutes?", ["Is the ward well organised?", "Are nights difficult for the staff?", "What patterns are hidden in the ward's data from the last ten years?"])])
    return finish(rng, "m_ready", "Which question is ready for analysis?", "", good, bad, "It names the action, the group, the outcome and the size that matters.")
@mcq_t("frame")
def m_break(rng):
    a, o, c, v = rng.choice(CASES); f = rng.choice([1, 2]); c = c * f; b = c / v * 100
    return finish(rng, "m_break", f"{a.capitalize()} costs {c:.2f} euros. Each avoided {o} is worth {v} euros. How large must the effect be to pay for itself?", "", f"{b:g} points", [f"{v / c:g} points", f"{b / 10:g} points", f"{b * 2.5:g} points", f"{b * 1.5:g} points", f"{b * 3:g} points"], f"Cost ÷ value = {c:g} / {v} = {b:g}%.")
@mcq_t("frame")
def m_who(rng):
    q, a = rng.choice([("how staff choose which patients they phone", "The staff who make the calls"), ("what an empty hour costs", "The finance team"), ("what status code 7 means", "The owner of the booking system"), ("which result would lead to which action", "The director who decides")])
    return finish(rng, "m_who", f"Whom do you ask first about **{q}**?", "", a, [x for x in ["The staff who make the calls", "The finance team", "The owner of the booking system", "The director who decides"] if x != a], "Ask the person who works with that part every day, or who will make the decision.")
@mcq_t("frame")
def m_measure(rng):
    w = rng.choice(["a new reminder", "a loyalty offer", "a new web page", "a training course"])
    return finish(rng, "m_measure", f"When should you choose the success measure for {w}?", "", "Before you look at the results", ["After you see which measure improved", "When the report is being written", "Only if two people disagree about what the results of the project mean"], "Choosing it afterwards makes it easy to pick one that looks good.")
@mcq_t("prepare")
def m_grow(rng):
    n = rng.randrange(4000, 15000, 500); x = rng.randrange(120, 1900, 20)
    return finish(rng, "m_grow", f"You left join {n:,} orders to a payments table and get {n + x:,} rows. What is the reason?", "", "Some orders match several payments", ["Some orders have no payment", f"{x:,} new orders were found", "The payments table has more columns than the orders table"], "A left join repeats a row for each match. Orders without a match stay as one row.")
@mcq_t("prepare")
def m_time(rng):
    g, bad = rng.choice([("why customers cancel", "reason given in the exit survey"), ("why patients are readmitted", "ward of the second stay"), ("why parcels arrive late", "refund paid for the delay"), ("why visits are missed", "call made after the missed visit")]); w = {"why customers cancel": ["age at sign-up", "first product bought", "number of orders in the month before cancelling"], "why patients are readmitted": ["age at the first stay", "ward of the first stay", "number of medicines at the first discharge"],
        "why parcels arrive late": ["weight of the parcel", "distance to the customer", "hour at which the parcel left the warehouse"], "why visits are missed": ["days between booking and visit", "earlier missed visits", "call made on the day before the visit took place"]}[g]
    return finish(rng, "m_time", f"You study {g}. Which column must **not** explain it?", "", bad.capitalize(), [x.capitalize() for x in w], "It exists only after the outcome. A cause must come before its effect.")
@mcq_t("prepare")
def m_recon(rng):
    t = rng.randrange(8000, 20000, 500); g = rng.randrange(300, 900, 50); w = rng.choice(["visits", "orders", "invoices"])
    return finish(rng, "m_recon", f"Your clean table has {t - g:,} {w}. The finance report says {t:,}. What do you do?", "", f"Find out which {g} are missing", ["Scale all results up to the larger total", "Use the average of the two numbers", "Ignore it, because the difference is only a few percent of the total"], "The missing rows may all come from one place or one week, and that would change the result.")
@mcq_t("prepare")
def m_zero(rng):
    c, a = rng.choice([("the number of calls, after joining a complete call log", "0: no call was made"), ("the blood pressure of a patient who was not measured", "Unknown: keep it missing"), ("the refunds of an order, after joining a complete refund list", "0: no refund was paid"), ("the age of a customer who did not answer", "Unknown: keep it missing")])
    z, m = ("0: no call was made" if "calls" in c else "0: no refund was paid" if "refunds" in c else "0: nothing was found"), "Unknown: keep it missing"
    return finish(rng, "m_zero", f"What does a missing value mean here: **{c}**?", "", a, [x for x in [z, m, "An error: delete the row", "The average of the other rows, because that is always the safest guess"] if x != a], "A missing match in a complete log means none. A value that nobody measured is unknown.")
@mcq_t("analyse")
def m_chosen(rng):
    w, who = rng.choice([("Customers who got a discount left more often", "customers who seemed about to leave"), ("Patients who saw the specialist recovered more slowly", "patients who were most ill"), ("Students with a tutor had lower marks", "students who were already behind"), ("Shops with extra security had more theft", "shops where theft was already high")])
    return finish(rng, "m_chosen", f"{w}. What is the most likely explanation?", "", f"It was given to {who}", ["It was harmful for nearly everyone", "The data must have been entered wrongly", "It had no effect, because an effect would be visible in the simple comparison"], "The two groups were different from the start. Compare similar cases.")
@mcq_t("analyse")
def m_weight(rng):
    w = rng.choice([.6, .7, .8, .9]); a, b = rng.choice([(10, 5), (8, 3), (12, 2), (6, 1)]); r = w * a + (1 - w) * b
    return finish(rng, "m_weight", f"The effect is {a} points in part A and {b} points in part B. Part A holds {w:.0%} of the cases. What is the combined effect?", "", f"{r:.1f} points", [f"{(a + b) / 2:.1f} points", f"{(1 - w) * a + w * b:.1f} points", f"{a + b:.1f} points"], f"{w:g} × {a} + {1 - w:.1f} × {b} = {r:.1f}.")
@mcq_t("analyse")
def m_mix(rng):
    u, why = rng.choice([("Harbour clinic misses more visits", "longer waits"), ("The North shop has more returns", "more shoes and fewer books"), ("Ward 4 has longer stays", "older patients")])
    return finish(rng, "m_mix", f"{u} in total, but it equals the others when similar cases are compared. What should the report say?", "", f"The difference comes from {why}", ["The staff there should work harder", "The total is wrong and should be removed", "There is no difference of any kind between this unit and all of the other units"], "The difference in the total is real, but it comes from the mix of cases.")
@mcq_t("analyse")
def m_robust(rng):
    k = rng.randint(4, 8)
    return finish(rng, "m_robust", f"You repeat the analysis in {k} other ways. {k - 1} agree with the main result and one does not. What do you report?", "", "All of them, and why one may differ", [f"The {k - 1} that agree", "Only the one that differs", "None of them, because checks are private notes that would confuse the people who read it"], "The reader needs to know where the result is weak.")
@mcq_t("decide")
def m_net(rng):
    a, o, c, v = rng.choice(CASES); e = rng.choice([2, 3, 4, 6, 8, 10]); n = rng.choice([100, 200, 500]); r = n * (e / 100 * v - c)
    return finish(rng, "m_net", f"{a.capitalize()} costs {c:.2f} euros and prevents {e} cases of “{o}” in 100. Each is worth {v} euros. What is the net result for {n} customers?", "", f"{r:+,.0f} euros", [f"{n * e / 100 * v:+,.0f} euros", f"{-n * c:+,.0f} euros", f"{n * (e / 100 * v + c):+,.0f} euros"], f"{n} × ({e}% × {v} − {c:g}) = {r:+,.0f}.")
@mcq_t("decide")
def m_inside(rng):
    b = rng.randint(3, 7); lo, hi, a = rng.choice([(b + 1, b + 7, "Act: the whole interval pays"), (b - 3, b + 3, "Test: the data does not settle it"), (b - 6, b - 1, "Do not act: even the best case loses")])
    return finish(rng, "m_inside", f"An action pays above {b} points. The 95% interval of its effect is {lo} to {hi}. What do you recommend?", "", a, [x for x in ["Act: the whole interval pays", "Test: the data does not settle it", "Do not act: even the best case loses", "Move the limit so that the whole interval lies on one side of it"] if x != a], "Ask whether the decision stays the same everywhere inside the interval.")
@mcq_t("decide")
def m_base(rng):
    w = rng.choice(["a new courier", "a call service", "a new supplier", "longer opening hours"])
    return finish(rng, "m_base", f"A report compares two offers for {w}. Which option is missing?", "", "Continue as today", ["Ask a third company for its logo", "Choose both offers at the same time", "Wait for some years until all of the uncertainty has gone away"], "The present way of working is always an option, and the others must beat it.")
@mcq_t("decide")
def m_real(rng):
    b = rng.choice([4, 5, 6]); e = b - rng.choice([2, 3])
    return finish(rng, "m_real", f"The effect is {e} points and clearly above zero. The break-even effect is {b} points. What is a fair summary?", "", "It works, but it does not pay for itself", ["It works, so it should be bought", "It has no effect at all", "The result cannot be used, because an effect is either large or it is not real"], "Real and worth it are two different questions.")
@mcq_t("deliver")
def m_repro(rng):
    p, a = rng.choice([("The notebook works for you but stops for a colleague in cell 3", "Restart and run all cells in order"), ("A price is typed in seven different cells", "Put it once in the settings at the top"), ("The simulation gives a new result on every run", "Set the random seed"), ("The report still shows last month's numbers", "Let the code write the numbers in the text")])
    return finish(rng, "m_repro", f"{p}. What is the best fix?", "", a, [x for x in ["Restart and run all cells in order", "Put it once in the settings at the top", "Set the random seed", "Let the code write the numbers in the text"] if x != a], "Each habit removes one way in which an analysis stops being repeatable.")
@mcq_t("deliver")
def m_hold(rng):
    b = rng.randint(24, 32); h = b - rng.randint(1, 3); n = h - rng.randint(4, 9)
    return finish(rng, "m_hold", f"Before the change the missed rate was {b}%. Now it is {n}%, and {h}% in the random holdout group. What is the best estimate of the effect?", "", f"{h - n} points", [f"{b - n} points", f"{b - h} points", f"{n} points"], f"Compare in the same weeks: {h} − {n} = {h - n}.")
@mcq_t("deliver")
def m_review(rng):
    h = rng.choice(["one hour", "half a day", "two hours"])
    return finish(rng, "m_review", f"A colleague can review your work for {h}. What matters most?", "", "The comparison and the number behind the decision", ["The colours and fonts of the charts", "The names of the variables in the code", "The order of the pages in the appendix, because readers often look there first"], "An error there would change the decision.")
@mcq_t("deliver")
def m_words(rng):
    e, a = rng.choice([("staff chose who got the call, and you compared similar patients", "Calls probably prevent missed visits"), ("a random half got the call, with a clear result", "Calls prevented missed visits in this test"), ("nine patients said they liked the call", "A few patients were positive")])
    return finish(rng, "m_words", f"Your evidence: **{e}**. Which sentence fits?", "", a, [x for x in ["Calls probably prevent missed visits", "Calls prevented missed visits in this test", "A few patients were positive", "Calls will always prevent missed visits in each clinic of every country"] if x != a], "The words must be as strong as the evidence, and not stronger.")

# ---------------- coding ----------------
@code_t("frame")
def k_break(rng):
    a, o, c, v = rng.choice(CASES); full = v + rng.randrange(10, 60, 5); lost = rng.choice([.6, .7, .8, .9])
    return task("k_break", "The effect that pays for itself", f"{a.capitalize()} costs `cost` euros. A {o} loses `value` euros in a share `lost` of the cases, and nothing in the others. Set `worth` to the average loss for one case, rounded to 2, and `needed` to the break-even effect in percentage points, rounded to 2 (from unrounded values).", f"cost = {c}\nvalue = {full}\nlost = {lost}", "worth = \nneeded = ",
                [["float(worth)", round(full * lost, 2), "worth is wrong."], ["float(needed)", round(c / (full * lost) * 100, 2), "needed is wrong: cost ÷ average loss, in percent."]], "needed = cost / (value * lost) * 100", "worth = round(value * lost, 2)\nneeded = round(cost / (value * lost) * 100, 2)")
@code_t("frame")
def k_can(rng):
    a, b = rng.randrange(200, 2000, 50), rng.randrange(200, 2000, 50); p = rng.choice([.1, .2, .25, .3]); g = rng.choice([2, 3, 4, 5, 6])
    m = 1.96 * _m.sqrt(p * (1 - p) * (1 / a + 1 / b)) * 100
    return task("k_can", "Can the data answer it?", f"Two groups have `n1` and `n2` rows and a rate of about `p`. Set `margin` to 1.96 × √(p(1 − p)(1/n1 + 1/n2)), in percentage points, rounded to 2. Set `enough` to True if the unrounded margin is smaller than `effect` points.", f"import math\nn1, n2, p = {a}, {b}, {p}\neffect = {g}", "margin = \nenough = ",
                [["float(margin)", round(m, 2), "margin is wrong."], ["bool(enough)", m < g, "enough is wrong."]], "math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))", "m = 1.96 * math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)) * 100\nmargin = round(m, 2)\nenough = m < effect")
@code_t("frame")
def k_rule(rng):
    q = []
    for _ in range(3): b = rng.randint(3, 8); q += [(b + 1, b + 6, b), (b - 3, b + 2, b), (b - 7, b - 1, b)]
    b = rng.randint(3, 8); q += [(b, b + 3, b), (b - 3, b, b)]; rng.shuffle(q)
    def f(lo, hi, b): return "act" if lo > b else "do not act" if hi < b else "test"
    return task("k_rule", "Write the decision rule first", "Write `rule(low, high, needed)`. Return `\"act\"` if the whole interval is above `needed`, `\"do not act\"` if it is completely below, and `\"test\"` in all other cases (also when an end is exactly equal to `needed`).", "", "def rule(low, high, needed):\n    pass",
                [[f"[rule(*x) for x in {q}]", [f(*x) for x in q], "rule is wrong."]], "low > needed means that the whole interval is above", "def rule(low, high, needed):\n    if low > needed:\n        return 'act'\n    if high < needed:\n        return 'do not act'\n    return 'test'")
@code_t("prepare")
def k_join(rng):
    ids = rng.sample(range(100, 999), 7); miss = [rng.randint(0, 1) for _ in ids]; miss[0] = 1; miss[1] = 0; c = [ids[0]] * rng.randint(2, 4) + [i for i in ids[2:6] for _ in range(rng.randint(0, 2))]; rng.shuffle(c)
    setup = PD + f"book = pd.DataFrame({{'id': {ids}, 'missed': {miss}}})\ncalls = pd.DataFrame({{'id': {c}}})"
    return task("k_join", "Join without adding rows", "Make `full`: every row of `book`, in the same order, plus a whole-number column `calls` with the number of rows in `calls` for that id (0 if there are none). Set `wrong` to the missed rate in percent (rounded to 1) that you would get from a **direct** left join of the two tables.", setup, "full = \nwrong = ",
                [["len(full)", 7, "full must have one row for each booking."], ["[int(v) for v in full['calls']]", [c.count(i) for i in ids], "the calls column is wrong."], ["float(wrong)", ev(setup, "float(round(book.merge(calls, on='id', how='left').missed.mean() * 100, 1))"), "wrong is wrong."]],
                "calls.groupby('id').size().rename('calls').reset_index()", "per = calls.groupby('id').size().rename('calls').reset_index()\nfull = book.merge(per, on='id', how='left', validate='one_to_one')\nfull['calls'] = full['calls'].fillna(0).astype(int)\nwrong = round(book.merge(calls, on='id', how='left')['missed'].mean() * 100, 1)")
@code_t("prepare")
def k_before(rng):
    n = 8; v = [f"2026-09-{rng.randint(10, 25):02} {rng.randint(8, 16):02}:00" for _ in range(n)]; setup = PD + f"visit = pd.to_datetime({v})\nh = {[rng.choice([-30, -20, -4, 1, 3]) if rng.random() < .75 or i < 2 else None for i in range(n)]}\ndf = pd.DataFrame({{'visit': visit, 'call': visit + pd.to_timedelta(h, unit='h')}})\ndel visit, h"
    return task("k_before", "Only calls before the visit", "A call counts only if it was made **before** the visit. Set `counts` to a list of True and False, one for each row (no call is False). Set `after` to the number of calls that were made after the visit.", setup, "counts = \nafter = ",
                [["[bool(v) for v in counts]", ev(setup, "[bool(v) for v in df.call < df.visit]"), "counts is wrong."], ["int(after)", ev(setup, "int((df.call > df.visit).sum())"), "after is wrong: a missing call is not after."]], "df['call'] < df['visit'] gives False for a missing call", "counts = (df['call'] < df['visit']).tolist()\nafter = int((df['call'] > df['visit']).sum())")
@code_t("prepare")
def k_flow(rng):
    n = rng.randint(9, 12); ids = rng.sample(range(100, 999), n); st = [rng.choice(["came", "came", "missed", "cancelled"]) for _ in ids]; st[:3] = ["came", "missed", "cancelled"]; rows = list(zip(ids, st)); rows += rng.sample(rows, rng.randint(1, 3)); rng.shuffle(rows); off = n + rng.choice([0, 0, 2, 5])
    setup = PD + f"raw = pd.DataFrame({rows}, columns=['id', 'status'])\nofficial = {off}"
    return task("k_flow", "Count the rows at each step", "Remove repeated ids, then remove cancelled bookings. Set `flow` to the list of row counts: at the start, after the first step, after the second step. Set `gap` to `official` minus the count after the first step. Set `rate` to the missed rate of the final table in percent, rounded to 1.", setup, "flow = \ngap = \nrate = ",
                [["[int(v) for v in flow]", [len(rows), n, n - st.count("cancelled")], "flow is wrong."], ["int(gap)", off - n, "gap is wrong."], ["float(rate)", ev(setup, "float(round((lambda d: (d[d.status != 'cancelled'].status == 'missed').mean() * 100)(raw.drop_duplicates('id')), 1))"), "rate is wrong."]],
                "d = raw.drop_duplicates('id')", "d = raw.drop_duplicates('id')\ne = d[d['status'] != 'cancelled']\nflow = [len(raw), len(d), len(e)]\ngap = official - len(d)\nrate = round((e['status'] == 'missed').mean() * 100, 1)")
@code_t("analyse")
def k_strata(rng):
    setup = strata(rng, rng.choice([2, 3])); e = "(lambda s: float(round((s[False] - s[True]) * 100, 2)))((lambda g: g.missed / g.n)(df.groupby('called')[['n', 'missed']].sum()))"
    return task("k_strata", "The simple and the fair comparison", "Each row has `n` bookings, of which `missed` were missed. Set `simple` to the missed rate without a call minus the rate with a call, over all rows. Set `fair` to the same difference inside each `wait` part, averaged with the part's share of all bookings as weight. Both in points, rounded to 2.", setup, "simple = \nfair = ",
                [["float(simple)", ev(setup, e), "simple is wrong: add the counts, then divide."], ["float(fair)", ev(setup, FX), "fair is wrong: the weights are the shares of all bookings."]], "r = (df.missed / df.n), with wait and called as the index, then unstack()",
                "t = df.groupby('called')[['n', 'missed']].sum()\ns = t['missed'] / t['n']\nsimple = round((s[False] - s[True]) * 100, 2)\nd = df.set_index(['wait', 'called'])\nr = (d['missed'] / d['n']).unstack()\nw = df.groupby('wait')['n'].sum() / df['n'].sum()\nfair = round(((r[False] - r[True]) * w).sum() * 100, 2)")
@code_t("analyse")
def k_who(rng):
    setup = strata(rng, 3)
    return task("k_who", "Who got the call?", "Set `share` to a dictionary from each `wait` part to the share of its bookings that were called, in percent, rounded to 1. Set `most` to the part that was called most often.", setup, "share = \nmost = ",
                [["{k: float(v) for k, v in share.items()}", ev(setup, "{k: float(round(v, 1)) for k, v in (df[df.called].groupby('wait').n.sum() / df.groupby('wait').n.sum() * 100).items()}"), "share is wrong."], ["most", ev(setup, "(df[df.called].groupby('wait').n.sum() / df.groupby('wait').n.sum()).idxmax()"), "most is wrong."]],
                "df[df['called']].groupby('wait')['n'].sum()", "s = df[df['called']].groupby('wait')['n'].sum() / df.groupby('wait')['n'].sum() * 100\nshare = {k: round(float(v), 1) for k, v in s.items()}\nmost = s.idxmax()")
@code_t("analyse")
def k_robust(rng):
    n = rng.sample(["no Harbour", "wait of 14+", "wait of 28+", "first visits", "last 6 weeks", "regression"], 5); main = round(rng.uniform(7, 10), 1); need = rng.choice([4, 5]); v = [round(main + rng.uniform(-2, 2), 1) for _ in n]; v[rng.randrange(5)] = round(need - rng.uniform(.4, 2), 1)
    d = dict(zip(n, v)); w = max(n, key=lambda k: abs(d[k] - main))
    return task("k_robust", "Try to break the result", "`checks` holds the effect from each check. Set `weak` to the sorted list of checks with an effect **below** `needed`. Set `span` to the tuple (smallest, largest) effect over the checks and the main result together.", f"main = {main}\nneeded = {need}\nchecks = {d}", "weak = \nspan = ",
                [["list(weak)", sorted(k for k in n if d[k] < need), "weak is wrong."], ["[float(x) for x in span]", [min(v + [main]), max(v + [main])], "span is wrong: include the main result."]], "values = list(checks.values()) + [main]", "weak = sorted(k for k, v in checks.items() if v < needed)\nvalues = list(checks.values()) + [main]\nspan = (min(values), max(values))")
@code_t("decide")
def k_options(rng):
    e = [rng.choice([.5, 1, 1.5]), rng.choice([3, 3.5, 4]), rng.choice([8, 9, 10, 12])]; b = [rng.randrange(8000, 24000, 500), rng.randrange(8000, 20000, 500), rng.randrange(4000, 12000, 500)]; c, v = 2, 40
    setup = PD + f"g = pd.DataFrame({{'bookings': {b}, 'effect': {e}}}, index=['short', 'middle', 'long'])   # effect in points\nprice, value = {c}, {v}"
    net = [round(x * (y / 100 * v - c)) for x, y in zip(b, e)]
    return task("k_options", "Everyone, or only some?", "For each group the yearly net is bookings × (effect / 100 × value − price). Set `everyone` to the net of calling all groups, and `best` to the net of calling only the groups with a positive net, both rounded to whole euros. Set `call` to the list of those groups, in the order of the table.", setup, "everyone = \nbest = \ncall = ",
                [["round(float(everyone))", sum(net), "everyone is wrong."], ["round(float(best))", sum(x for x in net if x > 0), "best is wrong."], ["list(call)", [k for k, x in zip(["short", "middle", "long"], net) if x > 0], "call is wrong."]], "net = g['bookings'] * (g['effect'] / 100 * value - price)",
                "net = g['bookings'] * (g['effect'] / 100 * value - price)\neveryone = round(net.sum())\nbest = round(net[net > 0].sum())\ncall = net[net > 0].index.tolist()")
@code_t("decide")
def k_sim(rng):
    s, m, e, n = rng.randint(1, 9999), rng.choice([.06, .08, .1]), rng.choice([.015, .02, .025]), rng.randrange(5000, 15000, 1000)
    setup = PD + f"rng = np.random.default_rng({s})\neffect = rng.normal({m}, {e}, 10_000)\nprice = rng.uniform(1.8, 2.6, 10_000)\nbookings, value = {n}, 40"
    x = "(bookings * (effect * value - price))"
    return task("k_sim", "A range for the gain", "`effect` and `price` hold 10,000 simulated values. For each pair, the net is bookings × (effect × value − price). Set `low` and `high` to the 5th and 95th percentile of the net, rounded to whole euros, and `loss` to the share of simulations with a net below 0, rounded to 4.", setup, "low = \nhigh = \nloss = ",
                [["[round(float(low)), round(float(high))]", ev(setup, f"[round(float(v)) for v in np.percentile({x}, [5, 95])]"), "low or high is wrong."], ["round(float(loss), 4)", ev(setup, f"round(float(({x} < 0).mean()), 4)"), "loss is wrong."]], "np.percentile(net, [5, 95])", "net = bookings * (effect * value - price)\nlow, high = [round(float(v)) for v in np.percentile(net, [5, 95])]\nloss = round((net < 0).mean(), 4)")
@code_t("decide")
def k_sens(rng):
    e = rng.choice([6.3, 7.1, 8.3, 9.7]); v = rng.choice([50, 60, 70]); P, E = [1.5, 2.0, 2.5, 3.0, 4.0], [.5, .65, .8, .95]
    bad = [(p, q) for p in P for q in E if p / (v * q) * 100 > e]
    return task("k_sens", "Which assumptions change the decision?", f"A call pays if price / (visit × empty) × 100 is at most `effect`. Set `max_price` to the highest price that still pays when `empty` is 0.8, rounded to 2. Set `fails` to the list of all tuples (price, empty) that do **not** pay, in the order of the two lists (first price, then empty).", f"effect, visit = {e}, {v}\nprices = {P}\nempties = {E}", "max_price = \nfails = ",
                [["float(max_price)", round(e / 100 * v * .8, 2), "max_price is wrong."], ["[tuple(x) for x in fails]", bad, "fails is wrong."]], "solve price / (visit * 0.8) * 100 = effect for the price", "max_price = round(effect / 100 * visit * 0.8, 2)\nfails = [(p, q) for p in prices for q in empties if p / (visit * q) * 100 > effect]")
@code_t("deliver")
def k_text(rng):
    q = [("21+ days", 9.8, 6.2, 13.4, 5), ("0-6 days", 1.2, -.8, 3.1, 5), ("7-20 days", 3.2, 1.0, 5.4, 5)]; q = [(g, round(e + (d := rng.choice([0, .1, .2, .3])), 1), round(a + d, 1), round(b + d, 1), n) for g, e, a, b, n in q]; rng.shuffle(q)
    def f(g, e, a, b, n): return f"{g}: {e:.1f} points ({a:.1f} to {b:.1f}), " + ("call" if a > n else "do not call" if b < n else "test")
    return task("k_text", "Let the code write the finding", "Write `line(group, effect, low, high, needed)`. It returns, for example, `\"21+ days: 9.8 points (6.2 to 13.4), call\"`, with one decimal. The last word is `call` if low is above `needed`, `do not call` if high is below it, and `test` otherwise.", "", "def line(group, effect, low, high, needed):\n    pass",
                [[f"[line(*x) for x in {q}]", [f(*x) for x in q], "line is wrong."]], "f'{effect:.1f} points ({low:.1f} to {high:.1f})'", "def line(group, effect, low, high, needed):\n    word = 'call' if low > needed else 'do not call' if high < needed else 'test'\n    return f'{group}: {effect:.1f} points ({low:.1f} to {high:.1f}), {word}'")
@code_t("deliver")
def k_checks(rng):
    n = rng.randint(6, 8); ids = rng.sample(range(100, 999), n); r = [rng.randint(0, 40) for _ in ids]; k = [rng.random() < .6 for _ in range(3)]
    if k[0]: ids[-1] = ids[0]
    if k[1]: r[1] = None
    if k[2]: r[2] = -rng.randint(1, 9)
    bad = [m for m, x in zip(["repeated id", "missing wait", "negative wait"], k) if x]
    return task("k_checks", "Checks inside the notebook", "Write `problems(df)`. It returns a list with the problems it finds, in this order: `\"repeated id\"`, `\"missing wait\"`, `\"negative wait\"`. If everything is fine, it returns an empty list.", PD + f"df = pd.DataFrame({{'id': {ids}, 'wait': {r}}})\ngood = pd.DataFrame({{'id': [1, 2], 'wait': [0, 5]}})", "def problems(df):\n    pass",
                [["problems(df)", bad, "problems(df) is wrong."], ["problems(good)", [], "a clean table has no problems."]], "df['id'].duplicated().any() and df['wait'].isna().any()", "def problems(df):\n    out = []\n    if df['id'].duplicated().any(): out.append('repeated id')\n    if df['wait'].isna().any(): out.append('missing wait')\n    if (df['wait'] < 0).any(): out.append('negative wait')\n    return out")
@code_t("deliver")
def k_hold(rng):
    a, b = rng.randrange(1500, 2500, 100), rng.randrange(200, 500, 50); pa, pb = rng.choice([.18, .2, .22]), rng.choice([.26, .28, .3]); x, y = round(a * pa) + rng.randint(-9, 9), round(b * pb) + rng.randint(-5, 5); p, q = x / a, y / b; se = _m.sqrt(p * (1 - p) / a + q * (1 - q) / b)
    return task("k_hold", "Did it work?", "The new calls went to all bookings except a random holdout group. Set `effect` to the missed rate of the holdout minus the rate with calls, in points, rounded to 2. Set `margin` to 1.96 × √(p₁(1 − p₁)/n₁ + p₂(1 − p₂)/n₂), in points, rounded to 2, with the unrounded rates.", f"import math\nwith_calls = {{'n': {a}, 'missed': {x}}}\nholdout = {{'n': {b}, 'missed': {y}}}", "effect = \nmargin = ",
                [["float(effect)", round((q - p) * 100, 2), "effect is wrong."], ["float(margin)", round(1.96 * se * 100, 2), "margin is wrong."]], "p = with_calls['missed'] / with_calls['n']", "p = with_calls['missed'] / with_calls['n']\nq = holdout['missed'] / holdout['n']\neffect = round((q - p) * 100, 2)\nmargin = round(1.96 * math.sqrt(p * (1 - p) / with_calls['n'] + q * (1 - q) / holdout['n']) * 100, 2)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
