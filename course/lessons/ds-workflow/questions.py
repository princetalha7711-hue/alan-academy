# Data Science lesson 1 (the workflow): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

PD = "import pandas as pd\n"
CHANNELS = ["ads", "friend", "search", "store"]
CUSTOMERS = ["Ayesha", "Bilal", "Hina", "Omar", "Sara", "Zain"]

def subs(rng, n=None):
    n = n or rng.randint(8, 12)
    return {"user": [f"u{i + 1}" for i in range(n)], "channel": [rng.choice(CHANNELS[:3]) for _ in range(n)],
            "days_active": [rng.randint(1, 120) for _ in range(n)], "cancelled": [True, False] + [rng.random() < 0.45 for _ in range(n - 2)]}
def lines(rng):
    n_orders = rng.randint(3, 5); order, cust, price = [], [], []
    for k in range(n_orders):
        c = rng.choice(CUSTOMERS[:3])
        for _ in range(rng.randint(2, 3) if k == 0 else rng.randint(1, 3)): order.append(100 + k); cust.append(c); price.append(rng.randint(2, 30) * 5)
    return {"order": order, "customer": cust, "price": price}
def rate(num, den): return round(num / den, 3)

# ---------------- multiple choice ----------------
KINDS = [("How many patients missed appointments in May?", "descriptive"), ("Why did no-shows rise in May?", "diagnostic"),
         ("Which patients are likely to miss next week?", "predictive"), ("Should we phone patients the day before?", "prescriptive"),
         ("What was average order value in Q1?", "descriptive"), ("Are late deliveries higher in the north because of one courier?", "diagnostic"),
         ("How many units will we sell in December?", "predictive"), ("Which price should the new plan have?", "prescriptive")]
@mcq_t("question")
def m_kind(rng):
    q, k = rng.choice(KINDS)
    return finish(rng, "m_kind", f"What kind of question is this? *{q}*", "", k, [x for x in ["descriptive", "diagnostic", "predictive", "prescriptive"] if x != k],
                  "Descriptive: what happened. Diagnostic: why. Predictive: what will happen. Prescriptive: what to do.")
@mcq_t("question")
def m_missing(rng):
    cases = [("What share of customers cancelled, compared with last year?", "the population: which customers", ["the outcome", "the comparison", "nothing is missing"]),
             ("Of May 2026 subscribers, how are they doing compared with May 2025?", "the outcome: what is measured", ["the population", "the comparison", "nothing is missing"]),
             ("What share of May 2026 subscribers cancelled within 30 days?", "the comparison: compared with what", ["the population", "the outcome", "the time window"]),
             ("Of patients booked in March, what share missed, compared with February?", "nothing important is missing", ["the population", "the outcome", "the comparison"])]
    q, a, w = rng.choice(cases)
    return finish(rng, "m_missing", f"Which part of a finished analysis question is missing here? *{q}*", "", a, w,
                  "A finished question names the population, the outcome (with its time window) and the comparison.")
@mcq_t("question")
def m_decision(rng):
    can, useless, useful = rng.choice([("change the onboarding screens", "cancellations by phone model", "cancellations by whether people finished onboarding"),
                                       ("send reminder texts", "no-shows by doctor's specialty", "no-shows by how far ahead the visit was booked"),
                                       ("change the delivery promise shown at checkout", "late orders by product colour", "late orders by promised delivery date")])
    return finish(rng, "m_decision", f"The team can only **{can}** this quarter. Which analysis helps that decision most?", "", useful, [useless, "everything, broken down every possible way", "a model with the highest accuracy possible"],
                  "Start from what can be changed. An analysis nobody can act on is interesting but not useful.")
@mcq_t("metrics")
def m_rate(rng):
    a_n, b_n = rng.choice([(1000, 500), (2000, 800), (1200, 400)]); a_x = rng.randint(8, 13) * a_n // 100; b_x = rng.randint(15, 22) * b_n // 100
    ra, rb = a_x / a_n, b_x / b_n
    return finish(rng, "m_rate", f"Clinic A had {a_x} no-shows from {a_n:,} appointments; clinic B had {b_x} from {b_n:,}. Which statement is right?", "",
                  f"B has the higher rate: {rb:.1%} vs {ra:.1%}", [f"A has the bigger problem: {a_x} vs {b_x} no-shows", f"A has the higher rate: {ra:.1%} vs {rb:.1%}", "Clinics of different sizes cannot be compared"],
                  "Divide by the number of appointments. Counts grow with size; rates can be compared.")
@mcq_t("metrics")
def m_counts(rng):
    s1, c1 = rng.choice([(4000, 400), (5000, 450)]); f = rng.choice([2, 3]); s2 = s1 * f; c2 = int(c1 * f * rng.choice([0.6, 0.75]))
    return finish(rng, "m_counts", f"Cancellations went from {c1} to {c2} while subscribers went from {s1:,} to {s2:,}. What happened to the cancellation rate?", "",
                  f"It fell from {c1 / s1:.1%} to {c2 / s2:.1%}", [f"It rose, because cancellations rose by {c2 - c1}", f"It rose from {c1 / s1:.1%} to {c2 / s1:.1%}", "It stayed the same"],
                  "The rate is cancellations divided by subscribers. More customers means more cancellations even when things improve.")
@mcq_t("metrics")
def m_guard(rng):
    primary, guard, wrong = rng.choice([("waiting time in the emergency room", "share of patients seen by a doctor", ["average waiting time", "number of nurses on shift", "patients per day"]),
                                        ("share of orders delivered on time", "average promised delivery time", ["share of orders delivered on time", "number of couriers", "orders per day"]),
                                        ("time to close a support ticket", "share of tickets reopened", ["time to close a ticket", "tickets per agent", "agent headcount"])])
    return finish(rng, "m_guard", f"A team tries to improve **{primary}**. Which guardrail metric best catches a fake win?", "", guard, wrong,
                  "A guardrail must not get worse while the main metric improves; it catches wins that come from gaming the target.")
@mcq_t("metrics")
def m_goodhart(rng):
    case = rng.choice(["Schools rewarded for test scores start teaching only what the test asks.", "Support agents close tickets fast without solving them.",
                       "A sales team hits its call target with very short calls."])
    return finish(rng, "m_goodhart", f"Which idea describes this? *{case}*", "", "Goodhart's law", ["Simpson's paradox", "Survivorship bias", "Regression to the mean"],
                  "When a measure becomes a target, people move the measure without moving what it stood for.")
@mcq_t("grain")
def m_grain(rng):
    d = lines(rng); setup = PD + f"orders = pd.DataFrame({d!r})"; what = rng.choice(["rows", "orders", "customers"])
    right = {"rows": len(d["order"]), "orders": len(set(d["order"])), "customers": len(set(d["customer"]))}[what]
    expr = {"rows": "len(orders)", "orders": "orders['order'].nunique()", "customers": "orders['customer'].nunique()"}[what]
    others = sorted({len(d["order"]), len(set(d["order"])), len(set(d["customer"])), len(d["order"]) + 1, len(set(d["order"])) + 1} - {right})
    return finish(rng, "m_grain", f"What does `{expr}` give?", setup + f"\n{expr}", str(right), [str(x) for x in others][:3],
                  "The table has one row per order line. Rows count lines; nunique counts distinct orders or customers.")
@mcq_t("grain")
def m_aov(rng):
    d = lines(rng); setup = PD + f"orders = pd.DataFrame({d!r})"
    per = {}
    for o, p in zip(d["order"], d["price"]): per[o] = per.get(o, 0) + p
    aov = round(sum(per.values()) / len(per), 2); line = round(sum(d["price"]) / len(d["price"]), 2)
    return finish(rng, "m_aov", "What is the average order value (the average total per order)?", setup, str(aov), [str(line), str(sum(d["price"])), str(max(per.values()))],
                  "Sum the lines of each order first, then average the order totals: orders.groupby('order')['price'].sum().mean().")
@mcq_t("grain")
def m_join(rng):
    lim = {c: rng.randint(2, 9) * 100 for c in CUSTOMERS[:2]}; n_a = rng.randint(2, 4)
    o = ["Ayesha"] * n_a + ["Bilal"]; setup = PD + f"customers = pd.DataFrame({{'customer': ['Ayesha', 'Bilal'], 'limit': [{lim['Ayesha']}, {lim['Bilal']}]}})\norders = pd.DataFrame({{'order': {list(range(101, 102 + n_a))}, 'customer': {o}}})\njoined = customers.merge(orders, on='customer')"
    got = lim["Ayesha"] * n_a + lim["Bilal"]; true = lim["Ayesha"] + lim["Bilal"]
    return finish(rng, "m_join", "What does `joined['limit'].sum()` give, and is it the customers' total credit limit?", setup + "\njoined['limit'].sum()",
                  f"{got}: Ayesha's limit is counted {n_a} times", [f"{true}: the join keeps one row per customer", f"{got}: yes, that is the total limit", f"{lim['Ayesha'] * n_a}: Bilal is dropped"],
                  "After the join there is one row per order, so each customer's limit is repeated once per order.")
@mcq_t("grain")
def m_key(rng):
    return finish(rng, "m_key", "`df['patient'].is_unique` is False but `df.duplicated(['patient', 'date']).any()` is False. What is one row?", "",
                  "One patient on one date", ["One patient", "One date", "Nothing can be said"], "Patient alone repeats; patient and date together are unique, so that pair is the grain.")
@mcq_t("compare")
def m_pp(rng):
    a = rng.choice([2, 4, 5, 8, 10]); b = a + rng.choice([1, 2, 3])
    rel = round((b - a) / a * 100)
    return finish(rng, "m_pp", f"A rate went from {a}% to {b}%. Which statement is right?", "",
                  f"+{b - a} percentage points, +{rel}% relative", [f"+{b - a}% relative, +{rel} percentage points", f"+{rel} percentage points", f"+{b - a}% relative"],
                  f"The difference is {b - a} points; divided by the starting {a}%, that is {rel}% relative.")
@mcq_t("compare")
def m_season(rng):
    thing, a, b = rng.choice([("Toy sales", "October", "December"), ("Ice cream sales", "April", "July"), ("Flu admissions", "September", "January")])
    return finish(rng, "m_season", f"{thing} rose a lot from {a} to {b}. What is the fairest way to judge whether the business really changed?", "",
                  f"Compare {b} with {b} of last year", [f"Compare {a} with {b} of this year", "Compare with the average of all months", f"Compare next {a} with this {b}"],
                  "Comparing the same period of different years removes the season.")
@mcq_t("compare")
def m_simpson(rng):
    return finish(rng, "m_simpson", "Hospital A has a higher survival rate than B for mild cases and for severe cases, but a lower rate overall. What explains it?", "",
                  "A treats many more severe cases", ["The data must contain an error", "B is better overall, so choose B", "Survival rates cannot be compared"],
                  "Simpson's paradox: groups of different sizes and risks change the weights when combined. Compare within each case type.")
@mcq_t("compare")
def m_baseline(rng):
    x = rng.choice(["Sales were 2.3 million this month.", "The no-show rate is 14%.", "Average delivery took 2.6 days."])
    return finish(rng, "m_baseline", f"*{x}* What is missing before anyone can act on this?", "", "A baseline to compare it with", ["A chart of the number", "More decimal places", "Nothing: it is a clear result"],
                  "A number only becomes information compared with last year, another group or the target.")
@mcq_t("recommend")
def m_value(rng):
    n = rng.choice([20_000, 40_000, 50_000]); a = rng.choice([0.12, 0.15]); b = round(a - rng.choice([0.02, 0.03]), 2); fee = rng.choice([5, 10])
    kept = round(n * (a - b)); v = kept * fee
    return finish(rng, "m_value", f"{n:,} new subscribers a month; cancellations would fall from {a:.0%} to {b:.0%}; the plan costs ${fee} a month. Roughly how much revenue is kept each month?", "",
                  f"${v:,}", [f"${n * fee:,}", f"${round(n * b) * fee:,}", f"${kept:,}"], f"{n:,} × {a - b:.2f} = {kept:,} customers kept, × ${fee} = ${v:,}.")
@mcq_t("recommend")
def m_causal(rng):
    a, b = rng.choice([("turned on notifications", "stay longer"), ("used the meal planner", "lose more weight"), ("booked online", "miss fewer appointments")])
    return finish(rng, "m_causal", f"Users who {a} {b}. What may an honest analyst conclude?", "", "The two go together; a test would show a cause",
                  [f"Doing it makes people {b}", "Force it on everyone", "The data cannot be trusted"], "Keen users may do both. Only an experiment separates cause from coincidence.")
@mcq_t("recommend")
def m_first(rng):
    return finish(rng, "m_first", "Where should the recommendation go in a one-page report for a busy manager?", "", "At the very top", ["At the end, after the evidence", "In an appendix", "Only in the chart titles"],
                  "Answer first, then the evidence: readers who stop after two lines still get the decision.")
@mcq_t("recommend")
def m_small(rng):
    return finish(rng, "m_small", "A difference is real but tiny: 0.02 percentage points of conversion, and the change costs a lot. What should the report say?", "",
                  "It is real but too small to be worth the cost", ["It is real, so act on it right away", "Nothing: never mention small effects", "Collect data until it grows"],
                  "Put the effect into money or people and weigh it against the cost of acting.")

# ---------------- coding ----------------
@code_t("question")
def k_pop(rng):
    d = subs(rng); ch = rng.choice(CHANNELS[:3]); lo = rng.choice([20, 30, 45])
    want = [u for u, c, a in zip(d["user"], d["channel"], d["days_active"]) if c == ch and a >= lo]
    return task("k_pop", "Define the population", f"The question is about users who came from **{ch}** and stayed at least **{lo}** days. Set `pop` to those rows of `subs`, and `n` to how many there are.",
                PD + f"subs = pd.DataFrame({d!r})", "pop = \nn = ", [["pop['user'].tolist()", want, "pop has the wrong rows."], ["n", len(want), "n is wrong."]],
                f"subs[(subs['channel'] == {ch!r}) & (subs['days_active'] >= {lo})]", f"pop = subs[(subs['channel'] == {ch!r}) & (subs['days_active'] >= {lo})]\nn = len(pop)")
@code_t("question")
def k_parts(rng):
    parts = {"decision": rng.choice(["change onboarding", None]), "population": rng.choice(["Jan-Jun 2026 subscribers", None]),
             "outcome": rng.choice(["cancel within 30 days", None]), "comparison": rng.choice(["vs 2025", None])}
    missing = [k for k, v in parts.items() if v is None]
    return task("k_parts", "Is the question finished?", "`q` holds the four parts of an analysis question; a part that is not decided yet is `None`. Set `missing` to the list of missing part names (in the order of `q`) and `ready` to True only if nothing is missing.",
                f"q = {parts!r}", "missing = \nready = ", [["missing", missing, "missing is wrong."], ["ready", not missing, "ready is wrong."]],
                "[k for k, v in q.items() if v is None]", "missing = [k for k, v in q.items() if v is None]\nready = len(missing) == 0")
@code_t("metrics")
def k_rate(rng):
    d = subs(rng); lim = rng.choice([14, 30, 60])
    num = sum(c and a <= lim for c, a in zip(d["cancelled"], d["days_active"]))
    return task("k_rate", "A rate with a precise definition", f"The metric is the share of all new subscribers who cancelled **within {lim} days** (`days_active` at most {lim}). Set `rate` to it, rounded to 3 decimals.",
                PD + f"subs = pd.DataFrame({d!r})", "rate = ", [["rate", rate(num, len(d["user"])), "rate is wrong: count cancelled AND within the window, divide by everyone."]],
                f"(subs['cancelled'] & (subs['days_active'] <= {lim})).mean()", f"rate = round((subs['cancelled'] & (subs['days_active'] <= {lim})).mean(), 3)")
@code_t("metrics")
def k_by(rng):
    d = subs(rng, 12)
    want = {}
    for c in sorted(set(d["channel"])):
        xs = [x for x, y in zip(d["cancelled"], d["channel"]) if y == c]; want[c] = rate(sum(xs), len(xs))
    return task("k_by", "Rates by channel", "Set `by_channel` to a dictionary from channel to its share of cancelled subscribers, rounded to 3 decimals.",
                PD + f"subs = pd.DataFrame({d!r})", "by_channel = ", [["{k: float(v) for k, v in by_channel.items()}", want, "by_channel is wrong."]],
                "subs.groupby('channel')['cancelled'].mean().round(3).to_dict()", "by_channel = subs.groupby('channel')['cancelled'].mean().round(3).to_dict()")
@code_t("metrics")
def k_guard(rng):
    b = {"on_time": round(rng.uniform(0.85, 0.92), 2), "promised_days": round(rng.uniform(1.8, 2.5), 1)}
    a = {"on_time": round(b["on_time"] + rng.choice([0.03, 0.05]), 2), "promised_days": round(b["promised_days"] * rng.choice([1.05, 1.3, 1.5]), 1)}
    broke = a["promised_days"] > b["promised_days"] * 1.1
    return task("k_guard", "Check the guardrail", "Set `gain` to the rise in on-time share (after minus before, rounded to 2) and `broken` to True if promised delivery days rose by more than 10%.",
                f"before = {b!r}\nafter = {a!r}", "gain = \nbroken = ", [["gain", round(a["on_time"] - b["on_time"], 2), "gain is wrong."], ["broken", broke, "broken is wrong."]],
                "after['promised_days'] > before['promised_days'] * 1.1", "gain = round(after['on_time'] - before['on_time'], 2)\nbroken = after['promised_days'] > before['promised_days'] * 1.1")
@code_t("grain")
def k_aov(rng):
    d = lines(rng); per = {}
    for o, p in zip(d["order"], d["price"]): per[o] = per.get(o, 0) + p
    return task("k_aov", "Average order value", "`orders` has one row per order line. Set `per_order` to a dictionary from order to its total, and `aov` to the average order value rounded to 2.",
                PD + f"orders = pd.DataFrame({d!r})", "per_order = \naov = ", [["{int(k): int(v) for k, v in per_order.items()}", per, "per_order is wrong."], ["aov", round(sum(per.values()) / len(per), 2), "aov is wrong: average the order totals, not the lines."]],
                "orders.groupby('order')['price'].sum()", "per_order = orders.groupby('order')['price'].sum().to_dict()\naov = round(sum(per_order.values()) / len(per_order), 2)")
@code_t("grain")
def k_counts(rng):
    d = lines(rng)
    return task("k_counts", "What the table contains", "Set `n_lines`, `n_orders` and `n_customers` to the number of rows, distinct orders and distinct customers.",
                PD + f"orders = pd.DataFrame({d!r})", "n_lines = \nn_orders = \nn_customers = ", [["n_lines", len(d["order"]), "n_lines is wrong."], ["n_orders", len(set(d["order"])), "n_orders is wrong."], ["n_customers", len(set(d["customer"])), "n_customers is wrong."]],
                "len(orders), orders['order'].nunique(), orders['customer'].nunique()", "n_lines = len(orders)\nn_orders = orders['order'].nunique()\nn_customers = orders['customer'].nunique()")
@code_t("grain")
def k_join(rng):
    cs = CUSTOMERS[:3]; lim = [rng.randint(2, 9) * 100 for _ in cs]; o = [rng.choice(cs) for _ in range(rng.randint(4, 6))]
    for i, c in enumerate(cs): o[i % len(o)] = c
    tot = [rng.randint(10, 90) for _ in o]
    setup = PD + f"customers = pd.DataFrame({{'customer': {cs}, 'limit': {lim}}})\norders = pd.DataFrame({{'customer': {o}, 'total': {tot}}})"
    return task("k_join", "Join without double counting", "Set `joined` to `customers` merged with `orders` on customer. Set `rows` to its number of rows, `revenue` to the sum of `total`, and `limits` to the customers' total credit limit counted **once per customer**.",
                setup, "joined = \nrows = \nrevenue = \nlimits = ", [["rows", len(o), "rows is wrong."], ["int(revenue)", sum(tot), "revenue is wrong."], ["int(limits)", sum(lim), "limits counts some customers more than once."]],
                "Take limits from customers, not from joined.", "joined = customers.merge(orders, on='customer')\nrows = len(joined)\nrevenue = joined['total'].sum()\nlimits = customers['limit'].sum()")
@code_t("compare")
def k_change(rng):
    a = rng.choice([0.04, 0.08, 0.1, 0.12, 0.2]); b = round(a + rng.choice([-0.03, -0.02, 0.01, 0.02, 0.03]), 2)
    return task("k_change", "Absolute and relative change", "Set `points` to the change from `before` to `after` in percentage points (rounded to 1) and `relative` to the relative change as a fraction (rounded to 3).",
                f"before = {a}\nafter = {b}", "points = \nrelative = ", [["points", round((b - a) * 100, 1), "points is wrong: multiply the difference by 100."], ["relative", round((b - a) / a, 3), "relative is wrong: divide the difference by before."]],
                "(after - before) * 100 and (after - before) / before", "points = round((after - before) * 100, 1)\nrelative = round((after - before) / before, 3)")
@code_t("compare")
def k_yoy(rng):
    base = rng.randint(70, 90) * 100; jump = rng.choice([1.35, 1.45]); g = rng.choice([1.08, 1.12, 1.15])
    w = {"2025-W50": base, "2025-W51": round(base * jump), "2026-W50": round(base * g), "2026-W51": round(base * jump * g)}
    return task("k_yoy", "Year on year", "Set `wow` to week 51 of 2026 compared with week 50 of 2026, and `yoy` to week 51 of 2026 compared with week 51 of 2025, both as relative changes rounded to 3. Which one shows the real growth?",
                f"orders = {w!r}", "wow = \nyoy = ", [["wow", round(w["2026-W51"] / w["2026-W50"] - 1, 3), "wow is wrong."], ["yoy", round(w["2026-W51"] / w["2025-W51"] - 1, 3), "yoy is wrong."]],
                "orders['2026-W51'] / orders['2025-W51'] - 1", "wow = round(orders['2026-W51'] / orders['2026-W50'] - 1, 3)\nyoy = round(orders['2026-W51'] / orders['2025-W51'] - 1, 3)")
@code_t("compare")
def k_within(rng):
    pa = rng.choice([100, 200]); pb = rng.choice([700, 800]); sa = rng.choice([800, 900]); sb = rng.choice([200, 300])
    ra = [rng.choice([0.98, 0.99]), rng.choice([0.88, 0.9])]; rb = [ra[0] - 0.02, ra[1] - 0.06]
    surv = [round(pa * ra[0]), round(sa * ra[1]), round(pb * rb[0]), round(sb * rb[1])]
    d = {"hospital": ["A", "A", "B", "B"], "case": ["mild", "severe", "mild", "severe"], "patients": [pa, sa, pb, sb], "survived": surv}
    within = {c: ("A" if surv[i] / d["patients"][i] > surv[i + 2] / d["patients"][i + 2] else "B") for i, c in enumerate(["mild", "severe"])}
    ov = {"A": round((surv[0] + surv[1]) / (pa + sa), 3), "B": round((surv[2] + surv[3]) / (pb + sb), 3)}
    return task("k_within", "Within groups and overall", "Set `overall` to a dictionary from hospital to its overall survival rate (survived / patients over both case types, rounded to 3) and `better` to a dictionary from case type to the hospital with the higher rate for that case.",
                PD + f"t = pd.DataFrame({d!r})", "overall = \nbetter = ", [["{k: float(v) for k, v in overall.items()}", ov, "overall is wrong: sum survived and patients per hospital first."], ["better", within, "better is wrong."]],
                "g = t.groupby('hospital')[['survived', 'patients']].sum(); for case types compare survived / patients within each case.",
                "g = t.groupby('hospital')[['survived', 'patients']].sum()\noverall = (g['survived'] / g['patients']).round(3).to_dict()\nt['rate'] = t['survived'] / t['patients']\nbetter = {c: t[t['case'] == c].sort_values('rate')['hospital'].iloc[-1] for c in ['mild', 'severe']}")
@code_t("recommend")
def k_value(rng):
    n = rng.choice([20_000, 35_000, 50_000]); a = rng.choice([0.12, 0.15, 0.18]); b = round(a - rng.choice([0.02, 0.03, 0.04]), 2); fee = rng.choice([4.99, 9.99])
    kept = n * (a - b)
    return task("k_value", "Put the effect in money", "Set `kept` to customers kept per month, `n_users × (before − after)`, rounded to 0 and made an int, and `revenue` to `kept × price` rounded to 2.",
                f"n_users = {n}\nbefore = {a}\nafter = {b}\nprice = {fee}", "kept = \nrevenue = ", [["kept", int(round(kept)), "kept is wrong."], ["revenue", round(int(round(kept)) * fee, 2), "revenue is wrong."]],
                "int(round(n_users * (before - after)))", "kept = int(round(n_users * (before - after)))\nrevenue = round(kept * price, 2)")
@code_t("recommend")
def k_best(rng):
    segs = rng.sample(["ads", "friend", "search", "store", "email"], 4)
    d = {s: {"users": rng.randint(2, 20) * 1000, "drop": rng.sample([0.01, 0.02, 0.03, 0.04, 0.05], 1)[0]} for s in segs}
    kept = {s: v["users"] * v["drop"] for s, v in d.items()}
    while len(set(kept.values())) < len(kept):
        for s in d: d[s]["users"] += rng.randint(1, 9) * 100
        kept = {s: v["users"] * v["drop"] for s, v in d.items()}
    best = max(kept, key=kept.get)
    return task("k_best", "Where to start", "For each segment, `users` is new users a month and `drop` the expected fall in the cancellation rate. Set `kept` to a dictionary from segment to customers kept (users × drop, rounded to 0) and `best` to the segment that keeps the most.",
                f"segments = {d!r}", "kept = \nbest = ", [["{k: round(v) for k, v in kept.items()}", {k: round(v) for k, v in kept.items()}, "kept is wrong."], ["best", best, "best is wrong."]],
                "max(kept, key=kept.get)", "kept = {s: round(v['users'] * v['drop']) for s, v in segments.items()}\nbest = max(kept, key=kept.get)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
