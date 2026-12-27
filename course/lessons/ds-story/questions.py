# Data Science lesson 12 (data storytelling and dashboards): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m

PD = "import math\nimport pandas as pd\n"
def ev(setup, expr): return eval(run(setup, expr))
REG = ["North", "South", "East", "West", "Coast", "Valley"]
def table(rng, k=None, flip=False):
    """a before/now table of orders and late orders, one row per region and period."""
    k = k or rng.choice([3, 4]); r = rng.sample(REG, k); d = rng.randrange(k); rows = []
    for i, name in enumerate(r):
        o = rng.randrange(1000, 4000, 100); a = rng.randint(30, 60); b = a + (rng.randint(120, 240) if i == d else rng.randint(-8, 8))
        rows += [("before", name, o, a), ("now", name, o + rng.randrange(-300, 400, 100), b)]
    if flip: rows = [("now" if p == "before" else "before", n, o, l) for p, n, o, l in rows]
    rows.sort(key=lambda t: t[0]); return PD + f"df = pd.DataFrame({rows}, columns=['period', 'region', 'orders', 'late'])"
T = "(lambda d: d.late.sum() / d.orders.sum() * 100)"

# ---------------- multiple choice ----------------
@mcq_t("message")
def m_title(rng):
    what, good = rng.choice([("sales by shop", "Two of our nine shops bring in half of all sales"), ("waiting time by hour", "Patients wait twice as long after 5 pm"), ("returns by product", "One pair of shoes causes a third of all returns"), ("visits by channel", "Email now brings more buyers than search")])
    return finish(rng, "m_title", f"Which is an **action title** for a chart of {what}?", "", good, [what.capitalize() + ", 2026", f"Overview of {what}", f"Bar chart that shows {what} for the whole company"], "An action title states the finding, not the name of the data.")
@mcq_t("message")
def m_first(rng):
    w = rng.choice(["a weekly report on returns", "a dashboard of website visits", "a monthly report on staff hours", "a chart of waiting times"])
    return finish(rng, "m_first", f"Someone asks you for {w}. What should you find out first?", "", "Which decision it will support", ["Which chart type they like best", "How many pages it should have", "Which program they want you to use for the charts and the tables"], "If no answer would change what they do, the report is not needed.")
@mcq_t("message")
def m_order(rng):
    aud, a = rng.choice([("a director with five minutes", "The recommendation and what it is worth"), ("a team lead who must fix the problem", "Where the problem is and who should act"), ("an analyst who will check your work", "The method, the code and the limits")])
    opts = ["The recommendation and what it is worth", "Where the problem is and who should act", "The method, the code and the limits", "Every chart that you made on the way"]
    return finish(rng, "m_order", f"What should come first for **{aud}**?", "", a, [o for o in opts if o != a], "Start with what this audience needs in order to act.")
@mcq_t("message")
def m_sowhat(rng):
    m, a, b, act = rng.choice([("Returns", 8, 12, "bring back the old size chart, which would save about 9,000 euros a month"), ("Missed appointments", 6, 11, "send the text reminder again, which would free about 40 hours a month"), ("Cancellations", 3, 5, "move the price change to renewal, which would keep about 200 customers a month")])
    return finish(rng, "m_sowhat", "Which sentence goes furthest up the **so what?** ladder?", "", f"{m} rose from {a}% to {b}%: {act}", [f"{m} are at {b}%", f"{m} rose from {a}% to {b}%", f"{m} were calculated from the full table after duplicates had been removed"], "It has the change, its value and an action.")
@mcq_t("kpi")
def m_ratio(rng):
    n1, n2 = rng.choice([10, 20, 40]), rng.choice([400, 500, 800]); p1, p2 = rng.choice([50, 60, 80]), rng.choice([10, 20, 30]); x = n1 * p1 // 100 + n2 * p2 // 100
    r = x / (n1 + n2) * 100; return finish(rng, "m_ratio", f"Shop A: {p1}% of {n1} visitors buy. Shop B: {p2}% of {n2} visitors buy. What is the rate for both together?", "", f"{r:.1f}%", [f"{(p1 + p2) / 2:.1f}%", f"{p1 + p2:.1f}%", f"{p1 * p2 / 100 + .4:.1f}%"], f"Buyers ÷ visitors = {x} / {n1 + n2}. The mean of the rates gives the small shop too much weight.")
@mcq_t("kpi")
def m_guard(rng):
    k, g, w = rng.choice([("shorter calls", "share of problems solved at the first call", ["calls per hour", "length of the longest call", "average call length in the evening"]), ("more parcels per driver", "share of parcels delivered undamaged and on time", ["parcels per hour", "kilometres per driver", "parcels loaded each morning"]), ("earlier hospital discharge", "share of patients readmitted within 30 days", ["discharges per day", "average length of stay", "free beds at noon"])])
    return finish(rng, "m_guard", f"A team is rewarded for **{k}**. Which guardrail fits best?", "", g, w, "A guardrail gets worse when the target is reached in a harmful way.")
@mcq_t("kpi")
def m_kind(rng):
    m, a = rng.choice([("customers lost last quarter", "Lagging"), ("complaints in the last three days", "Leading"), ("yearly profit", "Lagging"), ("share of trial users who are active in week 1", "Leading")])
    return finish(rng, "m_kind", f"A team wants to keep its customers. What kind of measure is **{m}**?", "", a, [x for x in ["Lagging", "Leading"] if x != a] + ["Vanity", "Guardrail for page speed"], "Lagging measures show the result. Leading ones are early signs that can still be acted on.")
@mcq_t("kpi")
def m_def(rng):
    m = rng.choice(["active user", "late order", "readmission", "new customer"])
    return finish(rng, "m_def", f"Two teams report different numbers of “{m}s” for the same month. What is the best fix?", "", "Write down one definition that both teams use", ["Report the average of the two numbers", "Always use the larger number", "Let each team keep its own number, because both are correct in their own way"], "A KPI needs a written rule for what counts.")
@mcq_t("compare")
def m_pp(rng):
    a = rng.choice([4, 5, 8, 10, 20]); d = rng.choice([1, 2, 3, 4]); b = a + d
    return finish(rng, "m_pp", f"A rate goes from {a}% to {b}%. Which statement is right?", "", f"+{d} percentage points, or {d / a * 100:+.0f} percent", [f"{d:+} percent, or {d / a * 100:+.0f} percentage points", f"+{d} percentage points, or {d / b * 100 + .4:+.1f} percent", f"+{b} percentage points, or {d:+} percent"], f"Difference: {b} − {a} = {d} points. Relative: {d} / {a} = {d / a:.0%}.")
@mcq_t("compare")
def m_period(rng):
    b, m = rng.choice([("a toy shop's January sales", "January of last year"), ("a beach hotel's November bookings", "November of last year"), ("a gym's sign-ups in January", "January of last year"), ("a school shop's August sales", "August of last year")])
    return finish(rng, "m_period", f"You must judge **{b}**. Which comparison is the fairest first step?", "", m, ["The month before", "The best month ever", "The average of all months since the start"], "The business is seasonal. The same month last year has the same season.")
@mcq_t("compare")
def m_contrib(rng):
    t = rng.choice([100, 200, 400]); a = round(t * rng.choice([.5, .75, 1.25, 1.5])); 
    return finish(rng, "m_contrib", f"Total sales rose by {t}. Shop A changed by +{a} and all other shops together by {t - a:+}. What share of the rise does A explain?", "", f"{a / t:.0%}", [f"{abs(t - a) / t:.0%}", f"{a / (a + abs(t - a)) * 100 + 3:.0f}%", f"{a}%"], f"{a} / {t}. A share above 100% means that others moved the other way.")
@mcq_t("compare")
def m_mix(rng):
    x, g = rng.choice([("The average salary fell, although every job group got a rise", "more staff in the lower-paid groups"), ("The overall conversion fell, although every device converts better", "more visits from devices that convert less"), ("The hospital's average stay rose, although every ward became faster", "more patients in wards with long stays")])
    return finish(rng, "m_mix", f"{x}. What is the likely reason?", "", f"The mix changed: {g}", ["The averages must have been rounded", "This is impossible, so the data is wrong", "The groups improved too slowly to change the total"], "A total rate depends on the group rates and on the size of each group.")
@mcq_t("dashboard")
def m_place(rng):
    return finish(rng, "m_place", "In which order should a dashboard page run, from top to bottom?", "", "Key numbers, trend, breakdown", ["Breakdown, trend, key numbers", "Filters, raw rows, key numbers", "Trend, raw rows, definitions, key numbers"], "First whether things are normal, then how they moved, then where to look.")
@mcq_t("dashboard")
def m_limits(rng):
    lo, hi = rng.choice([(4.1, 6.9), (10, 16), (22, 30)]); w = hi - lo; inside = rng.random() < .5; v = round(lo + w * rng.choice([.15, .8]), 1) if inside else round(hi + w * .3, 1)
    a = "Nothing special: this is normal movement" if inside else "Look for a cause: this is more than normal movement"
    return finish(rng, "m_limits", f"A weekly rate has control limits of {lo}% and {hi}%. This week it is {v}%. What should you do?", "", a, ["Look for a cause: this is more than normal movement" if inside else "Nothing special: this is normal movement", "Move the limits so that they fit this week", "Change the definition of the rate"], "Points inside the limits are what chance produces. Points outside deserve an investigation.")
@mcq_t("dashboard")
def m_alarm(rng):
    k = rng.choice([5, 10, 14, 20]); p = 1 - .95 ** k
    return finish(rng, "m_alarm", f"A dashboard has {k} independent measures. Each has a 5% chance of a false alarm per week. How likely is **at least one** false alarm?", "", f"{p:.0%}", ["5%", f"{.05 / k * 100:.1f}%", f"{.95 ** k * 100 + (4 if abs(p - .5) < .03 else 0):.0f}%"], f"1 − 0.95^{k} = {p:.3f}.")
@mcq_t("dashboard")
def m_drop(rng):
    w = rng.choice(["today's orders are down 85%", "this week's visits fell to a third", "no sales at all were recorded yesterday"])
    return finish(rng, "m_drop", f"A dashboard suddenly shows that {w}. What do you check first?", "", "Whether the data is complete", ["Whether the target is too high", "Whether staff are working hard enough", "Whether another chart type would look less alarming"], "Unfinished periods and failed loads are the most common reason for a sudden fall.")
@mcq_t("report")
def m_words(rng):
    e, a = rng.choice([("a randomised experiment with a clear result", "led to"), ("a survey in which two answers move together", "is linked to"), ("eleven customers in a first test", "is an early sign of")])
    return finish(rng, "m_words", f"Your evidence is **{e}**. Which words fit?", "", f"“{a}”", [f"“{x}”" for x in ["led to", "is linked to", "is an early sign of", "proves for ever"] if x != a], "Match the words to the strength of the evidence.")
@mcq_t("report")
def m_missing(rng):
    s, a = rng.choice([("Late orders rose from 5.5% to 8.3%, mostly in the South.", "What it costs and what to do"), ("We should close the evening desk by 1 May.", "The evidence for it"), ("Returns are at 12%.", "A comparison")])
    return finish(rng, "m_missing", f"What does this summary need most? *“{s}”*", "", a, [x for x in ["What it costs and what to do", "The evidence for it", "A comparison", "The version number of the software"] if x != a], "A summary needs the finding with a comparison, the evidence and an action.")
@mcq_t("report")
def m_picture(rng):
    n, base = rng.choice([(8, 10_000), (3, 1000), (6, 10_000), (4, 1000)]); s = f"{n / base * 100:g}%"
    return finish(rng, "m_picture", f"How can you say **{s}** so that people can picture it?", "", f"{n} in {base:,}", [f"{n} in {base // 10:,}", f"{n} in 100", f"1 in {base:,}"], f"{s} = {n} / {base:,}.")
@mcq_t("report")
def m_adds(rng):
    t = rng.choice([5000, 8000, 10_000]); g = rng.choice([150, 200, 340])
    return finish(rng, "m_adds", f"Your text says {t:,} orders, but the regions in your table add up to {t - g:,}. What do you do?", "", "Find the reason before sending the report", ["Round both numbers so that they agree", "Remove the table and keep the text", "Send it, because the difference is only a few percent"], "Numbers that do not add up cost trust, and there may be a real error.")

# ---------------- coding ----------------
@code_t("message")
def k_title(rng):
    n = rng.sample(["Centre", "Harbour", "Airport", "Mall", "Station", "Park"], 4); v = rng.sample(range(60, 400, 7), 4); setup = f"sales = {dict(zip(n, v))}"
    e = "(lambda k: f'{k} brings in {sales[k] / sum(sales.values()) * 100:.0f}% of all sales')(max(sales, key=sales.get))"
    return task("k_title", "Write the action title", "Set `title` to a sentence of the form `\"Mall brings in 41% of all sales\"`, for the shop with the largest sales. Use no decimals.", setup, "title = ", [["title", ev(setup, e), "title is wrong."]], "top = max(sales, key=sales.get)",
                "top = max(sales, key=sales.get)\ntitle = f\"{top} brings in {sales[top] / sum(sales.values()) * 100:.0f}% of all sales\"")
@code_t("message")
def k_value(rng):
    o, r0, r1 = rng.choice([2000, 2800, 5000]), rng.choice([4, 5, 6]), rng.choice([12, 15, 16]); c, e = rng.choice([9, 12, 15]), rng.choice([.3, .4, .5]); extra = o * (r1 - r0) // 100
    setup = f"orders = {o}\nrate_before, rate_now = {r0}, {r1}      # late orders in percent\nrefund = {c}                     # euros per late order\nextra_cost = {e}                 # euros per order for the old courier"
    return task("k_value", "What is the action worth?", "Set `extra_late` to the number of extra late orders caused by the higher rate, `saved` to the refunds they cost, and `net` to `saved` minus the cost of using the old courier for all orders.", setup, "extra_late = \nsaved = \nnet = ",
                [["round(extra_late)", extra, "extra_late is wrong."], ["round(saved)", extra * c, "saved is wrong."], ["round(net, 2)", round(extra * c - o * e, 2), "net is wrong."]], "orders * (rate_now - rate_before) / 100", "extra_late = orders * (rate_now - rate_before) / 100\nsaved = extra_late * refund\nnet = saved - orders * extra_cost")
@code_t("message")
def k_colors(rng):
    n = rng.sample(REG, 5); v = [rng.randint(3, 12) for _ in n]; v[rng.randrange(5)] = rng.randint(15, 25); setup = f"rates = {dict(zip(n, v))}"
    return task("k_colors", "One colour for the point", "Sort the regions from the highest rate to the lowest (ties by name) and set `order` to the list of names. Set `colors` to a list in the same order: `'#2F5BD3'` for the first one and `'#B9BDC7'` for all the others.", setup, "order = \ncolors = ",
                [["order", ev(setup, "sorted(rates, key=lambda k: (-rates[k], k))"), "order is wrong."], ["colors", ["#2F5BD3"] + ["#B9BDC7"] * 4, "colors is wrong."]], "sorted(rates, key=lambda k: (-rates[k], k))", "order = sorted(rates, key=lambda k: (-rates[k], k))\ncolors = ['#2F5BD3'] + ['#B9BDC7'] * (len(order) - 1)")
@code_t("kpi")
def k_def(rng):
    n = 12; st = [rng.choice(["delivered"] * 3 + ["cancelled"]) for _ in range(n)]; st[0], st[1] = "delivered", "cancelled"; dl = [rng.choice([0, 0, 0, 1, 2, 4]) for _ in range(n)]; lim = rng.choice([0, 1])
    setup = PD + f"orders = pd.DataFrame({{'status': {st}, 'days_late': {dl}}})"
    return task("k_def", "Follow the definition", f"The late rate counts only **delivered** orders, and an order is late when `days_late` is more than {lim}. Set `rate` to the late rate in percent, rounded to 1.", setup, "rate = ", [["float(rate)", ev(setup, f"float(round((orders[orders.status == 'delivered'].days_late > {lim}).mean() * 100, 1))"), "rate is wrong."]],
                "orders[orders['status'] == 'delivered']", f"done = orders[orders['status'] == 'delivered']\nrate = round((done['days_late'] > {lim}).mean() * 100, 1)")
@code_t("kpi")
def k_ratio(rng):
    k = rng.randint(3, 5); v = [rng.choice([15, 20, 30])] + [rng.randrange(300, 1500, 10) for _ in range(k - 1)]; s = [round(v[0] * .5)] + [round(x * rng.uniform(.05, .2)) for x in v[1:]]
    setup = PD + f"shops = pd.DataFrame({{'visits': {v}, 'sales': {s}}})"
    return task("k_ratio", "The fair overall rate", "Set `wrong` to the mean of the shops' own rates and `right` to all sales ÷ all visits, both in percent, rounded to 1.", setup, "wrong = \nright = ", [["float(wrong)", ev(setup, "float(round((shops.sales / shops.visits).mean() * 100, 1))"), "wrong is wrong: use the mean of the rates."], ["float(right)", ev(setup, "float(round(shops.sales.sum() / shops.visits.sum() * 100, 1))"), "right is wrong."]],
                "shops['sales'].sum() / shops['visits'].sum()", "wrong = round((shops['sales'] / shops['visits']).mean() * 100, 1)\nright = round(shops['sales'].sum() / shops['visits'].sum() * 100, 1)")
@code_t("kpi")
def k_active(rng):
    new = [rng.randrange(300, 600, 10) - 60 * i for i in range(5)]; left = [40 + 70 * i + rng.randrange(0, 40, 5) for i in range(5)]; setup = PD + f"m = pd.DataFrame({{'new': {new}, 'left': {left}}}, index=['Jan', 'Feb', 'Mar', 'Apr', 'May'])"
    return task("k_active", "Beyond the vanity number", "Set `active` to the list of active customers at the end of each month, starting from zero (new minus left, added up over time). Set `peak` to the name of the month with the most active customers.", setup, "active = \npeak = ",
                [["[int(v) for v in active]", ev(setup, "[int(v) for v in (m.new - m.left).cumsum()]"), "active is wrong."], ["peak", ev(setup, "(m.new - m.left).cumsum().idxmax()"), "peak is wrong."]], "(m['new'] - m['left']).cumsum()", "s = (m['new'] - m['left']).cumsum()\nactive = s.tolist()\npeak = s.idxmax()")
@code_t("compare")
def k_change(rng):
    setup = table(rng, flip=rng.random() < .4); b, n = f"{T}(df[df.period == 'before'])", f"{T}(df[df.period == 'now'])"
    return task("k_change", "Points and percent", "Work out the late rate of each period (all late ÷ all orders). Set `points` to the change from before to now in percentage points, rounded to 2, and `percent` to the relative change in percent, rounded to 1. Use unrounded rates.", setup, "points = \npercent = ",
                [["float(points)", ev(setup, f"float(round({n} - {b}, 2))"), "points is wrong."], ["float(percent)", ev(setup, f"float(round(({n} / {b} - 1) * 100, 1))"), "percent is wrong."]], "df.groupby('period')[['orders', 'late']].sum()",
                "t = df.groupby('period')[['orders', 'late']].sum()\nr = t['late'] / t['orders'] * 100\npoints = round(r['now'] - r['before'], 2)\npercent = round((r['now'] / r['before'] - 1) * 100, 1)")
@code_t("compare")
def k_drivers(rng):
    setup = table(rng); e = "(lambda n, b: ((n.late / n.orders.sum() - b.late / b.orders.sum()) * 100))(df[df.period == 'now'].set_index('region'), df[df.period == 'before'].set_index('region'))"
    return task("k_drivers", "Who drove the change?", "For each region, the contribution is late ÷ **all orders of that period**, in percent. Set `parts` to a dictionary from region to the change of its contribution (now − before), rounded to 2, and `top` to the region with the largest rise.", setup, "parts = \ntop = ",
                [["{k: float(v) + 0.0 for k, v in parts.items()}", ev(setup, f"{{k: float(round(v, 2)) + 0.0 for k, v in {e}.items()}}"), "parts is wrong: divide by all orders of the period."], ["top", ev(setup, f"{e}.idxmax()"), "top is wrong."]], "p = df.set_index('region'); divide by the sum of orders of that period",
                "n = df[df['period'] == 'now'].set_index('region')\nb = df[df['period'] == 'before'].set_index('region')\nd = (n['late'] / n['orders'].sum() - b['late'] / b['orders'].sum()) * 100\nparts = {k: round(float(v), 2) for k, v in d.items()}\ntop = d.idxmax()")
@code_t("compare")
def k_mix(rng):
    s0 = rng.choice([.3, .4, .5]); s1 = round(s0 + rng.choice([.2, .3, .4]), 1); r0 = [rng.choice([1.5, 2.0, 2.5]), rng.choice([5.0, 6.0, 7.0])]; r1 = [round(r0[0] + rng.choice([.1, .2, .3]), 1), round(r0[1] + rng.choice([.1, .2, .4]), 1)]
    setup = PD + f"d = pd.DataFrame({{'share_before': [{s0}, {round(1 - s0, 1)}], 'share_now': [{s1}, {round(1 - s1, 1)}], 'rate_before': {r0}, 'rate_now': {r1}}}, index=['mobile', 'desktop'])"
    return task("k_mix", "Rate effect and mix effect", "Set `rate_effect` to the sum of share_now × (rate_now − rate_before) and `mix_effect` to the sum of (share_now − share_before) × rate_before. Set `total` to the change of the overall rate. Round all three to 3.", setup, "rate_effect = \nmix_effect = \ntotal = ",
                [["float(rate_effect)", ev(setup, "float(round((d.share_now * (d.rate_now - d.rate_before)).sum(), 3))"), "rate_effect is wrong."], ["float(mix_effect)", ev(setup, "float(round(((d.share_now - d.share_before) * d.rate_before).sum(), 3))"), "mix_effect is wrong."], ["float(total)", ev(setup, "float(round((d.share_now * d.rate_now).sum() - (d.share_before * d.rate_before).sum(), 3))"), "total is wrong."]],
                "overall rate = (share * rate).sum()", "rate_effect = round((d['share_now'] * (d['rate_now'] - d['rate_before'])).sum(), 3)\nmix_effect = round(((d['share_now'] - d['share_before']) * d['rate_before']).sum(), 3)\ntotal = round((d['share_now'] * d['rate_now']).sum() - (d['share_before'] * d['rate_before']).sum(), 3)")
@code_t("dashboard")
def k_status(rng):
    t1, t2 = rng.randint(5, 40), rng.randint(50, 300); q = [(t1 + rng.randint(-4, 9), t1, 3, True) for _ in range(3)] + [(t2 + rng.randint(-30, 20), t2, 15, False) for _ in range(3)] + [(t1, t1, 3, True), (t2 - 15, t2, 15, False)]
    def st(v, t, tol, low): g = t - v if low else v - t; return "on target" if g >= 0 else "watch" if -g <= tol else "act"
    return task("k_status", "The status of a KPI", "Write `status(value, target, tolerance, lower_is_better)`. Return `\"on target\"` if the value reaches the target or is better, `\"watch\"` if it misses by at most the tolerance, and `\"act\"` otherwise.", "", "def status(value, target, tolerance, lower_is_better):\n    pass",
                [[f"[status(*x) for x in {q}]", [st(*x) for x in q], "status is wrong."]], "gap = target - value if lower_is_better else value - target", "def status(value, target, tolerance, lower_is_better):\n    gap = target - value if lower_is_better else value - target\n    if gap >= 0:\n        return 'on target'\n    return 'watch' if -gap <= tolerance else 'act'")
@code_t("dashboard")
def k_limits(rng):
    p, n = rng.choice([.04, .055, .08, .12]), rng.choice([800, 1500, 2500]); se = _m.sqrt(p * (1 - p) / n); w = [round(p + se * z, 4) for z in (rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(3.6, 5), rng.uniform(-2, 2), -rng.uniform(3.6, 5), rng.uniform(-2, 2))]; rng.shuffle(w)
    setup = f"import math\np, n = {p}, {n}\nweeks = {w}"
    return task("k_limits", "Noise or news?", "Set `low` and `high` to the control limits p ± 3√(p(1 − p)/n), rounded to 4. Set `news` to the list of week numbers (starting at 1) whose rate is outside the limits.", setup, "low = \nhigh = \nnews = ",
                [["[float(low), float(high)]", [round(p - 3 * se, 4), round(p + 3 * se, 4)], "low or high is wrong."], ["list(news)", [i for i, x in enumerate(w, 1) if not p - 3 * se <= x <= p + 3 * se], "news is wrong."]], "se = math.sqrt(p * (1 - p) / n)", "se = math.sqrt(p * (1 - p) / n)\nlow, high = round(p - 3 * se, 4), round(p + 3 * se, 4)\nnews = [i for i, r in enumerate(weeks, 1) if r < low or r > high]")
@code_t("dashboard")
def k_fresh(rng):
    k = rng.randint(9, 12); days = list(range(1, k + 1)); gone = sorted(rng.sample(range(2, k), 2)); keep = [d for d in days if d not in gone]; mth = rng.choice(["03", "05", "10"]); o = [rng.randint(280, 360) for _ in keep]; j = rng.randrange(1, len(keep)); o[j] = rng.randint(5, 60)
    setup = PD + f"d = pd.DataFrame({{'day': pd.to_datetime({[f'2026-{mth}-{x:02}' for x in keep]}), 'orders': {o}}})"
    return task("k_fresh", "Check the data before you show it", "Set `missing` to the list of missing days between the first and the last day, as strings such as `'2026-05-03'`. Set `low` to the list of days (same format) with fewer than half of the median number of orders.", setup, "missing = \nlow = ",
                [["list(missing)", [f"2026-{mth}-{x:02}" for x in gone], "missing is wrong."], ["list(low)", [f"2026-{mth}-{keep[j]:02}"], "low is wrong."]], "pd.date_range(d['day'].min(), d['day'].max()).difference(d['day'])", "full = pd.date_range(d['day'].min(), d['day'].max())\nmissing = [str(x.date()) for x in full.difference(d['day'])]\nlow = [str(x.date()) for x in d.loc[d['orders'] < 0.5 * d['orders'].median(), 'day']]")
@code_t("report")
def k_head(rng):
    n = rng.choice(["Late orders", "Returns", "Missed calls"]); q = [(round(rng.uniform(4, 6), 2), round(rng.uniform(7, 9), 2)), (round(rng.uniform(7, 9), 2), round(rng.uniform(4, 6), 2)), (5.01, 5.04)]; rng.shuffle(q)
    def h(b, a): return f"{n} stayed at {a:.1f}%" if round(b, 1) == round(a, 1) else f"{n} {'rose' if a > b else 'fell'} from {b:.1f}% to {a:.1f}%"
    return task("k_head", "A sentence that follows the data", f"Write `headline(before, now)`. Return `\"{n} rose from 5.5% to 8.3%\"` or `\"{n} fell from ... to ...\"`, with one decimal. If both values are equal after rounding to 1, return `\"{n} stayed at 5.0%\"`.", "", "def headline(before, now):\n    pass",
                [[f"[headline(b, a) for b, a in {q}]", [h(*x) for x in q], "headline is wrong."]], "verb = 'rose' if now > before else 'fell'", f"def headline(before, now):\n    if round(before, 1) == round(now, 1):\n        return f'{n} stayed at {{now:.1f}}%'\n    verb = 'rose' if now > before else 'fell'\n    return f'{n} {{verb}} from {{before:.1f}}% to {{now:.1f}}%'")
@code_t("report")
def k_adds(rng):
    n = rng.sample(REG, 4); v = [rng.randrange(1000, 4000, 100) for _ in n]; ok = rng.random() < .5; tot = sum(v) + (0 if ok else rng.choice([-300, 200, 500])); setup = f"regions = {dict(zip(n, v))}\ntotal_in_text = {tot}"
    s = [round(x / sum(v) * 100, 1) for x in v]
    return task("k_adds", "Do the parts add up?", "Set `gap` to the total in the text minus the sum of the regions, and `ready` to True only if there is no gap. Set `shares` to a dictionary from region to its share of the regions' sum in percent, rounded to 1.", setup, "gap = \nready = \nshares = ",
                [["int(gap)", tot - sum(v), "gap is wrong."], ["ready is True or ready == True", tot == sum(v), "ready is wrong."], ["{k: float(x) for k, x in shares.items()}", dict(zip(n, s)), "shares is wrong."]], "sum(regions.values())", "s = sum(regions.values())\ngap = total_in_text - s\nready = gap == 0\nshares = {k: round(v / s * 100, 1) for k, v in regions.items()}")
@code_t("report")
def k_per(rng):
    n, base = rng.randint(2, 9), rng.choice([100, 1000, 10_000]); m = rng.randrange(2100, 9800, 130)
    return task("k_per", "Numbers people can picture", f"`rate` is a proportion. Set `picture` to a text of the form `\"about 8 in 10,000\"` with the base {base:,}, a rounded count and a comma for thousands. Set `yearly` to the monthly cost × 12, rounded to the nearest thousand.", f"rate = {round((n + .2) / base, 7)}\nmonthly = {m}", "picture = \nyearly = ",
                [["picture", f"about {n} in {base:,}", "picture is wrong."], ["int(yearly)", int(round(m * 12, -3)), "yearly is wrong."]], "f'{base:,}' adds commas, and round(x, -3) rounds to thousands", f"picture = f'about {{round(rate * {base})}} in {{{base}:,}}'\nyearly = round(monthly * 12, -3)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
