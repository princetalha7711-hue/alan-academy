# Data Science lesson 15 (customer analytics): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

PD = "import numpy as np\nimport pandas as pd\n"
SK = PD + "from sklearn.cluster import KMeans\nfrom sklearn.preprocessing import StandardScaler\n"
def ev(setup, expr): return eval(run(setup, expr))
NAMES = ["Ana", "Ben", "Cleo", "Dov", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun"]
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"]
FIRM = ["meal-box company", "online pharmacy", "gym", "coffee shop", "pet-food shop", "language school"]
def orders(rng, months=4, people=None, col="date"):
    """an order table: each person joins in a random month and may order again later."""
    rows = []
    for p in rng.sample(NAMES, people or rng.randint(6, 8)):
        j = rng.randint(1, months - 1)
        for m in range(j, months + 1):
            for _ in range(1 if m == j else rng.choice([0, 0, 1, 1, 2])): rows.append((p, f"2026-{m:02}-{rng.randint(1, 28):02}", rng.randint(20, 90)))
    rng.shuffle(rows)
    return PD + f"o = pd.DataFrame({rows}, columns=['customer', 'date', 'euros'])\no['date'] = pd.to_datetime(o['date'])"
def cohort_table(rng, k=4):
    """a triangle of counts: rows are cohorts, columns are ages; the future is None."""
    rows = []
    for i in range(k):
        n = rng.randrange(100, 400, 10); r = [n]
        for a in range(1, k): r.append(round(r[-1] * rng.uniform(.45, .85)) if a < k - i else None)
        rows.append(r)
    s = rng.randint(0, 4); return PD + f"c = pd.DataFrame({rows}, index={MON[s:s + k]}, columns=range({k})).astype(float)"

# ---------------- multiple choice ----------------
@mcq_t("rfm")
def m_rfm_read(rng):
    (r, f), a = rng.choice([((rng.randint(150, 300), rng.randint(20, 40)), "A regular buyer who has gone silent"), ((rng.randint(1, 6), 1), "Somebody who has just started"), ((rng.randint(200, 350), 1), "Somebody who tried once, long ago"), ((rng.randint(1, 6), rng.randint(20, 40)), "An active regular buyer")])
    pool = ["A regular buyer who has gone silent", "Somebody who has just started", "Somebody who tried once, long ago", "An active regular buyer"]
    return finish(rng, "m_rfm_read", f"In the RFM table of a {rng.choice(FIRM)}, one customer has recency {r} days and frequency {f}. Who is this?", "", a, [x for x in pool if x != a], "Recency says how long the silence is. Frequency says how much was bought before it.")
@mcq_t("rfm")
def m_snapshot(rng):
    d1, d2, late = rng.randint(1, 9), rng.randint(20, 28), rng.randint(2, 8); m = rng.randint(1, 8)
    return finish(rng, "m_snapshot", f"The snapshot date is {d2} {MON[m]}. A customer ordered on {d1} {MON[m]} and on {late} {MON[m + 1]}. What is the recency?", "", f"{d2 - d1} days", [f"{d2 - late} days" if d2 - late != d2 - d1 else f"{d2} days", f"{d1} days" if d1 != d2 - d1 else f"{d1 + 40} days", f"{d2 + d1} days"], "Only orders up to the snapshot date count, and recency is counted back from that day.")
@mcq_t("rfm")
def m_score(rng):
    v = rng.sample(range(2, 200), 6); n = rng.sample(NAMES, 6); i = rng.randrange(6); g = 3 - sorted(v).index(v[i]) // 2
    return finish(rng, "m_score", f"Six customers get a recency score from 1 to 3 in equal groups (3 is best). Days since the last order: {', '.join(f'{a} {b}' for a, b in zip(n, v))}. What is {n[i]}'s score?", "", str(g), [str(x) for x in (1, 2, 3) if x != g] + ["6"], f"Sorted from few to many days: {sorted(v)}. The first two get 3, the next two get 2, the last two get 1.")
@mcq_t("rfm")
def m_valid(rng):
    w = rng.choice([f"orders in the next {rng.choice([30, 45, 60, 90])} days", f"who buys again within {rng.randint(2, 6)} months"])
    return finish(rng, "m_valid", f"A {rng.choice(FIRM)} wants to know whether its RFM score tells something about **{w}**. What is a fair test?", "", "Score customers on old data, then see what they did later",
                  ["Score customers on all data, then see how often they bought in that same data", "Check that each score has the same number of customers", "Ask the sales team whether the scores look right"], "The score may use only the past, and the outcome must come after it.")
@mcq_t("cohorts")
def m_cell(rng):
    s, a, b = rng.randint(0, 3), rng.randint(1, 2), rng.randint(3, 5)
    return finish(rng, "m_cell", f"A customer orders in {MON[s]}, {MON[s + a]} and {MON[s + b]}. Where does the {MON[s + b]} order belong in the retention table?", "", f"Cohort {MON[s]}, age {b}", [f"Cohort {MON[s + b]}, age 0", f"Cohort {MON[s]}, age 2" if b != 2 else f"Cohort {MON[s]}, age 1", f"Cohort {MON[s + a]}, age {b - a}"], "The first order fixes the cohort. The age is the number of months since then.")
@mcq_t("cohorts")
def m_zero(rng):
    s, a = rng.randint(2, 5), rng.randint(2, 3); now = s + a - 1; past = rng.random() < .5
    if past: now = s + a + 1
    r = "0, because that month is over and nobody ordered" if past else "Nothing, because that month has not come yet"
    return finish(rng, "m_zero", f"Nobody of the {MON[s]} cohort has an order at age {a}. All data up to the end of {MON[now]} is loaded. What belongs in the cell?", "", r, ["Nothing, because that month has not come yet" if past else "0, because that month is over and nobody ordered", "The value of the age before it, because customers rarely change", "The average of the column"], f"{MON[s]} plus {a} months is {MON[s + a]}. " + ("That month is in the data, so zero is a fact." if past else "That month is not in the data, so nobody knows."))
@mcq_t("cohorts")
def m_direction(rng):
    q, a = rng.choice([("how one group of customers develops as it gets older", "Along a row"), ("whether newer customers stay better than older ones did", "Down a column"), ("whether one bad calendar month hit all customers", "Along a diagonal")])
    return finish(rng, "m_direction", f"The retention table of a {rng.choice(FIRM)} has {rng.randint(5, 18)} cohorts as rows and ages in months as columns. How do you read it to see **{q}**?", "", a, [x for x in ["Along a row", "Down a column", "Along a diagonal", "Only the last known cell of each row"] if x != a], "A row is one cohort, a column is one age, and a diagonal is one calendar month.")
@mcq_t("cohorts")
def m_pool(rng):
    n = [rng.randrange(100, 200, 10), rng.randrange(300, 600, 20), rng.randrange(200, 400, 10)]; k = [round(n[0] * .6), round(n[1] * rng.choice([.3, .35]))]
    r = sum(k) / (n[0] + n[1]); m = MON[rng.randint(0, 5):][:3]
    return finish(rng, "m_pool", f"{m[0]}: {n[0]} joined, {k[0]} ordered at age 1. {m[1]}: {n[1]} joined, {k[1]} ordered at age 1. {m[2]}: {n[2]} joined and has not reached age 1. What is retention at age 1?", "", f"{r:.1%}", [f"{sum(k) / sum(n):.1%}", f"{(k[0] / n[0] + k[1] / n[1]) / 2:.1%}", f"{k[0] / n[0] + .05:.1%}"], f"({k[0]} + {k[1]}) / ({n[0]} + {n[1]}). The youngest cohort may not count yet.")
@mcq_t("churn")
def m_rate(rng):
    s = rng.randrange(1000, 4000, 200); p = rng.choice([4, 5, 8, 10]); lost = s * p // 100; new = rng.randrange(200, 800, 100); ln = new * 3 // 10
    return finish(rng, "m_rate", f"A {rng.choice(FIRM)} starts the month with {s:,} customers. {lost} of them leave. {new} people join, and {ln} of these leave in the same month. What is the churn rate of the customers who were there at the start?", "", f"{p:.1f}%", [f"{(lost + ln) / (s + new) * 100 + (.3 if abs((lost + ln) / (s + new) * 100 - p) < .1 else 0):.1f}%", f"{(lost + ln) / s * 100:.1f}%", f"{(new - ln) / s * 100 + 25:.1f}%"], f"{lost} / {s:,}. People who joined during the month are reported apart.")
@mcq_t("churn")
def m_year(rng):
    c, m = rng.choice([.02, .03, .04, .05, .06, .07, .08]), rng.choice([6, 9, 12, 18]); k = (1 - c) ** m
    return finish(rng, "m_year", f"Monthly churn is {c:.0%} and stays the same. What share of today's customers is left after {m} months?", "", f"{k:.0%}", [f"{1 - c * m:.0%}" if c * m < .9 and round(k - 1 + c * m, 2) > .005 else f"{k - .13:.0%}", f"{1 - k:.0%}" if abs(1 - 2 * k) > .01 else "20%", f"{1 - c:.0%}"], f"The shares that stay multiply: {1 - c:.2f}^{m} = {k:.3f}.")
@mcq_t("churn")
def m_surv(rng):
    n = rng.choice([20, 30, 40, 50, 60]); l1 = rng.randint(2, n // 5); act = rng.randint(2, n // 5); w2 = n - l1 - act; l2 = max(1, w2 // rng.choice([4, 7])); s = (1 - l1 / n) * (1 - l2 / w2); naive = 1 - (l1 + l2) / n; fmt = lambda v: f"{v:.3f}"
    return finish(rng, "m_surv", f"{n} customers. In month 1, {l1} leave, and {act} joined so recently that they have been seen for one month only. In month 2, {l2} of the {w2} others leave. What is the survival curve after month 2?", "", fmt(s), [fmt(naive), fmt(1 - l2 / w2), fmt((w2 - l2) / n)], f"(1 − {l1}/{n}) × (1 − {l2}/{w2}). The recent customers count in month 1 only.")
@mcq_t("churn")
def m_hazard(rng):
    a, b = rng.choice([20, 24, 30]), rng.choice([4, 5, 6])
    q, r, w = rng.choice([(f"The monthly hazard falls from {a}% in month 1 to {b}% in month 9. When does help reach the most people at risk?", "In the first weeks", ["In month 9", "After one year", "At the same rate in every month, since the risk is constant"]),
                          (f"The hazard falls from {a}% to {b}%. Which explanation needs **no** change in any single customer?", "Risky customers leave first", ["Customers learn to like the product", "The service becomes better with every month", "The price falls for loyal customers"]),
                          (f"The hazard is {b}% in most months but {a}% in month 4. What do you look for?", "Something that happens to customers in month 4", ["An error, because a hazard can only fall", "A reason why customers join in the month of April every year", "Nothing, since one month never matters"])])
    return finish(rng, "m_hazard", q, "", r, w, "The hazard is the share who leave in a month, of those who reached it. It shows when customers leave, but not by itself why.")
@mcq_t("clv")
def m_simple(rng):
    p = rng.randrange(40, 100, 10); m = rng.choice([8, 10, 12, 15, 18]); c = rng.choice([5, 10, 20])
    return finish(rng, "m_simple", f"A customer pays {p} euros a month. Serving the customer costs {p - m} euros a month. Monthly churn is {c}%. What is the simple CLV?", "", f"{m * 100 / c:,.0f} euros", [f"{p * 100 / c:,.0f} euros", f"{(p - m) * 100 / c + (1 if p == 2 * m else 0):,.0f} euros", f"{m * 12 + (7 if m * 12 == m * 100 / c else 0) + 1:,} euros"], f"Margin {m} ÷ churn {c / 100:g}.")
@mcq_t("clv")
def m_disc(rng):
    m, t, d = rng.choice([50, 80, 100, 200]), rng.choice([6, 10, 12, 24]), rng.choice([.01, .02]); v = m / (1 + d) ** t
    return finish(rng, "m_disc", f"A customer will bring {m} euros in {t} months. The discount rate is {d:.0%} a month. What is that worth today?", "", f"{v:.2f} euros", [f"{m * (1 + d) ** t:.2f} euros", f"{m * (1 - d * t):.2f} euros", f"{m / (1 + d):.2f} euros"], f"{m} / {1 + d:g}^{t}: divide once for every month of waiting.")
@mcq_t("clv")
def m_marginal(rng):
    clv = rng.randrange(66, 96, 3); n1 = rng.randrange(220, 300, 10); extra = rng.choice([80, 90, 100, 160, 170, 180]); nx = 10000 / extra; ok = nx < clv
    r = f"Yes: each extra customer costs {nx:.0f} euros" if ok else f"No: each extra customer costs {nx:.0f} euros"
    return finish(rng, "m_marginal", f"CLV is {clv} euros. The first 10,000 euros of a budget win {n1} customers. Another 10,000 euros would win {extra} more. Is the second amount worth it?", "", r,
                  [("No" if ok else "Yes") + f": the average customer costs {20000 / (n1 + extra):.0f} euros", ("No" if ok else "Yes") + f": the first {n1} customers cost only {10000 / n1:.0f} euros each, and later ones always cost the same", "It depends only on who joined before"], f"10,000 ÷ {extra} = {nx:.0f} euros for each extra customer. Compare that with {clv}.")
@mcq_t("clv")
def m_payback(rng):
    m, r, cac = rng.choice([10, 12, 15]), rng.choice([.7, .8, .9]), rng.choice([20, 25, 30, 34, 38]); tot, n, x = 0, 0, 1.0
    while tot < cac and n < 60: tot += m * x; x *= r; n += 1
    a = str(n) if tot >= cac else "It is never paid back"
    return finish(rng, "m_payback", f"A customer brings {m} euros of margin a month, first payment at the start. {r:.0%} stay from one month to the next. The CAC is {cac} euros. After how many payments is it paid back, without discounting?", "", a, [str(v) for v in (n + 1, max(1, n - 1), n + 3)] if tot >= cac else ["3", "5", str(round(cac / m) + 4)], f"Add up {m}, {m * r:.1f}, {m * r * r:.1f} and so on until the total reaches {cac}." + ("" if tot >= cac else f" The sum never gets above {m / (1 - r):.1f}."))
@mcq_t("segments")
def m_assign(rng):
    a, b = rng.randint(2, 6), rng.randint(12, 20); x = rng.choice([v for v in range(a + 1, b) if abs(v - a) != abs(v - b)]); near, far = (a, b) if abs(x - a) < abs(x - b) else (b, a)
    return finish(rng, "m_assign", f"In k-means the two centres are {a} and {b}. A customer has the value {x}. What happens in the next assign step?", "", f"The customer joins centre {near}", [f"The customer joins centre {far}", f"The customer joins both groups with half a weight each", f"A new centre is made at {x}"], f"Distances: {abs(x - a)} to {a} and {abs(x - b)} to {b}. The nearest centre wins.")
@mcq_t("segments")
def m_scale(rng):
    big, small = rng.choice([(f"yearly spending in euros (0 to {rng.randint(2, 9)},000)", f"orders a month (0 to {rng.randint(4, 12)})"), (f"days since joining (0 to {rng.randint(8, 30)}00)", f"complaints (0 to {rng.randint(3, 8)})"), (f"baskets in euros (10 to {rng.randint(2, 9)}00)", "share of orders with a discount (0 to 1)")])
    return finish(rng, "m_scale", f"You run k-means on **{big}** and **{small}** without scaling. What happens?", "", f"Almost only one column counts: {big.split(' (')[0]}", [f"Almost only one column counts: {small.split(' (')[0]}", "Both columns count equally, because k-means scales its input by itself", "k-means stops with an error"], "Distances are dominated by the column with the largest spread. Standardise first.")
@mcq_t("segments")
def m_k(rng):
    k = rng.choice([3, 4]); d = {j: round(900 / j) if j < k else round(900 / j * .55) for j in range(2, 7)}; s = {j: round(rng.uniform(.28, .4), 2) for j in range(2, 7)}; s[k] = round(rng.uniform(.52, .64), 2)
    return finish(rng, "m_k", f"Silhouette by number of groups: {', '.join(f'{j}: {v}' for j, v in s.items())}. Inertia: {', '.join(f'{j}: {v}' for j, v in d.items())}. Which k do these numbers support?", "", str(k), [str(j) for j in (6, 2, 5)], f"The silhouette is highest at {k}. Inertia falls for every larger k, so its lowest value proves nothing.")
@mcq_t("segments")
def m_uplift(rng):
    g = ["low", "middle", "high"]; base = [rng.randint(78, 84), rng.randint(45, 60), rng.randint(8, 15)]; w = rng.randrange(3); up = [rng.randint(0, 2) for _ in g]; up[w] = rng.randint(6, 11); o = [0, 1, 2]; rng.shuffle(o)
    txt = "; ".join(f"{g[i]} risk {base[i]}% → {base[i] + up[i]}%" for i in o)
    return finish(rng, "m_uplift", f"In a random test, the share of customers who stayed without → with a voucher was: {txt}. Which group gains most from vouchers?", "", f"The {g[w]}-risk group", [f"The {x}-risk group" for x in g if x != g[w]] + ["All groups equally, since every group got the same voucher"], f"Uplift is with minus without: {up[w]} points for {g[w]} risk. The other groups gain at most {max(up[i] for i in range(3) if i != w)}.")

# ---------------- coding ----------------
@code_t("rfm")
def k_rfm(rng):
    setup = orders(rng) + f"\ntoday = pd.Timestamp('2026-05-{rng.randint(1, 28):02}')"
    e = "(lambda g: pd.DataFrame({'r': (today - g['date'].max()).dt.days, 'f': g.size(), 'm': g['euros'].sum()}))(o.groupby('customer'))"
    return task("k_rfm", "One row for each customer", "From the order table `o`, make `rfm`: a DataFrame with one row for each customer (customer in the index) and the columns `recency` (days from the last order to `today`), `frequency` (number of orders) and `monetary` (sum of `euros`).", setup, "rfm = ",
                [[f"{{k: int(v) for k, v in rfm['{c}'].items()}}", ev(setup, f"{{k: int(v) for k, v in {e}['{x}'].items()}}"), f"{c} is wrong."] for c, x in [("recency", "r"), ("frequency", "f"), ("monetary", "m")]], "g = o.groupby('customer'); (today - g['date'].max()).dt.days",
                "g = o.groupby('customer')\nrfm = pd.DataFrame({'recency': (today - g['date'].max()).dt.days, 'frequency': g.size(), 'monetary': g['euros'].sum()})")
@code_t("rfm")
def k_score(rng):
    k = rng.choice([3, 4, 5]); n = k * rng.choice([2, 3]); d = [rng.randint(1, 60) for _ in range(n)]; f = [rng.choice([1, 1, 2, 3, 5, 8, 9]) for _ in range(n)]
    setup = PD + f"t = pd.DataFrame({{'days': {d}, 'orders': {f}}})"; s = lambda c: f"[int(v) for v in pd.qcut(({c}).rank(method='first'), {k}, labels=False) + 1]"
    return task("k_score", "Scores in equal groups", f"Set `R` and `F` to scores from 1 to {k} for the columns `days` and `orders`. Rank with `method='first'`, then use `pd.qcut` with {k} groups. **Few days** must give a high `R` (rank `-t['days']`), and many orders a high `F`.", setup, "R = \nF = ",
                [["[int(v) for v in F]", ev(setup, s("t.orders")), "F is wrong."], ["[int(v) for v in R]", ev(setup, s("-t.days")), "R is wrong: few days is good."]], f"pd.qcut(s.rank(method='first'), {k}, labels=False) + 1",
                f"score = lambda s: pd.qcut(s.rank(method='first'), {k}, labels=False) + 1\nR = score(-t['days'])\nF = score(t['orders'])")
@code_t("rfm")
def k_segment(rng):
    hi = rng.choice([3, 4]); q = [(r, f) for r in range(1, 6) for f in range(1, 6)]; rng.shuffle(q); q = q[:9] + [(hi, hi), (hi - 1, hi), (hi, hi - 1), (1, 1)]
    g = lambda r, f: "best" if r >= hi and f >= hi else "new" if r >= hi else "slipping away" if f >= hi else "quiet"
    return task("k_segment", "From scores to a group", f"Write `segment(r, f)` for a recency score and a frequency score. A score counts as high when it is {hi} or more. Return `'best'` if both are high, `'new'` if only recency is high, `'slipping away'` if only frequency is high, and `'quiet'` otherwise.", "", "def segment(r, f):\n    pass",
                [[f"[segment(r, f) for r, f in {q}]", [g(*x) for x in q], "segment is wrong."]], f"Test r >= {hi} and f >= {hi} first", f"def segment(r, f):\n    if r >= {hi} and f >= {hi}:\n        return 'best'\n    if r >= {hi}:\n        return 'new'\n    return 'slipping away' if f >= {hi} else 'quiet'")
@code_t("cohorts")
def k_cohort(rng):
    setup = orders(rng); e = "(lambda m: (m.groupby(o.customer).transform('min'), m))(o['date'].dt.to_period('M'))"
    return task("k_cohort", "Cohort and age", "Add two columns to `o`: `cohort`, the month of the customer's first order as text such as `'2026-01'`, and `age`, the number of months between that month and the month of this order.", setup, "o['cohort'] = \no['age'] = ",
                [["[str(v) for v in o['cohort']]", ev(setup, f"[str(v) for v in {e}[0]]"), "cohort is wrong."], ["[int(v) for v in o['age']]", ev(setup, f"[(a - b).n for a, b in zip({e}[1], {e}[0])]"), "age is wrong."]], "m = o['date'].dt.to_period('M'); m.groupby(o['customer']).transform('min')",
                "m = o['date'].dt.to_period('M')\nfirst = m.groupby(o['customer']).transform('min')\no['cohort'] = first.astype(str)\no['age'] = (m - first).apply(lambda gap: gap.n)")
@code_t("cohorts")
def k_table(rng):
    setup = orders(rng, people=8) + "\nm = o['date'].dt.to_period('M')\nfirst = m.groupby(o['customer']).transform('min')\no['cohort'] = first.astype(str)\no['age'] = (m - first).apply(lambda gap: gap.n)"
    e = "o.pivot_table(index='cohort', columns='age', values='customer', aggfunc='nunique')"; j = "{str(k): {str(int(a)): (None if v != v else float(v)) for a, v in r.items()} for k, r in %s.iterrows()}"
    return task("k_table", "Count people, not orders", "`o` already has `cohort` and `age`. Make `counts`, a table with cohorts as rows, ages as columns and the number of **different** customers in each cell. Make `share`, each row divided by its own age 0, rounded to 2. Leave empty cells empty.", setup, "counts = \nshare = ",
                [[j % "counts", ev(setup, j % e), "counts is wrong: a customer with two orders in a month counts once."], [j % "share", ev(setup, j % f"(lambda c: c.div(c[0], axis=0).round(2))({e})"), "share is wrong."]], "o.pivot_table(..., aggfunc='nunique') and counts.div(counts[0], axis=0)",
                "counts = o.pivot_table(index='cohort', columns='age', values='customer', aggfunc='nunique')\nshare = counts.div(counts[0], axis=0).round(2)")
@code_t("cohorts")
def k_joined(rng):
    setup = cohort_table(rng, rng.choice([4, 5])); a = rng.choice([1, 2])
    return task("k_joined", "One number for all cohorts", f"`c` holds the number of active customers by cohort (rows) and age (columns). The future is `NaN`. Set `kept` to the joined retention at age {a} in percent, rounded to 1: customers at age {a} ÷ customers at age 0, using only cohorts that have reached age {a}. Set `used` to the list of those cohorts.", setup, "used = \nkept = ",
                [["list(used)", ev(setup, f"list(c.index[c[{a}].notna()])"), "used is wrong."], ["round(float(kept), 1)", ev(setup, f"round(float(c[{a}].sum() / c[0][c[{a}].notna()].sum() * 100), 1)"), "kept is wrong: young cohorts may not count."]], f"seen = c[c[{a}].notna()]", f"seen = c[c[{a}].notna()]\nused = list(seen.index)\nkept = round(seen[{a}].sum() / seen[0].sum() * 100, 1)")
@code_t("churn")
def k_silent(rng):
    p = [rng.randint(2, 50) for _ in range(rng.randint(10, 14))] + [rng.randint(60, 70)]; gone = rng.randint(3, 8); L = sorted(rng.sample([10, 14, 21, 30, 45], 3))
    setup = f"pauses = {p}      # days of silence of people who came back\ngone = {gone}      # people who never came back"
    return task("k_silent", "How long is too long?", f"For each limit in `{L}`, work out the share of silent customers who came back later: the number of `pauses` of **at least** that many days ÷ (that number + `gone`). Set `back` to a dictionary from the limit to the share in percent, rounded to 1.", setup, "back = ",
                [["{str(k): float(v) for k, v in back.items()}", {str(d): round(sum(x >= d for x in p) / (sum(x >= d for x in p) + gone) * 100, 1) for d in L}, "back is wrong."]], "n = sum(p >= days for p in pauses)", f"back = {{}}\nfor days in {L}:\n    n = sum(p >= days for p in pauses)\n    back[days] = round(n / (n + gone) * 100, 1)")
@code_t("churn")
def k_curve(rng):
    k = rng.choice([4, 5]); n = rng.randint(12, 18); m = [rng.randint(1, k) for _ in range(n)] + [k]; l = [rng.random() < .5 for _ in range(n)] + [False]; l[0] = True
    setup = f"months = {m}\nleft = {l}"; s, out = 1.0, []
    for t in range(1, k + 1): s *= 1 - sum(a == t and b for a, b in zip(m, l)) / sum(a >= t for a in m); out.append(round(s, 3))
    return task("k_curve", "Survival curve with active customers", f"`months` says how long each customer has been seen. `left` is True if the customer left in that last month and False if still active. Set `curve` to the list of the shares still here after months 1 to {k}, rounded to 3. Round only the results, not the running product.", setup, "curve = ",
                [["[float(v) for v in curve]", out, "curve is wrong: active customers count as watched in every month in which they were seen."]], "watched = sum(m >= t for m in months)", f"curve, share = [], 1.0\nfor t in range(1, {k + 1}):\n    watched = sum(m >= t for m in months)\n    lost = sum(m == t and gone for m, gone in zip(months, left))\n    share *= 1 - lost / watched\n    curve.append(round(share, 3))")
@code_t("churn")
def k_haz(rng):
    n = rng.randrange(400, 1200, 50); a = [n]; w = rng.randint(1, 5); hz = [rng.uniform(.03, .15) for _ in range(6)]; hz[w] = rng.uniform(.25, .4)
    for h in hz: a.append(round(a[-1] * (1 - h)))
    setup = f"active = {a}      # customers of one cohort at the start and after months 1 to 6"
    e = [round((x - y) / x * 100, 1) for x, y in zip(a, a[1:])]
    return task("k_haz", "The dangerous month", "Set `hazard` to the list of the six monthly hazards in percent: customers lost in the month ÷ customers at its start, rounded to 1. Set `worst` to the month (1 to 6) with the highest hazard.", setup, "hazard = \nworst = ",
                [["[float(v) for v in hazard]", e, "hazard is wrong: divide by the customers at the start of that month."], ["int(worst)", e.index(max(e)) + 1, "worst is wrong."]], "zip(active, active[1:]) gives start and end of each month", "hazard = [round((a - b) / a * 100, 1) for a, b in zip(active, active[1:])]\nworst = hazard.index(max(hazard)) + 1")
@code_t("clv")
def k_clv(rng):
    m, r, d, h = rng.choice([8, 12, 15, 20]), rng.choice([.7, .8, .85, .9]), rng.choice([.005, .01, .02]), rng.choice([6, 12, 24])
    return task("k_clv", "CLV with a horizon", f"The first payment is today and counts in full. Set `value` to the discounted value of {h} monthly payments: the sum of margin × rᵗ / (1 + d)ᵗ for t = 0 to {h - 1}. Set `endless` to margin × (1 + d) / (1 + d − r). Round both to 2.", f"margin, r, d = {m}, {r}, {d}", "value = \nendless = ",
                [["round(float(value), 2)", round(sum(m * r ** t / (1 + d) ** t for t in range(h)), 2), f"value is wrong: use exactly {h} payments, the first at t = 0."], ["round(float(endless), 2)", round(m * (1 + d) / (1 + d - r), 2), "endless is wrong."]], f"sum(... for t in range({h}))",
                f"value = round(sum(margin * r ** t / (1 + d) ** t for t in range({h})), 2)\nendless = round(margin * (1 + d) / (1 + d - r), 2)")
@code_t("clv")
def k_pay(rng):
    q = [(rng.choice([10, 12, 15]), rng.choice([.6, .7, .8, .9]), rng.choice([20, 26, 38, 44, 60, 90])) for _ in range(5)] + [(10, .5, 30), (10, .9, 10)]
    def pb(m, r, c):
        tot = 0
        for n in range(1, 37):
            tot += m * r ** (n - 1)
            if tot >= c: return n
    return task("k_pay", "When is the cost paid back?", "Write `payback(margin, r, cac)`. The payments are margin, margin × r, margin × r² and so on. Return the number of payments after which their sum is at least `cac`, without discounting. Return `None` if 36 payments are not enough.", "", "def payback(margin, r, cac):\n    pass",
                [[f"[payback(*x) for x in {q}]", [pb(*x) for x in q], "payback is wrong."]], "Add up in a loop over range(1, 37) and return as soon as the total is large enough", "def payback(margin, r, cac):\n    total = 0\n    for n in range(1, 37):\n        total += margin * r ** (n - 1)\n        if total >= cac:\n            return n\n    return None")
@code_t("clv")
def k_next(rng):
    b = [10000, 20000, 30000, 40000]; n = [rng.randrange(200, 260, 10)]
    for lo, hi in [(130, 180), (95, 128), (50, 85)]: n.append(n[-1] + rng.randint(lo, hi))
    clv = rng.choice([72, 85, 95, 110]); setup = PD + f"clv = {clv}\nb = pd.DataFrame({{'budget': {b}, 'customers': {n}}})"
    return task("k_next", "The cost of the next customer", "Set `extra` to the list of the costs per **extra** customer for the second, third and fourth step of the budget (extra budget ÷ extra customers), rounded to 1. Set `best` to the budget with the highest profit, customers × `clv` − budget.", setup, "extra = \nbest = ",
                [["[float(v) for v in extra]", ev(setup, "[float(v) for v in (b.budget.diff() / b.customers.diff()).dropna().round(1)]"), "extra is wrong."], ["int(best)", ev(setup, "int(b.budget[(b.customers * clv - b.budget).idxmax()])"), "best is wrong."]], "b['budget'].diff() / b['customers'].diff()",
                "extra = (b['budget'].diff() / b['customers'].diff()).dropna().round(1).tolist()\nprofit = b['customers'] * clv - b['budget']\nbest = b['budget'][profit.idxmax()]")
@code_t("segments")
def k_step(rng):
    lo = rng.sample(range(1, 9), 4); hi = rng.sample(range(15, 30), 4); x = lo + hi; rng.shuffle(x); c = [float(rng.randint(1, 4)), float(rng.randint(9, 13))]
    setup = PD + f"x = np.array({x})\ncentres = np.array({c})"; g = "(np.abs(x - centres[1]) < np.abs(x - centres[0])).astype(int)"
    return task("k_step", "One step of k-means by hand", "Set `group` to the position (0 or 1) of the nearest centre for each value of `x`; if both are equally near, take 0. Then set `new` to the two new centres: the mean of `x` in each group, rounded to 2.", setup, "group = \nnew = ",
                [["[int(v) for v in group]", ev(setup, f"{g}.tolist()"), "group is wrong."], ["[round(float(v), 2) for v in new]", ev(setup, f"[round(float(x[{g} == k].mean()), 2) for k in (0, 1)]"), "new is wrong."]], "np.abs(x[:, None] - centres).argmin(axis=1)",
                "group = np.abs(x[:, None] - centres).argmin(axis=1)\nnew = [round(float(x[group == k].mean()), 2) for k in range(2)]")
@code_t("segments")
def k_profile(rng):
    s = rng.randint(1, 9999); a, b = rng.sample([(8, 40), (2, 160), (5, 90), (10, 180), (1, 30)], 2)
    setup = SK + f"rng = np.random.default_rng({s})\ndf = pd.DataFrame({{'orders': np.r_[rng.normal({a[0]}, .3, 21), rng.normal({b[0]}, .3, 13)], 'basket': np.r_[rng.normal({a[1]}, 6, 21), rng.normal({b[1]}, 6, 13)]}}).round(1)"
    e = "(lambda l: sorted([int((l == k).sum()), round(float(df.basket[l == k].mean()), 1)] for k in (0, 1)))(KMeans(2, n_init=10, random_state=0).fit_predict(StandardScaler().fit_transform(df)))"
    return task("k_profile", "Cluster, then describe", "Standardise `df` with `StandardScaler` and find 2 groups with `KMeans(2, n_init=10, random_state=0)`. Set `profile` to a list with one pair for each group: `[number of customers, mean basket in euros rounded to 1]`, sorted by the number of customers.", setup, "profile = ",
                [["[[int(n), float(m)] for n, m in profile]", ev(setup, e), "profile is wrong: use the original euros for the mean, not the standardised values."]], "labels = KMeans(...).fit_predict(StandardScaler().fit_transform(df)); then df.groupby(labels)['basket']",
                "labels = KMeans(2, n_init=10, random_state=0).fit_predict(StandardScaler().fit_transform(df))\ng = df['basket'].groupby(labels)\nprofile = sorted([int(n), round(float(m), 1)] for n, m in zip(g.size(), g.mean()))")
@code_t("segments")
def k_up(rng):
    n = rng.choice([500, 1000, 2000]); base = [rng.choice([.9, .93]), rng.choice([.5, .6]), rng.choice([.1, .15])]; up = [rng.choice([0, .01]), rng.choice([.08, .1, .12]), rng.choice([.01, .02])]; v, c = rng.choice([100, 150, 200]), rng.choice([5, 6, 7]); names = ["low", "middle", "high"]
    setup = PD + f"n = {n}      # people in each half of each group\nt = pd.DataFrame({{'without': {[round(b * n) for b in base]}, 'with': {[round((b + u) * n) for b, u in zip(base, up)]}}}, index={names})\nvalue, cost = {v}, {c}      # a customer who stays, and one voucher"
    e = "((t['with'] - t['without']) / n)"
    return task("k_up", "Who should get the voucher?", "`t` counts customers who stayed, without and with a voucher. Set `uplift` to a dictionary from group to its uplift in percentage points, rounded to 1. Set `send` to the list of groups in which the gain for each person, uplift as a proportion × `value` − `cost`, is above 0.", setup, "uplift = \nsend = ",
                [["{k: float(v) for k, v in uplift.items()}", ev(setup, f"{{k: float(v) for k, v in ({e} * 100).round(1).items()}}"), "uplift is wrong."], ["list(send)", ev(setup, f"list(t.index[{e} * value - cost > 1e-9])"), "send is wrong."]], "u = (t['with'] - t['without']) / n",
                "u = (t['with'] - t['without']) / n\nuplift = (u * 100).round(1).to_dict()\nsend = list(t.index[u * value - cost > 0])")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
