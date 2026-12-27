# Data Science lesson 19 (analytics engineering): question templates. Answers are computed by running Python and SQL.
try:
    from qlib import *
except ImportError:
    pass

PD = "import pandas as pd\n"
END = "9999-12-31"
def ev(setup, expr): return eval(run(setup, expr))
def d(m, k): return f"2026-{m:02}-{k:02}"
CITY = ["Leeds", "York", "Hull", "Bath", "Derby"]
def lit(v): return "NULL" if v is None else repr(v)
def rows(rs): return ", ".join("(" + ", ".join(lit(v) for v in r) + ")" for r in rs)
def db(script): return f'import sqlite3\ncon = sqlite3.connect(":memory:")\ncon.executescript("""\n{script}\n""")'
def q(sql): return f"[list(r) for r in con.execute({sql!r}).fetchall()]"
def scd(rng):
    """a type 2 customer table (C1 moves once, C2 stays) and orders on, before and after the day of the move."""
    a, b, c = rng.sample(CITY, 3); m, k = rng.randint(3, 6), rng.randint(5, 25); mv = d(m, k)
    dim = f"dim = pd.DataFrame({{'customer_key': [1, 2, 3], 'customer_id': ['C1', 'C1', 'C2'], 'city': ['{a}', '{b}', '{c}'],\n    'valid_from': ['2026-01-01', '{mv}', '2026-01-01'], 'valid_to': ['{mv}', '{END}', '{END}']}})"
    o = [("C1", d(m - 1, rng.randint(1, 28))), ("C1", mv), ("C2", d(m, rng.randint(1, 28))), ("C1", d(m + 1, rng.randint(1, 28))), ("C2", d(m + 1, rng.randint(1, 28)))]; rng.shuffle(o)
    am = rng.sample(range(20, 150, 5), 5)
    return PD + dim + f"\norders = pd.DataFrame({{'order_id': {[f'A{i}' for i in range(1, 6)]}, 'customer_id': {[x[0] for x in o]},\n    'day': {[x[1] for x in o]}, 'amount': {am}}})"

# ---------------- multiple choice ----------------
@mcq_t("layers")
def m_layer(rng):
    L = ["raw", "staging", "mart"]
    job, a = rng.choice([("keep the supplier's file exactly as it arrived", "raw"), ("store the wrong spelling that the till really sent", "raw"), ("turn the text '12.50' into a number", "staging"), ("keep the newest version of each record of one source", "staging"),
                         ("change 'Paid ' to 'paid'", "staging"), ("join orders to customers and calculate revenue", "mart"), ("apply the rule that refunds are taken off revenue", "mart")])
    return finish(rng, "m_layer", f"In which layer does this belong: **{job}**?", "", a, [x for x in L if x != a] + ["none of them"], "Raw keeps what arrived, staging cleans one source, and marts join and apply business rules.")
@mcq_t("layers")
def m_twice(rng):
    n, old, k = rng.choice([200, 350, 500, 800]), rng.choice([3000, 5000, 9000]), rng.choice([2, 3]); inserted = rng.random() < .5; w = {2: "twice", 3: "three times"}[k]
    how, a = ("inserts the day's rows", old + k * n) if inserted else ("deletes the day's rows and then inserts them", old + n)
    return finish(rng, "m_twice", f"A table has {old:,} rows and none for today. Today's file has {n} rows. A load **{how}**. By mistake it runs {w}. How many rows does the table have?", "", f"{a:,}",
                  [f"{(old + n if inserted else old + k * n):,}", f"{old:,}", f"{k * (old + n):,}"], "An insert repeats the rows in each run. Deleting the day first makes the load idempotent.")
@mcq_t("layers")
def m_idem(rng):
    good = rng.choice(["It replaces the rows of the day that it is given", "It updates or inserts rows by their key"])
    return finish(rng, "m_idem", "Which load is **idempotent**?", "", good, rng.sample(["It adds the new rows to the end of the table", "It adds 5% to every price in the table", "It keeps orders from the 30 days before the current time", "It adds one to a counter for each file that it reads"], 3), "The result must be the same after one run and after several runs with the same input.")
@mcq_t("layers")
def m_raw(rng):
    w = rng.choice(["a price of -5 euros", "a birth date in the year 2087", "the city 'Leds'", "a weight of 7,000 kg for a parcel", "an order date in 1926", "an age of 212 years", "a quantity of 0.3 for a chair"])
    return finish(rng, "m_raw", f"The raw table contains **{w}**. What is the best step?", "", "Keep raw as it is and add a rule in staging", ["Correct the value directly in raw", "Delete the row from raw", "Correct it in each report that shows the value"], "Raw is the record of what arrived. A rule in staging is visible and can be changed and run again.")
@mcq_t("model")
def m_grain(rng):
    t, a, w = rng.choice([("order_id, product_id, quantity", "one product in one order", ["one order", "one product", "one customer"]), ("patient_id, visit_date, doctor_id, minutes (a patient has at most one visit a day)", "one visit of one patient", ["one patient", "one doctor", "one day in the clinic"]),
                          ("shop_id, day, stock", "one shop on one day", ["one shop", "one day", "one product in one shop"]), ("student_id, course_id, mark", "one student in one course", ["one student", "one course", "one mark for the whole school"]),
                          ("ward_id, day, occupied_beds", "one ward on one day", ["one ward", "one bed in one ward", "one patient on one day in one ward"]), ("order_id, customer_id, order_date, total", "one order", ["one customer", "one customer on one day", "one product in one order"]), ("order_id, attempt, courier_id, result", "one attempt for one order", ["one order", "one courier", "one courier on one day of the week"])])
    return finish(rng, "m_grain", f"A table has the columns {t}. The rows are never repeated. What is the most likely grain?", "", f"One row is {a}", [f"One row is {x}" for x in w], "The grain is what one row stands for. The identifying columns together tell you.")
@mcq_t("model")
def m_kind(rng):
    t, a = rng.choice([("one row for each payment, with the amount", "fact"), ("one row for each scan, with the minutes it took", "fact"), ("one row for each parcel sent, with its weight", "fact"), ("one row for each product, with name and category", "dimension"), ("one row for each day, with weekday and holiday name", "dimension"), ("one row for each clinic, with address and region", "dimension")])
    o = {"fact": "A fact table", "dimension": "A dimension table"}
    return finish(rng, "m_kind", f"What kind of table is this: **{t}**?", "", o.pop(a), list(o.values()) + ["A staging table", "A semantic layer"], "Facts are events with numbers. Dimensions describe people, things, places and days.")
@mcq_t("model")
def m_city(rng):
    a, b = rng.sample(CITY, 2); m = rng.randint(3, 9); k = rng.randint(3, 25); before = rng.random() < .5; day = d(m, k + 2) if not before else d(m - 1, k); typ = rng.choice([1, 2])
    ans = b if typ == 1 or not before else a
    o = {a: f"To {a}", b: f"To {b}"}; right = o.pop(ans)
    return finish(rng, "m_city", f"A customer moved from {a} to {b} on {d(m, k)}. The customer table is **type {typ}**. The report joins each order to the version valid on its day. To which city does the order of {day} count?", "", right, list(o.values()) + ["To both cities", "To no city"],
                  "Type 1 keeps only the newest city, so all orders count there. Type 2 keeps both versions, and the date chooses one.")
@mcq_t("model")
def m_rows(rng):
    n = rng.choice([400, 900, 2000]); x = rng.choice([30, 45, 80]); y = rng.choice([10, 15, 20])
    return finish(rng, "m_rows", f"A **type 2** customer table starts with {n:,} customers and one row each. Then {x} customers move once, and {y} other customers move twice. How many rows does it have now?", "", f"{n + x + 2 * y:,}", [f"{n:,}", f"{n + x + y:,}", f"{n + 2 * x + 3 * y:,}"], f"Each change adds one row: {n:,} + {x} + 2 × {y}.")
@mcq_t("tests")
def m_which(rng):
    T = ["Unique", "Not null", "Accepted values", "Relationships", "Freshness"]
    c, a = rng.choice([("the same order number is loaded twice", "Unique"), ("the amount of some orders is empty", "Not null"), ("a status 'payed' appears", "Accepted values"), ("a country code 'XX' that nobody knows appears", "Accepted values"), ("orders point to a customer who is not in the customer table", "Relationships"), ("the load stopped three days ago", "Freshness")])
    return finish(rng, "m_which", f"Which test finds this problem: **{c}**?", "", a, rng.sample([x for x in T if x != a], 3), "Unique: repeated keys. Not null: missing values. Accepted values: unknown categories. Relationships: keys without a partner. Freshness: old data.")
@mcq_t("tests")
def m_fresh(rng):
    h, lim = rng.randint(6, 11), rng.choice([12, 24, 36]); days = rng.choice([0, 1, 2]); lh = rng.randint(1, 5); age = days * 24 + h - lh; ok = age <= lim
    return finish(rng, "m_fresh", f"It is {h:02}:00 on 20 May. The newest row was loaded at {lh:02}:00 on {20 - days} May. The limit is {lim} hours. What does the freshness test say?", "", f"{age} hours old: {'pass' if ok else 'fail'}",
                  [f"{age} hours old: {'fail' if ok else 'pass'}", f"{age + 24} hours old: {'pass' if age + 24 <= lim else 'fail'}", f"{h + lh + 1} hours old: {'pass' if h + lh + 1 <= lim else 'fail'}"], f"The age is {age} hours. It passes when the age is at most {lim} hours.")
@mcq_t("tests")
def m_recon(rng):
    x = rng.choice([200, 300, 500]); a, b = rng.sample(range(4000, 6000, 100), 2)
    return finish(rng, "m_recon", f"The bank reports {a:,} on Monday and {b:,} on Tuesday. The mart has {a + x:,} and {b - x:,}. What is the best conclusion?", "", "Orders are probably on the wrong day", ["Everything is correct, since the totals agree", f"The mart has lost {x} euros in total", f"The mart has {2 * x} euros too much in total"], f"The totals agree, but Monday is {x} too high and Tuesday {x} too low. The errors cancel out in the total.")
@mcq_t("tests")
def m_level(rng):
    stop, warn = rng.choice([("Order numbers are repeated in the revenue table", ["Three customers have no telephone number", "One product has no photo", "A comment field is empty more often than usual"]), ("Half of yesterday's payments are missing", ["Two shops have no opening hours", "One customer has no middle name", "A product description is shorter than usual"]),
                             ("The amounts of 40 orders are empty", ["Three customers have an old postcode format", "One supplier has no web address", "Two product photos are smaller than usual"]), ("Refunds have status 'paid'", ["A shop name is written in capital letters", "One courier has no telephone number", "Four orders have no delivery note"])])
    return finish(rng, "m_level", "Which failed test should **stop** the load, and not only give a warning?", "", stop, warn, "Stop when a number that people act on would be wrong. Give a warning for small gaps in columns that change no result.")
@mcq_t("metrics")
def m_add(rng):
    m, a = rng.choice([("revenue in euros", "Over shops and over days"), ("number of parcels sent", "Over shops and over days"), ("stock at closing time", "Over shops, but not over days"), ("money in the bank account at midnight", "Over shops, but not over days"), ("average order value", "Neither over shops nor over days"), ("return rate in percent", "Neither over shops nor over days")])
    o = ["Over shops and over days", "Over shops, but not over days", "Neither over shops nor over days", "Over days, but not over shops"]
    return finish(rng, "m_add", f"A table has one row per shop and day. Over what may you add up **{m}**?", "", a, [x for x in o if x != a], "Events and amounts are additive. Levels such as stock are not additive over time. Averages and rates are never additive.")
@mcq_t("metrics")
def m_fee(rng):
    f = rng.choice([4, 5, 6]); a, b = rng.randint(2, 5), rng.randint(1, 4)
    return finish(rng, "m_fee", f"Order A1 has {a} lines and order A2 has {b}. Each **order** has one delivery fee of {f} euros. You join the orders to their lines and add up the fee column. What do you get?", "", f"{f * (a + b)}", [f"{2 * f}", f"{f}", f"{f * (a + b) + 2 * f}"], f"The fee is repeated on each of the {a + b} lines. Customers paid only {2 * f}.")
@mcq_t("metrics")
def m_two(rng):
    a, b = rng.choice([(2, 5), (3, 4), (4, 5), (3, 6), (5, 6)]); x = rng.choice(["support tickets", "newsletter clicks", "product returns"])
    return finish(rng, "m_two", f"A customer has {a} orders and {b} {x}. Both tables are joined directly on the customer. How many rows does this customer get?", "", f"{a * b}", [f"{a + b}", f"{a * b + a}", f"{max(a, b)}"], f"Every order meets every row of the other table: {a} × {b}. Bring both to one row per customer first.")
@mcq_t("metrics")
def m_store(rng):
    m, a, w = rng.choice([("the monthly average order value", "Daily revenue and daily number of orders", ["The daily average order value", "The highest order value of each day", "The daily average and the weekday"]), ("the monthly share of late parcels", "Daily late parcels and daily parcels", ["The daily share of late parcels", "The highest daily share in each week", "The daily share and the weekday"]),
                          ("the average waiting time per month", "Daily waiting minutes and patients", ["The average waiting time of each day", "The longest waiting time of each day", "The average waiting time and the weekday"]), ("the yearly share of returned orders", "Daily returns and daily orders", ["The share of returned orders on each day", "The highest share of returns in each month", "The average of the daily shares so far"])])
    return finish(rng, "m_store", f"A daily summary table will be used for **{m}**. What should it store?", "", a, w, "Store the two parts. They can be added over days, and you divide at the end.")
@mcq_t("metrics")
def m_layerdef(rng):
    r, k = rng.choice(["refunds must be taken off revenue", "gift cards no longer count as revenue", "test orders must be left out of revenue"]), rng.choice([8, 12, 20])
    return finish(rng, "m_layerdef", f"From today, {r}. {k} reports show revenue. What is the best design?", "", "All reports use one shared definition, changed once", [f"The formula is changed in each of the {k} reports by its owner", "A note under each report explains the difference", "Only the most important report is changed"], "With a semantic layer the rule exists once, so no report can be forgotten.")
@mcq_t("runs")
def m_wait(rng):
    c = rng.choice([("stg_orders", "fct_orders and revenue_by_day", "dim_customer"), ("dim_customer", "fct_orders and revenue_by_day", "stg_orders"), ("fct_orders", "revenue_by_day only", "stg_orders and dim_customer")])
    ops = ["fct_orders and revenue_by_day", "revenue_by_day only", "dim_customer and stg_orders", "All of the other tables in the mart"]; late = rng.choice(["fails", "is stopped by a failed test", "does not finish", "has an error"])
    return finish(rng, "m_wait", f"fct_orders is built from stg_orders and dim_customer. revenue_by_day is built from fct_orders. Tonight **{c[0]}** {late}. Which tables must wait?", "", c[1], [x for x in ops if x != c[1]], "Everything that depends on the failed table must wait, directly or through another table.")
@mcq_t("runs")
def m_miss(rng):
    m, k = rng.randint(2, 11), rng.randint(8, 24); wm = d(m, k); old = d(m, k - rng.randint(2, 6)); new = [d(m, k + i) for i in rng.sample([1, 2, 3], 3)]
    return finish(rng, "m_miss", f"A load takes only orders with `day > '{wm}'`. Four orders arrived tonight, with the days below. Which one is lost?", "", old, new, "It arrived late: its day is before the watermark, so the filter leaves it out.")
@mcq_t("runs")
def m_diff(rng):
    c, a = rng.choice([("two days that you did not want to change are different", "Find the reason before you publish"), ("one old day has disappeared from the new table", "Find the reason before you publish"), ("only the days that you corrected are different, by the amount you expected", "Publish, and tell the readers"),
                      ("revenue is 3% higher in a month that you did not touch", "Find the reason before you publish"), ("the new table has more rows for a day with no new orders", "Find the reason before you publish"), ("the planned change appears on every day from the rule's start date, and nowhere else", "Publish, and tell the readers")])
    return finish(rng, "m_diff", f"You rebuilt old months with a new rule. The comparison of the old and the new table shows that **{c}**. What do you do?", "", a, [x for x in ["Find the reason before you publish", "Publish, and tell the readers"] if x != a] + ["Delete the old table first, then compare again", "Turn off the tests for the old months"], "Planned differences can go live with a message. A difference that you cannot explain is an error until you know better.")
@mcq_t("runs")
def m_upsert(rng):
    n, b, k = rng.choice([500, 800, 1200]), rng.choice([60, 90, 120]), rng.choice([10, 20, 25])
    return finish(rng, "m_upsert", f"A mart has {n:,} orders. A batch has {b} orders, and {k} of them are already in the mart. The batch is loaded with an **upsert** by order number, and then once more. How many rows are there?", "", f"{n + b - k:,}", [f"{n + b:,}", f"{n + 2 * b - 2 * k:,}", f"{n + 2 * b:,}"], f"{k} rows are replaced and {b - k} are added. The second run changes nothing.")

# ---------------- coding ----------------
@code_t("layers")
def k_stage(rng):
    ids = [f"A{i}" for i in rng.sample(range(1, 40), 5)]; st = lambda: rng.choice(["PAID", "paid ", " Paid", "Pending", "cancelled "]); recs = [(rng.choice([i, i.lower(), " " + i]), st(), d(3, rng.randint(1, 9))) for i in ids]
    a, b = rng.sample(ids, 2); recs += [(a.lower(), st(), d(3, rng.randint(10, 19))), (b, st(), d(2, rng.randint(1, 28)))]; rng.shuffle(recs)
    setup = PD + f"raw = pd.DataFrame({{'order_id': {[r[0] for r in recs]},\n    'status': {[r[1] for r in recs]},\n    'loaded_at': {[r[2] for r in recs]}}})"
    e = "(lambda s: s.sort_values('loaded_at').drop_duplicates('order_id', keep='last').sort_values('order_id'))(raw.assign(order_id=raw.order_id.str.strip().str.upper(), status=raw.status.str.strip().str.lower())).values.tolist()"
    return task("k_stage", "A staging table", "Remove spaces around `order_id` and `status`, make `order_id` upper case and `status` lower case. Then keep the row with the latest `loaded_at` for each order. Set `stg` to the result with the same three columns, sorted by `order_id`.", setup, "stg = ",
                [["stg.values.tolist()", ev(setup, e), "stg is wrong: clean the text before you look for repeated orders."]], "s.sort_values('loaded_at').drop_duplicates('order_id', keep='last')",
                "s = raw.copy()\ns['order_id'] = s['order_id'].str.strip().str.upper()\ns['status'] = s['status'].str.strip().str.lower()\nstg = s.sort_values('loaded_at').drop_duplicates('order_id', keep='last').sort_values('order_id')")
@code_t("layers")
def k_replace(rng):
    x, y = sorted(rng.sample(range(1, 29), 2)); m = rng.randint(1, 12); A, B = d(m, x), d(m, y); am = rng.sample(range(20, 200, 5), 5)
    setup = db(f"CREATE TABLE mart (day TEXT, order_id TEXT, amount INTEGER);\nINSERT INTO mart VALUES {rows([(A, 'A1', am[0]), (B, 'A2', am[1])])};") + f"\nbatch = [('{B}', 'A2', {am[2]}), ('{B}', 'A3', {am[3]})]"
    want = [[A, "A1", am[0]], [B, "A2", am[2]], [B, "A3", am[3]]]; sel = "[list(r) for r in con.execute('SELECT * FROM mart ORDER BY day, order_id').fetchall()]"
    return task("k_replace", "A load that is safe to repeat", "Write `load(day, rows)`: delete all rows of that day from the table `mart`, then insert `rows`, both inside `with con:`. The test runs your load twice.", setup, "def load(day, rows):\n    with con:\n        pass",
                [[f"[load('{B}', batch), load('{B}', batch), {sel}][2]", want, "the table is wrong after two runs."]], "con.execute('DELETE FROM mart WHERE day = ?', (day,)) and con.executemany('INSERT INTO mart VALUES (?, ?, ?)', rows)",
                "def load(day, rows):\n    with con:\n        con.execute('DELETE FROM mart WHERE day = ?', (day,))\n        con.executemany('INSERT INTO mart VALUES (?, ?, ?)', rows)")
@code_t("layers")
def k_amount(rng):
    v = [f"{rng.randint(10, 90)}.{rng.choice(['00', '50', '25'])}" for _ in range(5)] + rng.sample(["n/a", "", "unknown", "??"], rng.randint(1, 3)); rng.shuffle(v); setup = PD + f"raw = pd.Series({v})"
    return task("k_amount", "Numbers that arrive as text", "Turn `raw` into numbers and set `amount` to the result; what cannot be read must become NaN. Set `total` to the sum of the readable amounts and `unread` to how many could not be read.", setup, "amount = \ntotal = \nunread = ",
                [["round(float(total), 2)", ev(setup, "round(float(pd.to_numeric(raw, errors='coerce').sum()), 2)"), "total is wrong."], ["int(unread)", ev(setup, "int(pd.to_numeric(raw, errors='coerce').isna().sum())"), "unread is wrong."], ["int(amount.notna().sum())", 5, "amount should be a Series with 5 readable numbers."]],
                "pd.to_numeric(raw, errors='coerce')", "amount = pd.to_numeric(raw, errors='coerce')\ntotal = amount.sum()\nunread = amount.isna().sum()")
@code_t("model")
def k_grain(rng):
    k = rng.randint(3, 4); r = [(f"A{i}", j) for i in range(1, k + 1) for j in range(1, rng.randint(1, 3) + 1)]; r += [("A9", 1), ("A9", 2)]; bad = rng.random() < .5
    if bad: r.append(rng.choice(r))
    rng.shuffle(r); setup = PD + f"lines = pd.DataFrame({{'order_id': {[x[0] for x in r]}, 'line': {[x[1] for x in r]}}})"
    return task("k_grain", "Test the grain", "Set `by_order` to the number of rows whose `order_id` occurs more than once. Set `by_line` to the number of rows whose combination of `order_id` and `line` occurs more than once. Set `grain_ok` to True only if the grain \"one line of one order\" is true.", setup, "by_order = \nby_line = \ngrain_ok = ",
                [["int(by_order)", ev(setup, "int(lines.duplicated(['order_id'], keep=False).sum())"), "by_order is wrong: count all the rows, not only the later ones."], ["int(by_line)", ev(setup, "int(lines.duplicated(['order_id', 'line'], keep=False).sum())"), "by_line is wrong."], ["bool(grain_ok)", not bad, "grain_ok is wrong."]],
                "lines.duplicated(['order_id'], keep=False).sum()", "by_order = lines.duplicated(['order_id'], keep=False).sum()\nby_line = lines.duplicated(['order_id', 'line'], keep=False).sum()\ngrain_ok = by_line == 0")
@code_t("model")
def k_star(rng):
    c = rng.sample(["Ayesha", "Bilal", "Chen", "Dana", "Emeka", "Farah"], 3); city = {x: rng.choice(CITY) for x in c}; w = c + [rng.choice(c) for _ in range(3)]; rng.shuffle(w)
    setup = PD + f"wide = pd.DataFrame({{'order_id': {[f'A{i}' for i in range(1, 7)]}, 'name': {w},\n    'city': {[city[x] for x in w]}, 'amount': {rng.sample(range(20, 200, 5), 6)}}})"
    e = "(lambda dm: [dm.values.tolist(), wide.merge(dm, on=['name', 'city'])[['order_id', 'customer_key', 'amount']].sort_values('order_id').values.tolist()])((lambda t: t.assign(customer_key=range(1, len(t) + 1))[['customer_key', 'name', 'city']])(wide[['name', 'city']].drop_duplicates().sort_values('name')))"
    a = ev(setup, e)
    return task("k_star", "Split a wide table into a star", "Set `dim` to one row per customer with the columns `customer_key`, `name`, `city`, sorted by name, with keys 1, 2, 3 in that order. Set `fact` to the columns `order_id`, `customer_key`, `amount`, sorted by `order_id`.", setup, "dim = \nfact = ",
                [["dim.values.tolist()", a[0], "dim is wrong."], ["fact.values.tolist()", a[1], "fact is wrong."]], "wide[['name', 'city']].drop_duplicates().sort_values('name')",
                "dim = wide[['name', 'city']].drop_duplicates().sort_values('name').reset_index(drop=True)\ndim.insert(0, 'customer_key', dim.index + 1)\nfact = wide.merge(dim, on=['name', 'city'])[['order_id', 'customer_key', 'amount']].sort_values('order_id')")
@code_t("model")
def k_asof(rng):
    setup = scd(rng); p = "(lambda p: p[(p.valid_from <= p.day) & (p.day < p.valid_to)])(orders.merge(dim, on='customer_id'))"
    return task("k_asof", "The city at the time of the order", "Join each order to the version of its customer that was valid on the order's day: `valid_from <= day < valid_to`. Set `n` to the number of rows after this join and `by_city` to a dictionary from city to the sum of `amount`.", setup, "n = \nby_city = ",
                [["int(n)", ev(setup, f"len({p})"), "n is wrong: each order must find exactly one version."], ["{k: int(v) for k, v in by_city.items()}", ev(setup, f"{{k: int(v) for k, v in {p}.groupby('city')['amount'].sum().items()}}"), "by_city is wrong."]], "p = orders.merge(dim, on='customer_id'), then filter by the dates",
                "p = orders.merge(dim, on='customer_id')\np = p[(p['valid_from'] <= p['day']) & (p['day'] < p['valid_to'])]\nn = len(p)\nby_city = p.groupby('city')['amount'].sum().to_dict()")
@code_t("tests")
def k_four(rng):
    k = 7; ids = [f"A{i}" for i in range(1, k)]; ids.append(rng.choice(ids)); st = [rng.choice(["paid", "pending", "cancelled"]) for _ in range(k)]
    for i in rng.sample(range(k), rng.randint(1, 2)): st[i] = rng.choice(["payed", "PAID", "open"])
    am = [rng.randrange(20, 200, 5) for _ in range(k)]
    for i in rng.sample(range(k), rng.randint(1, 3)): am[i] = None
    setup = PD + f"orders = pd.DataFrame({{'order_id': {ids}, 'status': {st},\n    'amount': {am}}})\nallowed = ['paid', 'pending', 'cancelled']"
    return task("k_four", "Three tests on one table", "Set `failures` to a dictionary with the number of bad rows for each test: `'unique'` (all rows whose `order_id` occurs more than once), `'not_null'` (missing `amount`) and `'accepted'` (a `status` that is not in `allowed`).", setup, "failures = ",
                [["{k: int(v) for k, v in failures.items()}", ev(setup, "{'unique': int(orders.order_id.duplicated(keep=False).sum()), 'not_null': int(orders.amount.isna().sum()), 'accepted': int((~orders.status.isin(allowed)).sum())}"), "failures is wrong."]], "duplicated(keep=False), isna() and ~isin(allowed)",
                "failures = {'unique': orders['order_id'].duplicated(keep=False).sum(),\n            'not_null': orders['amount'].isna().sum(),\n            'accepted': (~orders['status'].isin(allowed)).sum()}")
@code_t("tests")
def k_rel(rng):
    n = rng.randint(3, 5); cust = [(f"C{i}",) for i in range(1, n + 1)] + [(None,)]; o = [f"C{rng.randint(1, n)}" for _ in range(4)] + [f"C{rng.randint(6, 9)}" for _ in range(rng.randint(1, 3))]; rng.shuffle(o)
    setup = db(f"CREATE TABLE customers (id TEXT);\nINSERT INTO customers VALUES {rows(cust)};\nCREATE TABLE orders (order_id TEXT, customer_id TEXT);\nINSERT INTO orders VALUES {rows([(f'A{i}', x) for i, x in enumerate(o, 1)])};")
    s = "SELECT o.order_id FROM orders o LEFT JOIN customers c ON c.id = o.customer_id WHERE c.id IS NULL ORDER BY o.order_id"
    return task("k_rel", "A relationships test in SQL", "Write a query that returns the `order_id` of every order whose `customer_id` does not exist in `customers`, sorted by `order_id`. One id in `customers` is NULL. Put the query in `sql`.", setup, 'sql = """\n\n"""',
                [["[list(r) for r in con.execute(sql).fetchall()]", ev(setup, q(s)), "The rows are not right. NOT IN does not work when the list contains NULL."]], "LEFT JOIN customers, then WHERE c.id IS NULL; or NOT EXISTS", f'sql = """\n{s}\n"""')
@code_t("tests")
def k_recon(rng):
    m = rng.randint(1, 12); days = [d(m, x) for x in sorted(rng.sample(range(1, 29), 5))]; bank = [rng.randrange(3000, 8000, 10) for _ in days]; mart = [b + rng.choice([0, 0, 1, -2]) for b in bank]; i, j = rng.sample(range(5), 2); x = rng.randrange(200, 600, 50); mart[i] += x; mart[j] -= x; tol = rng.choice([0.5, 1])
    setup = PD + f"t = pd.DataFrame({{'bank': {bank}, 'mart': {mart}}},\n    index={days})"
    return task("k_recon", "Reconcile by day", f"Set `total_gap` to the sum of `mart` minus the sum of `bank`. Set `bad_days` to the list of days (index labels, in order) on which the gap is more than {tol}% of `bank`, up or down.", setup, "total_gap = \nbad_days = ",
                [["int(total_gap)", sum(mart) - sum(bank), "total_gap is wrong."], ["list(bad_days)", ev(setup, f"t.index[((t.mart - t.bank) / t.bank * 100).abs() > {tol}].tolist()"), "bad_days is wrong."]], "((t['mart'] - t['bank']) / t['bank'] * 100).abs()",
                f"total_gap = t['mart'].sum() - t['bank'].sum()\ngap = ((t['mart'] - t['bank']) / t['bank'] * 100).abs()\nbad_days = t.index[gap > {tol}].tolist()")
@code_t("metrics")
def k_distinct(rng):
    u = rng.sample(range(100, 200), 5); dd, uu = [], []
    for k in (1, 2, 3):
        for x in [u[0]] + rng.sample(u[1:], rng.randint(2, 4)): dd += [k] * rng.choice([1, 1, 2]); uu += [x] * (len(dd) - len(uu))
    setup = PD + f"visits = pd.DataFrame({{'day': {dd},\n    'user': {uu}}})"
    return task("k_distinct", "Users that must not be added", "Set `added` to the sum of the numbers of different users per day, and `people` to the number of different users over all days.", setup, "added = \npeople = ",
                [["int(added)", ev(setup, "int(visits.groupby('day').user.nunique().sum())"), "added is wrong: count different users in each day, then add."], ["int(people)", ev(setup, "int(visits.user.nunique())"), "people is wrong."]], "visits.groupby('day')['user'].nunique()", "added = visits.groupby('day')['user'].nunique().sum()\npeople = visits['user'].nunique()")
@code_t("metrics")
def k_fee(rng):
    n = 4; ids = [f"A{i}" for i in range(1, n + 1)]; l = [i for i in ids for _ in range(rng.randint(1, 3))] + ["A1"]; fee = [rng.choice([3, 4, 5, 6]) for _ in ids]
    setup = PD + f"orders = pd.DataFrame({{'order_id': {ids}, 'fee': {fee}}})\nlines = pd.DataFrame({{'order_id': {l},\n    'amount': {[rng.randrange(10, 90, 5) for _ in l]}}})"
    return task("k_fee", "Bring both tables to one grain", "Set `wrong` to the sum of `fee` after a direct join of `lines` and `orders`. Then make `per_order`: one row per order, sorted by `order_id`, with the columns `order_id`, `amount` (sum of its lines) and `fee`. Set `right` to the sum of its `fee`.", setup, "wrong = \nper_order = \nright = ",
                [["int(wrong)", ev(setup, "int(lines.merge(orders, on='order_id').fee.sum())"), "wrong is wrong: it should be the sum that is too large."], ["per_order[['order_id', 'amount', 'fee']].values.tolist()", ev(setup, "lines.groupby('order_id', as_index=False).amount.sum().merge(orders, on='order_id').values.tolist()"), "per_order is wrong."], ["int(right)", sum(fee), "right is wrong."]],
                "lines.groupby('order_id', as_index=False)['amount'].sum()", "wrong = lines.merge(orders, on='order_id')['fee'].sum()\nper_order = lines.groupby('order_id', as_index=False)['amount'].sum().merge(orders, on='order_id')\nright = per_order['fee'].sum()")
@code_t("metrics")
def k_two(rng):
    o = ["C1", "C1", "C2", "C3"] + [rng.choice(["C1", "C2"])]; t = ["C1", "C1", "C2", "C4"] + [rng.choice(["C1", "C2"])]; rng.shuffle(o); rng.shuffle(t)
    setup = PD + f"orders = pd.DataFrame({{'customer': {o}, 'amount': {[rng.randrange(20, 200, 10) for _ in o]}}})\ntickets = pd.DataFrame({{'customer': {t}, 'cost': {[rng.randint(3, 12) for _ in t]}}})"
    return task("k_two", "Revenue and costs for each customer", "Set `profile` to a table with one row per customer, sorted by customer, with the columns `customer`, `amount` (sum of the orders) and `cost` (sum of the tickets). Include customers who are in only one of the two tables, with 0 for the missing number.", setup, "profile = ",
                [["[[str(a), int(b), int(c)] for a, b, c in profile[['customer', 'amount', 'cost']].values.tolist()]", ev(setup, "[[str(a), int(b), int(c)] for a, b, c in orders.groupby('customer', as_index=False).amount.sum().merge(tickets.groupby('customer', as_index=False).cost.sum(), on='customer', how='outer').fillna(0).sort_values('customer').values.tolist()]"), "profile is wrong: group both tables first, then use an outer join."]],
                "a.merge(b, on='customer', how='outer').fillna(0)", "a = orders.groupby('customer', as_index=False)['amount'].sum()\nb = tickets.groupby('customer', as_index=False)['cost'].sum()\nprofile = a.merge(b, on='customer', how='outer').fillna(0).sort_values('customer')")
@code_t("runs")
def k_down(rng):
    x, y = rng.sample(["customer", "product", "shop", "date"], 2); f = rng.choice(["orders", "returns", "visits"])
    needs = {f"stg_{f}": [], f"stg_{x}": [], f"stg_{y}": [], f"dim_{x}": [f"stg_{x}"], f"dim_{y}": [f"stg_{y}"], f"fct_{f}": [f"stg_{f}", f"dim_{x}"], f"{f}_by_day": [f"fct_{f}"], f"{y}_report": [f"dim_{y}", f"fct_{f}"]}
    def down(n):
        z = {t for t, s in needs.items() if n in s}; return z.union(*[down(t) for t in z])
    ask = rng.sample([k for k in needs], 4)
    return task("k_down", "What must wait?", "`needs` gives, for each table, the tables it is built from. Write `waiting(failed)`: the sorted list of all tables that depend on the failed table, directly or through other tables. Do not include the failed table.", f"needs = {needs}", "def waiting(failed):\n    pass",
                [[f"[waiting(t) for t in {ask}]", [sorted(down(t)) for t in ask], "waiting is wrong: follow the chain to the end."]], "Find the tables that need the failed one, then repeat for each of them.",
                "def waiting(failed):\n    found, todo = set(), [failed]\n    while todo:\n        now = todo.pop()\n        for table, sources in needs.items():\n            if now in sources and table not in found:\n                found.add(table)\n                todo.append(table)\n    return sorted(found)")
@code_t("runs")
def k_late(rng):
    m, w = rng.randint(2, 12), rng.randint(12, 20); wm = d(m, w); days = [w + 1, w + 1, w - 1, w - rng.randint(5, 9)] + [rng.randint(w - 4, w + 1) for _ in range(3)]; rng.shuffle(days); k = rng.choice([2, 3]); start = d(m, w - k)
    setup = PD + f"batch = pd.DataFrame({{'order_id': {[f'A{i}' for i in range(1, 8)]},\n    'day': {[d(m, x) for x in days]}}})\nwatermark = '{wm}'      # the newest day in the mart\nstart = '{start}'          # {k} days before the watermark"
    f = lambda c: [f"A{i}" for i, x in enumerate(days, 1) if c(x)]
    return task("k_late", "Which orders are lost?", "Set `simple` to the list of order numbers with `day` later than `watermark`. Set `look_back` to the list with `day` later than `start`. Set `still_lost` to the list of orders that even the second rule does not take. Keep the order of the table.", setup, "simple = \nlook_back = \nstill_lost = ",
                [["list(simple)", f(lambda x: x > w), "simple is wrong."], ["list(look_back)", f(lambda x: x > w - k), "look_back is wrong."], ["list(still_lost)", f(lambda x: x <= w - k), "still_lost is wrong."]], "batch.loc[batch['day'] > watermark, 'order_id'].tolist()",
                "simple = batch.loc[batch['day'] > watermark, 'order_id'].tolist()\nlook_back = batch.loc[batch['day'] > start, 'order_id'].tolist()\nstill_lost = batch.loc[batch['day'] <= start, 'order_id'].tolist()")
@code_t("runs")
def k_upsert(rng):
    a = rng.sample(range(1, 30), 5); am = rng.sample(range(20, 300, 5), 9); b = rng.sample(a, 2) + rng.sample(range(30, 60), 2); rng.shuffle(b); f = lambda z: [f"A{i:02}" for i in z]
    setup = PD + f"mart = pd.DataFrame({{'order_id': {f(sorted(a))}, 'amount': {am[:5]}}})\nbatch = pd.DataFrame({{'order_id': {f(b)}, 'amount': {am[5:]}}})"
    e = "(lambda x: x.sort_values('order_id').values.tolist())(pd.concat([mart[~mart.order_id.isin(batch.order_id)], batch]))"
    return task("k_upsert", "Replace or insert", "Write `upsert(mart, batch)`: return a table in which rows of `batch` replace rows of `mart` with the same `order_id`, and new ones are added. Sort by `order_id`. The test also runs it twice.", setup, "def upsert(mart, batch):\n    pass",
                [["upsert(mart, batch).values.tolist()", ev(setup, e), "the result is wrong after one run."], ["upsert(upsert(mart, batch), batch).values.tolist()", ev(setup, e), "a second run should change nothing."]], "mart[~mart['order_id'].isin(batch['order_id'])]",
                "def upsert(mart, batch):\n    keep = mart[~mart['order_id'].isin(batch['order_id'])]\n    return pd.concat([keep, batch]).sort_values('order_id')")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
