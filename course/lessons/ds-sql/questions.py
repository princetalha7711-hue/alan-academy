# Data Science lesson 8 (SQL for data analysis): question templates. Answers are computed by running the SQL.
try:
    from qlib import *
except ImportError:
    pass
import sys as _sys, types as _types, sqlite3 as _sq

# The lesson's examples use `from pharmacy import sql, connect`. This registers that small module.
PHARMACY = r'''
import sqlite3
SCRIPT = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
INSERT INTO customers VALUES (1, 'Ayesha', 'Lahore'), (2, 'Bilal', 'Karachi'), (3, 'Chen', 'Lahore'), (4, 'Dana', NULL), (5, 'Emeka', 'Karachi');
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, day TEXT, category TEXT, amount INTEGER);
INSERT INTO orders VALUES (101, 1, '2026-01-08', 'vitamins', 20), (102, 1, '2026-02-10', 'diabetes', 55), (103, 2, '2026-01-15', 'diabetes', 60),
 (104, 3, '2026-02-05', 'skin', 15), (105, 3, '2026-02-25', 'vitamins', 25), (106, 3, '2026-03-11', 'diabetes', 50),
 (107, 2, '2026-03-02', 'vitamins', NULL), (108, 5, '2026-03-04', 'skin', 30);
"""
def connect():
    con = sqlite3.connect(":memory:"); con.executescript(SCRIPT); return con
def sql(query, params=None):
    import pandas as pd
    con = connect()
    try: return pd.read_sql(query, con, params=params)
    finally: con.close()
'''
_ph = _types.ModuleType("pharmacy"); exec(PHARMACY, _ph.__dict__); _sys.modules["pharmacy"] = _ph

NAMES = ["Ayesha", "Bilal", "Chen", "Dana", "Emeka", "Farah", "Gita", "Hamza"]
def lit(v): return "NULL" if v is None else repr(v)
def rows(rs): return ", ".join("(" + ", ".join(lit(v) for v in r) + ")" for r in rs)
def ask(script, sql):
    con = _sq.connect(":memory:"); con.executescript(script)
    try: return [list(r) for r in con.execute(sql).fetchall()]
    finally: con.close()
def db(rng, nulls=True):
    """Customers and orders with new data; the last customer never orders, and amounts are all different."""
    n = rng.randint(4, 6); names = rng.sample(NAMES, n); cities = ["Lahore", "Karachi", "Multan"]
    cust = [(i + 1, names[i], None if nulls and i == 1 else rng.choice(cities)) for i in range(n)]
    k = rng.randint(8, 11); am = rng.sample(range(10, 95), k)
    who = [1, 1, 2, 2] + [rng.randint(1, n - 1) for _ in range(k - 4)]
    cats = ["vitamins", "diabetes", "skin"] + [rng.choice(["vitamins", "diabetes", "skin"]) for _ in range(k - 3)]; rng.shuffle(cats)
    days = sorted(["2026-01-%02d" % rng.randint(1, 28), "2026-02-%02d" % rng.randint(1, 28), "2026-03-%02d" % rng.randint(1, 28)] + [f"2026-0{rng.randint(1, 3)}-{rng.randint(1, 28):02d}" for _ in range(k - 3)])
    miss = rng.randrange(4, k) if nulls else -1
    od = [(101 + i, who[i], days[i], cats[i], None if i == miss else am[i]) for i in range(k)]
    return ("CREATE TABLE customers (id INTEGER, name TEXT, city TEXT);\nINSERT INTO customers VALUES " + rows(cust) + ";\n"
            "CREATE TABLE orders (id INTEGER, customer_id INTEGER, day TEXT, category TEXT, amount INTEGER);\nINSERT INTO orders VALUES\n " + ",\n ".join(rows([r]) for r in od) + ";")
def setup(script): return f'import sqlite3\ncon = sqlite3.connect(":memory:")\ncon.executescript("""\n{script}\n""")'
def sqltask(key, title, prompt, script, solution, hint):
    return task(key, title, prompt + " Put the query in `sql`.", setup(script), 'sql = """\n\n"""', [["[list(r) for r in con.execute(sql).fetchall()]", ask(script, solution), "The rows are not right."]], hint, f'sql = """\n{solution}\n"""')
def one(name, vals): return f"CREATE TABLE {name} (x INTEGER); INSERT INTO {name} VALUES " + ", ".join(f"({lit(v)})" for v in vals) + ";"

# ---------------- multiple choice ----------------
@mcq_t("select")
def m_clause(rng):
    job, a = rng.choice([("keep only the rows for one city", "WHERE"), ("show the largest amounts first", "ORDER BY"), ("return only the first 10 rows", "LIMIT"), ("choose which columns to show", "SELECT")])
    return finish(rng, "m_clause", f"Which clause would you use to **{job}**?", "", a, [x for x in ["WHERE", "ORDER BY", "LIMIT", "SELECT"] if x != a], "SELECT picks columns, WHERE filters rows, ORDER BY sorts, LIMIT cuts the result.")
@mcq_t("select")
def m_null(rng):
    n = rng.randint(6, 9); k = rng.randint(1, 2); c = rng.choice(["Lahore", "Karachi", "Multan"]); s = rng.randint(1, 2); r = n - k - s
    return finish(rng, "m_null", f"Of {n} customers, {s} live in {c}, {k} have a NULL city, and the rest live elsewhere. How many rows does this return?", f"SELECT * FROM customers WHERE city <> '{c}'", f"{r}",
                  [f"{r + k}", f"{n}", f"{s + k + n}"], "A comparison with NULL is never true, so customers with no city are left out too.")
@mcq_t("select")
def m_between(rng):
    lo = rng.randint(10, 20); hi = lo + rng.randint(10, 20); v = sorted({lo - 3, lo, lo + 4, hi, hi + 5}); r = len(ask(one("t", v), f"SELECT x FROM t WHERE x BETWEEN {lo} AND {hi}"))
    return finish(rng, "m_between", f"Table `t` has the values {', '.join(map(str, v))}. How many rows does this return?", f"SELECT x FROM t WHERE x BETWEEN {lo} AND {hi}", f"{r}", [f"{r - 1}", f"{r - 2}", f"{r + 1}"], "BETWEEN includes both ends.")
@mcq_t("select")
def m_intdiv(rng):
    b = rng.randint(4, 9); a = rng.randint(1, b - 1)
    return finish(rng, "m_intdiv", "What does SQLite return?", f"SELECT {a} / {b}", str(ask("", f"SELECT {a} / {b}")[0][0]), [f"{a / b:.2f}", "1", "NULL"], "Dividing two integers drops the decimals. Multiply by 1.0 to get a real rate.")
@mcq_t("groups")
def m_counts(rng):
    n = rng.randint(6, 9); k = rng.randint(1, 3); vals = [rng.choice([10, 20, 30]) for _ in range(n - k)] + [None] * k
    a, b, c = ask(one("t", vals), "SELECT COUNT(*), COUNT(x), COUNT(DISTINCT x) FROM t")[0]; right = f"{a}, {b}, {c}"
    w = [f"{a}, {a}, {c}", f"{b}, {b}, {c}", f"{a}, {b}, {c + 1}", f"{b}, {a}, {c}"]
    return finish(rng, "m_counts", f"Column x holds {', '.join(lit(v) for v in vals)}. What does this return?", "SELECT COUNT(*), COUNT(x), COUNT(DISTINCT x) FROM t", right, [x for x in w if x != right][:3], "COUNT(*) counts rows, COUNT(x) skips NULL, COUNT(DISTINCT x) counts different non-NULL values.")
@mcq_t("groups")
def m_avgnull(rng):
    k = rng.choice([2, 4]); vals = [rng.randint(2, 9) * 20 for _ in range(k)]; s = sum(vals)
    return finish(rng, "m_avgnull", f"Column x holds {', '.join(map(str, vals))}, NULL. What is AVG(x)?", "SELECT AVG(x) FROM t", f"{ask(one('t', vals + [None]), 'SELECT AVG(x) FROM t')[0][0]:g}", [f"{s / (k + 1):.4g}", "NULL", f"{s}"], "Aggregates skip NULL: divide by the number of recorded values.")
@mcq_t("groups")
def m_having(rng):
    q, a = rng.choice([("cities with more than 100 customers", "HAVING COUNT(*) > 100"), ("customers whose total spend is above 500", "HAVING SUM(amount) > 500"), ("only orders above 500, before grouping", "WHERE amount > 500"), ("only orders placed in 2026, before grouping", "WHERE day >= '2026-01-01'")])
    al = ["HAVING COUNT(*) > 100", "HAVING SUM(amount) > 500", "WHERE amount > 500", "WHERE SUM(amount) > 500", "WHERE COUNT(*) > 100", "WHERE day >= '2026-01-01'"]; w = [x for x in al if x != a]; rng.shuffle(w)
    return finish(rng, "m_having", f"Which condition keeps **{q}**?", "", a, w[:3], "WHERE filters rows before grouping; HAVING filters groups and can use aggregates.")
@mcq_t("groups")
def m_case(rng):
    n = rng.choice([4, 5, 8, 10]); k = rng.randint(1, n - 1); c = rng.choice(["returned", "late", "cancelled"])
    return finish(rng, "m_case", f"Of {n} orders, {k} have {c} = 1 and the others 0. What does this return?", f"SELECT AVG(CASE WHEN {c} = 1 THEN 1.0 ELSE 0 END) FROM orders", f"{k / n:g}", [f"{k}.0", f"{n}.0", "NULL"], "The average of ones and zeros is the share of ones.")
@mcq_t("joins")
def m_rows(rng):
    c = rng.randint(3, 6); per = [rng.randint(1, 3) for _ in range(c - 1)] + [0]; left = rng.random() < 0.5; s = sum(per); r = s + 1 if left else s
    return finish(rng, "m_rows", f"{c} customers have {', '.join(map(str, per))} orders. How many rows does this return?", f"SELECT * FROM customers c\n{'LEFT JOIN' if left else 'JOIN'} orders o ON o.customer_id = c.id", f"{r}", [f"{s if left else s + 1}", f"{s + c + 1}", f"{s + 2 * c + 2}"],
                  "One row per matching pair" + (", plus one row for the customer without orders." if left else ". The customer without orders is dropped."))
@mcq_t("joins")
def m_fan(rng):
    a, b = rng.sample(range(20, 120, 10), 2); k = rng.randint(2, 4)
    return finish(rng, "m_fan", f"Orders 1 and 2 are worth {a} and {b}. Order 1 has {k} rows in `deliveries`, order 2 has one. What does this return?", "SELECT SUM(o.amount) FROM orders o\nJOIN deliveries d ON d.order_id = o.id", f"{a * k + b}", [f"{a + b}", f"{(a + b) * k}", f"{(a + b) * (k + 1)}"], f"Order 1 is repeated {k} times by the join, so its amount is added {k} times.")
@mcq_t("joins")
def m_where_on(rng):
    m = rng.choice(["March", "2026", "last week"])
    return finish(rng, "m_where_on", f"You want all customers, each with only their orders from {m}. Where does the date condition go?", "SELECT ... FROM customers c LEFT JOIN orders o ON ...", "In ON, as part of the match", ["In WHERE, after the join", "In HAVING, after grouping", "In ORDER BY, at the end"], "In WHERE it removes the customers whose order columns are NULL.")
@mcq_t("joins")
def m_anti(rng):
    a, b = rng.choice([("customers", "orders"), ("patients", "appointments"), ("products", "reviews"), ("students", "results")])
    return finish(rng, "m_anti", f"How do you find {a} with no {b}?", "", f"LEFT JOIN {b}, keep rows where the {b} id IS NULL", [f"JOIN {b}, keep rows where the {b} id IS NULL", f"LEFT JOIN {b}, keep rows where the {b} id = NULL", f"JOIN {b} and add DISTINCT to the list of {a} found"], "Only a left join keeps the unmatched rows, and only IS NULL can find them.")
@mcq_t("ctes")
def m_order(rng):
    a, b, w = rng.choice([("WHERE", "GROUP BY", ["HAVING", "SELECT", "ORDER BY"]), ("GROUP BY", "HAVING", ["SELECT", "ORDER BY", "LIMIT"]), ("SELECT", "ORDER BY", ["WHERE", "GROUP BY", "HAVING"]), ("HAVING", "SELECT", ["WHERE", "GROUP BY", "FROM"])])
    return finish(rng, "m_order", f"In the order a query is evaluated, what comes directly after **{a}**, if all clauses are used?", "", b, w, "FROM, WHERE, GROUP BY, HAVING, SELECT, ORDER BY, LIMIT.")
@mcq_t("ctes")
def m_cte(rng):
    n = rng.choice(["spend", "totals", "per_customer"])
    return finish(rng, "m_cte", f"How long does `{n}` exist?", f"WITH {n} AS (SELECT customer_id, SUM(amount) AS s FROM orders GROUP BY customer_id)\nSELECT * FROM {n} WHERE s > 100", "Only while this query runs", ["Until the connection closes", "Permanently, as a new table", "Until the orders table changes"], "A CTE is a named step inside one query. Nothing is saved.")
@mcq_t("ctes")
def m_inject(rng):
    w = rng.choice(["name", "city", "email address"])
    return finish(rng, "m_inject", f"A web form sends a {w} that your Python code must search for. What is the safe way?", "", "con.execute(\"... WHERE v = ?\", (value,))", ["con.execute(f\"... WHERE v = '{value}'\")", "con.execute(\"... WHERE v = '\" + value + \"'\")", "con.execute(\"... WHERE v = '%s'\" % value)"], "A parameter is never read as SQL. The other three paste the text into the query.")
@mcq_t("windows")
def m_rank(rng):
    top = rng.randint(80, 99); t = top - rng.randint(3, 8); v = [top, t, t, t - rng.randint(2, 9)]
    f = rng.choice(["ROW_NUMBER", "RANK", "DENSE_RANK"]); al = {"ROW_NUMBER": "1, 2, 3, 4", "RANK": "1, 2, 2, 4", "DENSE_RANK": "1, 2, 2, 3"}
    return finish(rng, "m_rank", f"Scores are {', '.join(map(str, v))}. What does {f}() give, highest first?", f"SELECT x, {f}() OVER (ORDER BY x DESC) FROM t", al[f], [x for x in list(al.values()) + ["1, 3, 3, 4"] if x != al[f]], "ROW_NUMBER never repeats; RANK leaves a gap after ties; DENSE_RANK does not.")
@mcq_t("windows")
def m_over(rng):
    n = rng.randint(20, 90) * 10; g = rng.randint(3, 9)
    return finish(rng, "m_over", f"{n} orders belong to {g} cities. How many rows does this return?", "SELECT id, AVG(amount) OVER (PARTITION BY city) FROM orders", f"{n}", [f"{g}", "1", f"{n + g}"], "A window function keeps every row and adds a column.")
@mcq_t("windows")
def m_running(rng):
    v = [rng.randint(2, 9) * 10 for _ in range(4)]; r = [sum(v[:i + 1]) for i in range(4)]; j = lambda x: ", ".join(map(str, x))
    return finish(rng, "m_running", f"Months 1 to 4 have revenue {j(v)}. What does the new column hold?", "SELECT month, SUM(revenue) OVER (ORDER BY month) FROM t", j(r), [j([r[-1]] * 4), j(["NULL"] + v[:3]), j([r[-1] - x for x in [0] + r[:3]])], "With ORDER BY inside OVER, SUM adds up everything to the current row.")
@mcq_t("windows")
def m_filter(rng):
    return finish(rng, "m_filter", "Why does this query fail?", "SELECT id, ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY day DESC) AS rn\nFROM orders\nWHERE ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY day DESC) = 1", "Window functions are computed after WHERE", ["ROW_NUMBER needs a column name inside its brackets", "PARTITION BY and ORDER BY cannot be used together", "ROW_NUMBER starts at 0, so no row is equal to 1"], "Create the number in a CTE, then filter it in the next step.")

# ---------------- coding ----------------
@code_t("select")
def k_filter(rng):
    s = db(rng); c = rng.choice(["vitamins", "diabetes", "skin"])
    return sqltask("k_filter", "Filter and sort", f"Return `id` and `day` of all orders in the category `{c}`, newest first. Break ties by the larger id.", s, f"SELECT id, day FROM orders WHERE category = '{c}' ORDER BY day DESC, id DESC", "WHERE category = '...' ORDER BY day DESC, id DESC")
@code_t("select")
def k_notcity(rng):
    s = db(rng); c = rng.choice(["Lahore", "Karachi", "Multan"])
    return sqltask("k_notcity", "Everyone outside one city", f"Return `name` and the city, with `unknown` when it is NULL, for every customer **not known to live in {c}**. Customers with a missing city must be included. Sort by name.", s, f"SELECT name, COALESCE(city, 'unknown') FROM customers WHERE city <> '{c}' OR city IS NULL ORDER BY name", "city <> '...' OR city IS NULL, and COALESCE(city, 'unknown')")
@code_t("select")
def k_case(rng):
    s = db(rng); a = rng.randint(55, 70); b = rng.randint(25, 45)
    return sqltask("k_case", "Label each order", f"Return `id` and a label: `missing` if amount is NULL, `large` from {a} up, `medium` from {b} up, otherwise `small`. Sort by id.", s, f"SELECT id, CASE WHEN amount IS NULL THEN 'missing' WHEN amount >= {a} THEN 'large' WHEN amount >= {b} THEN 'medium' ELSE 'small' END AS label FROM orders ORDER BY id", "CASE WHEN amount IS NULL THEN ... WHEN ... THEN ... ELSE ... END")
@code_t("groups")
def k_cat(rng):
    return sqltask("k_cat", "Orders and revenue by category", "Return category, the number of orders (all rows) and the total amount, with missing amounts counted as 0. Sort by category.", db(rng), "SELECT category, COUNT(*), SUM(COALESCE(amount, 0)) FROM orders GROUP BY category ORDER BY category", "GROUP BY category with COUNT(*) and SUM(COALESCE(amount, 0))")
@code_t("groups")
def k_having(rng):
    return sqltask("k_having", "Repeat customers", "Return `customer_id` and the number of orders for customers with **at least two** orders. Sort by customer_id.", db(rng), "SELECT customer_id, COUNT(*) FROM orders GROUP BY customer_id HAVING COUNT(*) >= 2 ORDER BY customer_id", "HAVING COUNT(*) >= 2")
@code_t("groups")
def k_share(rng):
    c = rng.choice(["vitamins", "diabetes", "skin"])
    return sqltask("k_share", "A share per month", f"Return the month (`YYYY-MM`) and the share of its orders in the category `{c}`, rounded to 2. Sort by month.", db(rng), f"SELECT strftime('%Y-%m', day) AS month, ROUND(AVG(CASE WHEN category = '{c}' THEN 1.0 ELSE 0 END), 2) FROM orders GROUP BY month ORDER BY month", "AVG(CASE WHEN category = '...' THEN 1.0 ELSE 0 END)")
@code_t("joins")
def k_left(rng):
    return sqltask("k_left", "Orders per customer, zeros included", "Return each customer's `name` and number of orders. Customers with no orders must show 0. Sort by name.", db(rng), "SELECT c.name, COUNT(o.id) FROM customers c LEFT JOIN orders o ON o.customer_id = c.id GROUP BY c.id, c.name ORDER BY c.name", "LEFT JOIN, then COUNT(o.id)")
@code_t("joins")
def k_anti(rng):
    return sqltask("k_anti", "Customers who never ordered", "Return the `name` of every customer without any order, sorted by name.", db(rng), "SELECT c.name FROM customers c LEFT JOIN orders o ON o.customer_id = c.id WHERE o.id IS NULL ORDER BY c.name", "LEFT JOIN orders, then WHERE o.id IS NULL")
@code_t("joins")
def k_on(rng):
    m = rng.choice([1, 2, 3])
    return sqltask("k_on", "All customers, one month's orders", f"Return each customer's `name` and the number of orders in month `2026-0{m}`. Every customer must appear, with 0 if there were none. Sort by name.", db(rng), f"SELECT c.name, COUNT(o.id) FROM customers c LEFT JOIN orders o ON o.customer_id = c.id AND strftime('%Y-%m', o.day) = '2026-0{m}' GROUP BY c.id, c.name ORDER BY c.name", "Put the month condition in ON, not in WHERE")
@code_t("joins")
def k_fanout(rng):
    n = rng.randint(3, 5); od = [(i + 1, rng.choice(["Lahore", "Karachi"]), rng.randint(2, 15) * 10) for i in range(n)]; dl = [(i + 1, a) for i in range(n) for a in range(1, (3 if i == 0 else rng.randint(1, 3)) + 1)]
    s = f"CREATE TABLE orders (id INTEGER, city TEXT, amount INTEGER);\nINSERT INTO orders VALUES {rows(od)};\nCREATE TABLE deliveries (order_id INTEGER, attempt INTEGER);\nINSERT INTO deliveries VALUES {rows(dl)};"
    return sqltask("k_fanout", "Revenue without double counting", "Orders can have several delivery attempts. Return `city`, total amount and total attempts per city, with each order's amount counted **once**. Sort by city.", s, "WITH d AS (SELECT order_id, COUNT(*) AS n FROM deliveries GROUP BY order_id) SELECT o.city, SUM(o.amount), SUM(d.n) FROM orders o JOIN d ON d.order_id = o.id GROUP BY o.city ORDER BY o.city", "First group deliveries to one row per order, then join")
@code_t("ctes")
def k_above(rng):
    return sqltask("k_above", "Above-average customers", "Total the amounts per customer, then return `customer_id` and the total for customers above the **average of those totals**. Largest total first, ties by customer_id.", db(rng, False), "WITH spend AS (SELECT customer_id, SUM(amount) AS spent FROM orders GROUP BY customer_id) SELECT customer_id, spent FROM spend WHERE spent > (SELECT AVG(spent) FROM spend) ORDER BY spent DESC, customer_id", "WITH spend AS (...) SELECT ... WHERE spent > (SELECT AVG(spent) FROM spend)")
@code_t("ctes")
def k_first(rng):
    return sqltask("k_first", "New customers per month", "Find each customer's first order day, then return the month (`YYYY-MM`) and the number of customers whose first order was in it. Sort by month.", db(rng), "WITH f AS (SELECT customer_id, MIN(day) AS d FROM orders GROUP BY customer_id) SELECT strftime('%Y-%m', d) AS month, COUNT(*) FROM f GROUP BY month ORDER BY month", "First CTE: MIN(day) per customer")
@code_t("ctes")
def k_param(rng):
    s = db(rng); x = rng.randint(20, 40); sql = "SELECT id FROM orders WHERE category = ? AND amount >= ? ORDER BY id"; c = rng.choice(["vitamins", "diabetes", "skin"])
    con = _sq.connect(":memory:"); con.executescript(s); f = lambda c, v: [list(r) for r in con.execute(sql, (c, v)).fetchall()]
    ck = [[f"[list(r) for r in find({a!r}, {v})]", f(a, v), "The rows are not right."] for a, v in ((c, x), ("skin", 0), ("diabetes", 0))]; ck.append(["[list(r) for r in find(\"x' OR '1'='1\", 0)]", [], "Unsafe: the typed text changed the query. Use ? placeholders."])
    return task("k_param", "A safe search", "Write `find(category, least)`. It returns the rows (`fetchall()`) with the `id` of orders in that category with an amount of at least `least`, sorted by id. Use `?` placeholders.", setup(s), "def find(category, least):\n    pass", ck, "con.execute(\"... category = ? AND amount >= ?\", (category, least))", f"def find(category, least):\n    return con.execute(\"{sql}\", (category, least)).fetchall()")
@code_t("windows")
def k_top(rng):
    return sqltask("k_top", "Each customer's largest order", "Return `customer_id`, `id` and `amount` of each customer's largest recorded order. Sort by customer_id.", db(rng), "WITH r AS (SELECT customer_id, id, amount, ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY amount DESC) AS rn FROM orders WHERE amount IS NOT NULL) SELECT customer_id, id, amount FROM r WHERE rn = 1 ORDER BY customer_id", "ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY amount DESC) in a CTE")
@code_t("windows")
def k_run(rng):
    return sqltask("k_run", "Running revenue", "Return `id`, `amount` and the running total of amount in order of id.", db(rng, False), "SELECT id, amount, SUM(amount) OVER (ORDER BY id) FROM orders ORDER BY id", "SUM(amount) OVER (ORDER BY id)")
@code_t("windows")
def k_lag(rng):
    return sqltask("k_lag", "Change from the month before", "Return the month (`YYYY-MM`), its total amount, and the change from the previous month (NULL for the first). Sort by month.", db(rng, False), "WITH m AS (SELECT strftime('%Y-%m', day) AS month, SUM(amount) AS rev FROM orders GROUP BY month) SELECT month, rev, rev - LAG(rev) OVER (ORDER BY month) FROM m ORDER BY month", "rev - LAG(rev) OVER (ORDER BY month)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
