=== why | Three teams, three revenues
An online shop for garden tools holds a Monday meeting. Marketing says that revenue on the first day of the sale was 430 euros. Finance says 320. The web team says 350. They use the same table.

```python
import pandas as pd
raw = pd.DataFrame({
    "order_id": ["A1", "A2", "A2", "A3", "A4", "A5"],
    "status":   ["paid", "paid", "paid", "cancelled", "Paid ", "paid"],
    "amount":   [120, 80, 80, 50, 60, 40]})
print("marketing, all rows:        ", raw["amount"].sum())
print("finance, status is 'paid':  ", raw.loc[raw["status"] == "paid", "amount"].sum())
print("web team, copies removed:   ", raw.drop_duplicates()["amount"].sum())

clean = raw.drop_duplicates()
paid = clean["status"].str.strip().str.lower() == "paid"
print("all rules together:         ", clean.loc[paid, "amount"].sum())
```

Each team knew one part of the truth. Marketing forgot that A3 was cancelled. Finance missed A4, because its status is written `"Paid "` with a space, and counted A2 twice. The web team removed the copy but kept the cancelled order.

The data in this lesson is invented and tiny, so you can check it by eye. With two million rows you cannot. The solution is **one clean table that all teams use**, built by code, tested every night and written down.

Building that table is **analytics engineering**. In lesson 2 you cleaned a data set once, for one question. Here you build something that must be right again tomorrow, when you are not looking.

!def Analytics engineering | The work of turning raw data into clean, tested and documented tables that many people can use.

?check | Why did the three teams report different revenues? | One team added up the numbers wrongly | The database gave each user a different answer | Each team applied its own rules to the same table | The teams looked at different days, because the sale began later for some of them | 2 | Each team handled copies, cancelled orders and spelling in its own way.

=== layers | Raw, staging and marts
Data teams prepare a table in three steps, called **layers**:

| Layer | What it holds | Rule |
|---|---|---|
| **raw** | the data exactly as it arrived | never edit it |
| **staging** | a clean copy of each raw table | clean only, do not combine |
| **marts** | finished tables, such as orders or customers | join and apply business rules here |

Why keep raw data that you know is wrong? Because one day your cleaning rule will be wrong too. If raw is untouched, you correct the rule and build everything again.

Why have staging? So that each cleaning rule is written **once**. If five reports each repair the same spelling, one of them will forget.

!def Staging table | A cleaned copy of one raw table: correct types, consistent spelling, one row per record.

!def Mart | A finished table, or a group of tables, for people who answer business questions.

?check | An amount in the raw table is clearly wrong. What should you do? | Leave raw as it is and handle it in staging | Correct the value in the raw table | Delete the row from raw, then load it again | Correct it in each report, because every report has its own readers | 0 | Raw is the record of what arrived. A rule in staging is visible and can be changed later.

---
Here is a staging step as a function. Raw values are often all text.

```python
import pandas as pd
raw = pd.DataFrame({
    "order_id": [" a1", "A2", "A2", "A3", "A4"],
    "day": ["2026-03-01", "2026-03-01", "2026-03-01", "2026-03-02", "2026-03-02"],
    "status": ["PAID", "pending", "paid", "Cancelled", "paid "],
    "amount": ["120.00", "80.00", "80.00", "50.00", "n/a"],
    "loaded_at": ["2026-03-01 23:00", "2026-03-01 23:00", "2026-03-02 23:00",
                  "2026-03-02 23:00", "2026-03-02 23:00"]})

def stage_orders(raw):
    s = raw.copy()
    s["order_id"] = s["order_id"].str.strip().str.upper()
    s["status"] = s["status"].str.strip().str.lower()
    s["amount"] = pd.to_numeric(s["amount"], errors="coerce")     # unreadable becomes NaN
    s = s.sort_values("loaded_at", kind="stable").drop_duplicates("order_id", keep="last")
    return s.sort_values("order_id").reset_index(drop=True)

print(stage_orders(raw).drop(columns="loaded_at"))
```

Order A2 arrived twice: first as pending, then as paid. These are two **versions** of one order, so staging keeps the newest. The column `loaded_at` says when each row arrived.

The amount of A4 could not be read. The function does not write 0. It leaves the value missing, and a test will report it later.

```anim From raw to mart, one step at a time
r = pd.DataFrame({"order": [" a1", "A2", "A2", "A3"], "status": ["PAID", "pending", "paid", "Cancelled"], "amount": ["120.00", "80.00", "80.00", "50.00"], "loaded": ["1 Mar", "1 Mar", "2 Mar", "2 Mar"]})
F("Raw: every value is text. A2 is there twice, and the spelling is mixed.", T("raw_orders"), P("raw", r, hl=[(0, 0), (0, 1), (3, 1), (1, 0), (2, 0)]))
s = r.copy(); s["order"] = s["order"].str.strip().str.upper(); s["status"] = s.status.str.lower(); s["amount"] = [120, 80, 80, 50]
F("Staging, first step: clean the text and turn amounts into numbers.", T("strip, upper, lower, to_numeric"), P("cleaned", s, hl=[(0, 0), (0, 1), (3, 1)]))
F("Staging, second step: keep the newest version of each order. The older A2 goes.", T("sort by loaded, keep last"), P("cleaned", s, ghost=[(1, 0), (1, 1), (1, 2), (1, 3)], mark=[(2, 0), (2, 1), (2, 2), (2, 3)]))
k = s.drop(index=1).reset_index(drop=True)
F("The staging table has one row per order.", T("stg_orders"), P("staging", k))
F("The mart applies the business rule: only paid orders are revenue. 120 + 80 = 200.", T("status == 'paid'"), P("staging", k, hl=[(0, 2), (1, 2)], ghost=[(2, 0), (2, 1), (2, 2), (2, 3)]), O("→"), P("revenue", 200, mark=True))
```

?check | An order appears twice in raw: first "pending", then "paid" one day later. What should staging keep? | Both rows, because raw had both | The first version | Neither row, because an order that appears twice cannot be trusted | The version that arrived last | 3 | They are two versions of one order. The newest one describes the order as it is now.

---
A nightly load will sometimes stop halfway, and someone will start it again. What happens then?

```python
import sqlite3
con = sqlite3.connect(":memory:")
con.execute("CREATE TABLE added (day TEXT, order_id TEXT, amount REAL NOT NULL)")
con.execute("CREATE TABLE replaced (day TEXT, order_id TEXT, amount REAL NOT NULL)")
batch = [("2026-03-01", "A1", 120), ("2026-03-01", "A2", 80)]

def append(rows):
    with con:
        con.executemany("INSERT INTO added VALUES (?, ?, ?)", rows)

def replace_day(day, rows):
    with con:                                   # all of it happens, or none of it
        con.execute("DELETE FROM replaced WHERE day = ?", (day,))
        con.executemany("INSERT INTO replaced VALUES (?, ?, ?)", rows)

total = lambda t: con.execute(f"SELECT SUM(amount) FROM {t}").fetchone()[0]
for run in [1, 2]:
    append(batch); replace_day("2026-03-01", batch)
    print(f"after run {run}: append {total('added')}, replace the day {total('replaced')}")

try:
    replace_day("2026-03-01", [("2026-03-01", "A1", 120), ("2026-03-01", "A2", None)])
except sqlite3.IntegrityError as e:
    print("a bad batch stops:", e)
print("the old rows are still there:", total("replaced"))
```

The appending load doubles the revenue when it runs twice. The second load deletes the day and writes it again, so one run or ten runs give the same result. Such a step is called **idempotent**.

`with con:` puts the delete and the insert in one **transaction**. When the bad batch fails, the delete is undone as well.

!def Idempotent | A step that gives the same final result whether it runs once or many times with the same input. You can repeat a failed load without fear.

!def Transaction | A group of database changes that succeed together or fail together.

?check | A load inserts 500 new rows, fails at the end, and is started again. What is the likely problem? | The second run is slower | The 500 rows may be in the table twice | The table has no rows for that day | The second run takes the rows of another day instead | 1 | A plain insert is not idempotent. Repeating it can repeat the rows.

---
Two hidden things also make a repeated run differ:

- **The clock.** A rule such as "the last 30 days" that asks the computer for today's date gives another result tomorrow. Pass the date in, for example `build(run_date)`.
- **An undecided order.** "Keep the last row" means nothing if two rows have the same `loaded_at`. Use a second column to decide ties.

Many teams manage these steps with a tool called **dbt** (data build tool). Each table is one file with one SQL `SELECT`, called a *model*. Instead of a table name you write `ref('stg_orders')`, so dbt knows what to build first. It builds the tables, runs the tests and makes documentation pages.

?check | Which transform gives the same table when you repeat it next month? | One that receives the run date as an argument | One that uses today's date to find the last 30 days | One that adds its rows to the end | One that keeps any row when two versions arrived together | 0 | With the date as an input, the same input gives the same result.

---
drill | layers

=== model | Facts, dimensions and history
Almost every business question has the form *how much of something, by something*: revenue **by** city, visits **by** doctor. So a mart has two kinds of tables:

- A **fact table** holds events and their numbers: one row for each order, visit or payment. It grows every day.
- A **dimension table** describes the customers, products or places. You group and filter by its columns.

Before you create a fact table, finish this sentence: **"One row is one ..."** That is the **grain**. "One order" and "one product in one order" give two different tables, with different safe sums.

!def Fact table and dimension table | A fact table holds events or measurements: numbers, and keys that point to the dimensions. A dimension table describes one kind of thing, such as customers.

!def Grain | What exactly one row of a table stands for, for example "one product in one order". It decides which columns identify a row and what you may add up.

?check | A table has the columns order_id, product_id, quantity. Order 7 has three products and three rows. What is the grain? | One row is one order | One row is one product | One row is one product in one order | One row is one customer, since an order belongs to one customer | 2 | Order 7 has three rows, so a row cannot be a whole order.

---
Suppose one wide table repeats the customer's city on every row. If one row is corrected and another is not, you have two truths. So split it.

```python
import pandas as pd
wide = pd.DataFrame({
    "order_id": ["A1", "A1", "A2", "A3"],
    "line": [1, 2, 1, 1],
    "customer_id": ["C1", "C1", "C2", "C1"],
    "city": ["Leeds", "Leeds", "York", "Leeds"],
    "amount": [70, 50, 80, 40]})
print("rows sharing order_id:         ", wide.duplicated(["order_id"], keep=False).sum())
print("rows sharing order_id and line:", wide.duplicated(["order_id", "line"], keep=False).sum())

dim = wide[["customer_id", "city"]].drop_duplicates().reset_index(drop=True)
dim.insert(0, "customer_key", dim.index + 1)
fact = wide.merge(dim, on=["customer_id", "city"], validate="many_to_one")
fact = fact[["order_id", "line", "customer_key", "amount"]]
print(dim, fact, sep="\n\n")
print()
print(fact.merge(dim, on="customer_key").groupby("city")["amount"].sum())
```

The first two lines test the grain. Two rows share an order number, but none share order **and** line. The grain is "one line of one order".

`customer_key` is a **surrogate key**: a number made by the mart. The next page shows why the shop's own `customer_id` is not enough. `validate="many_to_one"` stops with an error if a key is repeated in the right table, which prevents the repeated rows of lesson 8.

!def Surrogate key | A key that the mart creates itself, usually a simple number. It identifies one row of a dimension.

With the fact in the middle and the dimensions around it, the picture looks like a star:

```figure A star schema: numbers in the middle, descriptions around them
from matplotlib.patches import Rectangle as R
fig, ax = plt.subplots(figsize=(6, 4.1)); ax.set_xlim(0, 10); ax.set_ylim(0, 8.3); ax.axis("off")
def box(x, y, name, cols, fact=False):
    h = .75 + .52 * len(cols); ax.add_patch(R((x, y - h), 3, h, fc="#EAF0FF" if fact else "white", ec="#2F5BD3" if fact else "#8A92A6", lw=1.4, zorder=2))
    ax.add_patch(R((x, y - .7), 3, .7, fc="#2F5BD3" if fact else "#16171B", ec="none", zorder=3)); ax.text(x + 1.5, y - .36, name, color="white", fontsize=9.5, weight="bold", ha="center", va="center", zorder=4)
    for i, c in enumerate(cols): ax.text(x + .18, y - 1 - .52 * i, c, fontsize=9, va="center", zorder=4, color="#2F5BD3" if c.endswith("_key") else "#16171B")
for a, b in [((3, 6.8), (3.5, 5.2)), ((7, 6.8), (6.5, 5.2)), ((3, 2), (3.5, 3.4)), ((7, 2), (6.5, 3.4))]: ax.plot(*zip(a, b), color="#8A92A6", lw=1.4, zorder=1)
box(3.5, 6, "fct_order_lines", ["customer_key", "product_key", "date_key", "shop_key", "quantity", "amount"], True)
box(0, 8.2, "dim_customer", ["customer_key", "name", "city"]); box(7, 8.2, "dim_product", ["product_key", "name", "category"])
box(0, 2.6, "dim_date", ["date_key", "weekday", "month"]); box(7, 2.6, "dim_shop", ["shop_key", "name", "region"])
```

Each fact row matches one row in each dimension, so a join cannot repeat it. That is why this **star schema** is popular: sums stay right.

Do not lose facts without a match. An order without a known customer is still revenue. Give the dimension a row with key 0 and the name "unknown", and point such orders to it.

!def Star schema | A fact table in the middle with dimension tables around it. Each fact row points to exactly one row in each dimension.

?check | Orders without a known customer point to a row called "unknown". Why? | It hides the problem from managers | They stay in the total, and you see how many there are | It makes the table smaller | It lets the database guess the most likely customer from other columns | 1 | Without that row, an inner join would drop the orders and revenue would be too low.

---
Customers change. C1 lived in Leeds and moved to York on 15 March. Where does her February order belong in a report by city?

- **Type 1: overwrite.** The table keeps only the current city. Her old orders move to York too, so an old report changes.
- **Type 2: add a row.** The table keeps both versions with their dates. The February order stays in Leeds.

```anim A customer moves: type 2 keeps both truths
c = ["key", "customer", "city", "valid_from", "valid_to"]
a = pd.DataFrame([[1, "C1", "Leeds", "2026-01-01", "9999-12-31"]], columns=c)
F("One customer, one row. The date 9999-12-31 means: still true.", T("dim_customer"), P("dimension", a))
F("On 15 March she moves. Type 1 would overwrite the city, and nobody could see that she ever lived in Leeds.", T("type 1: city = 'York'"), P("dimension", a.assign(city="York"), hl=[(0, 2)]))
b = a.assign(valid_to="2026-03-15")
F("Type 2 does not overwrite. First, close the old row on the day of the change.", T("valid_to = '2026-03-15'"), P("dimension", b, hl=[(0, 4)]))
d = pd.concat([b, pd.DataFrame([[2, "C1", "York", "2026-03-15", "9999-12-31"]], columns=c)], ignore_index=True)
F("Then add a new row with a new key. The customer number is the same.", T("customer_key = 2"), P("dimension", d, mark=[(1, 0), (1, 1), (1, 2), (1, 3), (1, 4)]))
F("Each order points to the version that was true on its day.", T("valid_from <= day < valid_to"), P("orders", pd.DataFrame({"order": ["A1", "A2"], "day": ["2026-02-10", "2026-03-20"], "key": [1, 2]}), mark=[(0, 2), (1, 2)]), O("→"), P("city", pd.DataFrame({"city": ["Leeds", "York"]}, index=[1, 2]), mark=[(0, 0), (1, 0)]))
```

C1 now has two rows, so `customer_id` no longer identifies one row. That is why the mart needs its own key.

If a name was only misspelt, the old value was never true. Then overwrite it.

!def Slowly changing dimension (type 2) | A dimension that keeps history. When a value changes, the old row gets an end date and a new row with a new key begins. Type 1 overwrites instead.

?check | A name was typed as "Smiht" and is corrected to "Smith". Which treatment fits? | Type 2, so that both names are kept with dates | A new customer number for the corrected name | No change, because a dimension must stay as it was built | Type 1, because the old value was never true | 3 | History is for values that were once true. A typing error was not.

---
Joining to a type 2 dimension needs the date as well. This is a **point-in-time join**: each event gets the version that was true on its day.

```python
import pandas as pd
END = "9999-12-31"
dim = pd.DataFrame({
    "customer_key": [1, 2, 3], "customer_id": ["C1", "C1", "C2"], "city": ["Leeds", "York", "York"],
    "valid_from": ["2026-01-01", "2026-03-15", "2026-01-01"], "valid_to": ["2026-03-15", END, END]})
orders = pd.DataFrame({"order_id": ["A1", "A2", "A3"], "customer_id": ["C1", "C1", "C2"],
                       "day": ["2026-02-10", "2026-03-15", "2026-03-20"], "amount": [100, 60, 40]})

pairs = orders.merge(dim, on="customer_id")
print("customer only:", len(pairs), "rows, sum", pairs["amount"].sum())
right = pairs[(pairs["valid_from"] <= pairs["day"]) & (pairs["day"] < pairs["valid_to"])]
print("with the date:", len(right), "rows, sum", right["amount"].sum())
print("city at the time:", right.groupby("city")["amount"].sum().to_dict())
now = orders.merge(dim[dim["valid_to"] == END], on="customer_id")
print("city today:      ", now.groupby("city")["amount"].sum().to_dict())
```

A join on the customer alone matches both versions, so the orders of C1 count twice: 360, where the truth is 200. With the dates, each order finds one version.

Look at the signs: `valid_from <= day`, but `day < valid_to`. Order A2 was placed on the day of the move and matches only the new row. With `<=` on both sides it would match both. Dates written as `YYYY-MM-DD` sort correctly as text, so you can compare them directly.

"Which city earned the money?" needs the city at the time. "Where do our buyers live now?" needs the city today.

?check | A type 2 table is joined on customer_id only. What goes wrong? | Customers with one version disappear | Every order gets the first version | Orders of customers with several versions are repeated | Nothing, because the surrogate key makes sure that each order is used once | 2 | The customer number matches every version. The date must choose one of them.

---
drill | model

=== tests | Tests that find bad rows first
Who finds the mistakes in your data? If the answer is "a manager, in a meeting", you need tests. A **data test** is a rule that code checks after each load. Write it as a query that **returns the bad rows**. No rows means that the test passed.

Four tests cover many common problems:

| Test | Question |
|---|---|
| **unique** | is a key ever repeated? |
| **not null** | is a needed value missing? |
| **accepted values** | is there a value we do not know? |
| **relationships** | does every key exist in the other table? |

```python
import sqlite3
con = sqlite3.connect(":memory:")
con.executescript("""
CREATE TABLE customers (id TEXT);
INSERT INTO customers VALUES ('C1'), ('C2');
CREATE TABLE orders (order_id TEXT, customer_id TEXT, status TEXT, amount REAL);
INSERT INTO orders VALUES ('A1', 'C1', 'paid', 120), ('A2', 'C2', 'paid', 80), ('A2', 'C2', 'paid', 80),
  ('A3', 'C9', 'cancelled', 50), ('A4', 'C1', 'payed', NULL);
""")
TESTS = {
    "unique":          "SELECT order_id FROM orders GROUP BY order_id HAVING COUNT(*) > 1",
    "not null":        "SELECT order_id FROM orders WHERE amount IS NULL",
    "accepted values": "SELECT status FROM orders WHERE status NOT IN ('pending', 'paid', 'cancelled')",
    "relationships":   """SELECT o.customer_id FROM orders o LEFT JOIN customers c
                          ON c.id = o.customer_id WHERE c.id IS NULL"""}
for name, query in TESTS.items():
    bad = [row[0] for row in con.execute(query)]
    print(f"{name:16}", "pass" if not bad else f"FAIL {bad}")
```

All four tests fail, and each names its cause: the repeated order A2, the missing amount of A4, the misspelt status "payed" and the customer C9 that does not exist.

!def Data test | A rule about a table that is checked automatically, usually after each load. Often it is a query that returns the rows breaking the rule.

?check | A test query for unique order numbers returns two rows. What does this mean? | Two order numbers are repeated | The test passed for two orders | The table has only two orders | The table must be loaded again until it returns as many rows as it holds | 0 | The query lists what breaks the rule: here, order numbers that occur more than once.

---
The dangerous kind of test is one that **always passes**:

```python
import sqlite3
con = sqlite3.connect(":memory:")
con.executescript("""
CREATE TABLE customers (id TEXT);
CREATE TABLE orders (order_id TEXT, customer_id TEXT);
INSERT INTO customers VALUES ('C1'), ('C2');
INSERT INTO orders VALUES ('A1', 'C1'), ('A3', 'C9');
""")
a = "SELECT order_id FROM orders WHERE customer_id NOT IN (SELECT id FROM customers)"
b = """SELECT order_id FROM orders o WHERE NOT EXISTS
       (SELECT 1 FROM customers c WHERE c.id = o.customer_id)"""
print("NOT IN:    ", con.execute(a).fetchall(), " NOT EXISTS:", con.execute(b).fetchall())
con.execute("INSERT INTO customers VALUES (NULL)")
print("now with one empty customer number in the list")
print("NOT IN:    ", con.execute(a).fetchall(), "         NOT EXISTS:", con.execute(b).fetchall())
```

One empty customer number is enough, and the first test never finds anything again. As you saw in lesson 8, a comparison with NULL is unknown, so "C9 is not in this list" becomes unknown too. Use `NOT EXISTS` or a left join.

So **break it on purpose**: put one bad row into a copy of the data and see whether the test fails.

Test your **code** as well. Make a tiny input with the difficult cases, write down the output you expect, and compare. This is a **unit test**.

!def Unit test | A small check that code gives the expected output for a small input made by hand. It runs when the code changes. A data test runs when the data changes.

?check | You have written a new data test and it passes. What should you do next? | Turn it off, because the data is clean | Run it several more times | Write the same test in another language and compare the two every night | Add a bad row to a copy and see whether it fails | 3 | A test that cannot fail gives false safety.

---
All rows can be perfect while **rows are missing**. Two tests look at the whole table: **freshness** (how old is the newest row?) and **volume** (do we have about as many rows as usual?).

```python
import pandas as pd
now = pd.Timestamp("2026-03-16 09:00")

def freshness(newest, now, limit_hours):
    age = (now - pd.Timestamp(newest)).total_seconds() / 3600
    return f"{age:.1f} hours old:", "pass" if age <= limit_hours else "FAIL"

print("orders   ", *freshness("2026-03-16 02:10", now, 24))
print("customers", *freshness("2026-03-13 02:10", now, 24))

mondays = pd.Series([1040, 985, 1010, 1075, 990, 1022])      # rows on the last six Mondays
today = 431
usual = mondays.median()
print(f"rows today: {today}, usual: {usual:.0f}, ratio {today / usual:.2f}:",
      "pass" if 0.5 <= today / usual <= 1.5 else "FAIL")
```

The orders are fresh, but the customers are more than three days old. The volume test compares a Monday with other Mondays, because weekdays differ. It fails too. Its limits of 0.5 and 1.5 are a choice: start wide.

?check | Every row passes its tests, but the load has not run since Friday. Which test finds this? | Unique | Freshness | Accepted values | Relationships, because new orders have no customer yet | 1 | Only a test of the table's age sees that newer rows are absent.

---
The last test compares your table with an **independent source**, such as the daily totals from the bank. This is **reconciliation**.

```python
import pandas as pd
d = pd.DataFrame({
    "bank": [5200.00, 4810.50, 5034.00, 4990.00],
    "mart": [5200.00, 5210.50, 4634.00, 4989.00]},
    index=["1 Mar", "2 Mar", "3 Mar", "4 Mar"])
d["gap"] = d["mart"] - d["bank"]
d["gap %"] = (d["gap"] / d["bank"] * 100).round(2)
d["ok"] = d["gap %"].abs() <= 0.5
print(d)
t = d[["bank", "mart"]].sum()
print(f"all days together: gap {t['mart'] - t['bank']:.2f}, {(t['mart'] / t['bank'] - 1) * 100:.3f}%")
```

The total is almost perfect: one euro is missing out of about 20,000. But 2 March has 400 euros too much and 3 March 400 too little. Perhaps late-evening orders were put on the wrong day. **Errors can cancel out in a total, so compare by day, shop or country.**

One euro on 4 March may be rounding. That is why the test has a **tolerance**, here 0.5%.

!def Reconciliation | Comparing totals in your table with an independent source.

**What happens when a test fails?** Decide this in advance.

- **Error:** a number that people use would be wrong, for example because orders are repeated. Stop, keep yesterday's table and tell someone. Old data that is shown as old is better than new data that is wrong.
- **Warning:** something is odd, but the table is still useful, for example three missing postcodes. Continue and look at it this week.

?check | The monthly total in the mart equals the bank's total exactly. What do you know? | Single days can still be wrong | Every day must be correct | The bank uses the same code as you | The other tests can be removed, since an equal total proves the table | 0 | Too much on one day and too little on another can give a perfect total.

---
drill | tests

=== metrics | One definition for each number
Can two people still get different revenues from a clean mart? Yes, if each of them writes the formula. Lesson 12 showed how to **write down** a KPI. Here you put the definition **in code**, in one place, and every report calls it.

```python
import pandas as pd
orders = pd.DataFrame({
    "order_id": ["A1", "A2", "A3", "A4", "A5", "A6"],
    "month": ["Jan", "Jan", "Jan", "Feb", "Feb", "Feb"],
    "customer_id": ["C1", "C2", "C1", "C1", "C3", "C3"],
    "status": ["paid", "paid", "cancelled", "paid", "paid", "paid"],
    "amount": [120, 80, 50, 60, 40, 30]})

METRICS = {"revenue": ("amount", "sum"),              # column, and how to combine it
           "orders":  ("order_id", "nunique"),
           "buyers":  ("customer_id", "nunique")}

def metric(name, by=None):
    column, how = METRICS[name]
    paid = orders[orders["status"] == "paid"]         # the shared rule, written once
    return paid.groupby(by, sort=False)[column].agg(how) if by else paid[column].agg(how)

for name in METRICS:
    print(f"{name:8} total {metric(name):4}   by month {metric(name, 'month').to_dict()}")
print("average order value:", metric("revenue") / metric("orders"))
```

Such a layer of definitions is called a **semantic layer**. When a rule changes, you change one line and all reports agree.

!def Semantic layer | A place where each metric is defined once, in code. Reports ask for a metric by name and do not write the formula again.

?check | The company decides to leave gift cards out of revenue. Twelve reports show revenue. What is the best design? | Change the formula in all twelve reports | Ask readers to subtract gift cards | Change one definition that all reports share | Make a new report and let each manager choose between the two | 2 | With one definition, one change is enough, and no report can be forgotten.

---
Look again at the output. Revenue by month adds up to the total: 200 + 130 = 330. But **buyers do not**: 2 + 2 = 4, and there are only 3. Customer C1 bought in both months and was counted twice.

| Kind of measure | May be added over | Examples |
|---|---|---|
| **additive** | everything | revenue, quantity |
| **semi-additive** | shops or products, but **not time** | stock, occupied beds |
| **non-additive** | nothing | different customers, averages, rates |

Ten rakes in shop A and five in shop B make 15. But ten on Monday and ten on Tuesday are not 20. For stock over time, take the last value or the average.

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(4)
visits = pd.DataFrame({"day": np.repeat(np.arange(1, 8), 300), "user": rng.integers(0, 600, 2100)})
per_day = visits.groupby("day")["user"].nunique()
print("different users per day:", per_day.tolist())
print("sum of the seven days:  ", per_day.sum())
print("different users, week:  ", visits["user"].nunique())
```

```figure Adding daily users counts the same people again and again
rng = np.random.default_rng(4); v = pd.DataFrame({"day": np.repeat(np.arange(1, 8), 300), "user": rng.integers(0, 600, 2100)}); d = v.groupby("day")["user"].nunique()
seen = [v[v.day <= k]["user"].nunique() for k in range(1, 8)]; fig, ax = plt.subplots(figsize=(6, 3.3)); x = np.arange(1, 8)
ax.plot(x, d.cumsum(), color="#B42318", lw=2.2, marker="o", ms=4); ax.plot(x, seen, color="#2F5BD3", lw=2.2, marker="o", ms=4)
ax.text(6.8, d.sum() + 40, f"daily numbers added: {d.sum():,}", color="#B42318", fontsize=9.5, ha="right"); ax.text(7, seen[-1] + 110, f"different people: {seen[-1]}", color="#2F5BD3", fontsize=9.5, ha="right")
ax.set_ylim(0, 1950); ax.set_xlabel("days counted"); ax.set_ylabel("users"); ax.set_xticks(x)
```

This invented app has at most 600 users, but the added daily numbers say 1,664.

!def Additive measure | A measure whose parts can be added over every dimension to give the correct total, such as revenue. A semi-additive measure cannot be added over time.

?check | A hospital has 80 occupied beds on Monday and 90 on Tuesday. What is a correct summary? | 170 occupied beds in two days | An average of 85 occupied beds per day | 10 occupied beds, the difference | 170 patients, because each occupied bed has one patient | 1 | Beds may be added over wards but not over days. The same patient can be there on both days.

---
So when you **store** a summary, store the parts. For an average or a rate, keep the sum and the count, and divide at the end. For different customers, keep the customer level.

A join can also break an additive measure. The usual cause is **two grains in one table**:

```anim A delivery fee that grows with every line
o = pd.DataFrame({"order": ["A1", "A2"], "fee": [5, 5]}); l = pd.DataFrame({"order": ["A1", "A1", "A1", "A2"], "amount": [20, 10, 30, 40]})
F("Two orders with a fee of 5 euros each. Order A1 has three lines.", T("grain: one order   |   grain: one line"), P("orders", o), P("lines", l, hl=[(0, 0), (1, 0), (2, 0)]))
j = l.merge(o, on="order")
F("Join them. The fee belongs to the order, but now it stands on every line.", T("lines JOIN orders"), P("joined", j, hl=[(0, 2), (1, 2), (2, 2)]))
F("The line amounts still add up correctly: 100. So the table looks right.", T("SUM(amount)"), P("joined", j, mark=[(0, 1), (1, 1), (2, 1), (3, 1)]), O("→"), P("amount", int(j.amount.sum()), mark=True))
F("The fees add up to 20, but customers paid 10.", T("SUM(fee)"), P("joined", j, hl=[(0, 2), (1, 2), (2, 2), (3, 2)]), O("→"), P("fee", int(j.fee.sum()), hl=True))
g = l.groupby("order", as_index=False).amount.sum().merge(o, on="order")
F("Bring both to the same grain first: one row per order. Then both sums are right.", T("GROUP BY order, then JOIN"), P("per order", g), O("→"), P("totals", pd.DataFrame({"amount": [100], "fee": [10]}, index=["sum"]), mark=[(0, 0), (0, 1)]))
```

Half of this report is correct. A reader who checks the amounts will trust the fees too.

?check | A daily table is used for the monthly average order value. What should it store? | The daily average only | The daily average and the weekday | The daily average with the highest and the lowest order of the day | Daily revenue and the daily number of orders | 3 | Both parts can be added over days. Dividing the two sums gives the correct monthly average.

---
Two fact tables are worse. Orders and support tickets share a customer, but do not belong to each other.

```python
import pandas as pd
orders = pd.DataFrame({"customer": ["C1", "C1", "C2"], "amount": [100, 50, 80]})
tickets = pd.DataFrame({"customer": ["C1", "C1", "C1", "C2", "C3"], "cost": [5, 5, 5, 5, 5]})

direct = orders.merge(tickets, on="customer")
print("joined directly:", direct["amount"].sum(), "revenue,", direct["cost"].sum(), "costs,", len(direct), "rows")

a = orders.groupby("customer", as_index=False)["amount"].sum()
b = tickets.groupby("customer", as_index=False)["cost"].sum()
good = a.merge(b, on="customer", how="outer", validate="one_to_one").fillna(0)
print("true totals:    ", orders["amount"].sum(), "revenue,", tickets["cost"].sum(), "costs")
print(good)
```

Customer C1 has 2 orders and 3 tickets, so the join makes 2 × 3 = 6 rows, and **both** sums are wrong. The rule: **never join two fact tables directly.** Bring each to the same grain, here one row per customer, and then join.

The outer join matters too. C3 has a ticket but no order, and an inner join would lose that cost.

!def Fan-out join trap | Wrong totals that appear when a join repeats rows whose numbers are then added. Bring each table to the same grain before joining.

?check | A customer has 4 orders and 5 tickets. You join the two tables on the customer. How many rows does this customer get? | 9 | 5 | 20 | 4, because the orders table is on the left | 2 | Every order meets every ticket: 4 × 5. Any sum over these rows is too large.

---
drill | metrics

=== runs | Run it every night
The mart needs staging, and staging needs raw. If you build them in the wrong order, the mart uses yesterday's staging table and no error appears. These connections form a **dependency graph**.

```figure Who needs whom: build from left to right
from matplotlib.patches import FancyBboxPatch as B
fig, ax = plt.subplots(figsize=(6.4, 3.2)); ax.set_xlim(0, 12.2); ax.set_ylim(0, 6); ax.axis("off")
P = {"raw\norders": (1.1, 1.3), "raw\ncustomers": (1.1, 4.3), "stg\norders": (3.9, 1.3), "stg\ncustomers": (3.9, 4.3), "dim\ncustomer": (6.6, 4.3), "fct\norders": (8.4, 1.3), "revenue\nby day": (11.1, 1.3), "customer\nvalue": (11.1, 4.3)}
E = [("raw\norders", "stg\norders"), ("raw\ncustomers", "stg\ncustomers"), ("stg\ncustomers", "dim\ncustomer"), ("dim\ncustomer", "fct\norders"), ("stg\norders", "fct\norders"), ("fct\norders", "revenue\nby day"), ("fct\norders", "customer\nvalue"), ("dim\ncustomer", "customer\nvalue")]
for a, b in E:
    (x0, y0), (x1, y1) = P[a], P[b]; flat = y0 == y1; s = np.sign(y1 - y0)
    ax.annotate("", (x1 - 1, y1) if flat else (x1 - .3, y1 - .7 * s), (x0 + 1, y0) if flat else (x0 + .3, y0 + .7 * s), arrowprops=dict(arrowstyle="-|>", color="#8A92A6", lw=1.4, shrinkA=0, shrinkB=0))
bad = {"stg\ncustomers"}; skip = {"dim\ncustomer", "fct\norders", "revenue\nby day", "customer\nvalue"}
for k, (x, y) in P.items():
    c, e = ("#B42318", "#B42318") if k in bad else ("#EAF0FF", "#2F5BD3") if k in skip else ("white", "#8A92A6")
    ax.add_patch(B((x - .95, y - .62), 1.9, 1.24, boxstyle="round,pad=0.05", fc=c, ec=e, lw=1.3, zorder=3)); ax.text(x, y, k, ha="center", va="center", fontsize=8.5, color="white" if k in bad else "#16171B", zorder=4)
ax.text(3.9, 5.35, "fails", color="#B42318", fontsize=9.5, ha="center", weight="bold"); ax.text(8.85, 5.35, "blue tables: must wait", color="#2F5BD3", fontsize=9.5, ha="center")
```

Python can find a correct order. The input gives, for each table, the tables it needs.

```python
from graphlib import TopologicalSorter
needs = {
    "stg_orders": ["raw_orders"], "stg_customers": ["raw_customers"],
    "dim_customer": ["stg_customers"], "fct_orders": ["stg_orders", "dim_customer"],
    "revenue_by_day": ["fct_orders"], "customer_value": ["fct_orders", "dim_customer"]}
print("build order:", *TopologicalSorter(needs).static_order(), sep="\n  ")

def downstream(name):
    direct = {t for t, sources in needs.items() if name in sources}
    return direct.union(*[downstream(t) for t in direct])

print("if stg_customers fails, wait with:", sorted(downstream("stg_customers")))
print("not affected:", sorted(set(needs) - downstream("stg_customers") - {"stg_customers"}))
```

**Look back** when a number is strange: which tables does it come from? **Look forward** before you change a table: whose reports will change?

!def Dependency graph | A map of which table is built from which. It gives the build order and shows what a failure affects.

?check | The staging table for customers fails its test. What should happen to the revenue table that depends on it? | Keep yesterday's version and wait | Build it anyway, with an empty city column | Delete it, so that nobody uses it | Build it from the raw table, because raw data needs no tests | 0 | Everything after a failed table must wait. Yesterday's version is old but correct.

---
Building everything again each night is called a **full refresh**. It is the safest method, so start with it. When it becomes too slow, build only what is new: an **incremental load**.

The simple version takes rows whose day is later than the newest day in the mart. That limit is called a **watermark**. It has a hole: some rows arrive late.

```anim The order that arrived late
m = pd.DataFrame({"order": ["A1", "A2", "A3"], "day": ["1 Mar", "2 Mar", "3 Mar"], "amount": [120, 80, 50]})
b = pd.DataFrame({"order": ["A3", "A4", "A5"], "day": ["3 Mar", "4 Mar", "2 Mar"], "amount": [55, 40, 60]})
F("The mart after last night. Its newest day is 3 March, so the watermark is 3 March.", T("watermark = max(day)"), P("mart", m, hl=[(2, 1)]))
F("Tonight three rows arrive: a corrected A3, a new A4, and A5 from 2 March, sent late by a shop without internet.", T("new rows"), P("batch", b, hl=[(0, 2), (2, 1)]))
F("The rule day > watermark takes only A4. The correction and the late order are lost, and no error appears.", T("day > '3 Mar'"), P("batch", b, mark=[(1, 0), (1, 1), (1, 2)], ghost=[(0, 0), (0, 1), (0, 2), (2, 0), (2, 1), (2, 2)]))
F("Look back a few days instead, here three. Now all three rows are taken.", T("day > '3 Mar' - 3 days"), P("batch", b, mark=[(i, j) for i in range(3) for j in range(3)]))
u = pd.concat([m[~m.order.isin(b.order)], b]).sort_values("order").reset_index(drop=True)
F("Do not append them, or A3 would be there twice. Replace rows with the same key and insert the rest.", T("replace or insert by order"), P("mart", u, mark=[(2, 2), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2)]))
```

There are two times here: when the order **happened** and when its row was **loaded**. Reports use the first. To find new rows the second is safer, because a late order has a new load time. If the source has no load time, look back a number of days.

!def Watermark | The point up to which data has already been processed. The next run takes only what comes after it.

?check | A load takes only orders whose day is later than the newest day in the mart. Which order does it miss? | An order from today | An order with a very large amount | An order from a customer who has never bought before | An order from last week that arrived today | 3 | Its day is before the watermark, so the filter leaves it out although the row is new.

---
"Replace or insert by key" is called an **upsert**. In SQLite and PostgreSQL it is one statement:

```python
import sqlite3
con = sqlite3.connect(":memory:")
con.executescript("""
CREATE TABLE mart (order_id TEXT PRIMARY KEY, day TEXT, amount REAL, loaded_at TEXT);
INSERT INTO mart VALUES ('A1', '2026-03-01', 120, '2026-03-01'), ('A2', '2026-03-02', 80, '2026-03-02'),
                        ('A3', '2026-03-03', 50, '2026-03-03');
""")
batch = [("A3", "2026-03-03", 55, "2026-03-04"), ("A4", "2026-03-04", 40, "2026-03-04"),
         ("A5", "2026-03-02", 60, "2026-03-04")]
UPSERT = """INSERT INTO mart VALUES (?, ?, ?, ?)
ON CONFLICT (order_id) DO UPDATE
SET day = excluded.day, amount = excluded.amount, loaded_at = excluded.loaded_at
WHERE excluded.loaded_at >= mart.loaded_at"""
for run in [1, 2]:
    with con: con.executemany(UPSERT, batch)
    print(f"run {run}:", con.execute("SELECT COUNT(*), SUM(amount) FROM mart").fetchone())
with con: con.execute(UPSERT, ("A3", "2026-03-03", 50, "2026-03-03"))      # an old version again
print("A3 is still", con.execute("SELECT amount FROM mart WHERE order_id = 'A3'").fetchone()[0])
```

`excluded` is SQL's name for the row that you tried to insert. Two runs give the same result, so the load is idempotent. The last condition protects a newer version from an older one.

How many days should you look back? Measure how late your rows are. Here are 5,000 invented orders:

```figure Looking back three days finds most late orders, but not all
rng = np.random.default_rng(6); late = rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 10, 14], 5000, p=[.86, .07, .025, .015, .008, .006, .005, .004, .004, .003]); k = np.arange(0, 8); s = [(late <= i).mean() * 100 for i in k]
fig, ax = plt.subplots(figsize=(6, 3.1)); ax.plot(k, s, color="#8A92A6", lw=2, zorder=1); ax.scatter(k, s, s=[90 if i == 3 else 34 for i in k], color=["#2F5BD3" if i == 3 else "#16171B" for i in k], zorder=2)
for i, v in zip(k, s): ax.text(i + (.12 if i < 2 else 0), v - 1.7, f"{v:.1f}", ha="left" if i < 2 else "center", fontsize=9, color="#2F5BD3" if i == 3 else "#16171B", weight="bold" if i == 3 else "normal")
ax.set_ylim(83, 101); ax.set_xlabel("days looked back"); ax.set_ylabel("orders found (%)"); ax.set_xticks(k)
```

A longer window finds more and costs more, and some rows still come later. Many teams use a short window every night and a full refresh every weekend.

?check | Why does an incremental load replace rows by key and not only insert them? | Inserting is not possible in SQL | Rows in the look-back window may already be in the mart | Replacing always takes less time | The table has to be sorted again after every single run | 1 | The window overlaps with days that were loaded before. Without the key, those rows would count twice.

---
Sometimes a rule changes and the past must be built again. This is a **backfill**. With idempotent loads that take the run date, it is only a loop over the days. Three rules keep it safe:

1. **Build a copy, compare, then swap.** Do not work in the live table.
2. **Use the history of that day**, such as the customer's city at the time.
3. **Tell people before old numbers change**, and say why.

The comparison is called a **data diff**:

```python
import pandas as pd
old = pd.DataFrame({"day": ["1 Mar", "2 Mar", "3 Mar", "4 Mar"], "revenue": [5200, 5210, 4634, 4990]})
new = pd.DataFrame({"day": ["1 Mar", "2 Mar", "3 Mar", "5 Mar"], "revenue": [5200, 4810, 5034, 5105]})
d = old.merge(new, on="day", how="outer", suffixes=("_old", "_new"), indicator=True)
print("only in old:", d.loc[d["_merge"] == "left_only", "day"].tolist())
print("only in new:", d.loc[d["_merge"] == "right_only", "day"].tolist())
both = d[d["_merge"] == "both"]
changed = both[both["revenue_old"] != both["revenue_new"]].drop(columns="_merge")
print(changed.assign(change=changed["revenue_new"] - changed["revenue_old"]).to_string(index=False))
```

The author wanted to correct 2 and 3 March, and those days changed as planned. But 4 March has **disappeared**.

The code needs care too:

- **Version control.** A tool such as Git stores every change with its author, date and reason.
- **Review.** A second person asks: Is the grain still true? Is there a test? Which reports are affected? Is the data diff explained?
- **Documentation next to the code.** Give the grain, the owner, the update time, the meaning and unit of each column, and known problems.

> **fct_orders.** One row is one order. Built every night at 02:00. Owner: data team. `amount` is in euros with tax, without the delivery fee. Cancelled orders are included: use the metric "revenue" for income.

!def Backfill | Running a load again for past dates, to correct errors or to apply a new rule to history.

?check | You change a rule and rebuild January to March. What should you do before the new table goes live? | Compare old and new, and explain every difference | Delete the old table to save space | Turn off the tests for the old months | Send it to all managers and wait until one of them reports a problem | 0 | A data diff shows the changes that you planned and those that you did not.

---
drill | runs

=== mistakes | Mistakes to watch for
- **Correcting the raw data.** Put the rule in staging.
- **Appending without a key check.** A second run doubles the numbers.
- **Joining a type 2 dimension on the customer only.** Add the dates.
- **Using `<=` at both ends of a validity period.** The day of the change matches twice.
- **Testing with `NOT IN` on a list that can contain NULL.** The test always passes.
- **Checking only the monthly total.** Errors can cancel out.
- **Adding up different customers, stock over time, or averages.** They are not additive.
- **Joining two fact tables directly.** Bring both to one grain first.
- **Loading only the newest day.** Late rows are lost.

=== summary | Summary
| Idea | Remember |
|---|---|
| raw, staging, marts | keep as it arrived; clean once; apply business rules |
| idempotent | one run or ten, same result |
| grain | one row is one ...; test it with a unique key |
| type 1 and type 2 | overwrite; or keep history with dates |
| point-in-time join | valid_from ≤ day < valid_to |
| tests | unique, not null, accepted values, relationships, freshness, volume, reconciliation |
| semantic layer | one definition in code for each metric |
| additive or not | revenue yes; stock not over time; customers no |
| fan-out trap | same grain first, then join |
| incremental load | load time or look-back window, then upsert |
| backfill | a copy, a data diff, then swap |

**Interview questions.** *What is the grain of a table?* What one row stands for. It decides the key, the joins and what can be added. *How do you make a load idempotent?* Replace a whole day in one transaction, or upsert by key, and take the run date as an input. *Your revenue does not match finance. How do you begin?* Compare by day to find the gap, then compare definitions, then look for repeated and missing orders. *How do you handle late data?* Select by load time or look back, and upsert by key.

=== exam | Analytics engineering exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a tested orders mart
Build the garden shop's orders table with pandas. All days and load times are text, such as `"2026-03-15"`, and can be compared directly. No function may change the tables it receives.

- `raw` has the text columns `order_id`, `customer_id`, `day`, `status`, `amount` and `loaded_at`.
- `dim` is the type 2 customer table with the columns `customer_key`, `customer_id`, `city`, `valid_from` and `valid_to`. The current version of a customer has `valid_to` = `"9999-12-31"`.

1. `stage_orders(raw)`: the clean orders, with the same six columns. Remove spaces around `order_id`, `customer_id` and `status`. Make both ids upper case and `status` lower case, and change `"canceled"` to `"cancelled"`. Turn `amount` into a number; what cannot be read becomes NaN. Then keep one row per `order_id`: the one with the latest `loaded_at`, and in a tie the one that is lower in `raw`. Sort by `order_id`, with an index from 0.
2. `run_tests(stg, dim)`: a dictionary with the number of bad **rows** for four tests. `"unique_order_id"` counts all rows whose `order_id` occurs more than once. `"not_null_amount"` counts missing amounts. `"accepted_status"` counts every status other than pending, paid, cancelled or refunded. `"known_customer"` counts rows whose `customer_id` is not in `dim`.
3. `add_version(dim, customer_id, city, day)`: a new `dim` with the customer's city from that day on. If the current version already has this city, return an unchanged copy. Otherwise set the current version's `valid_to` to `day` and add a row at the end that starts on `day` and is current. A new customer only gets the added row. The new `customer_key` is the largest key plus 1. `dim` is never empty, and `day` is always later than the current version's start. Index from 0.
4. `build_fact(stg, dim)`: one row per row of `stg`, with the columns `order_id`, `day`, `customer_key`, `status` and `amount`. The key is the version that was valid on the order's day (start included, end not included), or 0 if there is none. Keys are whole numbers. Sort by `order_id`, with an index from 0.
5. `upsert(mart, batch)`: both tables have the same columns and no repeated `order_id`. Rows of `batch` replace rows of `mart` with the same `order_id`, and the others are added. Sort by `order_id`, with an index from 0.
6. `revenue(fact, dim, by_city=False)`: the sum of `amount` for orders with status `paid`, rounded to 2. Missing amounts count as 0. With `by_city=True`, return a dictionary from city to revenue, each rounded to 2, with only the cities that have at least one paid order. Orders with key 0 belong to the city `"unknown"`.

project | ordersmart
