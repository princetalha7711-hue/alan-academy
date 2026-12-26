=== why | Why analysts still write SQL
A manager at an online pharmacy asks: "Which customers have never ordered, and who are our best ones?" The answer is not in a CSV file. It is in the company's **database**, spread over several tables, and one of those tables may have 400 million rows. You cannot load that into pandas. You ask the database to do the work and send back only the answer.

The language for asking is **SQL** (Structured Query Language, said "sequel" or "S-Q-L"). It dates from the 1970s and is still the most requested skill in data analyst job adverts, because nearly every company keeps its records in a system that speaks it: PostgreSQL, MySQL, SQL Server, BigQuery, Snowflake, and SQLite, the small one inside every phone.

!def Relational database | A store of data organised as tables, where each row is one record and each column has one meaning. Tables are linked by shared key columns, such as a customer number that appears in both the customers table and the orders table.

Python has SQLite built in. This example creates a tiny database in memory, asks it a question, and gets a DataFrame back:

```python
import sqlite3
import pandas as pd
con = sqlite3.connect(":memory:")
con.executescript("""
CREATE TABLE stock (medicine TEXT, units INTEGER);
INSERT INTO stock VALUES ('metformin', 120), ('insulin', 8), ('ibuprofen', 300);
""")
print(pd.read_sql("SELECT medicine, units FROM stock WHERE units < 150", con))
```

`CREATE TABLE` and `INSERT` built the table. `SELECT` asked the question. As an analyst you will write `SELECT` all day and the other two rarely.

?check | Why do analysts query a large table with SQL and not load it into pandas first? | SQL queries are always shorter than pandas code | The database does the work and returns only the answer | pandas cannot group or join tables, so a database is needed for any kind of summary | SQL is the only language that can read numbers | 1 | The data stays where it is. The database filters and summarises millions of rows and sends back a small result.

---
The rest of this lesson uses one small database, so you can check every answer by eye. To keep the examples short, this page provides a helper: `from pharmacy import sql`. It connects to a fresh copy of the database and runs `pd.read_sql` for you, just like the code above.

```python
from pharmacy import sql
print(sql("SELECT * FROM customers"))
print()
print(sql("SELECT * FROM orders"))
```

Look closely at the two tables before going on, because the traps in this lesson come from three details:

| Detail | Where |
|---|---|
| Dana's city is missing | `customers`, id 4 |
| Dana has no orders at all | `orders` has no `customer_id` 4 |
| Order 107 has no amount | the payment was never recorded |

!def Primary key and foreign key | A primary key identifies each row of a table uniquely, like `customers.id`. A foreign key is a column in another table that points to it, like `orders.customer_id`. Joins follow these links.

?check | In this database, which column links an order to the person who placed it? | orders.id | orders.customer_id | customers.city | The row position, since order 1 belongs to customer 1 and so on | 1 | orders.customer_id holds the id of a row in customers. It is a foreign key.

=== select | Choosing rows and columns
A query names the **columns** you want, the **table** they come from, and the **condition** rows must meet.

```python
from pharmacy import sql
print(sql("""
SELECT id, category, amount
FROM orders
WHERE category = 'diabetes'
ORDER BY amount DESC
"""))
```

Read it as a sentence: from orders, keep the rows where the category is diabetes, show three columns, largest amount first. Text goes in **single quotes**. Equality is a single `=`. Keywords are usually written in capitals so they stand out, but the database does not care.

| Part | Job | pandas equivalent |
|---|---|---|
| `SELECT id, amount` | choose columns | `df[["id", "amount"]]` |
| `FROM orders` | choose the table | the DataFrame itself |
| `WHERE amount > 30` | keep matching rows | `df[df.amount > 30]` |
| `ORDER BY amount DESC` | sort, largest first | `df.sort_values("amount", ascending=False)` |
| `LIMIT 3` | first rows only | `df.head(3)` |

?check | Which clause keeps only the orders above 30? | SELECT amount > 30 | WHERE amount > 30 | ORDER BY amount > 30 DESC, which puts the large orders at the top | FROM orders > 30 | 1 | WHERE filters rows. SELECT chooses columns, and ORDER BY only changes the order.

---
Conditions combine with `AND`, `OR` and `NOT`. Three shortcuts save typing:

```python
from pharmacy import sql
print(sql("SELECT id, category FROM orders WHERE category IN ('skin', 'vitamins')"))
print(sql("SELECT id, amount FROM orders WHERE amount BETWEEN 20 AND 50"))
print(sql("SELECT name FROM customers WHERE name LIKE '%a'"))
```

`IN` tests a list. `BETWEEN` includes **both** ends, so 20 and 50 are kept. `LIKE` matches text patterns: `%` stands for any run of characters, `_` for exactly one.

`AND` binds more tightly than `OR`, as multiplication does over addition. `city = 'Lahore' OR city = 'Karachi' AND id > 3` means Lahore (any id), or Karachi with id above 3. Write brackets whenever you mix them.

?check | Which amounts does `amount BETWEEN 20 AND 50` keep? | Those above 20 and below 50, without the ends | Those from 20 to 50, including both ends | Only the values 20 and 50 | From 20 up to but not including 50, the way Python's range and list slices work | 1 | BETWEEN is inclusive at both ends. This matters most with dates.

---
SQL marks a missing value as **NULL**. NULL means "unknown", and comparing anything with an unknown gives an unknown result, which `WHERE` treats as "do not keep".

```python
from pharmacy import sql
print("not Lahore:")
print(sql("SELECT name, city FROM customers WHERE city <> 'Lahore'"))
print("city = NULL finds", len(sql("SELECT * FROM customers WHERE city = NULL")), "rows")
print("city IS NULL finds", len(sql("SELECT * FROM customers WHERE city IS NULL")), "row")
```

Dana is missing from the first result. Her city is unknown, so the database cannot say it differs from Lahore. This silently drops people from reports. Use `IS NULL` and `IS NOT NULL` to test for missing values, and `COALESCE(city, 'unknown')` to replace them.

!def NULL | SQL's marker for a missing or unknown value. Any ordinary comparison with NULL gives NULL, not true or false, so the row is not kept by WHERE. Test for it with IS NULL.

```anim How WHERE treats a missing value
import sys; sys.path.insert(0, "lessons/ds-sql"); import questions
from pharmacy import sql
c = sql("SELECT name, city FROM customers"); c["city"] = c.city.fillna("NULL").astype(str)
F("Five customers. Dana's city is NULL: unknown.", T("SELECT name, city FROM customers"), P("customers", c, hl=[(3, 1)]))
r = c.copy(); r["city <> 'Lahore'"] = ["false", "true", "false", "NULL", "true"]
F("The database tests each row. For Dana the answer is neither true nor false, but NULL.", T("WHERE city <> 'Lahore'"), P("test", r, hl=[(3, 2)]))
F("Only rows where the test is true are kept. Dana disappears without a warning.", T("WHERE city <> 'Lahore'"), P("result", sql("SELECT name, city FROM customers WHERE city <> 'Lahore'")))
k = sql("SELECT name, COALESCE(city, 'unknown') AS city FROM customers WHERE city <> 'Lahore' OR city IS NULL")
F("Say what you want for missing values, and she is back.", T("WHERE city <> 'Lahore' OR city IS NULL"), P("result", k, mark=[(1, 0), (1, 1)]))
```

?check | A report uses `WHERE city <> 'Lahore'`. What happens to customers with no recorded city? | They are kept, because an empty city is not Lahore | They are left out, because the comparison gives NULL | The query stops with an error message about missing data in the column | They are counted as Lahore | 1 | Unknown compared with anything is unknown, and WHERE only keeps true. Add OR city IS NULL to keep them.

---
You can compute new columns and name them with `AS`. `CASE` is SQL's if-else:

```python
from pharmacy import sql
print(sql("""
SELECT id, amount,
       ROUND(amount * 0.9, 2) AS after_discount,
       CASE WHEN amount IS NULL THEN 'not recorded'
            WHEN amount >= 50 THEN 'large'
            WHEN amount >= 25 THEN 'medium'
            ELSE 'small' END AS size
FROM orders
"""))
```

`CASE` checks its conditions from top to bottom and stops at the first true one, so order matters. The missing amount is caught first; otherwise it would fall through to `ELSE` and be reported as a small order.

One trap from arithmetic: in SQLite, PostgreSQL and SQL Server, dividing two integers gives an integer. `3 / 4` is `0`. Multiply by `1.0` first when you compute a rate.

```python
from pharmacy import sql
print(sql("SELECT 3 / 4 AS whole, 3 * 1.0 / 4 AS real_rate"))
```

?check | A conversion rate is written as `buyers / visitors` with two integer columns, and SQLite reports 0 for every page. Why? | Nobody bought anything on any page | Integer division drops the decimals | The columns contain NULL, which SQL always shows as 0 in calculations | Rates must be computed in Python | 1 | 3 / 4 with integers is 0. Write buyers * 1.0 / visitors to get 0.75.

---
drill | select

=== groups | Summarising groups
An **aggregate function** turns many rows into one number: `COUNT`, `SUM`, `AVG`, `MIN`, `MAX`. With `GROUP BY` you get one number per group.

```python
from pharmacy import sql
print(sql("""
SELECT category,
       COUNT(*) AS orders,
       SUM(amount) AS revenue
FROM orders
GROUP BY category
ORDER BY revenue DESC
"""))
```

!def GROUP BY | A clause that sorts rows into groups with the same value in one or more columns, then returns one row per group. Every column in SELECT must be a grouping column or sit inside an aggregate function.

```anim GROUP BY, one step at a time
import sys; sys.path.insert(0, "lessons/ds-sql"); import questions
from pharmacy import sql
o = sql("SELECT id, category, amount FROM orders WHERE amount IS NOT NULL")
F("Seven orders with a recorded amount.", T("FROM orders"), P("orders", o))
s = o.sort_values(["category", "id"]).reset_index(drop=True)
F("The database brings rows with the same category together.", T("GROUP BY category"), P("grouped", s, hl=s.category.eq("skin").to_numpy()[:, None] & np.ones((1, 3), bool)))
F("Each group becomes one row. The diabetes amounts 55, 60 and 50 become one sum.", T("SUM(amount)"), P("diabetes", s[s.category == "diabetes"], hl=[(0, 2), (1, 2), (2, 2)]), O("→"), P("sum", s[s.category == "diabetes"].amount.sum(), mark=True))
g = sql("SELECT category, COUNT(*) AS orders, SUM(amount) AS revenue FROM orders WHERE amount IS NOT NULL GROUP BY category ORDER BY revenue DESC")
F("One row per category is the result, sorted by revenue.", T("ORDER BY revenue DESC"), P("result", g, mark=[(0, 2)]))
```

?check | A query groups 5,000 orders by city, and there are 12 different cities. How many rows come back? | 5,000 | 12 | 1 | 5,012, because each city adds a total row below its own orders | 1 | GROUP BY returns one row per group. Here a group is a city.

---
The different forms of `COUNT` answer different questions, and mixing them up is a classic source of wrong numbers:

```python
from pharmacy import sql
print(sql("""
SELECT COUNT(*) AS all_rows,
       COUNT(amount) AS with_amount,
       COUNT(DISTINCT customer_id) AS customers,
       ROUND(AVG(amount), 2) AS average,
       ROUND(SUM(amount) * 1.0 / COUNT(*), 2) AS sum_per_row
FROM orders
"""))
```

| Expression | Counts |
|---|---|
| `COUNT(*)` | rows, whatever they contain |
| `COUNT(amount)` | rows where amount is not NULL |
| `COUNT(DISTINCT customer_id)` | different customers |

`AVG` also ignores NULL: it divides 255 by 7, not by 8. Neither is always right. If a missing amount means "not recorded yet", 36.43 is the better estimate. If it means "free of charge", the order belongs in the average as zero: `AVG(COALESCE(amount, 0))`.

?check | A table has 100 orders, and 10 of them have no amount. What does `AVG(amount)` divide the total by? | 100 | 90 | 10 | 100, after it has filled the ten missing amounts with the average of the others | 1 | Aggregates skip NULL, so the average is over the 90 recorded amounts.

---
`WHERE` filters **rows** before grouping. `HAVING` filters **groups** after it. Only `HAVING` can use an aggregate.

```python
from pharmacy import sql
print(sql("""
SELECT customer_id, COUNT(*) AS orders, SUM(amount) AS spent
FROM orders
WHERE day >= '2026-02-01'
GROUP BY customer_id
HAVING COUNT(*) >= 2
"""))
```

First, orders before February are dropped. The rest are grouped. Then only customers with at least two remaining orders are kept: Chen, customer 3. Ayesha has two orders in total, but only one of them is in this period.

Dates here are text in the form `YYYY-MM-DD`. In that form, alphabetical order is date order, so `>=` works.

?check | You want the cities with more than 50 customers. Which clause does that? | WHERE COUNT(*) > 50 | HAVING COUNT(*) > 50 | LIMIT 50, after sorting the cities by their number of customers | ORDER BY COUNT(*) > 50 | 1 | The condition is about a group's size, which exists only after grouping. That is HAVING's job.

---
Put `CASE` inside an aggregate and you can compute several filtered totals in **one pass**. This pattern, **conditional aggregation**, builds most business dashboards:

```python
from pharmacy import sql
print(sql("""
SELECT strftime('%Y-%m', day) AS month,
       COUNT(*) AS orders,
       SUM(CASE WHEN category = 'diabetes' THEN 1 ELSE 0 END) AS diabetes_orders,
       ROUND(AVG(CASE WHEN category = 'diabetes' THEN 1.0 ELSE 0 END), 2) AS diabetes_share
FROM orders
GROUP BY month
ORDER BY month
"""))
```

Each row becomes 1 or 0. The sum of ones and zeros is a count; their average is a share. The function that cuts a date to its month differs between databases: `strftime` in SQLite, `date_trunc` in PostgreSQL and Snowflake, `DATE_FORMAT` in MySQL.

!def Conditional aggregation | Placing a CASE expression inside SUM, COUNT or AVG so that each total uses only the rows that meet its own condition. It gives several filtered totals side by side in one query.

?check | What does `AVG(CASE WHEN returned = 1 THEN 1.0 ELSE 0 END)` compute? | The average price of the returned orders | The share of orders that were returned | The number of returned orders | The average number of days that customers took to send their orders back | 1 | The average of ones and zeros is the proportion of ones.

---
drill | groups

=== joins | Joining tables
Names are in `customers`; money is in `orders`. A **join** matches rows of two tables on a key.

```python
from pharmacy import sql
print(sql("""
SELECT c.name, o.id AS order_id, o.amount
FROM customers AS c
JOIN orders AS o ON o.customer_id = c.id
ORDER BY o.id
"""))
```

`c` and `o` are short **aliases** for the tables. `ON` states which columns must match. Plain `JOIN` is an **inner join**: it keeps only pairs that match, so Dana, with no orders, is not in the result.

!def Inner join and left join | An inner join returns only the matching pairs of rows. A left join returns those too, plus every row of the left table that has no match, with NULL in the right table's columns.

?check | Ten customers exist, and three of them have never ordered. Which customers appear in an inner join with orders? | All ten | The seven who have ordered | The three who have not | All ten, with a zero in the amount column for the three who never ordered | 1 | An inner join keeps matching pairs only. No order means no pair.

---
A `LEFT JOIN` keeps everyone on the left side. That makes it the right choice for questions about **all** customers, including the silent ones:

```python
from pharmacy import sql
print(sql("""
SELECT c.name, COUNT(o.id) AS orders, COALESCE(SUM(o.amount), 0) AS spent
FROM customers AS c
LEFT JOIN orders AS o ON o.customer_id = c.id
GROUP BY c.id, c.name
ORDER BY spent DESC
"""))
```

Dana now appears with 0 orders. Notice `COUNT(o.id)`, not `COUNT(*)`: her row exists in the joined table, filled with NULL, so `COUNT(*)` would report one order for her.

```anim LEFT JOIN keeps the customer without orders
import sys; sys.path.insert(0, "lessons/ds-sql"); import questions
from pharmacy import sql
c = sql("SELECT id, name FROM customers WHERE id IN (1, 4, 5)"); o = sql("SELECT id, customer_id, amount FROM orders WHERE customer_id IN (1, 4, 5)")
o["amount"] = o.amount.astype(int)
F("Three customers and their orders. Dana (4) is not in the orders table.", T("customers, orders"), P("customers", c, hl=[(1, 0), (1, 1)]), P("orders", o))
j = sql("SELECT c.name, o.id AS order_id, o.amount FROM customers c JOIN orders o ON o.customer_id = c.id WHERE c.id IN (1, 4, 5) ORDER BY o.id").astype({"amount": int})
F("An inner join keeps matching pairs. Ayesha appears twice, once per order, and Dana not at all.", T("customers JOIN orders ON orders.customer_id = customers.id"), P("inner join", j, hl=[(0, 0), (1, 0)]))
l = sql("SELECT c.name, o.id AS order_id, o.amount FROM customers c LEFT JOIN orders o ON o.customer_id = c.id WHERE c.id IN (1, 4, 5) ORDER BY c.id, o.id").astype(object)
l = l.map(lambda v: "NULL" if v != v or v is None else int(v) if isinstance(v, float) else v)
F("A left join adds every unmatched customer, with NULL on the right.", T("customers LEFT JOIN orders ON ..."), P("left join", l, mark=[(2, 0)], ghost=[(2, 1), (2, 2)]))
F("COUNT(o.id) skips the NULL and gives Dana 0. COUNT(*) would count her empty row as 1.", T("COUNT(o.id)"), P("orders per customer", sql("SELECT c.name, COUNT(o.id) AS count_id, COUNT(*) AS count_star FROM customers c LEFT JOIN orders o ON o.customer_id = c.id WHERE c.id IN (1, 4, 5) GROUP BY c.id"), mark=[(1, 1)], hl=[(1, 2)]))
```

?check | After a LEFT JOIN from customers to orders, why count `o.id` and not `*`? | COUNT(*) is slower on joined tables | COUNT(*) gives 1 to customers with no orders | COUNT(o.id) also counts orders from customers who were deleted from the customers table | They always give the same number | 1 | The unmatched customer still has one row, filled with NULL. COUNT(o.id) skips it.

---
To find customers with **no** match, keep only the unmatched rows. This is called an **anti-join**:

```python
from pharmacy import sql
print(sql("""
SELECT c.name
FROM customers AS c
LEFT JOIN orders AS o ON o.customer_id = c.id
WHERE o.id IS NULL
"""))
```

The next trap catches experienced people. Suppose you want every customer, with only their March orders. Compare the two places for the date condition:

```python
from pharmacy import sql
print(sql("""SELECT c.name, o.id AS march_order FROM customers c
LEFT JOIN orders o ON o.customer_id = c.id
WHERE o.day >= '2026-03-01'"""))
print()
print(sql("""SELECT c.name, o.id AS march_order FROM customers c
LEFT JOIN orders o ON o.customer_id = c.id AND o.day >= '2026-03-01'"""))
```

In the first query `WHERE` runs after the join and removes rows with a NULL day, so the left join has quietly become an inner join. In the second, the condition is part of the matching, so everyone stays. **Conditions on the right table of a left join go in `ON`.**

?check | A LEFT JOIN is followed by `WHERE o.day >= '2026-03-01'`. What is the effect? | All customers stay, with only March orders | Customers without a March order disappear | The join returns an error, because WHERE cannot use a column from the right table | Only customers without March orders stay | 1 | For unmatched customers o.day is NULL, the test is not true, and the row is dropped.

---
**Fan-out** is the most expensive join mistake. Suppose each order can have several delivery attempts. Join orders to deliveries, and an order with two attempts appears twice, so its amount is added twice.

```python
import sqlite3
import pandas as pd
con = sqlite3.connect(":memory:")
con.executescript("""
CREATE TABLE orders (id INTEGER, amount REAL);
INSERT INTO orders VALUES (1, 100), (2, 40);
CREATE TABLE deliveries (order_id INTEGER, attempt INTEGER);
INSERT INTO deliveries VALUES (1, 1), (1, 2), (1, 3), (2, 1);
""")
print("true revenue: ", con.execute("SELECT SUM(amount) FROM orders").fetchone()[0])
print("after the join:", con.execute("SELECT SUM(o.amount) FROM orders o JOIN deliveries d ON d.order_id = o.id").fetchone()[0])
fixed = """SELECT SUM(o.amount) FROM orders o
JOIN (SELECT order_id, COUNT(*) AS attempts FROM deliveries GROUP BY order_id) d ON d.order_id = o.id"""
print("fixed:         ", con.execute(fixed).fetchone()[0])
```

Order 1 has three attempts, so its 100 is counted three times: 340 where the truth is 140. The fix is to reduce the "many" side to **one row per key before joining**. Do not reach for `SUM(DISTINCT amount)`: it breaks as soon as two orders have the same amount.

!def Fan-out | The multiplication of rows when a join key matches several rows on the other side. Any sum or count of the repeated table's columns is then too large. Check the row count before and after every join.

```anim Fan-out: how a join inflates revenue
o = pd.DataFrame({"id": [1, 2], "amount": [100, 40]}); d = pd.DataFrame({"order_id": [1, 1, 1, 2], "attempt": [1, 2, 3, 1]})
F("Two orders worth 140 in total. Order 1 needed three delivery attempts.", T("orders, deliveries"), P("orders", o), P("deliveries", d, hl=[(0, 0), (1, 0), (2, 0)]))
j = o.merge(d, left_on="id", right_on="order_id")[["id", "amount", "attempt"]]
F("The join makes one row per matching pair, so order 1's amount appears three times.", T("orders JOIN deliveries ON order_id = id"), P("joined", j, hl=[(0, 1), (1, 1), (2, 1)]))
F(f"The sum is now {j.amount.sum()}, not 140.", T("SUM(o.amount)"), P("wrong sum", j.amount.sum(), hl=True))
a = d.groupby("order_id", as_index=False).agg(attempts=("attempt", "count")); k = o.merge(a, left_on="id", right_on="order_id")[["id", "amount", "attempts"]]
F("Group deliveries first, so each order has exactly one row. Then join.", T("GROUP BY order_id, then JOIN"), P("joined", k), O("→"), P("sum", k.amount.sum(), mark=True))
```

?check | After joining orders to a table of support tickets, total revenue is higher than before. What is the likely cause? | The join found orders that were missing | Orders with several tickets are repeated | Customers with many tickets spend more, and the join brings that extra revenue to light | The tickets table contains prices | 1 | A join cannot create revenue. Repeated rows can. Count rows before and after the join.

---
drill | joins

=== ctes | Building a query in steps
Real questions need several steps: compute revenue per customer, then the average of that, then who is above it. A **subquery**, a query inside brackets, can do it, but nesting is hard to read. A **CTE** gives each step a name:

```python
from pharmacy import sql
print(sql("""
WITH spend AS (
    SELECT customer_id, SUM(amount) AS spent
    FROM orders
    GROUP BY customer_id
)
SELECT c.name, s.spent
FROM spend AS s
JOIN customers AS c ON c.id = s.customer_id
WHERE s.spent > (SELECT AVG(spent) FROM spend)
ORDER BY s.spent DESC
"""))
```

Read it from the top: `spend` is a temporary table with one row per customer. The main query uses it twice, once to list customers and once to get the average, 63.75. Ayesha (75) and Chen (90) are above it.

!def CTE (common table expression) | A named query written before the main one with WITH name AS (...). It exists only while the query runs. It lets you build a long query as a list of small, readable steps.

?check | What is the main advantage of a CTE over nested subqueries? | It saves its result permanently in the database | Each step has a name and can be read in order | It always runs several times faster, because the database keeps every step in memory | It can be used without a SELECT | 1 | CTEs are mainly about clarity: named steps, read from top to bottom, usable more than once in the query.

---
Chain CTEs with commas. Each can use the ones above it. This one finds each customer's **first order**, then counts new customers per month:

```python
from pharmacy import sql
print(sql("""
WITH first_orders AS (
    SELECT customer_id, MIN(day) AS first_day
    FROM orders
    GROUP BY customer_id
),
by_month AS (
    SELECT strftime('%Y-%m', first_day) AS month, COUNT(*) AS new_customers
    FROM first_orders
    GROUP BY month
)
SELECT * FROM by_month ORDER BY month
"""))
```

A good habit is to test each step alone: change the last line to `SELECT * FROM first_orders`, press Run, and check the rows before you build on them. Try it now in the box above.

```anim A CTE chain is a pipeline of small tables
import sys; sys.path.insert(0, "lessons/ds-sql"); import questions
from pharmacy import sql
o = sql("SELECT customer_id, day FROM orders ORDER BY customer_id, day"); f = sql("SELECT customer_id, MIN(day) AS first_day FROM orders GROUP BY customer_id")
F("Start: every order with its customer and day.", T("FROM orders"), P("orders", o))
F("Step 1: the earliest day of each customer.", T("first_orders AS (... MIN(day) ... GROUP BY customer_id)"), P("first_orders", f, hl=[(i, 1) for i in range(len(f))]))
f2 = f.assign(month=f.first_day.str[:7])
F("Step 2: cut each date to its month.", T("strftime('%Y-%m', first_day) AS month"), P("with month", f2, hl=[(i, 2) for i in range(len(f))]))
m = f2.groupby("month", as_index=False).agg(new_customers=("customer_id", "count"))
F("Step 3: count customers per month.", T("by_month AS (... GROUP BY month)"), P("by_month", m, mark=[(i, 1) for i in range(len(m))]))
```

?check | Your three-step CTE query gives a strange result. What is the best first move? | Rewrite everything as one nested query | Select from each step alone and check its rows | Add DISTINCT to the final SELECT, since strange results usually come from repeated rows | Run it again | 1 | Named steps can be inspected one at a time. Find the first one that looks wrong.

---
A query is **written** in one order and **evaluated** in another. This explains many error messages.

| Evaluated | Clause | What exists at this point |
|---|---|---|
| 1 | `FROM`, `JOIN` | all joined rows |
| 2 | `WHERE` | only matching rows |
| 3 | `GROUP BY` | groups |
| 4 | `HAVING` | only matching groups |
| 5 | `SELECT` | computed columns and aliases |
| 6 | `ORDER BY` | sorted result |
| 7 | `LIMIT` | first rows of it |

So `WHERE` cannot use `SUM(amount)`: the groups do not exist yet.

```python
from pharmacy import sql
try:
    sql("SELECT customer_id FROM orders WHERE SUM(amount) > 50 GROUP BY customer_id")
except Exception as e:
    print("error:", str(e).splitlines()[-1])
print(sql("SELECT customer_id FROM orders GROUP BY customer_id HAVING SUM(amount) > 50"))
```

`ORDER BY` runs after `SELECT`, which is why it can use an alias such as `revenue`. In PostgreSQL and SQL Server, `WHERE` cannot use a `SELECT` alias for the same reason. SQLite is more forgiving, so do not rely on it.

?check | Why does `WHERE SUM(amount) > 50` fail? | SUM works only on whole tables | WHERE runs before the groups exist | The comparison should be written with HAVING first and the GROUP BY clause after it | amount contains a NULL | 1 | Rows are filtered in step 2 and grouped in step 3. Conditions on group totals belong in HAVING.

---
When a value comes from a user or a variable, **never paste it into the SQL text**. Use a placeholder and pass the value separately:

```python
from pharmacy import connect
con = connect()
typed = "Lahore' OR '1'='1"
bad = f"SELECT name FROM customers WHERE city = '{typed}'"
print("pasted into the text:", con.execute(bad).fetchall())
print("as a parameter:      ", con.execute("SELECT name FROM customers WHERE city = ?", (typed,)).fetchall())
print("a normal value:      ", con.execute("SELECT name FROM customers WHERE city = ?", ("Lahore",)).fetchall())
```

The typed text changed the meaning of the first query, and it returned every customer. This is **SQL injection**, one of the oldest and most damaging security holes. With `?`, the database treats the value only as a value. `pd.read_sql` accepts the same thing through its `params` argument.

!def SQL injection | An attack in which text supplied by a user is pasted into a query and runs as part of it. Parameters prevent it: the query and the values travel separately, so a value can never become a command.

?check | How should a city typed by a user be put into a query? | With an f-string, inside single quotes | With a ? placeholder and a separate value | With an f-string, after removing spaces and making all of the letters lower case | By typing it into the query by hand | 1 | A parameter is never read as SQL, so it cannot change the query.

---
drill | ctes

=== windows | Window functions
`GROUP BY` collapses rows. Often you want to **keep every row** and add something about its group: its rank, a running total, the previous value. That is what a **window function** does.

```python
from pharmacy import sql
print(sql("""
SELECT id, customer_id, amount,
       SUM(amount) OVER (PARTITION BY customer_id) AS customer_total
FROM orders
WHERE amount IS NOT NULL
ORDER BY id
"""))
```

The word `OVER` makes it a window function. `PARTITION BY` says which rows belong together. All seven rows are still there, each with its customer's total beside it, so you can compute the order's share of the total in the same query.

!def Window function | A function followed by OVER (...) that computes a value for each row from a set of related rows, without collapsing them. PARTITION BY sets the group, and ORDER BY inside OVER sets the order within it.

?check | What is the difference between `GROUP BY customer_id` and `OVER (PARTITION BY customer_id)`? | There is none; they are two spellings | GROUP BY returns one row per customer, OVER keeps all rows | OVER can only be used with rankings, while GROUP BY works with sums and averages too | GROUP BY keeps every row, OVER returns one per customer | 1 | A window function adds a column and leaves the rows alone.

---
**Ranking within groups** answers questions like "each customer's largest order" or "the latest reading per patient". Number the rows inside each partition, then keep number 1:

```python
from pharmacy import sql
print(sql("""
WITH ranked AS (
    SELECT customer_id, id, amount,
           ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY amount DESC) AS rn
    FROM orders
    WHERE amount IS NOT NULL
)
SELECT customer_id, id, amount FROM ranked WHERE rn = 1
"""))
```

The CTE is needed because window functions are computed in the `SELECT` step, after `WHERE`. You cannot filter on `rn` in the same query that creates it.

| Values 90, 80, 80, 70 | Result |
|---|---|
| `ROW_NUMBER()` | 1, 2, 3, 4 (ties broken arbitrarily) |
| `RANK()` | 1, 2, 2, 4 (a gap after the tie) |
| `DENSE_RANK()` | 1, 2, 2, 3 (no gap) |

```anim The largest order per customer with ROW_NUMBER
import sys; sys.path.insert(0, "lessons/ds-sql"); import questions
from pharmacy import sql
o = sql("SELECT customer_id, id, amount FROM orders WHERE amount IS NOT NULL ORDER BY id").astype(int)
F("Seven orders. We want the largest one of each customer.", T("FROM orders"), P("orders", o))
s = o.sort_values(["customer_id", "amount"], ascending=[True, False]).reset_index(drop=True)
F("Inside each customer's partition, sort by amount, largest first.", T("PARTITION BY customer_id ORDER BY amount DESC"), P("sorted", s, hl=[(i, 0) for i in s.index[s.customer_id == 3]]))
s["rn"] = s.groupby("customer_id").cumcount() + 1
F("Number the rows. The count restarts at 1 for every customer.", T("ROW_NUMBER() OVER (...) AS rn"), P("ranked", s, hl=[(i, 3) for i in s.index]))
F("Keep the rows numbered 1.", T("WHERE rn = 1"), P("result", s[s.rn == 1], mark=[(i, 2) for i in range(int((s.rn == 1).sum()))]))
```

?check | You need the latest blood test of every patient. Which plan works? | ORDER BY day DESC LIMIT 1 | ROW_NUMBER per patient, latest day first, keep 1 | GROUP BY patient with MAX(result), because the largest result is the newest one | RANK all tests by result and keep the first | 1 | Partition by patient, order by day descending, keep rn = 1. LIMIT 1 would return one row for the whole table.

---
With `ORDER BY` inside `OVER`, `SUM` becomes a **running total**. `LAG` looks at the previous row, which gives change over time:

```python
from pharmacy import sql
print(sql("""
WITH monthly AS (
    SELECT strftime('%Y-%m', day) AS month, SUM(amount) AS revenue
    FROM orders
    GROUP BY month
)
SELECT month, revenue,
       SUM(revenue) OVER (ORDER BY month) AS running_total,
       LAG(revenue) OVER (ORDER BY month) AS previous,
       ROUND(100.0 * (revenue - LAG(revenue) OVER (ORDER BY month))
             / LAG(revenue) OVER (ORDER BY month), 1) AS growth_pct
FROM monthly
ORDER BY month
"""))
```

January has no previous month, so its growth is NULL, and pandas shows it as NaN. Leave it empty in a report. Zero would claim that nothing changed.

`LAG` takes the previous **row**, not the previous **month**. If a month had no orders it would have no row, and the comparison would silently jump over it. Real reports join to a **calendar table** with one row for every month to prevent this.

?check | March is compared with January because February had no sales. What happened? | LAG has a bug with short months | February has no row, and LAG takes the previous row | LAG always skips one row, so it must be written as LAG(revenue, 0) to get the month before | The months were stored as text | 1 | Window functions see rows, not dates. Join to a calendar table so every month has a row.

---
A **frame** limits the window to nearby rows. A 3-day **moving average** smooths noisy daily numbers:

```python
import sqlite3
import pandas as pd
con = sqlite3.connect(":memory:")
pd.DataFrame({"day": [1, 2, 3, 4, 5, 6], "visits": [30, 42, 36, 60, 48, 39]}).to_sql("clinic", con, index=False)
print(pd.read_sql("""
SELECT day, visits,
       ROUND(AVG(visits) OVER (ORDER BY day ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 1) AS avg3
FROM clinic
""", con))
```

The first two averages use fewer than three days, because no earlier rows exist. Either leave them out or say so.

This also shows how SQL and pandas work together: `df.to_sql` puts a DataFrame into a database, and `pd.read_sql` brings an answer back. In daily work, let SQL do the filtering, joining and grouping where the data lives, then use pandas for statistics and charts on the small result.

?check | Where should a 300-million-row table be filtered and grouped before a chart is made? | In pandas, after loading all of the rows | In the database, with SQL | In the charting library, since most of them can summarise data while they draw it | In a spreadsheet | 1 | Reduce the data where it lives, then load the small result into pandas.

---
drill | windows

=== mistakes | Mistakes to watch for
- **Comparing with NULL using `=` or `<>`.** Use `IS NULL`, and decide what should happen to missing values.
- **Using `COUNT(*)` after a left join.** Count a column from the right table.
- **Filtering the right table of a left join in `WHERE`.** Put the condition in `ON`.
- **Summing after a join that repeats rows.** Group the "many" side first, and compare row counts before and after.
- **Fixing repeated rows with `DISTINCT`.** Find out why they repeat.
- **Dividing two integers.** Multiply by `1.0`.
- **Putting a group condition in `WHERE`.** Use `HAVING`.
- **Filtering on a window function in the same query.** Wrap it in a CTE.
- **Pasting user input into the query text.** Use parameters.

=== summary | Summary
| Idea | Remember |
|---|---|
| order of evaluation | FROM, WHERE, GROUP BY, HAVING, SELECT, ORDER BY, LIMIT |
| NULL | unknown; not equal to anything; aggregates skip it |
| COUNT(*), COUNT(x), COUNT(DISTINCT x) | rows; non-missing values; different values |
| conditional aggregation | SUM or AVG of a CASE that gives 1 or 0 |
| inner and left join | matching pairs; everyone on the left |
| anti-join | LEFT JOIN, then WHERE right key IS NULL |
| fan-out | one-to-many joins repeat amounts; aggregate first |
| CTE | WITH name AS (...): one readable step at a time |
| window function | OVER keeps every row: rank, running total, LAG |

**Interview questions.** *What is the difference between WHERE and HAVING?* WHERE filters rows before grouping; HAVING filters groups after it and can use aggregates. *How do you find customers with no orders?* Left join customers to orders and keep rows where the order id is NULL. *How do you get the latest record per user?* ROW_NUMBER partitioned by user and ordered by date descending, in a CTE, then keep 1. *Revenue doubled after you added a join. What do you check?* Whether the key is unique on the joined side: a one-to-many join repeats amounts. *When would you use a window function and not GROUP BY?* When you need a group-level value next to each original row.

=== exam | SQL exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the monthly report for an online pharmacy
Write the queries behind a manager's monthly report. The hidden tests run them on **several different databases** with the same two tables, so do not write any answer by hand:

- `customers(id, name, city)`, where city can be NULL
- `orders(id, customer_id, day, category, amount)`, where day is text like `2026-03-04` and amount can be NULL

Set five text variables, each holding one query:

1. `REVENUE`: columns category, number of orders (all rows), and total amount with missing amounts counted as 0. Largest total first, ties by category.
2. `SILENT`: the names of customers with no orders, in alphabetical order.
3. `BY_CITY`: city (with `unknown` for NULL) and the number of **different customers who ordered**. Every city in `customers` must appear, even with 0. Sort by city.
4. `TOP_ORDER`: name, order id and amount of each customer's largest recorded order. Break ties by the smaller order id. Sort by name.
5. `GROWTH`: month (`YYYY-MM`), total amount with missing amounts as 0, and the change from the previous row (NULL for the first). Sort by month.

project | sqlreport
