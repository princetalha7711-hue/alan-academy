PROJECT_TESTS = r'''
import sqlite3
def _db(cust, orders):
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE customers (id INTEGER, name TEXT, city TEXT)")
    con.execute("CREATE TABLE orders (id INTEGER, customer_id INTEGER, day TEXT, category TEXT, amount INTEGER)")
    con.executemany("INSERT INTO customers VALUES (?, ?, ?)", cust)
    con.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", orders)
    return con
_a = _db([(1, "Ayesha", "Lahore"), (2, "Bilal", "Karachi"), (3, "Chen", "Lahore"), (4, "Dana", None)],
         [(101, 1, "2026-01-08", "vitamins", 20), (102, 1, "2026-02-10", "diabetes", 55), (103, 2, "2026-01-15", "diabetes", 60),
          (104, 1, "2026-02-25", "vitamins", 25), (105, 2, "2026-03-02", "vitamins", None)])
_b = _db([(1, "Zara", "Multan"), (2, "Ali", None), (3, "Kiran", "Quetta"), (4, "Hamza", "Quetta")],
         [(7, 1, "2025-11-30", "skin", 40), (8, 1, "2025-12-01", "skin", 40), (9, 2, "2025-12-20", "eye", 80), (10, 2, "2026-02-03", "eye", None)])
def _q(con, s): return con.execute(s).fetchall()
assert _q(_a, REVENUE) == [("diabetes", 2, 115), ("vitamins", 3, 45)], "REVENUE: count all rows, missing amounts are 0, largest first"
assert _q(_b, REVENUE) == [("eye", 2, 80), ("skin", 2, 80)], "REVENUE: ties go by category"
assert _q(_a, SILENT) == [("Chen",), ("Dana",)], "SILENT: customers without orders"
assert _q(_b, SILENT) == [("Hamza",), ("Kiran",)], "SILENT: in alphabetical order"
assert _q(_a, BY_CITY) == [("Karachi", 1), ("Lahore", 1), ("unknown", 0)], "BY_CITY: count each customer once, show unknown with 0"
assert _q(_b, BY_CITY) == [("Multan", 1), ("Quetta", 0), ("unknown", 1)], "BY_CITY: every city appears"
assert _q(_a, TOP_ORDER) == [("Ayesha", 102, 55), ("Bilal", 103, 60)], "TOP_ORDER: one largest recorded order each"
assert _q(_b, TOP_ORDER) == [("Ali", 9, 80), ("Zara", 7, 40)], "TOP_ORDER: ties go to the smaller id"
assert _q(_a, GROWTH) == [("2026-01", 80, None), ("2026-02", 80, 0), ("2026-03", 0, -80)], "GROWTH: change from the previous row"
assert _q(_b, GROWTH) == [("2025-11", 40, None), ("2025-12", 120, 80), ("2026-02", 0, -120)], "GROWTH: months sorted across the year end"
'''
STARTER = r'''REVENUE = """

"""

SILENT = """

"""

BY_CITY = """

"""

TOP_ORDER = """

"""

GROWTH = """

"""
'''
