PROJECT_TESTS = r'''
import pandas as pd
_E = "9999-12-31"
_raw = pd.DataFrame({
    "order_id": [" a3", "A1", "A2", "A2 ", "A4", "a5", "A5", "A6"],
    "customer_id": ["c1", "C1", " C2", "C2", "C9", "C2", "C2", "C1"],
    "day": ["2026-03-15", "2026-02-10", "2026-03-01", "2026-03-01", "2026-03-02", "2026-03-20", "2026-03-20", "2025-12-30"],
    "status": ["PAID", "paid ", "paid", "Pending", "Canceled", "paid", "refunded", "payed"],
    "amount": ["60.10", "100.25", "80", "80", "50", "35.5", "35.5", "n/a"],
    "loaded_at": ["2026-03-15", "2026-02-10", "2026-03-04", "2026-03-01", "2026-03-02", "2026-03-20", "2026-03-20", "2026-01-01"]})
_dim = pd.DataFrame({"customer_key": [1, 2, 3], "customer_id": ["C1", "C1", "C2"], "city": ["Leeds", "York", "York"],
    "valid_from": ["2026-01-01", "2026-03-15", "2026-01-01"], "valid_to": ["2026-03-15", _E, _E]})
_rc, _dc = _raw.copy(), _dim.copy()
_s = stage_orders(_raw)
assert list(_s.columns) == list(_raw.columns), "stage_orders: the same six columns"
assert _s["order_id"].tolist() == ["A1", "A2", "A3", "A4", "A5", "A6"] and _s.index.tolist() == list(range(6)), "stage_orders: clean ids, one row per order, sorted, index from 0"
assert _s["customer_id"].tolist() == ["C1", "C2", "C1", "C9", "C2", "C1"], "stage_orders: clean customer numbers"
assert _s["status"].tolist() == ["paid", "paid", "paid", "cancelled", "refunded", "payed"], "stage_orders: latest version, a tie goes to the lower row, canceled becomes cancelled"
assert _s["amount"].isna().tolist() == [False] * 5 + [True] and float(_s["amount"][2]) == 60.1, "stage_orders: amounts are numbers, unreadable ones are NaN"
assert _raw.equals(_rc), "stage_orders must not change raw"
assert {k: int(v) for k, v in run_tests(_s, _dim).items()} == {"unique_order_id": 0, "not_null_amount": 1, "accepted_status": 1, "known_customer": 1}, "run_tests on the staged orders"
_b = pd.concat([_s, _s.iloc[[0, 0, 3]]], ignore_index=True)
assert {k: int(v) for k, v in run_tests(_b, _dim).items()} == {"unique_order_id": 5, "not_null_amount": 1, "accepted_status": 1, "known_customer": 2}, "run_tests: count all rows with a repeated order_id"
_n = add_version(_dim, "C2", "Hull", "2026-04-01")
assert _n.values.tolist() == [[1, "C1", "Leeds", "2026-01-01", "2026-03-15"], [2, "C1", "York", "2026-03-15", _E], [3, "C2", "York", "2026-01-01", "2026-04-01"], [4, "C2", "Hull", "2026-04-01", _E]], "add_version: close the current row and add a new one"
assert add_version(_n, "C2", "Hull", "2026-05-01").values.tolist() == _n.values.tolist(), "add_version: the same city changes nothing"
_m = add_version(_n, "C7", "Bath", "2026-04-02")
assert _m.values.tolist()[-1] == [5, "C7", "Bath", "2026-04-02", _E] and len(_m) == 5 and _m.index.tolist() == list(range(5)), "add_version: a new customer"
_k = add_version(_n, "C1", "Leeds", "2026-06-01")
assert _k.values.tolist()[0] == [1, "C1", "Leeds", "2026-01-01", "2026-03-15"] and _k.values.tolist()[1][4] == "2026-06-01" and len(_k) == 5, "add_version: a customer can move back, and old versions stay closed as they were"
assert _dim.equals(_dc), "add_version must not change dim"
_f = build_fact(_s, _dim)
assert list(_f.columns) == ["order_id", "day", "customer_key", "status", "amount"], "build_fact: the five columns"
assert _f["order_id"].tolist() == _s["order_id"].tolist() and _f.index.tolist() == list(range(6)), "build_fact: one row per order, sorted"
assert _f["customer_key"].tolist() == [1, 3, 2, 0, 3, 0], "build_fact: the version valid on the day; 0 if there is none"
assert "int" in str(_f["customer_key"].dtype), "build_fact: keys are whole numbers"
_new = pd.DataFrame({"order_id": ["B1", "A1"], "day": ["2026-03-21", "2026-02-10"], "customer_key": [2, 1], "status": ["paid", "cancelled"], "amount": [12.0, 100.25]})
_fc = _f.copy(); _u = upsert(_f, _new)
assert _u["order_id"].tolist() == ["A1", "A2", "A3", "A4", "A5", "A6", "B1"] and _u["status"][0] == "cancelled" and _u.index.tolist() == list(range(7)), "upsert: replace the same order, add the new one"
assert upsert(_u, _new).equals(_u), "upsert: a second run changes nothing"
assert _f.equals(_fc), "upsert must not change mart"
assert float(revenue(_f, _dim)) == round(100.25 + 80 + 60.1, 2), "revenue: paid orders only"
assert {k: float(v) for k, v in revenue(_f, _dim, by_city=True).items()} == {"Leeds": 100.25, "York": 140.1}, "revenue by the city at the time of the order"
_g = pd.concat([_f, pd.DataFrame({"order_id": ["Z1", "Z2"], "day": ["2026-03-01"] * 2, "customer_key": [0, 1], "status": ["paid"] * 2, "amount": [7.5, None]})], ignore_index=True)
assert float(revenue(_g, _dim)) == round(100.25 + 80 + 60.1 + 7.5, 2), "revenue: a missing amount counts as 0"
assert {k: float(v) for k, v in revenue(_g, _dim, by_city=True).items()} == {"Leeds": 100.25, "York": 140.1, "unknown": 7.5}, "revenue: key 0 is the city unknown"
'''
STARTER = r'''import pandas as pd

def stage_orders(raw):
    pass

def run_tests(stg, dim):
    pass

def add_version(dim, customer_id, city, day):
    pass

def build_fact(stg, dim):
    pass

def upsert(mart, batch):
    pass

def revenue(fact, dim, by_city=False):
    pass
'''
