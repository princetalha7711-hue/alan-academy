PROJECT_TESTS = r'''
import pandas as pd
def _mk(d): return pd.DataFrame([(c, pd.Timestamp(x), e) for c, l in d.items() for x, e in l], columns=["customer", "date", "euros"]).sample(frac=1, random_state=3)
_o = _mk({"Ana": [("2026-01-05", 48.5), ("2026-02-03", 52.25), ("2026-02-20", 40), ("2026-04-09", 60)], "Ben": [("2026-01-20", 45)], "Cleo": [("2026-01-28", 70), ("2026-02-02", 66), ("2026-04-30", 31.1)],
          "Dov": [("2026-02-11", 39), ("2026-04-15", 41)], "Eli": [("2026-02-20", 80)], "Fay": [("2026-02-21", 20), ("2026-03-01", 20)], "Gus": [("2026-02-25", 55)], "Hana": [("2026-04-02", 33)]})
_r = rfm(_o, pd.Timestamp("2026-03-31"))
assert list(_r.index) == ["Ana", "Ben", "Cleo", "Dov", "Eli", "Fay", "Gus"], "one row per customer, sorted; Hana has no order yet on this day"
assert list(_r.columns) == ["recency", "frequency", "monetary"], "the three columns in this order"
assert [int(v) for v in _r["recency"]] == [39, 70, 57, 48, 39, 30, 34], "days from the last order up to today; later orders are ignored"
assert [int(v) for v in _r["frequency"]] == [3, 1, 2, 1, 1, 2, 1] and float(_r.loc["Ana", "monetary"]) == 140.75, "orders and euros up to today"
assert int(rfm(_o, pd.Timestamp("2026-04-30")).loc["Cleo", "recency"]) == 0, "an order on the day itself counts"
_t = retention(_o)
assert [str(i) for i in _t.index] == ["2026-01", "2026-02", "2026-04"] and [int(c) for c in _t.columns] == [0, 1, 2, 3], "cohorts as text, ages up to the last age of the oldest cohort"
assert [float(v) for v in _t.iloc[0]] == [1.0, 0.667, 0.0, 0.667], "count people, not orders; a past month without orders is 0"
assert [float(v) for v in _t.iloc[1, :3]] == [1.0, 0.25, 0.25] and pd.isna(_t.iloc[1, 3]), "the future is NaN"
assert float(_t.iloc[2, 0]) == 1.0 and _t.iloc[2, 1:].isna().all(), "the youngest cohort has age 0 only"
_y = retention(_mk({"A": [("2025-11-30", 5), ("2026-01-01", 5)], "B": [("2025-12-31", 5)]}))
assert [str(i) for i in _y.index] == ["2025-11", "2025-12"] and [float(v) for v in _y.iloc[0]] == [1.0, 0.0, 1.0] and float(_y.iloc[1, 1]) == 0.0, "cohorts can cross the end of a year"
assert [(int(a), int(b), int(c), float(d)) for a, b, c, d in survival([1, 1, 2, 3, 4, 2, 3, 4, 4, 4], [True] * 5 + [False] * 5)] == [(1, 10, 2, 0.8), (2, 8, 1, 0.7), (3, 6, 1, 0.583), (4, 4, 1, 0.438)], "the ten customers of the lesson"
assert [float(x[3]) for x in survival([1, 3, 3, 3, 3, 3, 3], [True, True, True, False, False, False, False])] == [0.857, 0.857, 0.571], "a month without a loss keeps the share; do not round on the way"
_c = pd.DataFrame({"margin": [12, 12, 12, 12], "retention": [0.6, 0.85, 0.8, 0.85], "cac": [55, 24, 40, 24]}, index=["advert", "friend", "search", "club"])
assert [(n, float(v), float(r), p) for n, v, r, p in channels(_c, 0.01, 12)] == [("club", 66.19, 2.76, 3), ("friend", 66.19, 2.76, 3), ("search", 54.19, 1.35, 6), ("advert", 29.5, 0.54, None)], "value, ratio and payback, best ratio first, ties by name"
assert [(x[0], x[3]) for x in channels(_c, 0.01, 4)] == [("club", 3), ("friend", 3), ("search", None), ("advert", None)], "no payback within a short horizon"
assert channels(pd.DataFrame({"margin": [10], "retention": [0.5], "cac": [15]}, index=["x"]), 0, 2) == [("x", 15.0, 1.0, 2)], "exactly equal counts as paid back"
assert headline(_o, 1) == "Month 1 retention is 43%: best 2026-01 (67%), worst 2026-02 (25%)", "from the counts, without the youngest cohort"
assert headline(_o, 2) == "Month 2 retention is 14%: best 2026-02 (25%), worst 2026-01 (0%)", "a cohort with 0% still counts"
assert headline(_o, 0) == "Month 0 retention is 100%: best 2026-01 (100%), worst 2026-01 (100%)", "ties: the older cohort"
assert headline(_o, 4) == "No cohort has reached month 4 yet", "nobody is that old"
'''
STARTER = r'''import pandas as pd

def rfm(orders, today):
    pass

def retention(orders):
    pass

def survival(months, left):
    pass

def channels(table, rate, horizon):
    pass

def headline(orders, age):
    pass
'''
