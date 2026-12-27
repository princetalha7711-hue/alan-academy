PROJECT_TESTS = r'''
import numpy as np, pandas as pd
_t = pd.DataFrame({"km": [20000, 60000, None, 100000, 45000, 150000], "sold": ["2026-03-01", "2026-03-01", "2026-04-15", "2026-05-20", "2026-06-01", "2026-06-30"],
                   "first_reg": ["2024-03-01", "2020-09-01", "2018-04-15", "2014-01-10", "2022-06-01", "2010-06-30"],
                   "fuel": ["petrol", "diesel", "petrol", "diesel", "electric", None], "make": ["Aster", "Borel", "Aster", "Borel", "Corvo", "Aster"]}, index=["C1", "C2", "C3", "C4", "C5", "C6"])
_p = pd.Series([20000, 15000, 11000, 7000, 30000, 4000], index=_t.index, dtype=float)
_n = pd.DataFrame({"km": [None, 80000], "sold": ["2026-07-01", "2026-07-01"], "first_reg": ["2025-07-01", "2016-07-01"], "fuel": ["hydrogen", "petrol"], "make": ["Zephyr", None]}, index=["N1", "N2"])
_before = _t.copy(deep=True), _n.copy(deep=True)
_f = [0, 0, 1, 1, 0, 1]
assert common(_t["fuel"], 2) == ["diesel", "petrol"] and common(_t["fuel"], 1) == ["diesel", "electric", "petrol"], "common: at least min_count, sorted, no missing values"
_s = smooth_means(_t["make"], _p, 2)
assert {k: round(float(v), 3) for k, v in _s.items()} == {"Aster": 12800.0, "Borel": 12750.0, "Corvo": 19666.667}, "smoothed means with m = 2"
_g = smooth_means(pd.Series(["a", None, "a"]), pd.Series([1.0, 9.0, 2.0]), 1)
assert {k: round(float(v), 3) for k, v in _g.items()} == {"a": 2.333}, "a missing category gets no entry, but its y counts in the mean of all y"
_o = [float(v) for v in out_of_fold(_t["make"], _p, _f, 2)]
assert _o == [7416.67, 7222.22, 21111.11, 19444.44, 7333.33, 21111.11], "encode each fold from the other folds"
_q = _p.copy(); _q["C1"] = 99999.0
assert float(out_of_fold(_t["make"], _q, _f, 2)[0]) == _o[0], "a car must not see its own price"
assert [float(v) for v in out_of_fold(pd.Series(["a", None, "b"]), pd.Series([1.0, 9.0, 2.0]), [0, 0, 1], 1)] == [2.0, 2.0, 5.0], "missing or not in the other folds: their plain mean"
_c = CarPrep(); assert _c.fit(_t, _p) is _c, "fit returns self"
_a, _b = _c.transform(_t), _c.transform(_n)
_cols = ["km_log", "km_missing", "age", "fuel_diesel", "fuel_petrol", "fuel_other", "make_price"]
assert list(_a.columns) == _cols and list(_b.columns) == _cols, "the same columns, in the given order, for training and new cars"
assert list(_a.index) == list(_t.index) and list(_b.index) == ["N1", "N2"], "keep the index"
assert [float(v) for v in _a["km_log"]] == [-1.751, -0.011, -0.011, 0.799, -0.467, 1.441], "km_log: fill with the training median, log1p, then standardise"
assert [int(v) for v in _a["km_missing"]] == [0, 0, 1, 0, 0, 0] and [int(v) for v in _b["km_missing"]] == [1, 0], "km_missing"
assert [float(v) for v in _a["age"]] == [2.0, 5.5, 8.0, 12.4, 4.0, 16.0], "age in years, rounded to 1"
assert _a[["fuel_diesel", "fuel_petrol", "fuel_other"]].astype(int).values.tolist() == [[0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1]], "rare and missing fuels are other"
assert _b[["fuel_diesel", "fuel_petrol", "fuel_other"]].astype(int).values.tolist() == [[0, 0, 1], [0, 1, 0]], "an unseen fuel is other"
assert [float(v) for v in _a["make_price"]] == [12800.0, 12750.0, 12800.0, 12750.0, 19666.67, 12800.0], "make_price for known makes"
assert [float(v) for v in _b["make_price"]] == [14500.0, 14500.0], "unseen or missing make: the mean of all training prices"
assert float(_b["km_log"].iloc[0]) == -0.011 and _c.transform(_n.iloc[[1]]).equals(_b.iloc[[1]]), "new cars use only training numbers, so one row alone gives the same result"
_h = CarPrep().fit_transform(_t, _p, _f)
assert list(_h.columns) == _cols and [float(v) for v in _h["make_price"]] == _o, "fit_transform uses out-of-fold values for make_price"
assert _h.drop(columns="make_price").equals(_a.drop(columns="make_price")), "the other columns are the same as in transform"
_k = CarPrep(min_count=3, m=0).fit(_t.assign(km=50000.0), _p).transform(_t.assign(km=50000.0))
assert list(_k.columns) == ["km_log", "km_missing", "age", "fuel_other", "make_price"] and set(map(float, _k["km_log"])) == {0.0}, "settings are used, and a standard deviation of 0 becomes 1"
assert _t.equals(_before[0]) and _n.equals(_before[1]), "do not change the input table"
'''
STARTER = r'''import numpy as np
import pandas as pd

def common(values, min_count):
    pass

def smooth_means(cats, y, m):
    pass

def out_of_fold(cats, y, folds, m):
    pass

class CarPrep:
    def __init__(self, min_count=2, m=2):
        self.min_count, self.m = min_count, m

    def fit(self, df, price):
        pass

    def transform(self, df):
        pass

    def fit_transform(self, df, price, folds):
        pass
'''
