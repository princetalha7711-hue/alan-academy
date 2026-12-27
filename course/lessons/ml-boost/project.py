PROJECT_TESTS = r'''
import copy
import numpy as np, pandas as pd
def _trips(n, seed):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"km": r.uniform(1, 20, n).round(1), "stops": r.integers(0, 9, n), "rain": (r.random(n) < .3).astype(int), "depot": np.ones(n)})
    return d, (10 + 2 * d.km + 3 * d.stops + 6 * d.rain + r.normal(0, 4, n)).round()
def _r(v, k=3): return [round(float(x), k) + 0.0 for x in v]
def _s(s): return None if s is None else (s["column"], round(float(s["limit"]), 4), round(float(s["yes"]), 3), round(float(s["no"]), 3))
def _refuses(f, name):
    try: f()
    except ValueError as e: return name in str(e)
    return False
_X = pd.DataFrame({"km": [1, 2, 3, 4, 5, 6]}); _y = [10, 12, 14, 30, 32, 40]
_T, _t = _trips(100, 1); _N, _n = _trips(200, 2)
assert _s(best_stump(_X, [-13, -11, -9, 7, 9, 17], min_leaf=1)) == ("km", 3.5, -11.0, 11.0), "best_stump: the six deliveries"
assert _s(best_stump(_X, [-2, 0, 2, -4, -2, 6], 1)) == ("km", 5.5, -1.2, 6.0), "best_stump: the second round"
assert _s(best_stump(_X, [-2, 0, 2, -4, -2, 6], 3)) == ("km", 3.5, 0.0, 0.0), "best_stump: both sides keep at least min_leaf rows"
assert _s(best_stump(pd.DataFrame({"b": [1, 2, 3, 4], "a": [1, 2, 3, 4]}), [1, -1, -1, 1], 1)) == ("b", 1.5, 1.0, -0.333), "best_stump: ties go to the first column, then to the smaller limit"
assert best_stump(_X, _y) is None and best_stump(pd.DataFrame({"a": [7, 7, 7, 7]}), [1, 2, 3, 4], 1) is None, "best_stump: None if no limit is allowed"
assert _s(best_stump(pd.DataFrame({"income": [21000, 35500, 60000, 82000], "one": [1, 1, 1, 1]}), [-3, -1, 2, 2], 1)) == ("income", 47750.0, -2.0, 2.0), "best_stump: raw units and a constant column"
_m = boost(_X, _y, rate=1, rounds=2, min_leaf=1)
assert _m["start"] == 23 and _m["rate"] == 1 and [_s(s) for s in _m["stumps"]] == [("km", 3.5, -11.0, 11.0), ("km", 5.5, -1.2, 6.0)], "boost: two rounds with rate 1"
_h = boost(_X, pd.Series(_y, index=[9, 8, 7, 3, 2, 1]), rate=0.5, rounds=2, min_leaf=1)
assert _r(predict(_h, _X)) == [14.75, 14.75, 14.75, 31.25, 31.25, 31.25], "boost and predict: rate 0.5, and y matched by position"
assert _r(predict(_h, _X, 1)) == [17.5, 17.5, 17.5, 28.5, 28.5, 28.5] and _r(predict(_h, _X, 0)) == [23.0] * 6, "predict: only the first rounds"
assert boost(_X, _y)["stumps"] == [] and boost(_X, _y, rounds=0, min_leaf=1)["stumps"] == [], "boost: no allowed question, or no rounds"
_a, _b = _T.copy(), _t.copy(); _f = boost(_T, _t, 1.0, 30)
assert _T.equals(_a) and _t.equals(_b), "the inputs must not change"
assert _r(predict(_f, _N[["rain", "km", "depot", "stops"]].assign(extra="x"))) == _r(predict(_f, _N)), "predict: columns are found by name"
_g = _T.copy(); _g.loc[4, "stops"] = np.nan
assert _refuses(lambda: best_stump(_g, _t), "stops") and _refuses(lambda: boost(_g, _t), "stops") and _refuses(lambda: predict(_f, _g), "stops"), "a missing value: ValueError with the name of the column"
assert len(predict(_f, _N.assign(depot=np.nan))) == 200, "predict: a missing value in a column that no stump uses does no harm"
_v = pd.DataFrame({"km": [1, 6]}); _p = {"start": 0.0, "rate": 1, "stumps": [{"column": "km", "limit": 3, "yes": s, "no": s} for s in (2, 2, -1, 1.5, 1, 3)]}
assert [best_rounds(_p, _v, [4.4, 4.4], p) for p in (1, 2, 9)] == [2, 4, 4], "best_rounds: patience decides how long you wait"
assert best_rounds(_p, _v, [0, 0]) == 0 and best_rounds(_p, _v, [2.5, 2.5]) == 1, "best_rounds: 0 is possible, and ties keep the smaller number"
_e = fit_early(_T, _t, 0.3, 150, 8)
assert len(_e["stumps"]) == 102 and abs(_e["start"] - _t.mean()) < 1e-9, "fit_early: every fifth row chooses the rounds, then all rows train the model"
assert _r(predict(_e, _N)[:3]) == [25.854, 49.022, 65.006], "fit_early: predictions for new deliveries"
assert report(_e, _N, _n) == "Average miss 3.7 minutes against 12.4 for the mean (70% less): use the model", "report: the model helps"
_z = np.random.default_rng(0); _Z = pd.DataFrame({"income": _z.uniform(2e4, 9e4, 200).round(), "id": _z.permutation(200)}); _q = _z.normal(100, 20, 200)
assert report(fit_early(_Z[:100], _q[:100], max_rounds=30), _Z[100:], _q[100:]).endswith("for the mean: keep the mean"), "report: columns without any information"
assert report({"start": 10.0, "rate": 1, "stumps": [{"column": "km", "limit": 3, "yes": 1.0, "no": 1.0}]}, _v, [20, 20]) == "Average miss 9.0 minutes against 10.0 for the mean: keep the mean", "report: exactly 90% is not below 90%"
'''
STARTER = r'''import numpy as np
import pandas as pd

def best_stump(X, residual, min_leaf=5):
    pass

def boost(X, y, rate=0.1, rounds=100, min_leaf=5):
    pass

def predict(model, X, rounds=None):
    pass

def best_rounds(model, X_val, y_val, patience=10):
    pass

def fit_early(X, y, rate=0.1, max_rounds=200, patience=10, min_leaf=5):
    pass

def report(model, X_new, y_new):
    pass
'''
