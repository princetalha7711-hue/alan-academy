PROJECT_TESTS = r'''
import numpy as np
def _err(f, *a):
    try: f(*a)
    except ValueError: return True
    return False
_y = np.zeros(1000, int); _y[[5, 100, 400, 999]] = 1
_k = keep_rows(_y, 10, 0)
assert len(_k) == 44 and len(set(_k)) == 44 and {5, 100, 400, 999} <= set(_k), "every fraud and ratio honest rows for each, without repeats"
assert list(_k) == sorted(_k) and list(_k) == list(keep_rows(_y, 10, 0)), "rising order, and the same seed gives the same rows"
assert list(_k) != list(keep_rows(_y, 10, 1)) and max(_k[:-1]) > 500, "honest rows are drawn at random from the whole table"
assert list(keep_rows(np.array([0, 1, 0, 0]), 10, 0)) == [0, 1, 2, 3], "fewer honest rows than asked for: keep them all"
assert _err(keep_rows, np.zeros(9, int), 5, 0) and _err(keep_rows, np.ones(9, int), 5, 0), "ValueError if one class is missing"
assert np.allclose(correct(np.array([0.0, 0.5, 0.8, 1.0]), 0.1), [0, 1 / 11, 2 / 7, 1]), "odds × kept; 0 stays 0 and 1 stays 1"
assert np.allclose(correct(np.array([0.3, 0.6]), 1.0), [0.3, 0.6]), "all honest rows kept: nothing changes"
def _pay(n, seed):
    r = np.random.default_rng(seed); a = r.lognormal(4, 1.2, n); d = r.normal(size=n); s = r.normal(size=n)
    f = (r.random(n) < 1 / (1 + np.exp(7.4 - 0.5 * np.log(a) - 1.3 * d - 0.8 * s))).astype(int)
    X = np.column_stack([a, d * 1000 + 5000, s, np.full(n, 7.0)]); X[r.random(n) < 0.03, 2] = np.nan; return X, f, a
_A, _f, _a = _pay(12000, 1); _B, _g, _b = _pay(12000, 2)
_c0, _c1 = _A.copy(), _B.copy(); _p = chances(_A, _f, _B, 8, 0, [0])
assert np.shape(_p) == (12000,) and np.isfinite(_p).all() and _p.min() >= 0 and _p.max() <= 1, "one probability per new row, also with missing values and a constant column"
assert np.array_equal(_A, _c0, equal_nan=True) and np.array_equal(_B, _c1, equal_nan=True), "do not change X or X_new"
assert abs(_p.mean() - _g.mean()) < 0.006, "the mean probability must be near the real share of fraud: use correct()"
assert _g[np.argsort(-_p)[:200]].mean() > 5 * _g.mean(), "the top of the list must hold many more frauds than chance"
_u = np.array([0.01, 1.0, 1.0, 1.0]); assert np.allclose(chances(_A * _u, _f, _B * _u, 8, 0, [0]), _p, atol=1e-3), "the unit of a column must not matter: scale the columns"
_s = np.array([[1.0, 10], [2, np.nan], [3, 10], [4, 30], [5, 10], [6, 20]]); _t = np.array([0, 0, 1, 0, 1, 1])
assert np.allclose(chances(_s, _t, np.array([[1.0, 10], [np.nan, 10], [6, np.nan]]), 9, 0), [0.2486, 0.5906, 0.8628], atol=0.004), "median of X for missing values, then scale with the chosen rows"
assert list(queue([0.6, 0.3, 0.2, 0.08, 0.05, 0.01], [20, 100, 40, 900, 100, 2000], 2, 15)) == [3, 1], "largest expected gain first, at most k"
assert list(queue([0.6, 0.3, 0.2, 0.08, 0.05, 0.01], [20, 100, 40, 900, 100, 2000], 9, 15)) == [3, 1, 5], "only rows with a gain above 0"
assert list(queue([0.5, 0.25, 0.5, 0.5], [40, 80, 40, 20], 5, 10)) == [0, 1, 2], "equal gains: smaller row number first; a gain of exactly 0 is left out"
assert list(queue([0.1], [10], 5, 10)) == [] and _err(queue, [0.5, np.nan], [10, 20], 5, 1) and _err(queue, [0.5, 0.5], [np.nan, 20], 5, 1), "an empty list is possible; a missing value is a ValueError"
_r = report(np.array([1, 0, 1, 0, 1]), np.array([100.0, 50, 30.25, 20, 900]), [0.5, 0.2, 0.8, 0.1, 0.9], [0, 1, 2], 12)
assert {k: float(v) for k, v in _r.items()} == {"checks": 3, "frauds": 2, "net": 94.25, "promised": 48.2, "low": 0.208, "high": 0.939}, "the six numbers of a report"
_r = report(np.array([1, 0]), np.array([10.0, 5]), [0.5, 0.5], [], 12)
assert {k: float(v) for k, v in _r.items()} == {"checks": 0, "frauds": 0, "net": 0.0, "promised": 0.0, "low": 0.0, "high": 1.0}, "an empty list"
def _v(a, f, b): return verdict({"checks": 40, "frauds": f, "net": a, "low": 0.2, "high": 0.5}, {"checks": 40, "frauds": 3, "net": b, "low": 0.0, "high": 0.2})
assert _v(5300.4, 14, 3200) == "Use the model: 5,300 euros net, 2,100 more than the simple rule.", "the model wins"
assert _v(-1200, 12, -3000) == "Stop: the queue loses 1,200 euros.", "a loss comes first, also when the simple rule loses more"
assert _v(800, 10, 800) == "Keep the simple rule: the model adds nothing.", "equal is not better"
assert _v(900, 9, 100) == "Use the model: 900 euros net, 800 more than the simple rule. Few frauds: treat this as a first sign.", "fewer than 10 frauds: add the warning"
_q = queue(_p, _b, 60, 15); _m = report(_g, _b, _p, _q, 15); _z = report(_g, _b, _p, list(np.argsort(-_b, kind="stable")[:60]), 15)
assert len(_q) == 60 and _m["net"] > _z["net"] and verdict(_m, _z).startswith("Use the model"), "the whole chain on 12,000 new payments"
_C, _h, _c = _pay(12000, 3); _D, _w, _d = _pay(12000, 4); _p2 = chances(_C, _h, _D, 8, 0, [0])
assert report(_w, _d, _p2, queue(_p2, _d, 60, 15), 15)["promised"] < 15000, "the promise must stay realistic: use the logarithm for the columns in logs"
'''
STARTER = r'''import numpy as np
from sklearn.linear_model import LogisticRegression

def keep_rows(y, ratio, seed):
    pass

def correct(q, kept):
    pass

def chances(X, y, X_new, ratio, seed, logs=()):
    pass

def queue(p, amount, k, cost):
    pass

def report(y, amount, p, rows, cost):
    pass

def verdict(model, simple):
    pass
'''
