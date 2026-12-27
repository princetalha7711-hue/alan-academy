PROJECT_TESTS = r'''
import math
import numpy as np
_x = [[-2], [-1], [1], [2]]; _y = [0, 1, 0, 1]
assert [float(v) for v in fit(_x, _y, rate=1, steps=1)] == [0.0, 0.1], "one step from zero: scale, subtract rate times the average of (p - y) times the scaled feature, then go back to real units"
assert [float(v) for v in fit(_x, _y, rate=1, steps=0)] == [0.0, 0.0], "no steps: all weights are 0"
_p = [[v] for v in (-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5)]
_w = [float(v) for v in fit(_p, [0, 0, 0, 1, 0, 1, 1, 1], rate=0.5)]
assert abs(_w[0]) < 0.002 and abs(_w[1] - 1.282) < 0.002, "the eight pumps of the lesson"
_r = np.random.default_rng(5); _n = 300
_X = np.column_stack([_r.normal(0, 1, _n), _r.integers(0, 2, _n), _r.uniform(0, 3, _n)])
_t = (_r.random(_n) < 1 / (1 + np.exp(-(-1.5 + 1.2 * _X[:, 0] + 1.5 * _X[:, 1] - 0.4 * _X[:, 2])))).astype(int)
_f = [float(v) for v in fit(_X, _t)]
assert len(_f) == 4 and all(round(v, 3) == v for v in _f), "the intercept and one weight per column, rounded to 3"
_A = np.column_stack([np.ones(_n), _X]); _g = _A.T @ (1 / (1 + np.exp(-_A @ np.array(_f))) - _t) / _n
assert np.abs(_g).max() < 0.01, "after 2,000 steps the gradient should be close to zero: update all weights together"
_a = np.column_stack([_r.integers(18, 90, 600), _r.integers(0, 11, 600)]).astype(float)
_u = (_r.random(600) < 1 / (1 + np.exp(-(-6 + 0.04 * _a[:, 0] + 0.6 * _a[:, 1])))).astype(int)
_f = [float(v) for v in fit(_a, _u)]
assert float(log_loss(_u, chance(_a, _f))) < 0.6 and 0 < _f[1] < 0.2, "raw ages must work too: scale the columns inside fit"
assert len(fit([[1, 5], [2, 5], [3, 5]], [0, 1, 1])) == 3, "a column that never changes has a standard deviation of 0: divide by 1"
assert [float(v) for v in chance([[0, 0], [1, 2], [3, 0]], [-1, 0.5, 1])] == [0.269, 0.818, 0.622], "score, then sigmoid, one probability per row"
assert float(chance(np.array([[4.0]]), [0, 0])[0]) == 0.5, "a score of 0 is a chance of 0.5, and X can be an array"
assert float(log_loss([1, 0, 1, 1], [0.8, 0.3, 0.6, 0.9])) == 0.299, "the four trains of the lesson"
assert float(log_loss([1, 0], [0.5, 0.5])) == 0.6931, "always 0.5 costs log 2"
assert math.isfinite(float(log_loss([1, 0], [0.0, 0.5]))) and 17 < float(log_loss([1, 0], [0.0, 0.5])) < 18, "a sure error is very expensive, but not infinite"
assert float(log_loss([1, 0], [1.0, 0.0])) == 0, "perfect and certain predictions cost 0"
assert float(limit(5, 200)) == 0.025 and float(limit(10, 30)) == 0.333, "cost of a call back divided by the cost of a missed case"
assert float(limit(50, 20)) == 1.0, "never above 1"
_c = ["Noor", "Ali", "Mia", "Tom", "Eva"]; _q = [0.4, 0.7, 0.05, 0.7, 0.2]
assert list(queue(_c, _q, 0.1, 3)) == ["Ali", "Tom", "Noor"], "highest first, ties by name, at most slots names"
assert list(queue(_c, _q, 0.2, 10)) == ["Ali", "Tom", "Noor", "Eva"], "exactly at the limit counts"
assert list(queue(["Zoe", "Ben"], [0.5, 0.5], 0.5, 1)) == ["Ben"], "sort before you cut the list"
assert list(queue(_c, _q, 0.9, 3)) == [], "nobody reaches the limit"
_o = odds_ratios(["age", "fever"], [-2, 0.05, 1.1])
assert {k: float(v) for k, v in _o.items()} == {"age": 1.05, "fever": 3.0}, "e to the power of each weight, without the intercept"
_o = odds_ratios(["age", "fever"], [-2, 0.05, 1.1], {"age": 10})
assert {k: float(v) for k, v in _o.items()} == {"age": 1.65, "fever": 3.0}, "ten units: multiply the weight by 10 before e to the power"
'''
STARTER = r'''import numpy as np

def fit(X, y, rate=0.1, steps=2000):
    pass

def chance(X, w):
    pass

def log_loss(y, p):
    pass

def limit(call_cost, miss_cost):
    pass

def queue(names, p, limit, slots):
    pass

def odds_ratios(cols, w, units=None):
    pass
'''
