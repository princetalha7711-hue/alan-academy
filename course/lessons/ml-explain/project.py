PROJECT_TESTS = r'''
import numpy as np
def _bad(f, *a):
    try: f(*a)
    except ValueError: return True
    return False
def _r(t): return [tuple(float(v) for v in r) for r in t]
def _e(d): return {'curve': _r(d['curve']), 'up': float(d['up']), 'down': float(d['down'])}
def _plan(d): return d if d is None else {int(k): float(v) for k, v in d.items()}
def _loans(seed, n, start):
    r = np.random.default_rng(seed); age = r.integers(20, 75, n); income = (r.gamma(6, 500, n)).round(-1); debt = r.integers(0, 61, n); late = np.minimum(r.geometric(.6, n) - 1, 5)
    X = np.column_stack([age, income, debt, late, np.full(n, 2.0)]).astype(float); return X, (r.random(n) < _box(X, start)).astype(int)
def _box(X, start=-3.0):
    z = start - .00035 * (X[:, 1] - 3000) + .06 * np.maximum(X[:, 2] - 25, 0) + .5 * X[:, 3] * (X[:, 0] < 40) + .2 * X[:, 3]
    return 1 / (1 + np.exp(-z))
def _line(X, y, Z):
    m, s = X.mean(0), X.std(0); k = s > 0; A = np.column_stack([np.ones(len(X)), (X[:, k] - m[k]) / s[k]]); w = np.zeros(A.shape[1])
    for _ in range(12): p = 1 / (1 + np.exp(-A @ w)); w -= np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + 1e-6 * np.eye(len(w)), A.T @ (p - y))
    return 1 / (1 + np.exp(-np.column_stack([np.ones(len(Z)), (Z[:, k] - m[k]) / s[k]]) @ w))
_X, _y = _loans(1, 400, -3.0); _N, _yn = _loans(2, 1500, -3.0); _x = np.array([31., 2100., 48., 1., 2.]); _keep = _X.copy()
_two = lambda Z: Z[:, 0] * Z[:, 1]
_cross = lambda Z: Z[:, 0] * (2 * Z[:, 1] - 1)
_names = ["age", "income", "debt", "late payments", "country"]
_R, _yr = _loans(5, 1500, -4.2); _S, _ys = _loans(6, 1500, -4.2)
assert _e(effect(_box, _X, 2, [0, 20, 40, 60])) == {'curve': [(0.0, 0.0659), (20.0, 0.0659), (40.0, 0.1432), (60.0, 0.3425)], 'up': 1.0, 'down': 0.0}, 'effect: mean curve for debt'
assert _e(effect(_cross, [[1, 0], [2, 1], [3, 1], [4, 0]], 0, [0, 1])) == {'curve': [(0.0, 0.0), (1.0, 0.0)], 'up': 0.5, 'down': 0.5}, 'effect: opposite single cases cancel in the mean, but show in up and down'
assert _e(effect(_box, _X, 4, [1, 2, 3])) == {'curve': [(1.0, 0.1337), (2.0, 0.1337), (3.0, 0.1337)], 'up': 0.0, 'down': 0.0}, 'effect: a column that the box does not use'
assert _r(ale(_box, _X, 2)) == [(0.0, 0.0), (12.0, 0.0), (25.0, 0.0), (36.0, 0.0492), (49.0, 0.1523), (60.0, 0.2812)], 'ale: debt in five intervals'
assert _r(ale(_box, _X, 3)) == [(0.0, 0.0), (1.0, 0.0398), (5.0, 0.2459)], 'ale: equal edges are kept once'
assert _r(ale(_box, _X, 1, 3)) == [(360.0, 0.0), (2350.0, -0.1003), (3280.0, -0.1319), (10060.0, -0.2367)], 'ale: income in three intervals'
assert _r(ale(_box, _X, 4)) == [(2.0, 0.0)], 'ale: a constant column gives one tuple'
assert _r(ale(_two, [[1, 1], [2, 3], [3, 10]], 0, 2)) == [(1.0, 0.0), (2.0, 2.0), (3.0, 12.0)], 'ale: a value equal to an edge belongs to the interval below'
assert _r(ale(_two, [[0, 1], [0, 1], [0, 1], [10, 2]], 0, 4)) == [(0.0, 0.0), (2.5, 2.5), (10.0, 17.5)], 'ale: the edges come from np.quantile'
assert shares(_two, [[0, 0], [2, 4]], [3, 5]) == (4.0, [6.0, 5.0]), 'shares: two columns that work together'
assert shares(_box, _X, _x) == (0.1337, [0.0496, 0.0416, 0.0991, 0.0292, 0.0]), 'shares: one loan against 400 rows'
assert _plan(smallest_change(_box, _X, _x, {1: [2100, 2400, 2700, 3000], 2: list(range(49)), 4: [1, 3]}, .2)) == {2: 34.0}, 'smallest_change: one column is enough'
assert _plan(smallest_change(_box, _X, _x, {1: [2100, 2400, 2700, 3000], 2: list(range(49)), 4: [1, 3]}, .12)) == {1: 2400.0, 2: 26.0}, 'smallest_change: two columns are needed'
assert smallest_change(_box, _X, _x, {1: [2100, 2400, 2700, 3000], 2: list(range(49)), 4: [1, 3]}, .6) == {}, 'smallest_change: already approved'
assert smallest_change(_box, _X, _x, {1: [2100, 2400], 4: [1, 3]}, .2) == None, 'smallest_change: no permitted change is enough'
assert _plan(smallest_change(lambda Z: Z[:, 0] / 10 + Z[:, 1] / 9, [[0, 0], [2, 2]], [2, 2], {0: [1], 1: [1]}, .35)) == {1: 1.0}, 'smallest_change: equal costs, take the lower chance'
assert letter(_names, _x, [.05, .0416, .0991, .0292, 0], {2: 34}) == "Main reasons: debt (48), age (31). Today's answer would be yes with: debt 34 instead of 48.", 'letter: two reasons and one change'
assert letter(_names, _x, [-.02, .05, .05, .004, 0], {2: 21, 1: 3000}) == "Main reasons: income (2100), debt (48). Today's answer would be yes with: income 3000 instead of 2100, debt 21 instead of 48.", 'letter: equal shares, and changes in rising order of the columns'
assert letter(_names, _x, [.009, -.1, 0, 0, 0], None) == 'No single reason stands out. No permitted change is enough.', 'letter: no reason and no change'
assert letter(_names, _x, [.2, 0, 0, 0, 0], {}) == 'The loan is approved.', 'letter: approved'
assert choose(_yn, _box(_N), _line(_X, _y, _N)) == 'Use the box with this kit: Brier 0.1052, simple model 0.1091, baseline 0.1270.', 'choose: the box wins clearly'
assert choose(_ys, _box(_S, -4.2), _line(_R, _yr, _S)) == 'Keep the simple model: Brier 0.0506, box 0.0499, baseline 0.0535.', 'choose: late payment is rare and the gain is small'
assert choose([0, 1, 0, 1], [.6, .4, .5, .5], [.7, .3, .5, .5]) == 'Use neither model: box 0.3050, simple model 0.3700, baseline 0.2500.', 'choose: both are worse than the baseline'
_y0 = np.tile([0.0, 1.0], 10); _p0 = np.where(np.arange(20) < 13, .3 + .4 * _y0, .7 - .4 * _y0)
assert choose(_y0, np.full(20, .5), _p0) == 'Use neither model: box 0.2500, simple model 0.2300, baseline 0.2500.', 'choose: 13 right answers of 20 can be luck: the simple model must beat the baseline by more than two standard errors'
assert _plan(smallest_change(lambda Z: np.where((Z[:, 0] != 2) | (Z[:, 1] != 0), .3, .9), [[0, 0], [10, 1]], [2, 0], {0: [5], 1: [1]}, .3)) == {0: 5.0}, 'smallest_change: divide by the standard deviation, and a chance equal to the limit is approved'
_y1 = np.tile([0.0, 1.0], 20); _k1 = np.where(np.arange(40) < 21, .2, .35)
assert choose(_y1, np.abs(_y1 - _k1), np.abs(_y1 - .3)) == 'Keep the simple model: Brier 0.0900, box 0.0792, baseline 0.2500.', 'choose: a gain of 1.6 standard errors is not enough for the box'
assert choose(_y1[:20], np.full(20, .8), np.full(20, .9)) == 'Use neither model: box 0.3400, simple model 0.4100, baseline 0.2500.', 'choose: the box must also be below the baseline'
_a, _p = shares(_box, _X, _x)
assert abs(_a + sum(_p) - _box(_x[None])[0]) < .001, "shares: base and shares must add up to the prediction"
_G = np.array([[1, float("nan")], [2, 3]])
assert _bad(effect, _two, _G, 0, [1, 2]) and _bad(ale, _two, _G, 0) and _bad(shares, _two, _G, [1, 2]) and _bad(smallest_change, _two, _G, [1, 2], {0: [1]}, .1), "a missing value in X is a ValueError: call check first"
assert _bad(shares, _two, [[1, 2], [3, 4]], [1, float("nan")]) and _bad(shares, _two, np.ones((3, 11)), np.ones(11)), "shares: a missing value in x or more than 10 columns is a ValueError"
assert _bad(choose, [0, 1, 1], [.2, .3, float("nan")], [.2, .3, .4]), "choose: a missing value is a ValueError"
assert np.array_equal(_X, _keep), "your functions must not change the table X"
'''
STARTER = r'''import numpy as np
from itertools import combinations, product
from math import factorial

def check(X):          # finished: call it first in rules 1 to 4; it returns a copy
    X = np.array(X, dtype=float)
    if X.ndim != 2 or X.size == 0:
        raise ValueError("X needs rows and columns")
    if np.isnan(X).any():
        raise ValueError("missing values: fill or remove them first")
    return X

def effect(predict, X, j, grid):
    pass

def ale(predict, X, j, bins=5):
    pass

def shares(predict, X, x):
    pass

def smallest_change(predict, X, x, options, limit):
    pass

def letter(names, x, parts, plan):
    pass

def choose(y, p_box, p_simple):
    pass
'''
