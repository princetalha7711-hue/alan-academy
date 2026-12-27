PROJECT_TESTS = r'''
import numpy as np
assert [list(map(int, f)) for f in folds(7, 3)] == [[0, 3, 6], [1, 4], [2, 5]], "row i goes to fold i % k"
_x = np.array([[-2.0], [-1], [0], [1], [2]]); _y = np.array([-5.0, -1, 0, 3, 3])
_i, _w = ridge(_x, _y, 0)
assert abs(_i) < 1e-9 and np.allclose(_w, [2]), "alpha 0 is least squares"
_i, _w = ridge(_x + 10, _y + 50, 5)
assert np.allclose(_w, [1]) and np.isclose(_i, 40), "shrink on the scaled column, then return to the original units"
_r = np.random.default_rng(4); _n = 90
_X = _r.normal(size=(_n, 12)) * np.array([1, 1000] + [1] * 10) + 5; _t = 50 + 4 * _X[:, 0] - 0.003 * _X[:, 1] + _r.normal(0, 5, _n)
_i, _w = ridge(_X, _t, 20); _km = _X.copy(); _km[:, 1] /= 1000; _i2, _w2 = ridge(_km, _t, 20)
assert np.shape(_w) == (12,) and np.allclose(_i + _X @ _w, _i2 + _km @ _w2), "the unit of a column must not change the predictions"
_c = cv_table(_X, _t, [0, 10, 1000], 5)
assert list(_c) == [0, 10, 1000] and all(len(v) == 2 for v in _c.values()), "one (mean, se) for each alpha"
def _want(al, k):
    out = []
    for f in range(k):
        te = np.arange(_n) % k == f; A = _X[~te]; m, s = A.mean(0), A.std(0); Z = (A - m) / s; b = _t[~te]
        w = np.linalg.solve(Z.T @ Z + al * np.eye(12), Z.T @ (b - b.mean())); out.append(np.sqrt(np.mean((_t[te] - b.mean() - (_X[te] - m) / s @ w) ** 2)))
    return np.mean(out), np.std(out, ddof=1) / k ** 0.5
assert all(np.allclose(_c[a], _want(a, 5), atol=0.0011) for a in _c), "fold errors: fit on the other rows only, then mean and standard error"
assert all(round(float(v), 3) == float(v) for p in _c.values() for v in p), "round mean and se to 3"
assert choose({0.1: (5.0, 0.2), 1: (4.8, 0.3), 10: (5.1, 0.3), 100: (5.2, 0.1)}) == 10, "the largest alpha within one standard error; the limit itself counts"
assert choose({1: (4.0, 0.1), 10: (4.0, 0.5), 100: (4.4, 0.1)}) == 100, "with equal means, the best alpha is the larger one"
assert choose({100: (9.0, 0.1), 1: (4.0, 0.0), 10: (4.2, 0.1)}) == 1, "the order of the table does not matter"
assert stop_round([9, 7, 6, 5.5, 5.8, 5.6, 5.9], 3) == 3, "the best round"
assert stop_round([5, 4, 4.5, 4.6, 1], 2) == 1, "training stopped before the last round"
assert stop_round([5, 4, 4, 4, 3], 2) == 1 and stop_round([5, 4, 4, 3], 2) == 3, "an equal error is no improvement"
assert stop_round([3, 2, 1], 5) == 2, "training may end before patience runs out"
_d = [diagnose(*v) for v in [(10.8, 11.2, 14, 5), (4.9, 12.9, 14, 5), (5.6, 6.3, 14, 5), (0.4, 15, 14, 5), (8, 12, 14, 5), (6, 7.1, 14, 5), (6, 14, 14, 5)]]
assert _d == ["underfitting", "overfitting", "good fit", "no better than baseline", "underfitting and overfitting", "good fit", "no better than baseline"], "the six rules, in order"
'''
STARTER = r'''import numpy as np

def folds(n, k):
    pass

def ridge(X, y, alpha):
    pass

def cv_table(X, y, alphas, k):
    pass

def choose(table):
    pass

def stop_round(errors, patience):
    pass

def diagnose(train, val, baseline, floor):
    pass
'''
