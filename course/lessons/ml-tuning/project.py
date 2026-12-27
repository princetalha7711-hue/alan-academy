PROJECT_TESTS = r'''
import numpy as np
_sp = {"alpha": ("log", 0.01, 100), "k": ("int", 1, 4), "kind": ("choice", ["a", "b"])}
_d = draw(_sp, 400, 1)
assert len(_d) == 400 and all(list(s) == ["alpha", "k", "kind"] for s in _d), "n dictionaries with every name of the space"
assert all(0.01 <= s["alpha"] <= 100 for s in _d) and 140 <= sum(s["alpha"] < 1 for s in _d) <= 260, "log-uniform: half of the draws lie below 1 here"
assert {s["k"] for s in _d} == {1, 2, 3, 4} and all(type(s["k"]) is int for s in _d), "whole numbers, both ends included, as Python int"
assert {s["kind"] for s in _d} == {"a", "b"}, "choice takes elements of the list"
assert draw(_sp, 5, 7) == draw(_sp, 5, 7) and draw(_sp, 5, 7) != draw(_sp, 5, 8), "the seed decides the draws"
_f = make_folds(23, 5, 3)
assert sorted(np.bincount(np.asarray(_f).astype(int)).tolist()) == [4, 4, 5, 5, 5], "fold sizes differ by at most 1"
assert list(_f) == list(make_folds(23, 5, 3)) and list(_f) != list(make_folds(23, 5, 4)) and list(_f) != [i % 5 for i in range(23)], "random order, fixed by the seed"

def _mean(X, y, Z, s): return np.full(len(Z), y.mean() + s["add"])
_x = np.arange(6.0).reshape(-1, 1); _y = np.array([1.0, 2, 3, 4, 5, 9]); _g = np.array([0, 1, 2, 0, 1, 2])
assert np.allclose(fold_errors(_mean, _x, _y, {"add": 0}, _g), [2.7041634566, 1.6770509831, 4.2426406871]), "train on the other folds, RMSE on this one"
def _bad(X, y, Z, s):
    if s["m"] == "stop" and 0.0 in Z: raise ValueError("no")
    p = np.zeros(len(Z)); p[0] = np.nan if s["m"] == "nan" and 5.0 in Z else 0; return p
assert [np.isinf(v) for v in fold_errors(_bad, _x, _y, {"m": "stop"}, _g)] == [True, False, False], "a learner that stops gives inf for this fold only"
assert [np.isinf(v) for v in fold_errors(_bad, _x, _y, {"m": "nan"}, _g)] == [False, False, True], "a prediction that is not finite gives inf"
_t = search(_mean, _x, _y, [{"add": 5}, {"add": 0}, {"add": 0, "note": 2}, {"add": -9}], _g)
assert [s for _, s in _t] == [{"add": 0}, {"add": 0, "note": 2}, {"add": 5}, {"add": -9}] and np.isclose(_t[0][0], 2.8746183756), "sorted by the mean error; equal means keep their order"
def _raises(*a):
    try: search(*a)
    except ValueError: return True
    return False
assert _raises(_mean, _x, np.array([0.0, 1, 0, 1, 1, 0]), [{"add": 0}], _g), "a yes/no outcome must be refused"
assert _raises(_mean, _x, np.array([1.0, 2, np.nan, 4, 5, 9]), [{"add": 0}], _g), "a missing outcome must be refused"
assert _raises(_bad, _x, _y, [{"m": "stop"}, {"m": "nan"}], _g), "stop if no candidate works"

_r = np.random.default_rng(5); _n = 90
_X = np.column_stack([_r.normal(45, 12, _n), _r.normal(30000, 8000, _n), np.full(_n, 7.0), _r.normal(size=(_n, 12))]); _Y = 100 + 1.5 * _X[:, 0] + 0.002 * _X[:, 1] + _r.normal(0, 15, _n); _X[::9, 1] = np.nan
_C = [{"alpha": a} for a in (0.1, 10, 100000)]
def _want(X, y, ok, ik, seed):
    F = np.asarray(make_folds(len(y), ok, seed)); out = ([], [], [])
    for f in range(ok):
        A, a, B, b = X[F != f], y[F != f], X[F == f], y[F == f]; G = np.asarray(make_folds(len(a), ik, seed)); m = []
        for c in _C: m.append(np.mean([np.sqrt(np.mean((ridge(A[G != g], a[G != g], A[G == g], c) - a[G == g]) ** 2)) for g in range(ik)]))
        c = _C[int(np.argmin(m))]; out[0].append(np.sqrt(np.mean((ridge(A, a, B, c) - b) ** 2))); out[1].append(np.sqrt(np.mean((a.mean() - b) ** 2))); out[2].append(c)
    return out
_seen = []
def _spy(X, y, Z, s): _seen.append(len(y)); return ridge(X, y, Z, s)
_q, _w = nested(_spy, _X, _Y, _C, 5, 4, 2), _want(_X, _Y, 5, 4, 2)
assert len(_q) == 3 and np.allclose(_q[0], _w[0]) and list(_q[2]) == _w[2], "the inner search may see only the rows outside the outer fold"
assert np.allclose(_q[1], _w[1]), "the baseline is the mean of the training rows of each outer fold"
assert set(_seen) == {54, 72}, "fit inside 72 rows for the search, and once on all 72 for the outer fold"
assert np.mean(_q[0]) < 0.8 * np.mean(_q[1]), "raw units, a constant column and missing values must work"
_N = _r.normal(size=(60, 15)); _z = _r.normal(size=60); _p = nested(ridge, _N, _z, _C, 5, 4, 0)
assert not verdict(_p[0], _p[1], 48, 12).startswith("Use"), "nothing to learn: the tuner must not recommend the model"

assert verdict([10, 12, 9, 13, 8], [13, 15, 12.5, 16, 11], 80, 20) == "Use the tuned model: it lowers the error by 3.10 (95% interval 2.68 to 3.52).", "base - tuned with the corrected interval"
assert verdict([10, 12, 9, 13, 8], [13, 15, 12.5, 16, 11], 80, 20, margin=3) == "Keep the baseline for now: it lowers the error by 3.10 (95% interval 2.68 to 3.52).", "the whole interval must lie above the margin"
assert verdict([11, 12, 9, 12, 10], [12, 15, 10, 14, 11], 80, 20) == "Keep the baseline for now: it lowers the error by 1.60 (95% interval -0.07 to 3.27).", "the corrected interval contains 0"
assert verdict([12, 15, 10.5, 14, 11], [9, 12, 8, 11, 8], 80, 20) == "Do not use the tuned model: it lowers the error by -2.90 (95% interval -3.32 to -2.48).", "a model that is clearly worse"
assert verdict([1, float("inf"), 1], [5, 5, 5], 80, 40) == "Do not use the model: an error of the tuned model is not a finite number.", "infinite errors"
'''
STARTER = r'''import numpy as np
from scipy import stats

def ridge(X_train, y_train, X_new, settings):      # finished: a learner to try your tool on
    middle = np.nanmedian(X_train, axis=0)
    A = np.where(np.isfinite(X_train), X_train, middle)
    B = np.where(np.isfinite(X_new), X_new, middle)
    mean, sd = A.mean(axis=0), A.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1)               # a constant column gets the spread 1
    Z = (A - mean) / sd
    w = np.linalg.solve(Z.T @ Z + settings["alpha"] * np.eye(Z.shape[1]),
                        Z.T @ (y_train - y_train.mean()))
    return y_train.mean() + (B - mean) / sd @ w

def draw(space, n, seed):
    pass

def make_folds(n, k, seed):
    pass

def fold_errors(learn, X, y, settings, folds):
    pass

def search(learn, X, y, candidates, folds):
    pass

def nested(learn, X, y, candidates, outer_k, inner_k, seed):
    pass

def verdict(tuned, base, n_train, n_test, margin=0):
    pass
'''
