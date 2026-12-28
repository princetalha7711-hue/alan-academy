PROJECT_TESTS = r'''
import numpy as np
_nan = float("nan")
_X = np.array([[1.0, 2.0, 5.0, 9.0], [2.0, 4.1, 5.0, 1.0], [3.0, 6.0, 5.0, _nan], [4.0, 8.1, 5.0, 7.0], [1.0, 2.0, 5.0, 9.0], [3.0, 6.0, 5.0, _nan]])
_y = np.array([1.0, 2, 3, 4, 5, 6])
_a = audit(_X, _y)
assert _a["rows"] == 6 and _a["missing"] == 2, "count the rows, and the cells of X that are not finite"
assert _a["repeated"] == 1, "one complete row repeats an earlier row; rows with a missing cell do not count"
assert [int(j) for j in _a["constant"]] == [2], "column 2 has only one value"
assert [[int(i) for i in p] for p in _a["related"]] == [[0, 1]], "only columns 0 and 1 are related; constant columns are left out"
_b = audit(np.array([[1.0, 9.0, _nan], [2.0, 7.0, _nan], [3.0, 5.1, _nan], [4.0, _nan, _nan]]), _y[:4])
assert [int(j) for j in _b["constant"]] == [2] and [[int(i) for i in p] for p in _b["related"]] == [[0, 1]], "an empty column counts as constant; a strong negative correlation also counts, over the rows where both values exist"
def _stops(f, *a):
    try: f(*a)
    except ValueError: return True
    return False
assert _stops(audit, _X, np.array([1.0, 2, 3, 4, _nan, 6])), "a missing outcome must raise a ValueError"

_seen = []
def _spy(X, y, Z):
    _seen.append((len(X), len(Z))); assert not set(X[:, 0]) & set(Z[:, 0]), "a row must never be predicted by a model that was trained on it"
    return np.full(len(Z), y.mean())
_U = np.arange(23.0).reshape(-1, 1); _v = np.arange(23.0) ** 2
_p = np.asarray(out_of_fold(_spy, _U, _v, 5, 3)); _f = make_folds(23, 5, 3)
assert _p.shape == (23,) and len(_seen) == 5, "one prediction for each row, and one call of learn for each fold"
assert np.allclose(_p, [_v[_f != g].mean() for g in _f]), "each prediction belongs in the place of its own row"

assert choose({"one": 50.0, "line": 44.0, "forest": 43.1}, 1) == "line", "the first model within the margin of the best"
assert choose({"one": 50.0, "line": 44.0, "forest": 43.1}, 0) == "forest", "margin 0: only the best is left"
assert choose({"one": 50.0, "line": 44.0, "forest": 43.0}, 7) == "one", "a loss of exactly best + margin is still inside the margin"
assert choose({"one": _nan, "line": 44.0, "forest": float("inf")}, 1) == "line", "a loss that is not finite is never chosen"
assert _stops(choose, {"one": _nan, "line": float("inf")}, 1), "raise a ValueError if no loss is finite"

_r = np.random.default_rng(1); _s = _r.gamma(2, 20, 300); _m = _s - _r.normal(4, 15, 300)
_g = gain(_s, _m, 4000, 0)
assert len(_g) == 3 and np.isclose(_g[0], np.mean(_s - _m)), "the mean of simple - model, so that a positive number is a saving"
_h = 1.96 * np.std(_s - _m) / np.sqrt(300)
assert abs(_g[1] - (_g[0] - _h)) < 0.35 and abs(_g[2] - (_g[0] + _h)) < 0.35, "95% of the bootstrap means lie between low and high; draw rows, and keep the two errors of a row together"
assert tuple(gain(_s, _m, 500, 7)) == tuple(gain(_s, _m, 500, 7)) and tuple(gain(_s, _m, 500, 7)) != tuple(gain(_s, _m, 500, 8)), "the seed decides the draws"
assert _stops(gain, _s, _m[:-1], 100, 0), "errors of different length do not belong to the same rows"

_e = np.array([1.0, 3, 5, 7, 100, 9]); _k = np.array(["b", "a", "b", "a", "rare", "a"])
_w = by_group(_e, _k, 2)
assert list(_w) == ["a", "b", "rare"], "one entry for each group, sorted"
assert int(_w["a"][0]) == 3 and np.isclose(_w["a"][1], 19 / 3) and int(_w["b"][0]) == 2 and np.isclose(_w["b"][1], 3), "the number of rows and the mean error"
assert int(_w["rare"][0]) == 1 and _w["rare"][1] is None, "too few rows: give the number and None, and do not hide the group"

assert conclude("line", 6.04, 2.5, 9.61, 2) == "Use the line: it lowers the mean error by 6.0 (95% interval 2.5 to 9.6).", "a clear and useful gain"
assert conclude("line", 1.2, 0.4, 2.0, 2) == "Keep the simple rule: it lowers the mean error by 1.2 (95% interval 0.4 to 2.0).", "a clear gain below the margin has no practical value"
assert conclude("forest", 6.0, -1.0, 13.0, 2) == "Keep the simple rule: it lowers the mean error by 6.0 (95% interval -1.0 to 13.0).", "the interval contains 0"
assert conclude("forest", -5.0, -8.0, -2.0, 2) == "Do not use the forest: it lowers the mean error by -5.0 (95% interval -8.0 to -2.0).", "clearly worse"
assert conclude("line", 2.0, 0.5, 3.5, 2).startswith("Use the line"), "a gain equal to the margin is large enough"

from sklearn.datasets import load_diabetes
_t = load_diabetes(scaled=False); _A, _B = split(len(_t.target), 0.3, 0)
assert audit(_t.data, _t.target) == {"rows": 442, "missing": 0, "repeated": 0, "constant": [], "related": []}, "the real table: no pair lies above 0.9"
_D, _d = _t.data[_A].copy(), _t.target[_A]; _L = {}
for _n, _q in [("one column", one_column), ("line", line), ("neighbours", neighbours)]: _L[_n] = float(np.mean(np.abs(out_of_fold(_q, _D, _d, 5, 0) - _d)))
assert choose(_L, 2) == "line", "the real table: the line is the simplest model within 2 points of the best"
_D[::9, 2] = np.nan; assert np.isfinite(out_of_fold(line, np.column_stack([_D, np.ones(len(_D))]), _d, 5, 0)).all(), "missing cells and a constant column must work"
_c = [np.abs(_q(_t.data[_A], _d, _t.data[_B]) - _t.target[_B]) for _q in (one_column, line)]
_z = np.random.default_rng(3).normal(size=_t.data.shape)
_o = [np.abs(_q(_z[_A], _d, _z[_B]) - _t.target[_B]) for _q in (one_column, line)]
assert not conclude("line", *gain(*_o, 2000, 0), 2).startswith("Use"), "columns without information: the study must not recommend the model"
'''
STARTER = r'''import numpy as np

# ----- finished: use these, do not change them -----
def split(n, share, seed):                       # row numbers: working rows, test rows
    order = np.random.default_rng(seed).permutation(n)
    cut = round(n * share)
    return np.sort(order[cut:]), np.sort(order[:cut])

def make_folds(n, k, seed):                      # a fold number from 0 to k - 1 for each row
    return np.random.default_rng(seed).permutation(np.arange(n) % k)

def prepare(X_train, X_new):                     # median for missing cells, then scale
    fill = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0 for c in X_train.T])
    A = np.where(np.isfinite(X_train), X_train, fill)
    B = np.where(np.isfinite(X_new), X_new, fill)
    mean, sd = A.mean(axis=0), A.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1)
    return (A - mean) / sd, (B - mean) / sd

def line(X_train, y_train, X_new):               # ridge regression with alpha 1
    A, B = prepare(X_train, X_new)
    w = np.linalg.solve(A.T @ A + np.eye(A.shape[1]), A.T @ (y_train - y_train.mean()))
    return y_train.mean() + B @ w

def one_column(X_train, y_train, X_new):         # the strong simple rule: a line through one column
    A, B = prepare(X_train, X_new)
    j = np.argmax(np.abs(A.T @ (y_train - y_train.mean())))
    return line(A[:, [j]], y_train, B[:, [j]])

def neighbours(X_train, y_train, X_new):         # the mean of the 15 most similar rows
    A, B = prepare(X_train, X_new)
    far = ((B[:, None, :] - A[None, :, :]) ** 2).sum(axis=2)
    return y_train[np.argsort(far, axis=1)[:, :15]].mean(axis=1)

# ----- your part -----
def audit(X, y):
    pass

def out_of_fold(learn, X, y, k, seed):
    pass

def choose(losses, margin):
    pass

def gain(simple_error, model_error, draws, seed):
    pass

def by_group(error, group, smallest):
    pass

def conclude(name, saved, low, high, margin):
    pass
'''
