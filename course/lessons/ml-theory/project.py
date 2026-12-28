PROJECT_TESTS = r'''
import numpy as np
_X = np.array([[30.0, 7, 1000], [50, 7, np.nan], [np.nan, 7, 3000], [70, 7, 8000]]); _Z = np.array([[np.nan, 9, 3000], [90, 7, np.nan]])
_A, _B = prepare(_X, _Z)
assert np.allclose(_A, [[1.0, -1.4142135624, 0.0, -1.063410138], [1.0, 0.0, 0.0, -0.2900209467], [1.0, 0.0, 0.0, -0.2900209467], [1.0, 1.4142135624, 0.0, 1.6434520314]]), "a column of ones, training median, np.std, a constant column becomes 0"
assert np.allclose(_A[:, 1:].mean(axis=0), 0) and np.allclose(_A[:, [1, 3]].std(axis=0), 1), "the training columns have mean 0 and standard deviation 1"
assert np.allclose(_B, [[1, 0, 0, _A[1, 3]], [1, 2.8284271247, 0, _A[1, 3]]]), "new rows use the median, mean and standard deviation of the training rows; a constant column stays 0"

_D = np.array([[1.0, -1], [1, 0], [1, 2], [1, 1], [1, 3]]); _y = np.array([1.0, 2, 6, 3, 9]); _b = np.array([0.0, 0, 1, 0, 1]); _w = np.array([0.5, -0.2])
_l, _s = loss_slope(_D, _y, _w, "squared")
assert np.isclose(_l, 25.45) and np.allclose(_s, [-7.8, -16.6]), "squared loss and its slopes"
_l, _s = loss_slope(_D, _b, _w, "log")
assert np.isclose(_l, 0.8640823195) and np.allclose(_s, [0.173017924, -0.5237448886]), "log loss and its slopes"
with np.errstate(all="raise", under="ignore"):
    try: _l, _s = loss_slope(np.array([[1.0], [1.0]]), np.array([0.0, 1.0]), np.array([1000.0]), "log")
    except FloatingPointError: _l, _s = np.nan, [np.nan]
assert np.isclose(_l, 500) and np.allclose(_s, [0.5]), "a score of 1000: the loss is 1000 for y = 0 and 0 for y = 1, without overflow"
def _refused(*a):
    try: loss_slope(*a)
    except ValueError: return True
    return False
assert _refused(_D, _y, _w, "log") and _refused(_D, _b, _w, "cubic"), "refuse outcomes other than 0 and 1 for the log loss, and an unknown kind"

assert np.isclose(safe_rate(_D, "squared"), 0.1464466094), "half of the limit for the squared loss"
assert np.isclose(safe_rate(_D, "log"), 1.1715728753), "half of the guaranteed limit for the log loss: p * (1 - p) is at most 0.25"

for _k, _t, _r, _want in [("squared", _y, 0.05, {'plain': [1.2294599905, 2.2057036496], 'momentum': [1.6397480893, 2.1928655319], 'adam': [0.2113695704, 0.1703808051]}), ("log", _b, 0.5, {'plain': [-0.4017756572, 0.7262244751], 'momentum': [-1.4745713273, 1.6235291575], 'adam': [-0.4367035509, 1.1049604013]})]:
    for _m, _v in _want.items():
        assert np.allclose(train(_D, _t, _k, _m, _r, 3, 2, 4), _v, atol=1e-6), f"{_m} descent, {_k} loss: check the order of the rows, the last small batch and the falling rate"
assert not np.isfinite(train(_D, _y, "squared", "plain", 1e6, 200, 5, 0)).all(), "a rate that is far too large: return the weights that are not finite"

def _ward(n, seed):
    r = np.random.default_rng(seed); age, cost, days = r.normal(60, 18, n), r.lognormal(9, 0.6, n), r.integers(0, 30, n).astype(float)
    X = np.column_stack([age, cost, np.full(n, 7.0), days]); X[r.random(n) < 0.1, 1] = np.nan
    return X, (r.random(n) < 1 / (1 + np.exp(-(0.05 * (age - 60) + 0.08 * (days - 15) - 4)))) * 1.0
_T, _V, _N = _ward(400, 1), _ward(300, 2), _ward(600, 3); _a, _v = prepare(_T[0], _V[0]); _n = prepare(_T[0], _N[0])[1]
_data = (_a, _T[1], _v, _V[1], _n, _N[1]); _q = compare(_data, "log", ["plain", "adam"], [0.01, 0.1, 1], 3, 40)
assert list(_q) == ["plain", "adam", "constant"] and _q["constant"][0] is None and len(_q["constant"][1]) == 3, "one entry for each method and one for the constant"
_c = _T[1].mean(); assert np.allclose(_q["constant"][1], -np.mean(np.where(_N[1] == 1, np.log(_c), np.log(1 - _c)))), "the constant is the training mean, judged on the new rows"
for _m in ("plain", "adam"):
    _u = [loss_slope(_v, _V[1], train(_a, _T[1], "log", _m, f * safe_rate(_a, "log"), 3, 40, 0), "log")[0] for f in (0.01, 0.1, 1)]
    _f = [0.01, 0.1, 1][int(np.argmin(_u))]; assert _q[_m][0] == _f, "choose the factor on the validation rows with seed 0"
    assert np.allclose(_q[_m][1], [loss_slope(_n, _N[1], train(_a, _T[1], "log", _m, _f * safe_rate(_a, "log"), 3, 40, s), "log")[0] for s in (1, 2, 3)]), "judge on the new rows with the seeds 1, 2 and 3"
assert verdict(_q, 0.01).startswith("Keep plain descent"), "raw units, a constant column, missing values and a rare outcome must work"
assert compare((_D, _y, _D, _y, _D, -_y), "squared", ["plain", "momentum"], [0.01, 1], 20, 5)["plain"][0] == 1, "the new rows may not take part in the choice of the factor"
_e = compare((_D, _y, _D, _y, _D, _y), "squared", ["plain", "momentum"], [1e200, 1e201], 200, 5)
assert _e["plain"] == (1e200, [float("inf")] * 3), "a loss that is not finite counts as inf, and the earlier factor wins a tie"
_g = np.random.default_rng(2); _h = _g.normal(size=(300, 1)) + 0.1 * _g.normal(size=(300, 4)); _o = _h @ [3.0, -2, 1, -1] + _g.normal(0, 0.1, 300); _h = np.column_stack([np.ones(300), _h])
_z = compare((_h[:100], _o[:100], _h[100:200], _o[100:200], _h[200:], _o[200:]), "squared", ["plain", "momentum"], [0.03, 0.1, 0.3, 1, 1.9], 40, 100)
assert verdict(_z, 0.01).startswith("Switch to momentum"), "a narrow valley from related columns: momentum must win"

_i = float("inf"); _k = (None, [0.5, 0.5, 0.5])
assert verdict({"plain": (1, [0.45, 0.46, 0.44]), "momentum": (1, [0.43, 0.43, 0.43]), "adam": (1, [0.41, 0.42, 0.4]), "constant": _k}, 0.01) == "Switch to adam: loss 0.410 on new rows, against 0.450 for plain descent.", "a clear gain for each seed"
assert verdict({"plain": (1, [0.45, 0.46, 0.44]), "adam": (1, [0.41, 0.42, 0.4]), "constant": _k}, 0.045) == "Keep plain descent: loss 0.450 on new rows, against 0.410 for adam.", "the gain must be more than the margin"
assert verdict({"plain": (1, [0.45, 0.5, 0.4]), "adam": (1, [0.41, 0.41, 0.41]), "constant": _k}, 0.01).startswith("Keep plain descent"), "the rival must win for each of the three seeds"
assert verdict({"plain": (1, [0.6, 0.6, 0.6]), "adam": (1, [0.55, 0.55, 0.55]), "constant": _k}, 0.01) == "Keep the constant: loss 0.500 on new rows, against 0.600 for plain descent.", "no method beats the constant"
assert verdict({"plain": (1, [0.495, 0.495, 0.495]), "adam": (1, [0.496, 0.496, 0.496]), "constant": _k}, 0.01).startswith("Keep the constant") and verdict({"plain": (1, [0.6, 0.6, 0.6]), "adam": (1, [0.495, 0.495, 0.495]), "constant": _k}, 0.01).startswith("Keep the constant"), "beating the constant by less than the margin is not enough"
assert verdict({"plain": (1, [0.4, 0.4, 0.4]), "adam": (1, [_i, 0.3, 0.3]), "constant": _k}, 0.01).startswith("Keep plain descent"), "a rival that explodes once is not better"
'''
STARTER = r'''import numpy as np

def prepare(X_train, X_new):
    pass

def loss_slope(A, y, w, kind):
    pass

def safe_rate(A, kind):
    pass

def train(A, y, kind, method, rate, epochs, batch, seed):
    pass

def compare(data, kind, methods, factors, epochs, batch):
    pass

def verdict(results, margin):
    pass
'''
