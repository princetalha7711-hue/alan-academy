PROJECT_TESTS = r'''
import numpy as np
def _homes(n, seed):
    r = np.random.default_rng(seed)
    X = np.column_stack([r.uniform(40, 180, n).round(), r.integers(1, 7, n).astype(float), r.uniform(-2, 16, n).round(1)])
    return X, (700 + 6 * X[:, 0] + 40 * X[:, 1] - 45 * X[:, 2] + r.normal(0, 60, n)).round()
def _near(a, b, t=1e-6): return np.allclose(np.asarray(a, float), np.asarray(b, float), atol=t, rtol=1e-6)
_X, _y = _homes(150, 4); _Xt, _yt = _homes(50, 9)
_m, _s = fit_scale(_X)
assert _near(_m, _X.mean(axis=0)) and _near(_s, _X.std(axis=0)), "one mean and one std for each column"
_m, _s = fit_scale(np.array([[1.0, 5.0], [3.0, 5.0]]))
assert _near(_m, [2, 5]) and _near(_s, [1, 1]), "a column with one repeated value gets the std 1"
_h, _c = np.array([[1.0], [2.0], [3.0], [4.0]]), np.array([3.0, 5.0, 8.0, 8.0])
_g = gradient(_h, _c, np.zeros(1), 0.0)
assert _near(_g[0], [-34.5]) and _near(_g[1], -12), "the first slopes of the farm example"
_g = gradient(_h, _c, np.array([1.8]), 1.5)
assert _near(_g[0], [0]) and _near(_g[1], 0), "the slopes are zero at the bottom"
_g = gradient(_X, _y, np.array([1.0, 2.0, 3.0]), 4.0); _e = _X @ [1, 2, 3] + 4 - _y
assert _near(_g[0], [2 * (_e * _X[:, j]).mean() for j in range(3)]) and _near(_g[1], 2 * _e.mean()), "the slopes for three features"
_one = train(_X, _y, rate=0.1, steps=1); _Z = (_X - _X.mean(axis=0)) / _X.std(axis=0)
assert _near(_one["w"], 0.2 * _Z.T @ _y / 150) and _near(_one["b"], 0.2 * _y.mean()), "one step from zero, with both slopes from the same errors"
_M = train(_X, _y); _A = np.column_stack([np.ones(150), _X]); _best = np.linalg.lstsq(_A, _y, rcond=None)[0]
assert len(_M["losses"]) == 301 and _near(_M["losses"][0], (_y ** 2).mean()), "losses holds the start and every step"
assert _near(_M["losses"][-1], ((_y - _A @ _best) ** 2).mean(), 1e-3), "300 steps reach the lowest loss"
assert _near(_M["y_mean"], _y.mean()) and _near(_M["means"], _X.mean(axis=0)) and _near(_M["stds"], _X.std(axis=0)), "keep the scale and the mean of y in the model"
assert _near(predict(_M, _Xt), np.column_stack([np.ones(50), _Xt]) @ _best, 0.01), "predictions agree with the direct solution"
assert _near(predict(_M, _Xt[:1]), predict(_M, _Xt)[:1]), "one home: scale it with the stored means and stds"
_u = in_units(_M, ["area", "people", "temp"])
assert list(_u) == ["base", "area", "people", "temp"] and _near(list(_u.values()), _best.round(2), 0.011), "weights in ordinary units"
assert all(round(float(v), 2) == float(v) for v in _u.values()), "round the weights to 2"
_r = report(_M, _Xt, _yt); _d = _yt - np.column_stack([np.ones(50), _Xt]) @ _best
assert _near([_r["mae"], _r["rmse"]], [round(np.abs(_d).mean(), 1), round((_d ** 2).mean() ** 0.5, 1)], 0.01), "mae and rmse"
assert _near(_r["r2"], round(1 - (_d ** 2).sum() / ((_yt - _yt.mean()) ** 2).sum(), 3), 1e-6), "r2 against the mean of the y in the report"
assert _near(_r["baseline_mae"], round(np.abs(_yt - _y.mean()).mean(), 1), 1e-6), "the baseline uses the mean of the training homes"
for _rate, _steps in [(1.2, 60), (3.0, 2000)]:
    try:
        with np.errstate(all="ignore"): train(_X, _y, rate=_rate, steps=_steps)
        _ok = False
    except ValueError: _ok = True
    assert _ok, "raise a ValueError when the loss explodes"
_k = train(np.column_stack([_X, np.full(150, 7.0)]), _y)
assert np.isfinite(_k["losses"][-1]) and _near(_k["losses"][-1], _M["losses"][-1], 1e-3), "a constant column does no harm"
'''
STARTER = r'''import numpy as np

def fit_scale(X):
    pass

def gradient(X, y, w, b):
    pass

def train(X, y, rate=0.1, steps=300):
    pass

def predict(model, X):
    pass

def in_units(model, names):
    pass

def report(model, X, y):
    pass
'''
