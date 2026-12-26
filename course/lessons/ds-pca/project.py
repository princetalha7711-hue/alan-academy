PROJECT_TESTS = r'''
import numpy as np
_r = np.random.default_rng(11); _t, _u = _r.normal(size=(2, 60))
_X = np.column_stack([75 + 12 * _t + _r.normal(0, 3, 60), 90 + 9 * _t + _r.normal(0, 3, 60), 70 - 8 * _u + _r.normal(0, 4, 60), 120 + 11 * _u + _r.normal(0, 6, 60)])
_before = _X.copy(); _m = fit_pca(_X)
_Z = (_X - _X.mean(axis=0)) / _X.std(axis=0, ddof=1)
assert np.array_equal(_X, _before), "fit_pca: do not change the input"
assert np.allclose(_m["mean"], _X.mean(axis=0)) and np.allclose(_m["sd"], _X.std(axis=0, ddof=1)), "fit_pca: mean and sd of each column, ddof=1"
assert np.all(np.diff(_m["values"]) <= 1e-9) and abs(sum(_m["values"]) - 4) < 1e-9, "fit_pca: eigenvalues of the standardised data, largest first"
assert np.allclose(np.cov(_Z, rowvar=False) @ _m["vectors"], _m["vectors"] * _m["values"]), "fit_pca: vectors must be the matching eigenvectors, one per column"
assert all(v[np.abs(v).argmax()] > 0 for v in _m["vectors"].T), "fit_pca: the largest weight of each component must be positive"
_f = {"values": np.array([2.0, 1.0, 0.6, 0.4])}
assert [n_components(_f, s) for s in (0.5, 0.51, 0.75, 0.9, 1.0)] == [1, 2, 2, 3, 4], "n_components: smallest number that reaches the share"
_s = transform(_m, _X, 2)
assert _s.shape == (60, 2) and np.allclose(_s, _Z @ _m["vectors"][:, :2]), "transform: scores of the fitted data"
assert np.allclose(transform(_m, _X[:1] + 5, 3), (_X[:1] + 5 - _X.mean(axis=0)) / _X.std(axis=0, ddof=1) @ _m["vectors"][:, :3]), "transform: new patients use the model's mean and sd"
assert np.allclose(rebuild(_m, transform(_m, _X, 4)), _X), "rebuild: with all components you get the original units back"
_e = (((_X - rebuild(_m, _s)) / _X.std(axis=0, ddof=1)) ** 2).sum() / (_Z ** 2).sum()
assert abs(_e - _m["values"][2:].sum() / 4) < 1e-9, "rebuild: with two components the loss equals the unexplained share"
_g = {"vectors": np.array([[0.1, 0.9], [-0.8, 0.2], [0.59, -0.39]])}
assert main_columns(_g, ["age", "pulse", "waist"], 0) == ["pulse", "waist"], "main_columns: use absolute weights"
assert main_columns(_g, ["age", "pulse", "waist"], 1) == ["age", "waist"], "main_columns: component j is column j"
'''
STARTER = r'''import numpy as np

def fit_pca(X):
    pass

def n_components(model, share):
    pass

def transform(model, X, k):
    pass

def rebuild(model, S):
    pass

def main_columns(model, names, j):
    pass
'''
