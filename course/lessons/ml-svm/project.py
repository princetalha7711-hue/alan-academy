PROJECT_TESTS = r'''
import numpy as np
_X = np.array([[1, 1], [2, 0], [0, 1], [4, 5], [3, 6], [6, 4]], float); _y = np.array([-1, -1, -1, 1, 1, 1])
_m, _s = fit_scale(np.array([[1., 7.], [3., 7.], [5., 7.]]))
assert np.allclose(_m, [3, 7]) and np.allclose(_s, [1.632993, 1]), "means, sd that divides by n, and 1 for a column that never changes"
assert objective([0, 0], 0, _X, _y, 0.1) == 1.0, "with zero weights every case costs 1"
assert objective([0.24, 0.32], -1.56, _X, _y, 0.1) == 0.008, "the widest street has no hinge loss, only the penalty"
assert objective([1, 0], -2, _X, _y, 0.2) == 0.2667, "average hinge loss plus lam / 2 times the squared length"
_w, _b = train(_X, _y, steps=1)
assert np.allclose(_w, [0.167, 0.217]) and _b == 0, "the first step"
_w, _b = train(_X, _y, steps=2)
assert np.allclose(_w, [0.116, 0.182]) and _b == -0.05, "the second step: only the good parts push, and b moves"
_w, _b = train(_X, _y, steps=10000)
assert np.allclose(_w, [0.24, 0.32], atol=0.003) and abs(_b + 1.56) < 0.006, "many steps find the widest street"
_r = np.random.default_rng(7); _z = np.where(_r.random(300) < 0.3, 1, -1)
_M = np.column_stack([_r.normal(50, 4, 300) + 5 * _z, _r.normal(0.8, 0.1, 300) - 0.1 * _z, np.full(300, 2.0)])
_m, _s = fit_scale(_M[:200]); _A, _B = (_M[:200] - _m) / _s, (_M[200:] - _m) / _s
_w, _b = train(_A, _z[:200], lam=0.05, steps=1000)
assert np.allclose(_w, [1.267, -0.864, 0.0], atol=0.0011) and abs(_b - -0.709) < 0.0011, "training on 200 scaled parts with lam = 0.05"
assert list(support([0.24, 0.32], -1.56, _X, _y)) == [0, 3], "cases on the edge are support vectors"
assert list(support([0.12, 0.16], -0.78, _X, _y)) == [0, 1, 2, 3, 4, 5], "cases inside the street are support vectors too"
assert sort_parts([3, 4], -19.5, _X, 2.6) == ["check", "pass", "pass", "check", "reject", "reject"], "the limit is a distance, not a score"
assert sort_parts([3, 4], -19.5, _X, 2.5)[:4] == ["pass", "pass", "pass", "reject"], "a distance equal to the limit is not checked"
assert sort_parts([1, 0], -1, _X, 0)[0] == "pass", "a part exactly on the boundary passes when limit is 0"
_k = np.repeat([1, -1], [60, 1140]); _N = _r.normal(0, 1, (1200, 2)) + 2 * (_k == 1)[:, None]; _o = _r.permutation(1200); _N, _k = _N[_o], _k[_o]
_m, _s = fit_scale(_N[:800]); _wr, _br = train((_N[:800] - _m) / _s, _k[:800])
_e = report(_k[800:], sort_parts(_wr, _br, (_N[800:] - _m) / _s, 0.3))
assert _e["missed"] <= 2 and _e["false_alarms"] < 60, "only 5% of the parts are faulty: use the class weights, or the model misses the faulty parts"
assert sort_parts([1, 1], 0, np.array([[np.nan, 1.0], [3, 3]]), 0.1) == ["check", "reject"], "a missing sensor value goes to a person"
assert sort_parts([0, 0], -1, _X, 0.1) == ["check"] * 6, "with zero weights no part can be judged"
_d = sort_parts(_w, _b, _B, 0.5)
assert report(_z[200:], _d) == {'missed': 0, 'false_alarms': 0, 'checked': 0.13, 'accuracy': 1.0}, "the report on 100 new parts"
assert report([1, -1, 1, -1], ["pass", "reject", "reject", "check"]) == {"missed": 1, "false_alarms": 1, "checked": 0.25, "accuracy": 0.333}, "four parts by hand"
assert report([1, -1], ["check", "check"]) == {"missed": 0, "false_alarms": 0, "checked": 1.0, "accuracy": None}, "everything goes to a person"
'''
STARTER = r'''import numpy as np

def fit_scale(X):
    pass

def objective(w, b, X, y, lam):
    pass

def train(X, y, lam=0.1, steps=2000):
    pass

def support(w, b, X, y):
    pass

def sort_parts(w, b, X, limit):
    pass

def report(y, decisions):
    pass
'''
