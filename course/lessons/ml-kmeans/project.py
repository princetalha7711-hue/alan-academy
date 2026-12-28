PROJECT_TESTS = r'''
import numpy as np
def _err(f, *a):
    try: f(*a)
    except ValueError: return True
    return False
_X = np.array([[1.0, 10, 7], [2, 20, 7], [3, np.nan, 7], [6, 40, 7]]); _N = np.array([[3.0, 20, 9], [np.nan, 60, 7]]); _cx, _cn = _X.copy(), _N.copy()
_P = prepare(_X, _N)
assert np.shape(_P) == (2, 3) and np.array_equal(_X, _cx, equal_nan=True) and np.array_equal(_N, _cn, equal_nan=True), "one scaled row for each row of X_new, and the inputs do not change"
assert np.allclose(_P[:, 0], [0.0, -0.267261], atol=1e-5), "fill with the median of X (2.5), then use the mean and the standard deviation of X"
assert np.allclose(_P[:, 2], [2, 0]), "a constant column: divide by 1, not by 0"
_T = np.array([[1.0], [2], [3], [4], [400]]); _l = np.log1p(_T[:, 0])
assert np.allclose(prepare(_T, _T)[:, 0], (_l - _l.mean()) / _l.std()), "a long tail (skewness above 1, nothing below 0): use log1p before scaling"
assert np.allclose(prepare(_T, np.array([[-5.0]])), -_l.mean() / _l.std()), "log column: new values below 0 count as 0"
_M = _T - 2; assert np.allclose(prepare(_M, _M)[:, 0], (_M[:, 0] - _M.mean()) / _M.std()), "no logarithm if X has a value below 0"
assert _err(prepare, np.array([[0.0, 1], [1, 2], [0, 3]]), np.array([[0.0, 1]])), "exactly two different values in a column: ValueError"
_Z = np.array([[0.0, 0], [0, 1], [5, 5], [5, 6], [9, 0], [9, 1]])
for _s in range(5):
    _r = np.random.default_rng(_s); _w = [int(_r.integers(6))]
    while len(_w) < 3:
        _d = np.array([min(((_Z[i] - _Z[j]) ** 2).sum() for j in _w) for i in range(6)]); _w.append(int(_r.choice(6, p=_d / _d.sum())))
    assert [int(v) for v in seeds(_Z, 3, np.random.default_rng(_s))] == _w, "k-means++: the first row by rng.integers, then rng.choice with p = D2 / D2.sum()"
assert _err(seeds, np.zeros((5, 2)), 2, np.random.default_rng(0)), "fewer different rows than centres: ValueError"
_g, _c, _v = group(_Z, 3, 0, 5)
assert [int(v) for v in _g] == [0, 0, 1, 1, 2, 2] and np.allclose(_c, [[0, .5], [5, 5.5], [9, .5]]) and np.isclose(_v, 1.5), "three pairs; equal sizes are numbered by their smallest row number"
_q = np.random.default_rng(7); _B = np.vstack([_q.normal(m, .5, (s, 2)) for m, s in [((0, 0), 20), ((6, 0), 50), ((0, 6), 30)]])
_g, _c, _v = group(_B, 3, 1, 5)
assert [int((np.asarray(_g) == j).sum()) for j in range(3)] == [50, 30, 20] and np.allclose(_c, [_B[np.asarray(_g) == j].mean(axis=0) for j in range(3)]), "the largest group is number 0, and centres follow the numbers"
assert np.isclose(_v, sum(((_B[np.asarray(_g) == j] - _c[j]) ** 2).sum() for j in range(3))), "wcss is the sum of the squared distances to the own centre"
_G = np.vstack([_q.normal((a, b), .6, (12, 2)) for a in (0, 4, 8) for b in (0, 4, 8)])
assert group(_G, 9, 0, 20)[2] <= min(group(_G, 9, s, 1)[2] for s in range(6)) + 1e-6, "more starts must not end with a worse result: keep the lowest WCSS"
_x = np.array([[1.0], [2], [3], [8], [10]])
assert float(silhouette(_x, [0, 0, 0, 1, 1])) == 0.7673 and float(silhouette(_x, [0, 0, 1, 1, 1])) == 0.3631, "silhouette of five shops"
assert float(silhouette(_x, [0, 0, 0, 0, 1])) == 0.2497, "a row alone in its group counts 0, but it is still in the mean"
assert float(silhouette(_x, [2] * 5)) == 0.0 and float(silhouette(np.ones((4, 1)), [0, 0, 1, 1])) == 0.0, "one group, or equal rows: 0.0"
def _shops(kinds, seed):
    r = np.random.default_rng(seed); k = np.repeat([0, 1, 2], 30) if kinds else np.zeros(90, int)
    X = np.column_stack([r.lognormal(np.array([5, 6.5, 5.2])[k], .35), r.normal(np.array([3000, 3200, 6000])[k], 450), np.full(90, 7.0)]); X[::29, 1] = np.nan; return X
_a = _shops(True, 1); _Za = prepare(_a, _a); _ra = compare(_Za, 3, 0, 8); _b = _shops(False, 2); _rb = compare(prepare(_b, _b), 3, 0, 8)
assert set(_ra) == {"silhouette", "smallest", "cloud"} and float(_ra["silhouette"]) == float(silhouette(_Za, group(_Za, 3, 0, 5)[0])), "the three values, with 5 starts"
_h = np.random.default_rng([0, 1]); _w = []
for _ in range(8): _d = _h.normal(size=(90, 90)) @ _Za / 90 ** .5; _w.append(float(silhouette(_d, group(_d, 3, 0, 5)[0])))
assert np.isclose(float(_ra["cloud"]), max(_w)), "cloud is the largest silhouette of the clouds"
assert np.isclose(float(_ra["smallest"]), round(min((np.asarray(group(_Za, 3, 0, 5)[0]) == j).mean() for j in range(3)), 3)), "smallest is the share of the smallest group"
assert verdict(_ra).startswith("Worth testing") and verdict(_rb).startswith("No evidence"), "the whole chain: raw shops with three kinds, and raw shops without groups"
_a[4, 0] = 9e7; _Zo = prepare(_a, _a); assert verdict(compare(_Zo, 4, 0, 5)).startswith("Look at the smallest group"), "one impossible value makes a tiny group"
assert verdict({"silhouette": 0.38, "smallest": 0.01, "cloud": 0.38}) == "No evidence of groups: 0.38, and data without groups reaches 0.38.", "equal is not better, and this rule comes first"
assert verdict({"silhouette": 0.6, "smallest": 0.008, "cloud": 0.38}) == "Look at the smallest group first: it holds only 0.8% of the shops.", "a tiny group"
assert verdict({"silhouette": 0.6, "smallest": 0.05, "cloud": 0.38}) == "Worth testing in practice: 0.60, and data without groups reaches 0.38.", "0.05 is not below 0.05"
'''
STARTER = r'''import numpy as np

def prepare(X, X_new):
    pass

def seeds(Z, k, rng):
    pass

def group(Z, k, seed, starts):
    pass

def silhouette(Z, labels):
    pass

def compare(Z, k, seed, times):
    pass

def verdict(result):
    pass
'''
