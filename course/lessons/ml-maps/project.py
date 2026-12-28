PROJECT_TESTS = r'''
import numpy as np, pandas as pd
def _refuses(f, word=""):
    try: f()
    except ValueError as e: return word in str(e)
    return False
def _r(v, k=3): return (np.asarray(v, float).round(k) + 0.0).tolist()
_g = np.random.default_rng(5); _n = 60; _s = np.arange(_n) % 3
_c = _g.normal(0, 3, (3, 6))
_z = _c[_s] + _g.normal(size=(_n, 6))
_T = pd.DataFrame({"age": 50 + 5 * _z[:, 0], "income": 40000 + 9000 * _z[:, 1], "visits": _z[:, 2], "bmi": 25 + _z[:, 3], "dose": 100 + 30 * _z[:, 4], "rare": (np.arange(_n) % 20 == 0).astype(int), "site": 7}, index=np.arange(_n)[::-1] + 500)
_line = pd.DataFrame({"a": [0, 1, 2, 4, 8]})
assert _r(scaled(pd.DataFrame({"a": [1, 2, 3], "b": [5, 5, 5], "c": [10, 10, 40]}))) == [[-1.225, -0.707], [0.0, -0.707], [1.225, 1.414]], "scaled: z-scores with n, and no constant column"
assert scaled(pd.DataFrame({"a": [1, 2, 3], "b": [0.1, 0.1, 0.1]})).shape == (3, 1), "scaled: 0.1 in every row is constant as well"
_m = _T.copy(); _m.iloc[3, 3] = np.nan; _m.iloc[1, 4] = np.nan
assert _refuses(lambda: scaled(_m), "bmi"), "scaled: a missing value gives a ValueError with the name of the first such column"
assert _refuses(lambda: scaled(_T[["site"]]), "constant"), "scaled: only constant columns"
assert np.asarray(nearest([[0, 0], [1, 0], [3, 0], [3, 1]], 2)).tolist() == [[1, 2], [0, 2], [3, 1], [2, 1]], "nearest: nearest first"
assert np.asarray(nearest([[0, 0], [1, 0], [-1, 0], [0, 1]], 2)).tolist() == [[1, 2], [0, 3], [0, 3], [0, 1]], "nearest: ties go to the smaller position"
assert np.asarray(nearest([[5, 5], [5, 5], [5, 5], [9, 9]], 2)).tolist() == [[1, 2], [0, 2], [0, 1], [0, 1]], "nearest: rows with the same place, and never the row itself"
assert _refuses(lambda: nearest([[0, 0], [1, 0], [2, 0]], 3)) and _refuses(lambda: nearest([[0, 0], [1, 0], [2, 0]], 0)), "nearest: k must be from 1 to n - 1"
assert _r(kept(_line, [[0, 0], [1, 0], [2, 0], [4, 0], [8, 0]], 2)) == [1.0] * 5, "kept: a perfect map"
assert _r(kept(_line, pd.DataFrame({"x": [0, 1, 9, 2, 3], "y": [0] * 5}, index=[4, 3, 2, 1, 0]), 2)) == [0.5, 0.5, 0.0, 0.5, 0.5], "kept: count the rows in both lists, and match by position"
assert _refuses(lambda: kept(_line, [[0, 0], [1, 1]], 1)) and _refuses(lambda: kept(_line, [[0, 0], [1, 1], [2, 2], [3, np.nan], [4, 4]], 1)), "kept: another number of rows, or a missing place"
_a = _T.copy(); _p = np.asarray(pca_map(_T), float)
assert _T.equals(_a), "the table must not change"
assert abs(np.mean(kept(_T, _T[["income", "age"]].to_numpy(), 5)) - np.mean(kept(_T, _T[["income", "age"]].to_numpy() * 1000, 5))) < 1e-12, "kept: the unit of the map does not matter"
assert far(_line, [[0, 0], [1, 0], [2, 0], [4, 0], [8, 0]]) == 1.0 and far(_line, [[1, 1]] * 5) is None, "far: a perfect map, and a map with one place"
assert far(_line, [[0, 0], [1, 0], [9, 0], [2, 0], [3, 0]]) == -0.177, "far: ranks with ties, each pair once"
assert _p.shape == (_n, 2) and _r(_p[:2]) == [[-1.403, -1.563], [-0.713, 1.005]], "pca_map: two components of the scaled table, with the sign rule"
assert abs(np.cov(_p.T)[0, 1]) < 1e-9 and _p[:, 0].var() > _p[:, 1].var(), "pca_map: components are uncorrelated, the largest first"
_q = np.asarray(pca_map(_line), float)
assert _r(_q[:, 1]) == [0.0] * 5 and _r(_q[:, 0]) == _r(scaled(_line)[:, 0]), "pca_map: one column"
_two = np.asarray(pca_map(pd.DataFrame({"a": [1, 2, 3, 4], "b": [8, 6, 5, 1]})), float)
assert _two[0, 0] < 0 < _two[3, 0], "pca_map: for equal weights the sign of the first column counts"
assert report(_T, _p, 5) == 'Of the 5 nearest rows the map keeps 56%, PCA 56%, chance 8%: use the PCA map', "report: the PCA map is not better than itself"
_w = _p + np.random.default_rng(1).normal(0, 1e6, _p.shape)
assert report(_T, _w, 5).endswith(": do not use this map"), "report: a random map"
_h = np.arange(48) % 8; _e = np.random.default_rng(3).normal(0, 1, (48, 8)); _k = np.zeros(48); _k[7] = 1
_G = pd.DataFrame({"weight": 70 + 9 * _e[:, 0], "age": 50 + 5 * _e[:, 1], "price": 900 * _k + _e[:, 2] / 9, "cost": 800 * _k + _e[:, 3] / 9})
assert report(_G, _e[:, :2], 5) == 'Of the 5 nearest rows the map keeps 90%, PCA 67%, chance 11%: use it for near neighbours and for the order of distances', "report: one extreme row owns the PCA map, and the other map is better near and far"
_L = pd.DataFrame(_e + 9 * np.eye(8)[_h] + 12 * _h[:, None] * np.array([1, 1, 0, 0, 0, 0, 0, 0]), columns=list("abcdefgh"))
assert report(_L, np.array([3, 7, 0, 5, 1, 6, 2, 4])[_h][:, None] * np.array([[90, 0]]) + _e[:, :2], 5) == 'Of the 5 nearest rows the map keeps 95%, PCA 81%, chance 11%: use it for near neighbours only', "report: near neighbours are kept, the order of distances is not"
'''
STARTER = r'''import numpy as np
import pandas as pd

def scaled(table):
    pass

def nearest(points, k):
    pass

def kept(table, xy, k=10):
    pass

def far(table, xy):
    pass

def pca_map(table):
    pass

def report(table, xy, k=10):
    pass
'''
