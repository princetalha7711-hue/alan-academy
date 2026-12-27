PROJECT_TESTS = r'''
import numpy as np
_A = np.array([[50, 2000], [52, 9000], [80, 2100], [120, 8000], [81, 2500]]); _p = np.array([200, 150, 300, 380, 310])
_m, _s = scales(_A)
assert np.allclose(_m, [76.6, 4720]) and np.allclose(_s, [25.405511, 3107.024300]), "mean and np.std of each column"
assert np.allclose(scales(np.array([[1, 7], [3, 7]]))[1], [1, 1]), "a column without spread gets 1"
assert np.allclose(np.asarray(distances(_A, np.array([80, 2000]))).round(3), [1.181, 2.508, 0.032, 2.492, 0.166]), "scale first, then the Euclidean distance"
_q = np.array([80, 2000])
assert [int(i) for i in similar(_A, _q, 3)] == [2, 4, 0], "nearest first"
assert [int(i) for i in similar(_A, _q, 9)] == [2, 4, 0, 3, 1], "k larger than the table: return all rows"
_T = np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [5, 5], [-5, -5]])
assert [int(i) for i in similar(_T, np.array([0, 0]), 3)] == [0, 1, 2], "equal distances: the lower position first"
assert estimate(_A, _p, _q, 1) == 300.0 and estimate(_A, _p, _q, 3) == 299.4, "weights 1 / distance"
_E = np.vstack([_A, [80, 2100]]); _pe = np.append(_p, 340)
assert estimate(_E, _pe, np.array([80, 2100]), 4) == 320.0, "identical homes: the plain mean of those homes only"
assert estimate(_E, _pe, np.array([80, 2100]), 1) == 300.0, "only homes among the k nearest count"
_r = np.random.default_rng(3); _n = 60
_X = np.column_stack([_r.uniform(35, 140, _n).round(), _r.uniform(300, 12000, _n).round()]); _y = (60 + 3.2 * _X[:, 0] - 0.009 * _X[:, 1] + _r.normal(0, 14, _n)).round()
_k, _e = choose_k(_X, _y, [1, 2, 3, 5, 10, 30])
assert (int(_k), float(_e)) == (3, 16.51), "leave one home out, and learn the scale without it"
assert int(choose_k(_X[:4], _y[:4], [8, 5, 3])[0]) == 3, "equal scores: the smaller k"
assert report(_A, _p, _q, 3) == "Estimate 299.4 from 3 similar homes (200.0 to 310.0)", "the sentence with an estimate"
assert report(_A, _p, _q, 9).startswith("Estimate ") and "from 5 similar homes (150.0 to 380.0)" in report(_A, _p, _q, 9), "count the homes that were really used"
assert report(_A, _p, np.array([200, 2000]), 3) == "No similar home: the nearest is 3.7 away", "too far away: refuse"
assert report(_A, _p, np.array([200, 2000]), 3, limit=5).startswith("Estimate "), "the limit can change"
'''
STARTER = r'''import numpy as np

def scales(X):
    pass

def distances(X, q):
    pass

def similar(X, q, k):
    pass

def estimate(X, y, q, k):
    pass

def choose_k(X, y, ks):
    pass

def report(X, y, q, k, limit=1.5):
    pass
'''
