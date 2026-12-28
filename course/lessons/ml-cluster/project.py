PROJECT_TESTS = r'''
import numpy as np, pandas as pd
def _town(a, b, s, seed):
    r = np.random.default_rng(seed); M = np.vstack([r.normal([0, 0], 12, (a, 2)), r.normal([700, 400], 15, (b, 2)), r.uniform([-600, -500], [1000, 900], (s, 2))]); M = M[r.permutation(len(M))]
    return pd.DataFrame({"lat": (60.17 + M[:, 1] / 111320).round(6), "lon": (24.94 + M[:, 0] / 111320 / np.cos(np.radians(60.17))).round(6)})
def _r(v, k=2): return [round(float(x), k) + 0.0 for x in np.asarray(v, float).ravel()]
def _l(v): return [int(x) for x in v]
def _refuses(f, name):
    try: f()
    except ValueError as e: return name in str(e)
    return False
_g = pd.DataFrame({"when": ["a", "b", "c"], "lon": [24.94, 24.95, 24.96], "lat": [60.0, 60.01, 60.02]}, index=[7, 7, 3]); _c = _g.copy()
_M = to_metres(_g)
assert np.shape(_M) == (3, 2) and _r(_M) == [-556.43, -1113.2, 0.0, 0.0, 556.43, 1113.2], "to_metres: metres east first, then metres north, with the cosine of the mean latitude"
assert _refuses(lambda: to_metres(_g.assign(lon=[1, np.nan, 2])), "lon") and _refuses(lambda: to_metres(_g.assign(lat=[1, np.nan, 2])), "lat"), "to_metres: a missing value gives a ValueError with the column name"
assert _refuses(lambda: to_metres(_g.assign(lat=[1, 95, 2])), "lat") and _refuses(lambda: to_metres(_g.assign(lon=[1, -181, 2])), "lon") and len(to_metres(_g.assign(lon=[179, 120, 100]))) == 3, "to_metres: impossible degrees give a ValueError, but a longitude of 179 is possible"
_P = np.array([[100, 0], [140, 0], [170, 0], [220, 0], [400, 0], [600, 0], [630, 0], [670, 0]], float)
assert _r(k_distance(_P, 3)) == [40, 40, 50, 70, 70, 70, 80, 200] and _r(k_distance(_P, 1)) == [0.0] * 8, "k_distance: the point itself counts as the first, and the result is sorted"
assert _l(dbscan(_P, 50, 3)) == [0, 0, 0, 0, -1, 1, 1, 1], "dbscan: the eight bikes of the lesson"
assert _l(dbscan(_P[::-1], 50, 3)) == [0, 0, 0, -1, 1, 1, 1, 1], "dbscan: groups are numbered by their first core point in the rows"
assert _l(dbscan(_P, 50, 5)) == [-1] * 8 and _l(dbscan(_P, 200, 3)) == [0] * 8 and _l(dbscan(_P, 1, 1)) == list(range(8)), "dbscan: only noise, one group, and min_samples of 1"
_Q = np.array([[50, 0], [0, 0], [-10, 0], [-20, 0], [100, 0], [110, 0], [120, 0]], float)
assert _l(dbscan(_Q, 50, 4)) == [0, 0, 0, 0, 1, 1, 1] and _l(dbscan(_Q[[0, 4, 5, 6, 1, 2, 3]], 50, 4)) == [0, 0, 0, 0, 1, 1, 1], "dbscan: a border point does not join two groups, and gets the smaller number"
_T = _town(40, 25, 85, 1); _D = _T.copy(); _W = to_metres(_T); _L = dbscan(_W, 50, 5)
_t = places(_T.set_index(np.arange(150) + 7).assign(extra="x"), _L)
assert list(_t.columns) == ["label", "n", "lat", "lon", "radius"] and list(_t.index) == [0, 1], "places: five columns, and a new index"
assert _r(_t.iloc[0], 5) == [0, 42, 60.16999, 24.94001, 39.4] and _r(_t.iloc[1], 5) == [1, 26, 60.1736, 24.95261, 45.9], "places: size, centre in degrees and radius in metres"
_u = places(_T, np.where(np.arange(150) < 10, 0, np.arange(150) % 3 + 1)); assert _l(_u["n"]) == [47, 47, 46, 10] and _l(_u["label"]) == [2, 3, 1, 0], "places: the largest first, ties by label"
_e = places(_T, np.full(150, -1)); assert len(_e) == 0 and list(_e.columns) == ["label", "n", "lat", "lon", "radius"], "places: no group gives an empty table with the columns"
assert _l(random_sizes(_W, 90, 4, 4, 1)) == [7, 14, 7, 16] and _l(random_sizes(_W, 50, 5, 6, 3)) == [0] * 6, "random_sizes: one generator for all runs, and 0 without a group"
assert report(_T) == "2 places stand out with 68 of 150 accidents; the largest has 42 near 60.16999, 24.94001; random points gave at most 5: inspect these places first", "report: two places"
assert report(_town(40, 0, 85, 2)) == "1 place stands out with 40 of 125 accidents; the largest has 40 near 60.16999, 24.94003; random points gave at most 5: inspect these places first", "report: one place"
assert report(_town(0, 0, 150, 3)) == "No place stands out: the largest group has 0 accidents, and random points gave up to 5", "report: accidents without any pattern"
assert report(_T, 150, 3) == "No place stands out: the largest group has 63 accidents, and random points gave up to 146", "report: with a radius that is too large, chance gives larger groups"
assert report(pd.DataFrame({"lat": [1.0] * 9, "lon": [2.0] * 9})) == "No place stands out: the largest group has 9 accidents, and random points gave up to 9", "report: all accidents in one position"
def _roads(n, hot, seed):
    r = np.random.default_rng(seed); t, k = r.uniform(-4000, 4000, n), r.integers(0, 3, n); M = np.column_stack([np.where(k == 1, 200, t), np.where(k == 0, 0, np.where(k == 1, t, t / 2))]) + r.normal(0, 3, (n, 2))
    return np.vstack([M, r.normal([900, 0], 12, (hot, 2))])
def _deg(M): return pd.DataFrame({"lat": 60.17 + M[:, 1] / 111320, "lon": 24.94 + M[:, 0] / 111320 / np.cos(np.radians(60.17))})
_R = _roads(5000, 0, 9)
assert not report(_deg(_roads(300, 0, 1))).startswith("No place") and report(_deg(_roads(300, 0, 1)), road=_R).startswith("No place stands out"), "road: accidents spread evenly along roads are not a dangerous place"
assert report(_deg(_roads(300, 45, 1)), road=_R).startswith("1 place stands out"), "road: a real place with 45 accidents is still found"
assert _T.equals(_D) and _g.equals(_c), "the inputs must not change"
'''
STARTER = r'''import numpy as np
import pandas as pd

def to_metres(df):
    pass

def k_distance(P, k):
    pass

def dbscan(P, eps, min_samples):
    pass

def places(df, labels):
    pass

def random_sizes(P, eps, min_samples, runs=20, seed=0, road=None):
    pass

def report(df, eps=50, min_samples=5, runs=20, seed=0, road=None):
    pass
'''
