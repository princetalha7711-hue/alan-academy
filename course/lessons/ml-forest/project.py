PROJECT_TESTS = r'''
import numpy as np
def _machines(n, seed):
    r = np.random.default_rng(seed); heat = r.normal(70, 8, n).round(1); shake = r.uniform(0, 10, n).round(1); load = r.integers(200, 3000, n).astype(float); price = r.uniform(20000, 90000, n).round()
    s = -4.2 + 3 * (heat > 74) * (shake > 5) + 2.2 * (load > 2300); fail = (r.random(n) < 1 / (1 + np.exp(-s))).astype(int); shake[r.random(n) < 0.05] = np.nan
    return np.column_stack([heat, shake, load, price, np.full(n, 5.0)]), fail
_X, _y = _machines(90, 1); _N, _z = _machines(300, 501)
def _q(v): return None if v is None else (int(v[0]), round(float(v[1]), 4))
def _t(v): return round(float(v), 4) if not isinstance(v, tuple) else (int(v[0]), round(float(v[1]), 4), _t(v[2]), _t(v[3]))
_A = np.array([[1, 9.0], [2, 9], [3, 9], [4, 9], [5, 9], [6, 9]])
assert _q(best_question(_A, np.array([0, 0, 0, 1, 1, 1]), [0, 1], 1)) == (0, 3.5), "best_question: the limit halfway between the groups"
assert best_question(_A, np.array([0, 0, 0, 1, 1, 1]), [1], 1) is None, "best_question: a constant column gives no question"
assert _q(best_question(_A, np.array([1, 0, 0, 0, 0, 0]), [0], 2)) == (0, 2.5), "best_question: both sides need min_leaf rows"
assert best_question(_A, np.array([1, 0, 0, 0, 0, 0]), [0], 4) is None, "best_question: None if no question is allowed"
assert _q(best_question(np.column_stack([_A[:, 0], _A[:, 0]]), np.array([0, 1, 1, 1, 1, 0]), [1, 0], 1)) == (1, 1.5), "best_question: for ties the first column in the list, then the smaller limit"
assert _q(best_question(np.array([[1.0], [2], [np.nan], [np.nan]]), np.array([0, 0, 1, 1]), [0], 1)) == (0, 1.5), "best_question: rows with a missing value belong to the no side"
assert _q(best_question(_X, _y, [0, 1, 2, 3, 4], 3)) == (0, 74.05), "best_question on the 90 machines"
assert _t(grow(_A, np.array([0, 0, 0, 1, 1, 1]), 2, 3, 1, np.random.default_rng(0))) == (0, 3.5, 0.0, 1.0), "grow: one question is enough here"
assert _t(grow(_A, np.array([0, 0, 0, 1, 1, 1]), 1, 0, 1, np.random.default_rng(0))) == 0.5, "grow: depth 0 is a single leaf"
assert all(_t(grow(_A, np.array([0, 0, 0, 1, 1, 1]), 1, 2, 1, np.random.default_rng(i))) == (0, 3.5, 0.0, 1.0) for i in range(6)), "grow: draw only from columns with two or more different values"
assert _t(grow(_X, _y, 2, 2, 3, np.random.default_rng(1))) == (0, 74.05, (0, 62.95, 0.0667, 0.0), (0, 75.0, 0.75, 0.1053)), "grow on the 90 machines: draw the columns with rng.permutation, yes side first"
assert np.allclose(walk((0, 3.5, 0.2, (1, 8.0, 0.4, 0.9)), np.array([[3.5, 1], [4, 8], [4, 8.1], [np.nan, 8], [np.nan, np.nan]])), [0.2, 0.4, 0.9, 0.4, 0.9]), "walk: value equal to the limit goes to yes, a missing value to no"
assert np.allclose(walk(0.25, _A), np.full(6, 0.25)), "walk: a tree can be a single leaf"
_F = train(_X, _y, trees=12); _f = train(_X, _y, trees=3)
assert len(_F) == 12 and [int(v) for v in _F[0][1]][:5] == [4, 5, 9, 10, 13] and len(_F[0][1]) == 32, "train: the rows that were not drawn, sorted"
assert _t(_F[2][0]) == _t(_f[2][0]) and _t(_F[2][0]) != _t(_F[3][0]), "train: tree b uses seed + b"
_c = np.asarray(chances(_F, _N), dtype=float)
assert _c.shape == (300,) and not np.isnan(_c).any() and np.allclose(_c[:6], [0.033333, 0.0375, 0.0, 0.002874, 0.007576, 0.511111], atol=1e-5), "chances: the mean of all trees, also with missing values"
_o = np.asarray(chances(_f, _X, oob=True), dtype=float)
assert int(np.isnan(_o).sum()) == 26, "chances: nan for rows that no tree left out"
assert np.allclose(_o[~np.isnan(_o)][:8], [0.0, 0.0, 0.0, 0.166667, 0.0, 0.0, 0.0, 0.0], atol=1e-5), "chances: with oob=True use only the trees that did not see the row"
_y4 = [1, 0, 1, 0, 0]
assert report(_y4, [0.9, 0.5, 0.1, 0.0, 0.0], 50, 400) == "Keep the rule 'visit everybody': it costs 250, and the forest 500.", "report: a forest that is not better than a simple rule"
assert report(_y4, [0.9, 0.1, 0.125, 0.0, np.nan], 50, 400) == "Use the forest: 2 visits cost 100 in all, against 200 for the rule 'visit everybody'.", "report: skip missing chances; a chance equal to the limit means a visit"
assert report([0, 0, 1], [0.0, 0.0, 0.0], 100, 300) == "Keep the rule 'visit nobody': it costs 300, and the forest 300.", "report: equal costs keep the simple rule"
assert report([1, 0], [np.nan, np.nan], 50, 400) == "No machine has a chance yet: train more trees.", "report: no chances at all"
assert report(_y, chances(_F, _X, oob=True), 50, 400) == "Use the forest: 21 visits cost 1850 in all, against 2400 for the rule 'visit nobody'.", "the out-of-bag report for the 90 machines"
assert report(_z, _c, 50, 400) == "Use the forest: 67 visits cost 7750 in all, against 10400 for the rule 'visit nobody'.", "the report for 300 new machines"
'''
STARTER = r'''import numpy as np

def best_question(X, y, columns, min_leaf):
    pass

def grow(X, y, m, depth, min_leaf, rng):
    pass

def walk(tree, X):
    pass

def train(X, y, trees=50, m=None, depth=4, min_leaf=3, seed=0):
    pass

def chances(forest, X, oob=False):
    pass

def report(y, chance, visit, failure):
    pass
'''
