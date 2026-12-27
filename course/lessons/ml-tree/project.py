PROJECT_TESTS = r'''
import copy
import numpy as np, pandas as pd
_X = pd.DataFrame({"income": [22, 30, 35, 38, 45, 52, 60, 75], "debt": [0.5, 0.6, 0.2, 0.7, 0.1, 0.55, 0.3, 0.2]}); _y = [1, 1, 0, 1, 0, 0, 0, 0]
_r = np.random.default_rng(3); _n = 150
_L = pd.DataFrame({"income": _r.uniform(15, 80, _n).round(), "debt": _r.uniform(0, .8, _n).round(2), "years": _r.integers(0, 21, _n)})
_p = np.select([(_L.debt > .45) & (_L.income < 40), _L.debt > .45, _L.years < 3], [.8, .3, .55], .07); _late = (_r.random(_n) < _p).astype(int)
assert [float(gini(v)) for v in ([1, 0], [1, 1, 1], [1, 0, 0], [0, 0, 1, 2], [])] == [0.5, 0.0, 0.4444, 0.625, 0.0], "gini: two classes, a pure group, three classes, an empty list"
def _s(t): return None if t is None else (t[0], float(t[1]), float(t[2]))
assert _s(best_split(_X, _y)) == ("income", 41.5, 0.2812), "best question for the eight loans"
assert _s(best_split(_L, _late, 5)) == ("debt", 0.455, 0.0624), "best question for the 150 loans"
assert _s(best_split(pd.DataFrame({"b": [1, 2, 3, 4], "a": [1, 2, 3, 4]}), [0, 1, 1, 0])) == ("b", 1.5, 0.1667), "ties: first column in the table, then the smaller threshold"
assert _s(best_split(pd.DataFrame({"a": [1, 2, 3, 4, 5]}), [1, 0, 0, 0, 0], 2)) == ("a", 2.5, 0.12), "both sides keep at least min_leaf loans"
assert best_split(pd.DataFrame({"a": [1, 2, 3, 4]}), [1, 0, 0, 0], 3) is None, "no allowed question: None"
assert best_split(pd.DataFrame({"a": [5, 5, 5]}), [1, 0, 1]) is None and best_split(_X, [0] * 8) is None, "equal values or a pure group: None"
_t = grow(_X, _y)
assert _t == {"n": 8, "ones": 3, "column": "income", "threshold": 41.5, "yes": {"n": 4, "ones": 3, "column": "debt", "threshold": 0.35, "yes": {"n": 1, "ones": 0}, "no": {"n": 3, "ones": 3}}, "no": {"n": 4, "ones": 0}}, "the tree for the eight loans"
assert grow(_X, _y, max_depth=0) == {"n": 8, "ones": 3}, "depth 0 is a single leaf"
assert "column" not in grow(_X, _y, max_depth=1)["yes"], "depth 1 is one question"
assert [float(chance(_t, r)) for r in ({"income": 41.5, "debt": 0.36}, {"income": 30, "debt": 0.35}, {"income": 80, "debt": 0.9})] == [1.0, 0.0, 0.0], "a value equal to the threshold goes to yes"
_T = grow(_L, _late, 3, 5)
assert float(chance(_T, {"income": 50, "debt": 0.6, "years": 4})) == 0.4 and float(chance(_T, {"income": 50, "debt": 0.1, "years": 9})) == 0.035, "the share in the leaf, rounded to 3"
assert rules(_t) == ["income <= 41.5 and debt <= 0.35 -> 0 of 1 late", "income <= 41.5 and debt > 0.35 -> 3 of 3 late", "income > 41.5 -> 0 of 4 late"], "one rule for each leaf, yes side first"
assert rules({"n": 9, "ones": 3}) == ["all -> 3 of 9 late"], "a tree with a single leaf"
assert len(rules(_T)) == 7 and rules(_T)[5] == "debt > 0.455 and income > 38.5 and years <= 17.5 -> 18 of 45 late", "the rules for the 150 loans"
_c = copy.deepcopy(_T)
assert [len(rules(prune(_T, a))) for a in (0, 0.01, 0.02, 0.05, 0.1)] == [7, 5, 4, 3, 1], "a larger alpha gives a smaller tree"
assert rules(prune(_T, 0.02)) == ["debt <= 0.455 and years <= 2.5 -> 6 of 9 late", "debt <= 0.455 and years > 2.5 -> 5 of 70 late", "debt > 0.455 and income <= 38.5 -> 17 of 19 late", "debt > 0.455 and income > 38.5 -> 18 of 52 late"], "the pruned rules"
assert _T == _c, "prune must not change the old tree"
assert prune({"n": 9, "ones": 3}, 0.1) == {"n": 9, "ones": 3}, "a single leaf stays a leaf"
'''
STARTER = r'''import numpy as np
import pandas as pd

def gini(labels):
    pass

def best_split(X, y, min_leaf=1):
    pass

def grow(X, y, max_depth=3, min_leaf=1):
    pass

def chance(tree, row):
    pass

def rules(tree):
    pass

def prune(tree, alpha):
    pass
'''
