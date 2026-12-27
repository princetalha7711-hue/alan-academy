PROJECT_TESTS = r'''
import numpy as np
_y = np.array([1, 1, 0, 1, 0, 1, 0, 0, 0, 0]); _s = np.array([0.95, 0.90, 0.80, 0.65, 0.60, 0.45, 0.40, 0.30, 0.20, 0.10])
def _f(d): return {k: None if v is None else float(v) for k, v in d.items()}
assert _f(confusion(_y, _s, 0.5)) == {"tp": 3, "fp": 2, "fn": 1, "tn": 4}, "the four counts at threshold 0.5"
assert _f(confusion(_y, _s, 0.45)) == {"tp": 4, "fp": 2, "fn": 0, "tn": 4}, "a score equal to the threshold is an alarm"
assert _f(rates(_y, _s, 0.5)) == {"precision": 0.6, "recall": 0.75, "specificity": 0.667, "f1": 0.667}, "the four rates, rounded to 3"
assert _f(rates(_y, _s, 1.01)) == {"precision": 0.0, "recall": 0.0, "specificity": 1.0, "f1": 0.0}, "no alarm at all: precision is 0.0"
assert _f(rates(np.zeros(3, int), np.array([0.1, 0.2, 0.9]), 0.5)) == {"precision": 0.0, "recall": 0.0, "specificity": 0.667, "f1": 0.0}, "no fraud at all: recall is 0.0"
assert tuple(map(float, best_threshold(_y, _s, 200, 10))) == (0.45, 20.0), "missed frauds are expensive"
assert tuple(map(float, best_threshold(_y, _s, 10, 200))) == (0.9, 20.0), "false alarms are expensive"
assert tuple(map(float, best_threshold(_y, _s, 1, 1))) == (0.9, 2.0), "the same cost: take the highest threshold"
assert tuple(map(float, best_threshold(np.array([0, 0, 1]), np.array([0.9, 0.8, 0.1]), 5, 40))) == (1.01, 5.0), "raising no alarm can be the cheapest"
assert tuple(map(float, best_threshold(_y, _s, 12.345, 0.111))) == (0.45, 0.22), "round the cost to 2"
assert float(auc(_y, _s)) == 0.875, "21 of 24 pairs"
assert float(auc(np.array([1, 0, 1, 0]), np.array([0.5, 0.5, 0.9, 0.1]))) == 0.875, "a tie counts as half"
assert auc(np.ones(4, int), np.array([0.1, 0.2, 0.3, 0.4])) is None and auc(np.zeros(2, int), np.array([0.1, 0.2])) is None, "one class only: None"
_r = np.random.default_rng(4); _n = 1200; _Y = (_r.random(_n) < 0.1).astype(int); _S = 1 / (1 + np.exp(-(_r.normal(0, 1, _n) + 2 * _Y - 1))); _G = np.array(["web", "shop", "phone"])[_r.integers(0, 3, _n)]
assert float(auc(_Y, _S)) == 0.916, "the ranking chance on 1,200 payments"
_g = by_group(_y, _s, np.array(["web", "web", "shop", "shop", "web", "web", "shop", "web", "shop", "web"]), 0.5, least=2)
assert list(_g) == ["shop", "web"] and _f(_g) == {"shop": None, "web": 0.667}, "recall for each group, None when there are too few frauds"
_h = by_group(_Y, _S, _G, 0.6)
assert list(_h) == ["phone", "shop", "web"] and _f(_h) == {'phone': 0.758, 'shop': 0.78, 'web': 0.605}, "recall by group on 1,200 payments, in alphabetical order"
assert by_group(_y, _s, np.array(["a"] * 10), 0.5) == {"a": None}, "least is 5 unless another value is given"
_a, _b = (_S >= 0.5).astype(int), (_S >= 0.35).astype(int)
assert tuple(map(float, compare(_Y, _a, _b, 200, 10))) == (-0.292, -1.5, 0.759), "the paired bootstrap of the cost difference"
assert tuple(map(float, compare(_Y, _b, _a, 200, 10, n=300, seed=5))) == (0.292, -0.742, 1.426), "n and seed can change, and the sign follows b minus a"
assert tuple(map(float, compare(_Y, _a, _a, 200, 10))) == (0.0, 0.0, 0.0), "a model compared with itself"
'''
STARTER = r'''import numpy as np

def confusion(y, scores, t):
    pass

def rates(y, scores, t):
    pass

def best_threshold(y, scores, miss, alarm):
    pass

def auc(y, scores):
    pass

def by_group(y, scores, groups, t, least=5):
    pass

def compare(y, a, b, miss, alarm, n=1000, seed=0):
    pass
'''
