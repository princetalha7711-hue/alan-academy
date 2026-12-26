PROJECT_TESTS = r'''
assert z_test(800, 20000, 880, 20000) == (1.994, 0.0461), "the checkout example"
assert z_test(500, 10000, 500, 10000) == (0.0, 1.0), "no difference"
assert diff_ci(800, 20000, 880, 20000) == (0.01, 0.79), "unpooled interval in points"
assert n_per_group(0.04, 0.044) == 39473, "4.0% to 4.4%"
assert n_per_group(0.04, 0.048, power=0.9) == 13807, "power can change"
assert bonferroni({"a": 0.003, "b": 0.018, "c": 0.041, "d": 0.2, "e": 0.62}) == ["a"], "threshold 0.01"
assert bonferroni({"x": 0.004, "y": 0.001}) == ["x", "y"], "threshold 0.025, sorted names"
assert verdict(800, 20000, 880, 20000) == "launch", "significant and B higher"
assert verdict(880, 20000, 800, 20000) == "stop", "significant and B lower"
assert verdict(800, 20000, 820, 20000) == "no clear difference", "not significant"
'''
STARTER = r'''import math
from statistics import NormalDist

def z_test(xa, na, xb, nb):
    pass

def diff_ci(xa, na, xb, nb):
    pass

def n_per_group(p1, p2, alpha=0.05, power=0.8):
    pass

def bonferroni(p_values, alpha=0.05):
    pass

def verdict(xa, na, xb, nb, alpha=0.05):
    pass
'''
