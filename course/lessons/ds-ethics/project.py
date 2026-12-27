PROJECT_TESTS = r'''
import numpy as np, pandas as pd
_d = pd.DataFrame({
    "name": list("ABCDEFGHIJKL"),
    "age": [31, 34, 38, 39, 52, 55, 59, 50, 90, 97, 40, None],
    "postcode": ["10412", "10967", "10155", "10001", "21300", "21777", "21412", "21001", "10412", "10999", "10412", "10300"],
    "illness": ["flu", "asthma", "flu", "diabetes", "cancer", "cancer", "cancer", "cancer", "flu", None, "asthma", "flu"]},
    index=[f"P{i:02}" for i in range(12, 0, -1)])
_before = _d.copy()
_c = coarsen(_d)
assert _d.equals(_before), "coarsen must not change the original table"
assert set(_c.columns) == {"name", "age_band", "postcode", "illness"}, "age is replaced by age_band"
assert list(_c["age_band"]) == ["30-39"] * 4 + ["50-59"] * 4 + ["90+", "90+", "40-49", "unknown"], "bands of ten, 90+ and unknown"
assert list(_c["postcode"]) == ["10"] * 4 + ["21"] * 4 + ["10"] * 4 and list(_c.index) == list(_d.index), "two characters, same rows"
_q = ["age_band", "postcode"]
assert smallest_group(_d, ["age", "postcode"]) == 1, "exact values: everyone is alone"
assert smallest_group(_c, _q) == 1 and smallest_group(_c.iloc[:8], _q) == 4 and smallest_group(_c.iloc[:10], _q) == 2, "k is the smallest group"
_m = pd.DataFrame({"job": ["cook", "cook", None, None, None], "area": ["1", "1", "2", "2", "2"], "pay": [1, 2, 3, None, None]})
assert smallest_group(_m, ["job", "area"]) == 2 and smallest_group(_m.iloc[1:], ["job"]) == 1, "a missing value is a group of its own"
assert at_risk(_c, _q, k=2) == ["P01", "P02"], "groups with fewer than k rows, sorted labels"
assert at_risk(_c, _q) == [f"P{i:02}" for i in range(1, 13)] and at_risk(_c.iloc[:8], _q, k=4) == [], "the default is 5, and exactly k rows are enough"
assert at_risk(_m, ["job"], k=3) == [0, 1], "rows with a missing value belong to a group too"
assert diversity(_c.iloc[:8], _q, "illness") == 1 and diversity(_c.iloc[:4], _q, "illness") == 3, "different sensitive values in each group"
assert diversity(_c.iloc[8:10], _q, "illness") == 2 and diversity(_m, ["job"], "pay") == 2, "a missing sensitive value counts as one value"
_v = pd.DataFrame({"ward": ["west"] * 120 + ["east"] * 80 + ["icu"]})
assert noisy_counts(_v, "ward", 0.5, np.random.default_rng(5)) == {"east": 82, "icu": 3, "west": 120}, "one draw per value in sorted order, scale 1 / epsilon"
assert noisy_counts(_v, "ward", 0.1, np.random.default_rng(2)) == {"east": 74, "icu": 0, "west": 130}, "a smaller epsilon adds more noise, and a count is never negative"
assert review(_d, ["phone", "name"], ["age", "postcode"], "illness") == ["remove name", "k is 1, needs 5", "l is 1, needs 2"], "all three problems, only columns that exist"
assert review(_c.iloc[:4].drop(columns="name"), ["name"], _q, "illness", k=4) == [], "nothing to report"
assert review(_c.iloc[:8], ["illness", "name"], _q, "illness", k=4, l=3) == ["remove illness", "remove name", "l is 1, needs 3"], "keep the order of direct, and use the limits given"
'''
STARTER = r'''import numpy as np
import pandas as pd

def coarsen(df):
    pass

def smallest_group(df, quasi):
    pass

def at_risk(df, quasi, k=5):
    pass

def diversity(df, quasi, sensitive):
    pass

def noisy_counts(df, col, epsilon, rng):
    pass

def review(df, direct, quasi, sensitive, k=5, l=2):
    pass
'''
