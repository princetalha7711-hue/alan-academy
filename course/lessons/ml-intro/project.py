PROJECT_TESTS = r'''
import numpy as np, pandas as pd
_r = np.random.default_rng(21); _n = 240
_km = _r.uniform(0.5, 14, _n).round(1); _st = _r.integers(1, 9, _n); _zone = np.where(_r.random(_n) < 0.7, "city", "hills")
_late = (_r.random(_n) < np.where(_km > 9, 0.85, 0.12)).astype(int)
_d = pd.DataFrame({"stops": _st, "km": _km, "zone": _zone, "late": _late}, index=[f"D{i:03}" for i in range(_n)])
_s = pd.DataFrame({"km": [2.0, 9.0, 4.0, 7.0, 3.0, 8.0], "bags": [1, 1, 1, 1, 1, 1], "late": [0, 1, 0, 1, 1, 1]})
_a, _b = split(_d)
assert (len(_a), len(_b)) == (180, 60) and not set(_a.index) & set(_b.index), "a quarter of the rows is hidden, and no row is in both parts"
_o = [f"D{int(i):03}" for i in np.random.default_rng(0).permutation(_n)]
assert list(_b.index) == _o[:60] and list(_a.index) == _o[60:], "the first mixed positions are the test rows, in the mixed order"
assert len(split(_s, 0.4, 3)[1]) == 2 and list(split(_s, 0.4, 3)[1].index) == [int(i) for i in np.random.default_rng(3).permutation(6)[:2]], "share and seed can change"
assert baseline(_s, _s) == 0.667, "the most common label of the training rows"
assert baseline(_s, _s.iloc[[0, 2, 1]]) == 0.333, "the label comes from train, even if test looks different"
assert baseline(_s.iloc[[0, 1, 2, 3]], _s) == 0.333, "a tie in train means 0"
assert fit_rule(_s, ["bags", "km"]) == {"feature": "km", "threshold": 2.5, "mistakes": 1}, "skip a feature with one value; take the smaller threshold for equal mistakes"
_t = pd.DataFrame({"a": [1, 2, 3, 4], "b": [5, 6, 7, 8], "late": [0, 0, 1, 1]})
assert fit_rule(_t, ["b", "a"]) == {"feature": "b", "threshold": 6.5, "mistakes": 0}, "for equal mistakes the first feature in the list wins"
_f = fit_rule(_a, ["stops", "km"])
assert _f["feature"] == "km" and _f["mistakes"] == 23 and abs(_f["threshold"] - 9.05) < 0.0011, "the best rule on 180 deliveries"
_q = {"feature": "km", "threshold": 4.0, "mistakes": 0}
assert list(predict(_q, _s)) == [0, 1, 0, 1, 0, 1], "greater than the threshold, not equal to it"
_g = by_group(_f, _d, "zone")
assert {k: float(v) for k, v in _g.items()} == {'city': 0.888, 'hills': 0.855}, "the share of right predictions in each group"
assert report(_d, ["stops", "km"]) == "Late if km > 9.05: 90.0% right on new deliveries, baseline 56.7%. Use it.", "the report for a useful rule"
assert report(_d, ["stops"]) == "Late if stops > 7.5: 58.3% right on new deliveries, baseline 56.7%. Keep the baseline.", "a rule that does not beat the baseline"
'''
STARTER = r'''import numpy as np
import pandas as pd

def split(df, share=0.25, seed=0):
    pass

def baseline(train, test):
    pass

def fit_rule(train, features):
    pass

def predict(rule, df):
    pass

def by_group(rule, df, column):
    pass

def report(df, features, share=0.25, seed=0):
    pass
'''
