PROJECT_TESTS = r'''
import numpy as np, pandas as pd
_r = np.random.default_rng(11); _n = 200
_km = _r.uniform(1, 15, _n).round(1); _m2 = (40 + 3 * _km + _r.normal(0, 12, _n)).round(); _rent = (300 + 9 * _m2 - 35 * _km + _r.normal(0, 70, _n)).round()
_d = pd.DataFrame({"km": _km, "m2": _m2, "rent": _rent}, index=[f"F{i:03}" for i in range(_n)])
_s = pd.DataFrame({"km": [1, 2, 3, 4, 5], "min": [14, 17, 19, 24, 26]})
assert fit(_s, "min", ["km"]) == {"intercept": 10.7, "km": 3.1}, "the five deliveries"
assert fit(_d, "rent", ["km", "m2"]) == {"intercept": 287.45, "km": -36.3, "m2": 9.32}, "the 200 flats"
_i = intervals(_d, "rent", ["km", "m2"])
assert list(_i) == ["km", "m2"] and tuple(map(float, _i["km"])) == (-39.53, -33.07) and tuple(map(float, _i["m2"])) == (8.53, 10.1), "95% intervals with the t distribution, without the intercept"
_j = intervals(_s, "min", ["km"], level=0.9)["km"]
assert tuple(map(float, _j)) == (2.51, 3.69), "level can change, and n - k is 3 here"
assert r_squared(_s, "min", ["km"]) == 0.981 and r_squared(_d, "rent", ["km", "m2"]) == 0.758, "R squared"
assert bias(_d, "rent", "km", "m2") == 26.23, "short slope minus long slope"
_e = _d.iloc[:40].copy(); _e.loc["F003", "rent"] += 900; _e.loc["F020", "rent"] -= 900
assert unusual(_e, "rent", ["km", "m2"]) == ["F003", "F020"], "far above and far below both count"
assert unusual(_e, "rent", ["km", "m2"], limit=10) == [], "a higher limit finds fewer"
assert sentence(_d, "rent", "km", ["km", "m2"]) == "km: -36.30 per unit (95% CI -39.53 to -33.07), holding m2 constant", "the sentence"
assert sentence(_s, "min", "km", ["km"]) == "km: 3.10 per unit (95% CI 2.30 to 3.90)", "nothing held constant"
'''
STARTER = r'''import numpy as np
import pandas as pd
from scipy import stats

def fit(df, y, cols):
    pass

def intervals(df, y, cols, level=0.95):
    pass

def r_squared(df, y, cols):
    pass

def bias(df, y, col, other):
    pass

def unusual(df, y, cols, limit=2):
    pass

def sentence(df, y, col, cols):
    pass
'''
