PROJECT_TESTS = r'''
import numpy as np, pandas as pd
_r = np.random.default_rng(3); _g = np.repeat([0, 1], 1000); _b = _r.gamma(4, 15, 2000)
_s = 50 + 0.8 * _b + 2 * _g + _r.normal(0, 18, 2000)
_d = pd.DataFrame({"group": np.where(_g == 1, "new", "old"), "spend": _s, "before": _b, "orders": 1 + _r.poisson(3, 2000), "rating": _r.normal(4, 1, 2000)})
_f = lambda t: tuple(map(float, t))
assert float(srm(50210, 49790)) == 0.1841 and float(srm(50600, 49400)) == 0.0001, "group sizes against a 50/50 plan"
assert float(srm(9000, 1100, 0.1)) == 0.0028 and float(srm(9000, 1000, 0.1)) == 1.0, "a plan of 90/10"
_x = pd.DataFrame({"group": ["old"] * 3 + ["new"] * 3, "spend": [22, 38, 60, 21, 39, 60], "before": [20, 40, 60, 10, 30, 50]})
assert _f(effect(_x, "spend"))[0] == 0.0 and _f(effect(_x, "spend", "before"))[0] == 8.8, "the six customers from the explainer: theta uses all six"
assert _f(effect(_d, "spend")) == (0.73, 1.35, 0.54), "without adjustment"
assert _f(effect(_d, "spend", "before")) == (2.58, 0.81, 3.17), "with CUPED"
_o = pd.DataFrame({"group": ["old"] * 5 + ["new"] * 5, "spend": [20, 30, 75, 70, 105, 30, 60, 60, 110, 130], "orders": [1, 2, 3, 4, 5] * 2})
assert _f(ratio_effect(_o, "spend", "orders")) == (6.0, 1.64, 10.36), "totals first, then the delta method"
assert _f(ratio_effect(_d, "spend", "orders")) == (0.02, -1.13, 1.17), "spend per order in the large test"
assert [float(limit(k, 5)) for k in range(1, 6)] == [4.56, 3.23, 2.63, 2.28, 2.04], "limits for five looks"
assert (float(limit(1, 1)), float(limit(1, 2)), float(limit(2, 3))) == (1.96, 2.8, 2.45), "the constant depends on the number of looks"
assert decide(0.0005, 9, -9, 5, 5) == "broken", "a broken split comes before everything else"
assert decide(0.4, 9, -2.04, 5, 5) == "stop", "the guardrail comes before the win, and the limit itself counts"
assert decide(0.4, -2.04, 0, 5, 5) == "stop" and decide(0.4, 2.04, 0, 5, 5) == "launch", "the main metric at the limit"
assert decide(0.001, 2.5, -2.5, 2, 5) == "continue", "2.5 is not enough at look 2, and 0.001 is not below 0.001"
assert decide(0.4, 1.9, 0.3, 5, 5) == "no clear difference", "nothing crossed at the last look"
assert readout(_d, "spend", "before", "rating", 5, 5) == "spend: +2.58 (SE 0.81), look 5 of 5: launch", "the full sentence"
assert readout(_d, "spend", "before", "rating", 1, 5) == "spend: +2.58 (SE 0.81), look 1 of 5: continue", "the same data at the first look"
_h = _d.copy(); _h.loc[_h["group"] == "new", "rating"] -= 0.3
assert readout(_h, "spend", "before", "rating", 5, 5) == "spend: +2.58 (SE 0.81), look 5 of 5: stop", "a guardrail that got worse"
_c = _d.copy(); _c["spend"] -= 4 * _g
assert readout(_c, "spend", "before", "rating", 5, 5) == "spend: -1.41 (SE 0.81), look 5 of 5: no clear difference", "the sign and the last look"
assert readout(_d.iloc[150:], "spend", "before", "rating", 5, 5) == "broken: fix the split, do not read the result", "850 old and 1,000 new customers"
'''
STARTER = r'''import numpy as np
import pandas as pd
from scipy import stats

def srm(n_old, n_new, share_new=0.5):
    pass

def effect(df, metric, before=None):
    pass

def ratio_effect(df, top, bottom):
    pass

def limit(look, looks):
    pass

def decide(p_srm, z, z_guard, look, looks):
    pass

def readout(df, metric, before, guard, look, looks):
    pass
'''
