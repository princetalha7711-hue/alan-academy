PROJECT_TESTS = r'''
import numpy as np, pandas as pd
def _shop(seed, effect, extra=0.0, n=900):
    r = np.random.default_rng(seed); k = r.integers(0, 3, n)
    m = (r.random(n) < np.array([0.15, 0.4, 0.8])[k]).astype(int); g = np.array([0, 2, 6])[k]
    b = np.array([20, 50, 90])[k] + r.normal(0, 8, n)
    return pd.DataFrame({"member": m, "segment": np.array(["light", "regular", "heavy"])[k], "earlier": (b - g - extra * m + r.normal(0, 6, n)).round(2),
                         "before": b.round(2), "after": (b + g + extra * m + effect * m + r.normal(0, 6, n)).round(2)})
_t = pd.DataFrame({"member": [1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0], "segment": ["heavy"] * 5 + ["light"] * 5 + ["regular"] * 3,
                   "earlier": [85, 95, 88, 80, 90, 20, 22, 18, 20, 25, 50, 48, 52], "before": [90, 100, 92, 84, 96, 20, 24, 19, 20, 26, 50, 50, 52],
                   "after": [102, 110, 103, 90, 100, 25, 27, 20, 23, 27, 90, 51, 54]})
_a, _b, _c = _shop(1, 7), _shop(2, 1), _shop(3, 0, extra=4)
_ab = lambda v: tuple(map(float, v))
assert naive(_t) == 24.02 and naive(_a) == 39.92, "the simple gap in `after`"
assert did(_t) == 10.93 and did(_a) == 10.01, "difference-in-differences over all customers"
assert did(_a, "earlier", "before") == 2.46, "start and end can change"
assert matched(_t) == 4.53, "heavy: 11 - 5 = 6, light: 4 - 1.67 = 2.33, weights 3/5 and 2/5; 'regular' has only one member, so it is left out"
assert matched(_a) == 7.12 and matched(_c, "earlier", "before") == 3.69, "members are the weights"
assert balance(_t, "before") == 0.39 and balance(_a, "before") == 1.17, "standardised mean difference with ddof=1"
assert balance(_t.assign(same=1), "same") == 0.0, "a column without any variation"
assert _ab(interval(_t)) == (2.88, 6.19) and _ab(interval(_a)) == (6.01, 8.22), "matched result plus and minus 1.96 SE"
assert _ab(interval(_a, "earlier", "before")) == (-0.81, 1.22), "the interval of the placebo period"
assert verdict(_a, 3) == "Keep it: 7.12 per member (95% CI 6.01 to 8.22), cost 3.00", "the whole range is above the cost"
assert verdict(_b, 3) == "Stop it: 1.71 per member (95% CI 0.61 to 2.81), cost 3.00", "the whole range is below the cost"
assert verdict(_a, 7.5) == "Run an experiment: 7.12 per member (95% CI 6.01 to 8.22), cost 7.50", "the cost is inside the range"
assert verdict(_a, 6.01).startswith("Run an experiment") and verdict(_a, 8.22).startswith("Run an experiment"), "a cost equal to an end of the range is not decided"
assert verdict(_c, 1) == "Do not decide yet: the groups were already moving apart", "check the period before the start first"
'''
STARTER = r'''import numpy as np
import pandas as pd

def naive(df):
    pass

def did(df, start="before", end="after"):
    pass

def matched(df, start="before", end="after"):
    pass

def balance(df, col):
    pass

def interval(df, start="before", end="after"):
    pass

def verdict(df, cost):
    pass
'''
