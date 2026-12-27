PROJECT_TESTS = r'''
import pandas as pd
def _mk(b, n): return pd.DataFrame([{"period": p, "region": r, "orders": o, "late": l} for p, d in (("before", b), ("now", n)) for r, (o, l) in d.items()])
_a = _mk({"North": (4000, 160), "South": (3000, 180), "West": (3000, 210)}, {"North": (4200, 168), "South": (2800, 448), "West": (3000, 210)})
_b = _mk({"East": (1000, 90), "Hill": (500, 50), "Lake": (2500, 100)}, {"East": (1200, 60), "Hill": (400, 52), "Lake": (2400, 96)})
_c = _mk({"A": (1000, 50), "B": (1000, 50)}, {"A": (1000, 60), "B": (1000, 40)})
assert kpi(_a, "before") == 5.5 and kpi(_a, "now") == 8.3, "all late orders divided by all orders"
assert kpi(_b, "before") == 6.0, "do not average the regions' rates"
assert tuple(map(float, change(_a))) == (2.76, 50.2), "points and relative percent, from unrounded rates"
assert tuple(map(float, change(_b))) == (-0.8, -13.3), "a fall is negative"
assert [(r, float(p)) for r, p in drivers(_a)] == [("South", 2.68), ("North", 0.08), ("West", 0.0)], "contributions, largest first"
assert [(r, float(p)) for r, p in drivers(_b)] == [("East", -0.75), ("Lake", -0.1), ("Hill", 0.05)], "sort by size, up or down"
assert [r for r, p in drivers(_c)] == ["A", "B"], "ties by name"
assert abs(sum(p for r, p in drivers(_a)) - 2.76) < 0.011, "contributions add up to the total change"
assert [alert(0.055, r, 2500) for r in (0.08, 0.061, 0.04, 0.042)] == ["high", "normal", "low", "normal"], "three standard errors"
assert alert(0.055, 0.08, 200) == "normal", "a small week moves more by chance"
assert headline(_a) == "Late orders rose from 5.5% to 8.3%; South explains 97% of the rise", "the headline for a rise"
assert headline(_b) == "Late orders fell from 6.0% to 5.2%; East explains 94% of the fall", "the headline for a fall"
assert headline(_c) == "Late orders stayed at 5.0%", "no change"
_d = _mk({"A": (1000, 100), "B": (1000, 20)}, {"A": (1000, 40), "B": (1000, 100)})
assert headline(_d) == "Late orders rose from 6.0% to 7.0%; B explains 400% of the rise", "the region must move in the direction of the total"
'''
STARTER = r'''import math
import pandas as pd

def kpi(df, period):
    pass

def change(df):
    pass

def drivers(df):
    pass

def alert(base, rate, n):
    pass

def headline(df):
    pass
'''
