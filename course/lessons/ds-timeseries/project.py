PROJECT_TESTS = r'''
import numpy as np, pandas as pd
_t = ["2026-03-05 19:40", "2026-03-02 08:10", "2026-03-02 21:30", "2026-03-03 07:20", "2026-03-06 01:15", "2026-03-05 10:00", "2026-03-06 00:20", "2026-03-02 11:45"]
_d = daily(_t)
assert [str(i.date()) for i in _d.index] == ["2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05"], "every day from the first arrival to the day before the last one"
assert [int(v) for v in _d] == [3, 1, 0, 2], "visits per day, and 0 for a day without arrivals"
def _mk(n, jump=0, at=0, noise=7, week=(25, 8, 0, -4, -3, -14, -12), seed=13):
    r = np.random.default_rng(seed); t = np.arange(n)
    return pd.Series((110 + 0.1 * t + np.array(week)[t % 7] + r.normal(0, noise, n) + jump * (t >= at)).round(), pd.date_range("2026-01-05", periods=n))
_y = _mk(140)
_s = pd.Series([10, 20, 30, 40, 50, 60, 70] * 2 + [14, 24, 34, 44, 54, 64, 74] * 2, pd.date_range("2026-01-07", periods=28))
_f = forecast(_s, 9)
assert [float(v) for v in _f] == [12, 22, 32, 42, 52, 62, 72, 12, 22] and str(_f.index[0].date()) == "2026-02-04" and len(_f) == 9, "the mean of the last 4 values of the same weekday, repeated for later weeks"
assert [float(v) for v in forecast(_y)] == [147.2, 127.0, 121.5, 122.2, 114.2, 113.5, 113.2], "a forecast for the next 7 days"
assert [float(v) for v in forecast(_y[:-3])] == [112.8, 113.5, 115.8, 147.2, 127.0, 121.5, 122.2], "the data may end on any weekday"
_e = backtest(_y, 84)
assert len(_e) == 56 and str(_e.index[0].date()) == "2026-03-30" and [float(v) for v in _e[:3]] == [9.5, -3.8, -10.5], "real minus forecast, starting right after the first `start` days"
assert len(backtest(_y[:-3], 84)) == 49, "leave out an incomplete last week"
assert mase(_y, 84) == 0.86 and mase(_y, 28) == 0.82, "the scale uses the first `start` days only"
_p = plan(_y, 28)
assert list(_p.columns) == ["forecast", "low", "high", "nurses"] and len(_p) == 7 and str(_p.index[0].date()) == "2026-05-25", "the table for next week"
assert [[float(v) for v in r] for r in _p.iloc[[0, 5]].to_numpy()] == [[147.2, 140.2, 158.0, 16.0], [113.5, 106.5, 124.3, 13.0]], "range from the quantiles of the errors, nurses rounded up"
assert [int(v) for v in plan(_y, 28, level=0.5, per_nurse=8)["nurses"]] == [20, 17, 16, 17, 16, 15, 15], "level and per_nurse can change"
_q = (_y - 113).clip(lower=0); assert float(plan(_q, 28)["low"].min()) == 0, "a range below zero makes no sense"
assert advice(_y, 84) == "use the forecast", "a good forecast"
assert advice(_mk(140, jump=40, at=133), 84) == "level changed", "all of the last 7 errors above zero"
assert advice(_mk(140, jump=-40, at=133), 84) == "level changed", "all of the last 7 errors below zero"
_w = pd.Series(100 + 10.0 * (np.arange(140) // 7 % 2), _y.index); _w.iloc[84:] = 100 + 40.0 * (np.arange(56) % 2)
assert advice(_w, 84) == "use the simple rule", "not better than the simple rule"
'''
STARTER = r'''import numpy as np
import pandas as pd

def daily(times):
    pass

def forecast(y, h=7):
    pass

def backtest(y, start):
    pass

def mase(y, start):
    pass

def plan(y, start, level=0.8, per_nurse=10):
    pass

def advice(y, start):
    pass
'''
