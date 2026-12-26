PROJECT_TESTS = r'''
import pandas as pd
ev = pd.DataFrame({"when": ["2026-03-02 09:10", "2026-03-02 11:30", "2026-03-03 11:05", "2026-03-05 08:00",
                            "2026-03-09 11:45", "2026-03-10 23:10", "2026-03-11 11:20", "2026-03-12 07:00",
                            "2026-03-12 11:50", "2026-03-15 10:00"]})
d = daily(ev)
assert type(d.index).__name__ == "DatetimeIndex" and len(d) == 14, "daily: one row per day from 2 to 15 March"
assert d.loc["2026-03-04"] == 0 and d.loc["2026-03-12"] == 2 and d.sum() == 10, "daily: counts per day, 0 for empty days"
w = weekly(ev)
assert w.tolist() == [4, 6], "weekly: weeks ending Sunday 8 and 15 March"
sm = smooth(d, 3)
assert pd.isna(sm.iloc[1]) and sm.iloc[2] == 1.0 and sm.loc["2026-03-12"] == 1.3, "smooth: rolling mean rounded to 1"
assert busiest_hour(ev) == 11, "busiest_hour: 11:00 to 11:59 has the most admissions"
f = features(d)
assert f.columns.tolist() == ["today", "lag1", "avg7_before"] and len(f) == 7, "features: today, lag1, avg7_before, rows with both features known"
assert f["lag1"].iloc[0] == d.iloc[6] and round(f["avg7_before"].iloc[0], 6) == round(d.iloc[0:7].mean(), 6), "features: lag1 is yesterday, avg7_before ends yesterday"
'''
STARTER = r'''import pandas as pd

def daily(events):
    pass

def weekly(events):
    pass

def smooth(d, n):
    pass

def busiest_hour(events):
    pass

def features(d):
    pass
'''
