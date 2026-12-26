PROJECT_TESTS = r'''
import pandas as pd
patients = pd.DataFrame({"pid": ["P1", "P2", "P3"], "age": [34, 71, 58]})
admissions = pd.DataFrame({"pid": ["P1", "P2", "P2", "P9"], "ward": ["A1", "B2", "C3", "A1"], "cost": [45, 120, 98, 18]})
wards = pd.DataFrame({"code": ["A1", "B2", "C3"], "ward_name": ["Cardiology", "Surgery", "Maternity"]})
f = full(admissions, patients, wards)
assert len(f) == 4 and f["pid"].tolist() == ["P1", "P2", "P2", "P9"], "full: every admission, in order, no extra rows"
assert f["ward_name"].tolist() == ["Cardiology", "Surgery", "Maternity", "Cardiology"] and "code" not in f.columns, "full: ward names added, code dropped"
assert f["age"].iloc[:3].tolist() == [34, 71, 71] and pd.isna(f["age"].iloc[3]), "full: ages added, NaN with no patient record"
bad = pd.concat([wards, wards.iloc[:1]])
try:
    full(admissions, patients, bad); raise AssertionError("full must use validate='many_to_one' (a repeated ward code should raise an error)")
except AssertionError: raise
except Exception: pass
assert unmatched(admissions, patients) == ["P9"], "unmatched: admission ids with no patient record"
y = year({"Jan": admissions.iloc[:2], "Feb": admissions.iloc[2:]})
assert len(y) == 4 and y["month"].tolist() == ["Jan", "Jan", "Feb", "Feb"] and y.index.tolist() == [0, 1, 2, 3], "year: stacked with a month column and a fresh index"
monthly = pd.DataFrame({"ward": ["A1", "B2"], "Jan": [45, 120], "Feb": [98, 60]})
lg = to_long(monthly)
assert lg.columns.tolist() == ["ward", "month", "cost"] and len(lg) == 4, "to_long: columns ward, month, cost"
w = to_wide(lg)
assert w.loc["B2", "Feb"] == 60 and sorted(w.columns.tolist()) == ["Feb", "Jan"], "to_wide: wards as index, one column per month"
'''
STARTER = r'''import pandas as pd

def full(admissions, patients, wards):
    pass

def unmatched(admissions, patients):
    pass

def year(parts):
    pass

def to_long(monthly):
    pass

def to_wide(long):
    pass
'''
