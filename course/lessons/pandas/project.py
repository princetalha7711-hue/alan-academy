PROJECT_TESTS = r'''
import pandas as pd
raw = pd.DataFrame({"pid": ["P1", "P2", "P3", "P4", "P5", "P6"], "ward": [" b2", "A1 ", "b2", "c3", "A1", "B2"],
                    "age": [34, 71, 58, 29, 45, 66], "days": ["3", "9", "12", "2", "5", "8"], "cost": [45000, 120000, None, 18000, 60000, 98000]})
orig = raw.copy()
c = clean(raw)
assert len(c) == 5 and "P3" not in c["pid"].tolist(), "clean drops rows with a missing cost"
assert c["ward"].tolist() == ["B2", "A1", "C3", "A1", "B2"], "clean puts ward in upper case without spaces"
assert c["days"].tolist() == [3, 9, 2, 5, 8], "clean turns days into numbers"
r = ward_report(c)
assert list(r.index) == ["A1", "B2", "C3"] and list(r.columns) == ["patients", "avg_days", "total_cost"], "ward_report: wards sorted by total cost, three columns"
assert r.loc["A1", "patients"] == 2 and r.loc["B2", "avg_days"] == 5.5 and r.loc["A1", "total_cost"] == 180000, "ward_report values"
assert long_stays(c) == ["P2", "P6"] and long_stays(c, 4) == ["P2", "P5", "P6"], "long_stays: more than the given days, sorted"
p = cost_per_day(c)
assert p["per_day"].tolist() == [15000.0, 13333.33, 9000.0, 12000.0, 12250.0], "per_day = cost / days, rounded to 2"
assert "per_day" not in c.columns and raw.equals(orig), "do not change the tables you are given"
'''
STARTER = r'''import pandas as pd

def clean(df):
    pass

def ward_report(df):
    pass

def long_stays(df, days=7):
    pass

def cost_per_day(df):
    pass
'''
if __name__ == '__main__':
    from answers import REFERENCE
    ns = {}; exec(REFERENCE, ns); exec(PROJECT_TESTS, ns); print('project reference passes')
    ns = {}
    try: exec(STARTER, ns); exec(PROJECT_TESTS, ns); print('BAD: starter passes')
    except Exception as e: print('starter fails:', type(e).__name__)
