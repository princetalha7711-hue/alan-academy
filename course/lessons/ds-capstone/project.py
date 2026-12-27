PROJECT_TESTS = r'''
import pandas as pd
_st = pd.DataFrame({"store": [" s03", "S01", "s02 ", "S04", "S05", "S01 ", "S06", "S07"], "customers": [3000, 900, 2500, 4000, 1000, 1200, 5000, 2600],
                    "status": ["open", "open", " Open", "open", "OPEN ", "open", "open", "closed"]})
def _ans(code, yes, no): return [(code, "yes")] * yes + [(code, "no")] * no
_sv = pd.DataFrame(_ans("S01", 30, 70) + _ans("s02 ", 60, 40) + _ans("S03", 18, 32) + _ans(" S04", 50, 50) + _ans("S05", 10, 90) + _ans("S06", 9, 3) + _ans("S07", 90, 10) + _ans("S99", 5, 5)
                   + [("S02", " YES "), ("S02", "No"), ("S02", None), ("S02", "maybe"), ("S06", "")], columns=["store", "answer"])
_s = {"take_up": 0.4, "orders": 2, "margin": 2.5, "fixed": 1600, "min_asked": 40}
_a, _b = _st.copy(), _sv.copy()
_c = clean_stores(_st)
assert list(_c.columns) == ["store", "customers"] and _c["store"].tolist() == ["S01", "S02", "S03", "S04", "S05", "S06"], "clean codes, open stores only, sorted"
assert _c["customers"].tolist() == [1200, 2500, 3000, 4000, 1000, 5000] and _c.index.tolist() == [0, 1, 2, 3, 4, 5], "keep the last row of a repeated code, new index"
_z = pd.DataFrame({"store": ["A1", "a1", "B1"], "customers": [10, 20, 30], "status": ["open", "closed", "open"]})
assert clean_stores(_z)["store"].tolist() == ["B1"], "the last row says that A1 is closed: choose the last row before you filter"
_t = add_survey(_st, _sv)
assert len(_t) == 6 and _t["asked"].tolist() == [100, 102, 50, 100, 100, 12] and _t["yes"].tolist() == [30, 61, 18, 50, 10, 9], "only yes and no count, with clean codes"
_e = add_survey(_z, _sv)
assert _e["asked"].tolist() == [0] and _e["yes"].tolist() == [0] and _e["asked"].dtype.kind == "i", "a store without answers stays, with whole number 0"
assert _st.equals(_a) and _sv.equals(_b), "do not change the input tables"
assert tuple(map(float, share_range(30, 100))) == (0.21, 0.3, 0.39), "share and interval"
assert tuple(map(float, share_range(1, 20))) == (0.0, 0.05, 0.146) and tuple(map(float, share_range(19, 20))) == (0.854, 0.95, 1.0), "limit the interval to 0 and 1"
assert share_range(0, 0) is None, "nobody was asked"
assert float(profit(1200, 0.3, _s)) == -880.0 and float(profit(4000, 0.402, _s)) == 1616.0, "profit"
assert [(k, float(a), float(b)) for k, a, b in rank_stores(_st, _sv, _s)] == [("S04", 1616.0, 2400.0), ("S02", 915.0, 1390.0), ("S03", -238.0, 560.0), ("S01", -1096.0, -880.0), ("S05", -1518.0, -1400.0)], "rank by the low profit"
_u = pd.DataFrame({"store": ["K2", "K1"], "customers": [2000, 2000], "status": ["open", "open"]})
_v = pd.DataFrame(_ans("K1", 30, 30) + _ans("K2", 30, 30), columns=["store", "answer"])
assert [r[0] for r in rank_stores(_u, _v, _s)] == ["K1", "K2"], "ties by store code"
assert recommend(_st, _sv, _s, 3) == "Start: S04, S02. Test: S03. Not now: S01, S05. Ask more: S06.", "the recommendation"
assert recommend(_st, _sv, _s, 1) == "Start: S04. Test: S02, S03. Not now: S01, S05. Ask more: S06.", "a store without a place moves to test"
assert recommend(_st, _sv, {**_s, "min_asked": 1000}, 2) == "Start: none. Test: none. Not now: none. Ask more: S01, S02, S03, S04, S05, S06.", "empty parts say none"
assert recommend(_st, _sv, {**_s, "min_asked": 12}, 1).startswith("Start: S06. "), "exactly min_asked answers is enough"
'''
STARTER = r'''import math
import pandas as pd

def clean_stores(stores):
    pass

def add_survey(stores, survey):
    pass

def share_range(yes, asked):
    pass

def profit(customers, share, s):
    pass

def rank_stores(stores, survey, s):
    pass

def recommend(stores, survey, s, places):
    pass
'''
