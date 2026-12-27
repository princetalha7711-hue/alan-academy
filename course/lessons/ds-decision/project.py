PROJECT_TESTS = r'''
import numpy as np, pandas as pd
_p = pd.DataFrame({"few": [-200, -40, -90, 0], "normal": [50, 45, 30, 0], "many": [300, 120, 110, 0]}, index=["buy", "lease", "used", "refer"])
_q = {"many": 0.3, "few": 0.25, "normal": 0.45}
_l = pd.DataFrame({"normal": [0.6, 0.4], "many": [0.8, 0.2], "few": [0.1, 0.9]}, index=["busy", "quiet"])
_w = pd.DataFrame({"few": [0.5, 0.5], "normal": [0.5, 0.5], "many": [0.5, 0.5]}, index=["busy", "quiet"])
_z = pd.DataFrame({"few": [0, 0, 1], "normal": [0, 1, 0], "many": [1, 0, 0], }, index=["a", "b", "c"], dtype=float)
_n = pd.concat([_z, pd.DataFrame([[0.0, 0.0, 0.0]], columns=_z.columns, index=["never"])])
_t = pd.DataFrame({"s1": [10, 0, 10, 10], "s2": [0, 10, 0, 0]}, index=["B", "A", "C", "D"]); _h = {"s1": 0.5, "s2": 0.5}
_before = _p.copy()
def _f(d): return {k: float(v) for k, v in d.items()}
assert _f(expected(_p, _q)) == {"buy": 62.5, "lease": 46.25, "used": 24.0, "refer": 0.0}, "expected values: match the states by name"
assert list(dominated(_p)) == ["used"], "used is dominated by lease"
assert list(dominated(_t)) == [], "equal rows do not dominate each other"
_e = pd.DataFrame({"s1": [5, 5, 4], "s2": [7, 6, 6]}, index=["top", "mid", "low"])
assert list(dominated(_e)) == ["low", "mid"], "equal in one state and worse in another is dominated; sort the names"
_c = _f(certain(_p, _q, 100))
assert _c == {"buy": -75.85, "lease": 28.74, "used": -4.7, "refer": 0.0}, "certainty equivalents with R = 100"
_d = _f(certain(_p, _q, 2000))
assert max(_c, key=_c.get) == "lease" and max(_d, key=_d.get) == "buy", "a careful clinic leases, a large group buys"
assert float(evpi(_p, _q)) == 50.0, "perfect information: the best of each state, minus the best expected value"
assert float(evpi(_p.loc[["refer"]], _q)) == 0.0, "with one option, information is worth nothing"
assert float(study_value(_p, _q, _l)) == 24.3, "the value of the study"
assert float(study_value(_p, _q, _w)) == 0.0, "a study that says nothing is worth nothing"
assert float(study_value(_p, _q, _z)) == 50.0, "a perfect study is worth the EVPI"
assert float(study_value(_p, _q, _n)) == 50.0, "a result that never happens adds 0"
assert advice(_p, _q, _l, 10) == "Pay for the study: worth 24.30, cost 10.00, net gain 14.30", "the study pays"
assert advice(_p, _q, _l, 30) == "Choose buy now: expected value 62.50; the study is worth 24.30 and costs 30.00", "the study is too expensive"
assert advice(_p, _q, _z, 50) == "Choose buy now: expected value 62.50; the study is worth 50.00 and costs 50.00", "no net gain: choose now"
assert advice(_t, _h, pd.DataFrame({"s1": [1.0], "s2": [1.0]}, index=["same"]), 1) == "Choose A now: expected value 5.00; the study is worth 0.00 and costs 1.00", "ties by name"
assert _p.equals(_before), "do not change the inputs"
'''
STARTER = r'''import numpy as np
import pandas as pd

def expected(payoffs, probs):
    pass

def dominated(payoffs):
    pass

def certain(payoffs, probs, R):
    pass

def evpi(payoffs, probs):
    pass

def study_value(payoffs, probs, likelihood):
    pass

def advice(payoffs, probs, likelihood, cost):
    pass
'''
