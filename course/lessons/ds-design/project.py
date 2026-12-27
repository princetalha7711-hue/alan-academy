PROJECT_TESTS = r'''
import numpy as np, pandas as pd
def _mk(rows):   # clinic, arm, patients, missed
    d = pd.DataFrame([(c, a, int(i < k)) for c, a, n, k in rows for i in range(n)], columns=["clinic", "arm", "missed"]); return d.sample(frac=1, random_state=3)
_big = _mk([("City", "text", 300, 36), ("City", "letter", 300, 54), ("Port", "text", 150, 30), ("Port", "letter", 150, 45), ("Hill", "text", 50, 12), ("Hill", "letter", 50, 14)])
_uneven = _mk([("A", "text", 80, 8), ("A", "letter", 20, 4), ("B", "text", 30, 15), ("B", "letter", 70, 42)])
_same = _mk([("A", "text", 2000, 400), ("A", "letter", 2000, 402), ("B", "text", 1000, 100), ("B", "letter", 1000, 98)])
assert patients_needed(1600, 20, 0.05, 0.8) == 3900, "1600 x 1.95 / 0.8 is exactly 195 full clinics"
assert patients_needed(500, 30, 0.02, 0.9) == 900, "round up to full clinics"
assert patients_needed(100, 1, 0.3, 1) == 100, "clinics of one patient have no design effect"
_p = {"P7": "Port", "C3": "City", "C1": "City", "P2": "Port", "C9": "City", "C4": "City", "P5": "Port", "C8": "City"}
_a = assign(_p, 14)
assert sorted(_a) == sorted(_p) and set(_a.values()) == {"text", "letter"}, "every patient gets text or letter"
assert [sum(_a[k] == "text" for k in _p if _p[k] == c) for c in ("City", "Port")] == [2, 1], "half of each clinic gets the text, the extra patient gets the letter"
_g = np.random.default_rng(14); _c, _q = _g.permutation(["C1", "C3", "C4", "C8", "C9"]), _g.permutation(["P2", "P5", "P7"])
assert {str(k) for k, v in _a.items() if v == "text"} == {str(x) for x in [*_c[:2], *_q[:1]]}, "one generator, clinics in order, sorted ids"
assert assign(_p, 14) == _a, "the same seed gives the same draw"
_b = pd.DataFrame({"arm": ["text"] * 4 + ["letter"] * 4, "age": [40, 50, 60, 70, 35, 45, 60, 64], "visits": [1, 2, 2, 3, 3, 4, 5, 6], "beds": [2] * 8})
assert {k: float(v) for k, v in balance(_b, ["age", "visits", "beds"]).items()} == {"age": 0.3, "visits": -2.31, "beds": 0.0}, "SMD: text minus letter, 0.0 without any spread"
assert tuple(map(float, effect(_big))) == (-7.0, -11.8, -2.2), "weighted by clinic, in points"
assert tuple(map(float, effect(_uneven))) == (-10.0, -24.2, 4.2), "compare inside each clinic, do not pool the clinics"
_ans = [("young", 1)] * 8 + [("young", 0)] * 2 + [("old", 1)] * 12 + [("old", 0)] * 18
assert weighted_share(_ans, {"young": 3000, "old": 1000}) == 70.0, "each group counts with its true size"
assert weighted_share(_ans, {"young": 3000, "old": 1000, "middle": 4000}) == 70.0, "leave out groups without answers"
assert decision(_big, 2) == "roll out: -7.0 points (95% CI -11.8 to -2.2)", "clear and large enough"
assert decision(_big, 8) == "not clear yet: -7.0 points (95% CI -11.8 to -2.2)", "a real fall, but perhaps too small"
assert decision(_uneven, 2).startswith("not clear yet: -10.0"), "the interval contains zero"
assert decision(_same, 5).startswith("do not roll out: "), "a fall of 5 points is ruled out"
'''
STARTER = r'''import math
import numpy as np
import pandas as pd

def patients_needed(n_simple, m, icc, stay):
    pass

def assign(patients, seed):
    pass

def balance(df, cols):
    pass

def effect(df):
    pass

def weighted_share(answers, population):
    pass

def decision(df, min_gain):
    pass
'''
