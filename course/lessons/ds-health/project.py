PROJECT_TESTS = r'''
import pandas as pd
def _mk(rows):
    d = pd.DataFrame(rows, columns=["stay", "patient", "hospital", "risk", "admit", "discharge", "planned", "died"])
    for c in ("admit", "discharge"): d[c] = pd.to_datetime(d[c])
    return d
_end = pd.Timestamp("2026-04-15")
_a = _mk([
    ("D", "P1", "Hill", "low", "2026-02-16", "2026-02-17", True, False), ("A", "P1", "Hill", "low", "2026-01-03", "2026-01-08", False, False),
    ("C", "P1", "Lake", "high", "2026-01-24", "2026-02-02", False, False), ("B", "P1", "Hill", "low", "2026-01-20", "2026-01-24", False, False),
    ("E", "P1", "Lake", "low", "2026-03-25", "2026-03-30", False, False), ("F", "P2", "Lake", "high", "2026-02-01", "2026-02-05", False, False),
    ("G", "P3", "Hill", "high", "2026-02-10", "2026-02-14", False, True), ("H", "P4", "Hill", "high", "2026-01-02", "2026-01-10", False, False),
    ("I", "P4", "Lake", "high", "2026-02-09", "2026-02-12", False, False), ("J", "P5", "Lake", "low", "2026-01-02", "2026-01-10", False, False),
    ("K", "P5", "Lake", "low", "2026-02-10", "2026-03-16", False, False), ("L", "P6", "Hill", "low", "2026-03-10", "2026-03-17", False, False)])
_f = flag(_a, _end)
assert {k: bool(v) for k, v in _f.items()} == {"A": True, "C": False, "D": False, "F": False, "H": True, "I": False, "J": False, "K": False}, "index stays: check transfers, deaths, planned stays, day 30, day 31 and the end of the data"
assert _f["H"] == True and _f["J"] == False, "day 30 counts, day 31 does not"
assert "K" in _f and "L" not in _f, "a follow-up that ends on the last day is complete; one day later is not"
_g = _mk([("X", "P1", "Hill", "low", "2026-01-01", "2026-01-05", False, False), ("Y", "P1", "Hill", "low", "2026-01-08", "2026-01-09", True, False), ("Z", "P1", "Hill", "low", "2026-01-15", "2026-01-20", False, False)])
assert {k: bool(v) for k, v in flag(_g, _end).items()} == {"X": False, "Y": True, "Z": False}, "only the very next stay counts"
_r = rates(_a, _end)
assert {k: (int(v[0]), int(v[1]), float(v[2])) for k, v in _r.items()} == {"Hill": (3, 2, 66.7), "Lake": (5, 0, 0.0)}, "stays, returns and rate for the hospital of the index stay"
def _big(spec):
    rows = []; k = 0
    for h, r, n, b in spec:
        for i in range(n):
            k += 1; rows.append((f"S{k}", f"P{k}", h, r, "2026-01-01", "2026-01-05", False, False))
            if i < b: rows.append((f"R{k}", f"P{k}", h, r, "2026-01-15", "2026-04-10", False, False))
    return _mk(rows)
_b = _big([("Riverside", "low", 800, 48), ("Riverside", "high", 200, 42), ("Central", "low", 400, 20), ("Central", "high", 600, 108)])
assert {k: (int(v[0]), int(v[1]), float(v[2])) for k, v in rates(_b, _end).items()} == {"Central": (1000, 128, 12.8), "Riverside": (1000, 90, 9.0)}, "the two hospitals of the lesson"
_t = {k: tuple(map(float, v)) for k, v in adjusted(_b, _end).items()}
assert _t == {"Central": (135.17, 0.95), "Riverside": (82.83, 1.09)}, "expected returns from the risk groups"
assert tuple(map(float, interval(128, 135.1667))) == (0.79, 1.13) and tuple(map(float, interval(30, 15))) == (1.35, 2.86), "exact Poisson limits divided by expected"
assert tuple(map(float, interval(0, 4))) == (0.0, 0.92), "zero returns: the lower limit is 0"
assert [verdict(1.2, 1.9), verdict(0.5, 0.9), verdict(0.8, 1.3), verdict(1.0, 1.4), verdict(0.7, 1.0)] == ["higher than expected", "lower than expected", "as expected", "as expected", "as expected"], "a limit of exactly 1 is as expected"
assert report(_b, _end) == ["Central: 128 of 1000 returned, O/E 0.95 (0.79 to 1.13), as expected", "Riverside: 90 of 1000 returned, O/E 1.09 (0.87 to 1.34), as expected"], "the report"
_c = _big([("Oak", "low", 300, 60), ("Elm", "low", 300, 15), ("Hillview", "low", 20, 4), ("Ash", "low", 40, 0)])
assert report(_c, _end) == ["Ash: 0 of 40 returned, O/E 0.00 (0.00 to 0.77), lower than expected", "Elm: 15 of 300 returned, O/E 0.42 (0.23 to 0.69), lower than expected", "Hillview: fewer than 5 returned, not shown", "Oak: 60 of 300 returned, O/E 1.67 (1.28 to 2.15), higher than expected"], "small counts are hidden, zero is shown"
assert report(_c, _end, small=16)[1] == "Elm: fewer than 16 returned, not shown" and report(_c, _end, small=4)[2].startswith("Hillview: 4 of 20 returned"), "small can change"
'''
STARTER = r'''import pandas as pd
from scipy import stats

def flag(df, end):
    pass

def rates(df, end):
    pass

def adjusted(df, end):
    pass

def interval(observed, expected):
    pass

def verdict(low, high):
    pass

def report(df, end, small=5):
    pass
'''
