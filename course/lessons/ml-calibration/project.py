PROJECT_TESTS = r'''
import numpy as np
def _mk(seed, n, m):
    r = np.random.default_rng(seed); z = r.normal(m, 1, n); y = (r.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return (1 / (1 + np.exp(-(1.6 * z + 1.3)))).round(2), y
def _bad(f, *a):
    try: f(*a)
    except ValueError: return True
    return False
def _t(rows): return [tuple(float(v) for v in r) for r in rows]
_P, _Y = _mk(3, 600, -1.5); _Q, _Z = _mk(4, 400, -1.5); _R, _W = _mk(5, 1200, -3.6); _R2, _W2 = _mk(6, 2000, -3.6)
assert _t(curve([.2, .2, .2, .8, .8, .5], [0, 1, 0, 1, 1, 0], 3)) == [(.2, .333, 3), (.5, 0, 1), (.8, 1, 2)], "curve: equal chances stay in one group"
assert _t(curve([.3] * 4, [0, 1, 0, 0])) == [(.3, .25, 4)], "curve: a constant score gives one group, empty groups are left out"
assert _t(curve(_P, _Y)) == [(0.049, 0.016, 122.0), (0.152, 0.163, 129.0), (0.279, 0.198, 111.0), (0.478, 0.242, 124.0), (0.749, 0.491, 114.0)], "curve: 600 patients in five groups"
assert _t(curve(_R, _W, 4)) == [(0.0, 0.012, 347.0), (0.01, 0.025, 322.0), (0.027, 0.027, 296.0), (0.117, 0.089, 235.0)], "curve: a rare outcome and four groups"
_s = scores([.8, .3, .5, .1], [1, 0, 1, 0], 2)
assert _s == {"brier": .0975, "baseline": .25, "skill": .61, "ratio": .85, "ece": .275}, "scores: four patients"
assert scores([.2, .4], [0, 0], 2) == {"brier": .1, "baseline": 0, "skill": None, "ratio": None, "ece": .3}, "scores: nobody came back, so skill and ratio are None"
assert scores([.7, .9], [1, 1], 1) == {"brier": .05, "baseline": 0, "skill": None, "ratio": .8, "ece": .2}, "scores: everybody came back, so only skill is None"
assert scores(_R, _W) == {'brier': 0.0318, 'baseline': 0.033, 'skill': 0.037, 'ratio': 0.948, 'ece': 0.0146}, "scores: a rare outcome"
_a, _b = [.1] * 10 + [.3] * 10 + [.2] * 10 + [.6] * 10, [0] * 9 + [1] + [1] * 3 + [0] * 7 + [1] * 5 + [0] * 5 + [1] * 8 + [0] * 2
assert _t(fit_steps(_a, _b)) == [(.1, .1), (.2, .4), (.6, .8)], "fit_steps: sort by chance, then merge steps that go down"
assert _t(fit_steps([.1] * 20 + [.5] * 20, ([0, 1] * 20))) == [(.1, .5)], "fit_steps: equal shares are merged"
assert _t(fit_steps([.3] * 80, [0, 0, 0, 1] * 20)) == [(.3, .25)], "fit_steps: a constant score gives one block"
_S = fit_steps(_P, _Y)
assert _t(_S) == [(0.0, 0.0), (0.02, 0.0194), (0.1, 0.0769), (0.11, 0.1443), (0.2, 0.1791), (0.27, 0.2), (0.31, 0.2321), (0.52, 0.25), (0.53, 0.3), (0.57, 0.38), (0.7, 0.3846), (0.74, 0.5), (0.84, 0.5833), (0.89, 0.8333), (0.97, 1.0)], "fit_steps: 600 patients"
assert _bad(fit_steps, [.1, .5] * 50, [0, 0] * 41 + [0, 1] * 9), "fit_steps: fewer than 10 rows of one class is a ValueError"
assert [float(v) for v in apply_steps([(.1, .05), (.4, .2), (.6, .8)], [.1, .39, .4, .59, .95, .02])] == [.05, .05, .2, .2, .8, .05], "apply_steps: the last block that starts at or below the chance"
_m = [5, 1, 4, 2, 3, 9, 7, 8, 6]
assert float(margin(_m, [0] * 9)) == 8 and float(margin([0] * 9, _m, .5)) == 5, "margin: position (n + 1) x coverage, misses in both directions"
assert float(margin(_m, [0] * 9, .9)) == 9 and float(margin(_m, [0] * 9, .95)) == float("inf"), "margin: the largest miss, or infinity when there are too few rows"
assert float(margin(list(range(1, 25)), [0] * 24, .28)) == 7, "margin: round the product to 9 decimals before rounding up"
assert _bad(margin, [1, float("nan"), 3], [1, 2, 3]), "margin: a missing value is a ValueError"
assert report(_Q, apply_steps(_S, _Q), _Z) == 'Use the corrected score: Brier 0.1588, old score 0.1800, baseline 0.1798.', "report: the corrected score on 400 new patients"
assert report(_R2, apply_steps(fit_steps(_R, _W), _R2), _W2) == 'Keep the old score: Brier 0.0380, corrected score 0.0383, baseline 0.0384.', "report: a rare outcome"
assert report([.1, .9], [.2, .8], [0, 1]) == "Keep the old score: Brier 0.0100, corrected score 0.0400, baseline 0.2500.", "report: the correction does not help"
assert report([.5, .5], [.9, .1], [0, 1]) == "Use no score: the best Brier score is 0.2500, the baseline has 0.2500.", "report: equal to the baseline is not good enough"
assert all(_bad(f, *a) for f in (curve, scores, fit_steps) for a in (([.2, float("nan")] * 20, [0, 1] * 20), ([20, 80] * 20, [0, 1] * 20))), "a missing value or percentages instead of chances: call check first"
'''
STARTER = r'''import math
import numpy as np

def check(p, y):          # finished: call it first in curve, scores and fit_steps
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    if len(p) == 0 or p.shape != y.shape:
        raise ValueError("p and y need the same number of rows, at least one")
    if np.isnan(p).any() or np.isnan(y).any():
        raise ValueError("missing values: remove or repair these rows first")
    if p.min() < 0 or p.max() > 1 or not np.isin(y, [0, 1]).all():
        raise ValueError("p must lie between 0 and 1, and y must be 0 or 1")
    return p, y

def curve(p, y, bins=5):
    pass

def scores(p, y, bins=5):
    pass

def fit_steps(p, y):
    pass

def apply_steps(steps, p):
    pass

def margin(real, predicted, coverage=0.8):
    pass

def report(p_old, p_new, y):
    pass
'''
