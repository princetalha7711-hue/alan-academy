PROJECT_TESTS = r'''
import numpy as np
from scipy.stats import beta, betabinom
_y = np.array([0, 3, 2, 40, 90, 12, 5, 0]); _n = np.array([20, 12, 25, 400, 500, 200, 20, 0])
def _want(y, n):
    y, n = np.asarray(y), np.asarray(n); m = (y.sum() + 0.5) / (n.sum() + 1)
    s = [betabinom.logpmf(y, n, m * t, (1 - m) * t).sum() for t in STRENGTHS]; t = STRENGTHS[int(np.argmax(s))]
    return m * t, (1 - m) * t
_p = fit_prior(_y, _n)
assert len(_p) == 2 and np.allclose(_p, _want(_y, _n)), "fit_prior: the strength with the highest sum of log probabilities"
assert np.allclose(fit_prior([10, 10, 10, 10], [100, 100, 100, 100]), np.array([40.5 / 401, 360.5 / 401]) * max(STRENGTHS)), "equal shares: the largest strength of the list fits best"
assert np.allclose(fit_prior([0, 50, 2, 48], [50, 50, 50, 50]), np.array([100.5 / 201, 100.5 / 201]) * min(STRENGTHS)), "very different shares: a small strength"
assert np.allclose(fit_prior([0, 0, 0], [5, 8, 3]), _want([0, 0, 0], [5, 8, 3])) and min(fit_prior([0, 0, 0], [5, 8, 3])) > 0, "no events at all: a and b stay above 0"
def _raises(y, n):
    try: fit_prior(y, n)
    except ValueError: return True
    return False
assert _raises([1, 5, 2], [10, 4, 20]), "more events than patients must be refused"
assert _raises([1, -1, 2], [10, 4, 20]) and _raises([1, float("nan"), 2], [10, 4, 20]), "negative and missing values must be refused"
assert _raises([1, 2, 0, 0], [10, 14, 0, 0]), "fewer than 3 wards with patients must be refused"

_e = estimates(_y, _n, (4, 36))
assert len(_e) == 8 and np.allclose(_e[1], [7 / 52, *beta(7, 45).ppf([.025, .975])]), "estimates: posterior mean, low and high"
assert np.allclose(_e[7], [0.1, *beta(4, 36).ppf([.025, .975])]), "a ward without patients gets the prior"
assert np.allclose(estimates([3], [12], (4, 36), level=0.8)[0], [7 / 52, *beta(7, 45).ppf([.1, .9])]), "level sets the width of the interval"
_c = chance_above(_y, _n, (4, 36), 0.15)
assert np.allclose(_c, [beta(4 + s, 36 + m - s).sf(0.15) for s, m in zip(_y, _n)]), "chance_above: the posterior probability to the right of the limit"

assert [int(i) for i in visits([0.1, 0.8, 0.31, 0.8, 0.5], 300, 1000)] == [1, 3, 4, 2], "visits: highest chance first, equal chances keep the order"
assert [int(i) for i in visits([0.25, 0.2, 0.26], 1000, 4000)] == [2], "the expected saving must be higher than the cost, not equal"
assert list(visits([0.9, 0.99], 500, 400)) == [], "a visit that costs more than it can save"

_ny, _nn = np.array([1, 1, 3, 44, 80, 15, 3, 2]), np.array([22, 10, 0, 380, 520, 210, 25, 10]); _ny[2] = 0
_k = compare(_y, _n, _ny, _nn); _a, _b = _want(_y, _n); _ov = _y.sum() / _n.sum()
_own = np.array([s / m if m else _ov for s, m in zip(_y, _n)]); _g = {"own share": _own, "overall share": np.full(8, _ov), "borrowed": (_y + _a) / (_n + _a + _b)}
_u = _nn > 0
assert set(_k) == set(_g), "compare: three keys"
for _name, _v in _g.items():
    assert np.isclose(_k[_name], np.sqrt(np.sum(_nn[_u] * (_v[_u] - _ny[_u] / _nn[_u]) ** 2) / _nn.sum())), f"compare: wrong error for {_name}"
_r = np.random.default_rng(3); _N = np.r_[_r.integers(3, 40, 60), _r.integers(2000, 6000, 20)].astype(int); _t = _r.beta(2, 98, 80); _Y, _Z = _r.binomial(_N, _t), _r.binomial(_N, _t)
_q = compare(_Y, _N, _Z, _N)
assert _q["borrowed"] < _q["own share"] and _q["borrowed"] < _q["overall share"], "rare events and very large wards must work too"

assert report({"own share": 0.05, "overall share": 0.04, "borrowed": 0.03}) == "Use the borrowed estimates: error 0.0300 against 0.0400 for the overall share.", "a clear gain"
assert report({"own share": 0.035, "overall share": 0.04, "borrowed": 0.0349}) == "Keep the own share: error 0.0350 against 0.0349 for the borrowed estimates.", "a gain below the margin is not enough"
assert report({"own share": 0.035, "overall share": 0.04, "borrowed": 0.0349}, margin=0).startswith("Use the borrowed estimates: error 0.0349 against 0.0350 for the own share"), "margin can be changed"
assert report({"own share": 0.04, "overall share": 0.04, "borrowed": 0.05}) == "Keep the overall share: error 0.0400 against 0.0500 for the borrowed estimates.", "equal simple rules: take the overall share"
'''
STARTER = r'''import numpy as np
from scipy.stats import beta, betabinom

STRENGTHS = [5, 10, 20, 50, 100, 200, 500, 1000]      # finished: the strengths to try

def fit_prior(yes, n):
    pass

def estimates(yes, n, prior, level=0.95):
    pass

def chance_above(yes, n, prior, limit):
    pass

def visits(chances, visit_cost, miss_cost):
    pass

def compare(yes, n, new_yes, new_n):
    pass

def report(errors, margin=0.02):
    pass
'''
