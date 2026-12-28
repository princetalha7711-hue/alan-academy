PROJECT_TESTS = r'''
import numpy as np
_y = np.array([np.arange(42.0), np.r_[np.zeros(28), np.full(14, 5.0)]])
_X, _l = table(_y, 28)
assert np.shape(_X) == (2, 7, 4) and np.allclose(_l, [13.5, 1]), "level: mean of the 28 days before start, at least 1"
assert np.allclose(_X[0, 2], [1, 23 / 13.5, 12.5 / 13.5, 24 / 13.5]) and np.allclose(_X[1, :, 0], 1), "columns: 1, same weekday last week, mean of 4 same weekdays, mean of the last week"
_c = _y.copy(); _c[:, 28:] = 999
assert np.allclose(table(_c, 28)[0], _X), "nothing from day start or later may enter the table"

def _shops(S, T, drift, seed, noise=0.1):
    r = np.random.default_rng(seed); w = np.array([.85, .8, .9, 1, 1.15, 1.35, .95])[np.arange(T) % 7]
    return (np.exp(r.normal(4.5, 1, (S, 1))) * np.exp(r.normal(0, drift, (S, T)).cumsum(1)) * w * np.exp(r.normal(0, noise, (S, T)))).round()
_Y = _shops(25, 210, 0.03, 7)
def _raises(f, *a):
    try: f(*a)
    except ValueError: return True
    return False
assert _raises(fit, _Y, []) and _raises(fit, _Y, [21]) and _raises(fit, _Y, [28, 204]), "fit: no weeks, too early, or not finished"
def _ref(Y, starts, s):
    A = []; b = []
    for q in starts:
        X, l = table(Y, q); A.append(np.reshape(X, (-1, 4))); b.append((Y[:, q:q + 7] / np.reshape(l, (-1, 1))).ravel())
    w = np.linalg.lstsq(np.vstack(A), np.concatenate(b), rcond=None)[0]; X, l = table(Y, s); return np.maximum(X @ w * np.reshape(l, (-1, 1)), 0)
_o = _shops(3, 210, 0.03, 8); _o[:, :150] = 0
assert np.allclose(fit(np.vstack([_Y, _o]), range(28, 169, 7)), fit(_Y, range(28, 169, 7))) and _raises(fit, _o, [56]), "fit: leave out weeks of shops that are not active"
_w = fit(_Y, range(28, 196, 7))
assert np.shape(_w) == (4,) and np.allclose(forecast(_Y, _w, 203), _ref(_Y, range(28, 196, 7), 203)), "least squares on scaled targets, and forecasts back in units of sales"
assert np.allclose(forecast(_Y, np.array([-9.0, 0, 0, 0]), 203), 0), "no forecast below 0"

_S = list(range(126, 210, 7)); _e = backtest(_Y, _S)
assert list(_e) == ["last week", "four weeks", "month", "moved", "model"] and all(len(v) == 12 for v in _e.values()), "five lists with one error for each week"
_sc = np.abs(_Y[:, 7:140] - _Y[:, :133]).mean(1)
assert np.isclose(_e["last week"][2], np.mean(np.abs(_Y[:, 140:147] - _Y[:, 133:140]).mean(1) / _sc)), "MASE: the scale comes from the days before the test week"
_m4 = _Y[:, 112:140].reshape(25, 4, 7).mean(1); _lv = np.maximum(_Y[:, 112:140].mean(1), 1)[:, None]
assert np.isclose(_e["month"][2], np.mean(np.abs(_Y[:, 140:147] - _Y[:, 112:140].mean(1)[:, None]).mean(1) / _sc)), "month: the mean of the last 28 days, the same for all seven days"
assert np.isclose(_e["moved"][2], np.mean(np.abs(_Y[:, 140:147] - _m4 * _Y[:, 133:140].mean(1)[:, None] / _lv).mean(1) / _sc)), "moved: four weeks x mean of the last 7 days / level"
assert np.isclose(_e["model"][2], np.mean(np.abs(_Y[:, 140:147] - _ref(_Y, range(28, 134, 7), 140)).mean(1) / _sc)), "train on all full weeks before the test week, and only on these"
_Z = _Y.copy(); _Z[:, 147:] = 1
assert np.allclose(backtest(_Z, [140])["model"], _e["model"][2]), "days after the test week must not matter"
_M = np.vstack([_Y, np.full(210, 12.0), np.zeros(210)]); _g = backtest(_M, [140])
assert np.isclose(_g["last week"][0], _e["last week"][2]), "shops that never change (scale 0) are left out of the average"
assert np.isclose(backtest(np.vstack([_Y, _o]), [161])["model"][0], backtest(_Y, [161])["model"][0]), "a shop that has just opened is not judged"
_N = _Y.copy(); _N[0, 140:147] = np.nan; _N[1, 141] = np.nan; _N[2, 60] = np.nan; _n = backtest(_N, [140]); _k = clean(_N); _sc = np.abs(_k[:, 7:140] - _k[:, :133]).mean(1)
assert np.isclose(_n["last week"][0], np.mean(np.nanmean(np.abs(_N[1:, 140:147] - _k[1:, 133:140]), 1) / _sc[1:])), "judge only days that were measured, and leave out a shop without any"
assert _raises(backtest, np.full((2, 70), 3.0), [49]) and _raises(backtest, _Y, [28]), "no shop to judge, or no week to train on"

assert margin([3, -8, 2, 20, 5, 11, -3, 6, 9]) == 11 and margin([1, 2, 3]) == float("inf"), "conformal position (n + 1) x promise, rounded up; too few misses give inf"
assert margin([3, -8, np.nan, 2, 20, 5, 11, -3, 6, 9], 0.5) == 6 and margin(range(1, 100), 0.9) == 90, "sign and missing values do not count"

assert not verdict(_e).startswith("Use") and "rule 'moved'" in verdict(_e), "levels that move: the model beats last week clearly, but not the strongest simple rule"
assert verdict({k: _e[k] for k in ("last week", "four weeks", "model")}).startswith("Use the model"), "compare with every rule in the dictionary, and only with these"
_f = backtest(_shops(25, 210, 0, 9), _S); assert not verdict(_f).startswith("Use"), "a fixed level: the simple rule is good enough"
_q = {"last week": [1, 1, 1, 1], "four weeks": [.8, .8, .8, .8], "model": [.7, .7, .7, .82]}
assert verdict(_q) == "Use the model: the error of the model differs by -8.8% from the rule 'four weeks', and it is better in 3 of 4 weeks.", "compare with the better rule"
assert verdict(_q, 0.1) == "Keep the simple rule: the error of the model differs by -8.8% from the rule 'four weeks', and it is better in 3 of 4 weeks.", "the gain is below min_gain"
assert verdict(dict(_q, model=[.3, .3, .82, .82])).startswith("Keep the simple rule"), "a large gain in only half of the weeks is not enough"
assert verdict({"last week": [1, 1], "four weeks": [1, 1], "model": [1.5, .9]}) == "Do not use the model: the error of the model differs by +20.0% from the rule 'last week', and it is better in 1 of 2 weeks.", "a worse model; equal rules"
assert verdict({"last week": [0, 0], "four weeks": [1, 1], "model": [1, 1]}) == "Keep the simple rule: it makes no errors.", "a rule without errors"
'''
STARTER = r'''import numpy as np

def clean(raw):                      # finished: a missing day gets the value of 7 days before
    Y = np.array(raw, dtype=float)
    if np.isnan(Y[:, :7]).any():
        raise ValueError("the first week must be complete")
    for t in range(7, Y.shape[1]):
        gap = np.isnan(Y[:, t])
        Y[gap, t] = Y[gap, t - 7]
    return Y

def active(Y, start):                # finished: which shops sold something in each of the last 4 weeks
    return (Y[:, start - 28:start].reshape(len(Y), 4, 7).sum(axis=2) > 0).all(axis=1)

def table(Y, start):
    pass

def fit(Y, starts):
    pass

def forecast(Y, weights, start):
    pass

def backtest(raw, starts):
    pass

def margin(misses, promise=0.8):
    pass

def verdict(errors, min_gain=0.05):
    pass
'''
