PROJECT_TESTS = r'''
import numpy as np
_n = np.nan
assert abs(spread([20, 21, 19, 22, 20, 60]) - 1 / 0.6745) < 1e-9, "MAD / 0.6745: here the MAD is 1"
assert abs(spread([5, 5, 5, 5, 9]) - 1.2533 * 0.8) < 1e-9, "MAD of 0: use 1.2533 × the mean absolute distance from the median"
assert spread([7, 7, 7]) == np.inf and spread([_n, _n]) == np.inf, "no change, or no value: np.inf"
assert abs(spread(np.array([20, _n, 21, 19, 22, 20, 60])) - 1 / 0.6745) < 1e-9, "ignore missing values"
_X = np.array([[1.0, 100], [2, 100], [3, 100], [10, _n], [12, _n], [14, _n], [50, 300]]); _p = np.array(["A"] * 3 + ["B"] * 3 + ["C"])
_m = learn(_X, _p, 3)
assert sorted(_m) == ["A", "B", "all"], "one key for each pump with at least `least` rows, and the key 'all'"
assert np.allclose(_m["A"][0], [2, 100]) and np.allclose(_m["A"][1], [1 / 0.6745, np.inf]), "medians first, then spreads; a sensor that never changed has np.inf"
assert np.allclose(_m["B"][0], [12, _n], equal_nan=True) and _m["B"][1][1] == np.inf, "a column without values: median np.nan, spread np.inf"
assert np.allclose(_m["all"][0], [10, 100]) and np.allclose(_m["all"][1], [7 / 0.6745, 1.2533 * 50]), "'all' uses every row, also those of small groups"
_Y = np.array([[5.0, 999], [_n, 100], [_n, _n], [18, _n], [10, 725.99]]); _q = np.array(["A", "A", "A", "B", "Z"]); _c = _Y.copy()
_s = strange(_Y, _q, _m)
assert np.shape(_s) == (5,) and np.allclose(_s[[0, 1, 3]], [3 * 0.6745, 0, 3 * 0.6745]), "largest |value - median| / spread; a sensor with spread np.inf gives 0"
assert np.isnan(_s[2]) and np.array_equal(_Y, _c, equal_nan=True), "a row without a number has the score np.nan; do not change X"
assert abs(_s[4] - 625.99 / (1.2533 * 50)) < 1e-6, "a pump that is not in the dictionary uses 'all'"
_e = events(np.array([4.0, 9, 5, 3, 7, _n, 6, 9]), np.array(["A", "A", "A", "A", "B", "B", "A", "C"]), np.array([20, 3, 4, 5, 8, 9, 10, 1]), 4, 6)
assert [(e["pump"], int(e["start"]), int(e["end"]), float(e["peak"]), int(e["alarms"])) for e in _e] == [("C", 1, 1, 9.0, 1), ("A", 3, 10, 9.0, 3), ("B", 8, 8, 7.0, 1), ("A", 20, 20, 4.0, 1)], "a gap of exactly `gap` hours stays one event; a score equal to the limit is an alarm; highest peak first, then earlier start"
_e2 = events(np.array([5.004, 5.001, 5.0]), np.array(["B", "A", "C"]), np.array([2, 2, 1]), 4, 6)
assert [e["pump"] for e in _e2] == ["C", "A", "B"] and events(np.array([1.0, _n]), np.array(["A", "B"]), np.array([1, 2]), 4, 6) == [], "sort by the rounded peak, then start, then name; no alarm gives an empty list"
assert visits(_e, 3) == ["C", "A", "B"] and visits(_e, 1) == ["C"] and visits([], 4) == [], "each pump once, at most k"
assert verdict(8, 3, 10, 2, 100, 2000) == "Use the new list: 8 of 10 were real, the simple rule found 3. About 40 more may be missed.", "the new list wins"
assert verdict(5, 6, 10, 0, 50, 900) == "Keep the simple rule: it found 6 of 10, the new list 5. About 0 more may be missed.", "the simple rule wins"
assert verdict(4, 4, 10, 0, 0, 900) == "Keep the simple rule: it found 4 of 10, the new list 4. Nobody checked the other pumps.", "equal is not better; no sample"
assert verdict(0, 0, 10, 1, 30, 100) == "No real fault found: do not switch the alarms on. About 3 more may be missed.", "nothing found comes first"
def _plant(seed, days, bad):
    r = np.random.default_rng(seed); P, H = 80, 24 * days; own = np.random.default_rng(99).uniform([40, 900, 1], [70, 1500, 4], (80, 3))
    V = own[:, None] + r.normal(size=(P, H, 3)) * [1.5, 20, 0.2]
    for i in bad: V[i, 30:60, i % 3] += np.array([14, 190, 1.9])[i % 3]
    V = np.concatenate([V, np.full((P, H, 1), 7.0)], axis=2); V[r.random(V.shape) < 0.02] = np.nan
    return V.reshape(-1, 4), np.repeat([f"P{i:02d}" for i in range(P)], H), np.tile(np.arange(H), P)
_bad = [3, 10, 17, 24, 38, 45, 52, 66]; _names = {f"P{i:02d}" for i in _bad}
_A, _pa, _ = _plant(1, 6, []); _B, _pb, _h = _plant(2, 4, _bad)
_nm = learn(_A, _pa, 50); _sc = strange(_B, _pb, _nm); _ev = events(_sc, _pb, _h, 6, 6); _go = visits(_ev, 8)
_hot = np.nan_to_num(_B[:, 0]); _raw = list(dict.fromkeys(_pb[np.argsort(-_hot, kind="stable")].tolist()))[:8]
assert (_sc >= 6).sum() > 150 and len(_ev) < 30, "about 240 bad readings must become few events"
assert len(set(_go) & _names) >= 7 and len(set(_raw) & _names) <= 4, "80 pumps with their own levels: your list must find the planted faults"
_u = np.array([1.8, 0.001, 1000, 5.0]); assert np.allclose(strange(_B * _u, _pb, learn(_A * _u, _pa, 50)), _sc, equal_nan=True), "the unit of a sensor must not matter"
def _cycle(X, h): X = X.copy(); X[:, 0] += 12 * (h % 24 < 12); return X
def _part(p, h): return np.array([f"{a} {'day' if b % 24 < 12 else 'night'}" for a, b in zip(p, h)])
_ha = _plant(1, 6, [])[2]; _ds = strange(_cycle(_B, _h), _part(_pb, _h), learn(_cycle(_A, _ha), _part(_pa, _ha), 40))
assert len(set(visits(events(_ds, _pb, _h, 6, 6), 8)) & _names) >= 7, "day and night: names with the situation in learn and strange, plain names in events"
_K, _pk, _hk = _plant(3, 4, []); assert len(events(strange(_K, _pk, _nm), _pk, _hk, 6, 6)) <= 4, "a new healthy period must give almost no alarms"
'''
STARTER = r'''import numpy as np

def spread(x):
    pass

def learn(X, pump, least):
    pass

def strange(X, pump, normal):
    pass

def events(score, pump, hour, limit, gap):
    pass

def visits(event_list, k):
    pass

def verdict(found, simple, k, sample_hits, sample_size, outside):
    pass
'''
