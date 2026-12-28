PROJECT_TESTS = r'''
import numpy as np, pandas as pd
def _err(f, *a):
    try: f(*a)
    except ValueError: return True
    return False
def _df(rows): return pd.DataFrame(rows, columns=["reader", "book", "day"])
_L = _df([("Ana", "Atlas", 1), ("Ana", "Bread", 2), ("Ben", "Atlas", 3), ("Ben", "Bread", 3), ("Ben", "Bread", 5), ("Cem", "Bread", 4), ("Cem", "Chess", 6),
          ("Ana", "Chess", 10), ("Ana", "Atlas", 12), ("Ana", "Dogs", 11), ("Ana", "Chess", 15), ("Dua", "Atlas", 11), ("Ben", "Atlas", 12), (None, "Atlas", 2), ("Ben", None, 11), ("Cem", "Atlas", np.nan)])
_copy = _L.copy(); _p, _t = split_time(_L, 10)
assert _L.equals(_copy), "do not change the table loans"
assert len(_p) == 7 and _p["day"].max() < 10 and not _p.isna().any().any(), "past: complete rows before the day"
assert {k: list(v) for k, v in _t.items()} == {"Ana": ["Chess", "Dogs"]}, "truth: new books only, each once, sorted, and only readers with a past"
assert _err(split_time, _L, 0) and _err(split_time, _L, 99), "ValueError if one of the two parts is empty"
assert list(popular(_p)) == ["Bread", "Atlas", "Chess"], "count different readers, not loans"
assert list(popular(_df([("a", "Z", 1), ("a", "Z", 2), ("b", "M", 1), ("c", "B", 1), ("d", "B", 1)]))) == ["B", "M", "Z"], "equal numbers: alphabetical order"
_n = _df([("a", "Old", 1), ("b", "Old", 2), ("c", "Old", 3), ("a", "New", 8), ("b", "New", 9), ("c", "Mid", 5)])
assert list(popular(_n)) == ["Old", "New", "Mid"] and list(popular(_n, since=5)) == ["New", "Mid"] and list(popular(_n, since=8)) == ["New"], "since: only the loans from this day on count"
_s = similar_books(_p, 0)
assert list(_s.index) == ["Atlas", "Bread", "Chess"] == list(_s.columns), "books in alphabetical order on both sides"
assert np.allclose(_s.to_numpy(float), [[0, 2 / 6 ** .5, 0], [2 / 6 ** .5, 0, 1 / 3 ** .5], [0, 1 / 3 ** .5, 0]]), "cosine of 0/1 columns with a diagonal of 0; repeated loans count once, and no common reader gives 0"
assert np.allclose(similar_books(_p, 2).to_numpy(float), [[0, 1 / 6 ** .5, 0], [1 / 6 ** .5, 0, 1 / 3 ** 1.5], [0, 1 / 3 ** 1.5, 0]]), "multiply by n / (n + shrink)"
assert list(recommend(_p, _s, "Ana", 5)) == ["Chess"] and list(recommend(_p, _s, "Cem", 5)) == ["Atlas"], "only books that the reader has not borrowed"
assert list(recommend(_p, _s, "Zoe", 2)) == ["Bread", "Atlas"], "a new reader gets the popular list"
_q = _df([("a", "A", 1), ("a", "B", 1), ("b", "A", 1), ("b", "C", 1), ("c", "D", 1), ("d", "D", 1), ("d", "E", 1), ("e", "D", 1), ("f", "A", 1), ("f", "A", 2), ("f", "A", 3)])
assert list(recommend(_q, similar_books(_q, 0), "f", 4)) == ["B", "C", "D", "E"], "similar books first (ties in popular order), then fill up with popular ones"
assert list(recommend(_q, similar_books(_q, 0), "f", 1)) == ["B"], "at most k books"
_e = evaluate({"b": ["X", "A", "Y", "B"], "a": ["C", "Q"], "z": ["K"]}, {"b": ["A", "B", "C"], "a": ["C"], "c": ["A"]}, 3)
_w = (1 / np.log2(3)) / (1 + 1 / np.log2(3) + .5)
assert np.allclose(_e["each"], [1, _w, 0]), "each: NDCG at k per reader of truth, readers in alphabetical order, 0 without a list"
assert abs(_e["ndcg"] - round((1 + _w) / 3, 4)) < 1e-9 and abs(_e["recall"] - .4444) < 1e-9 and _e["books"] == 5, "ndcg, recall and books"
assert np.allclose(evaluate({"a": ["A", "B"]}, {"a": ["A", "B", "C", "D"]}, 2)["each"], [1]), "IDCG uses min(m, k) hits"
def _r(each): return {"each": list(each), "ndcg": round(float(np.mean(each)), 4), "recall": .1, "books": 9}
_b = np.tile([.1, .2, .3, .4], 10)
assert verdict(_r([.5] * 12), _r([.1] * 12)) == "Too few readers to decide: 12.", "fewer than 30 readers"
assert verdict(_r(_b), _r(_b)) == "Keep the popular list: the model is not better." == verdict(_r(_b - .1), _r(_b)), "no gain"
assert verdict(_r(_b + np.tile([.3, -.27], 20)), _r(_b)) == "Keep the popular list: a gain of 0.015 is within the noise.", "a gain within 2 standard errors, taken per reader"
assert verdict(_r(_b + np.tile([.372, -.228], 20)), _r(_b)) == "Keep the popular list: a gain of 0.072 is within the noise.", "a gain of 1.5 standard errors is still within the noise"
assert verdict(_r(_b + np.tile([.1, .08], 20)), _r(_b)) == "Test the model with readers: NDCG 0.340 against 0.250.", "a clear gain"
_g = np.random.default_rng(3); _K = np.arange(60) % 5; _W = np.log(_g.dirichlet(np.full(5, .3), 300)[:, _K] + 1e-9) + _g.normal(0, .7, 60); _O = np.argsort(-(_W + _g.gumbel(size=_W.shape)), axis=1)[:, :10]
_A = _df([(f"r{u:03}", f"book {int(b):02}", int(j)) for u in range(300) for j, b in enumerate(_O[u])]); _p, _t = split_time(_A, 7); _s = similar_books(_p, 5); _pop = popular(_p); _have = _p.groupby("reader")["book"].agg(set)
_m = evaluate({r: recommend(_p, _s, r, 5) for r in _t}, _t, 5); _z = evaluate({r: [b for b in _pop if b not in _have[r]][:5] for r in _t}, _t, 5)
assert len(_t) == 300 and _m["ndcg"] > _z["ndcg"] + .05 and _m["books"] > _z["books"] and verdict(_m, _z).startswith("Test the model"), "the whole chain on 300 readers"
'''
STARTER = r'''import numpy as np
import pandas as pd

def split_time(loans, day):
    pass

def popular(past, since=None):
    pass

def similar_books(past, shrink):
    pass

def recommend(past, sim, reader, k):
    pass

def evaluate(lists, truth, k):
    pass

def verdict(model, simple):
    pass
'''
