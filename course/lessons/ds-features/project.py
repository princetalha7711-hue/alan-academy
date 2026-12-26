PROJECT_TESTS = r'''
import pandas as pd, numpy as np
_y = [0, 0, 0, 0, 1, 1, 1, 1]
_d = pd.DataFrame({"age": [50, 55, 60, 52, 61, 66, 58, 70], "months": [601, 659, 722, 625, 731, 790, 697, 842], "bed": [4, 9, 2, 7, 3, 8, 6, 5],
                   "hospital": [1] * 8, "fax": [None] * 5 + [1, 2, 3], "call": [0.0, 0.1, 0.0, 0.1, 5.0, 5.1, 5.0, 5.1], "half": [None, None, None, None, 1, 2, 3, 4]})
_copy = _d.copy()
assert useless(_d) == ["fax", "hospital"], "useless: constant, or MORE than half missing (exactly half may stay)"
assert useless(pd.DataFrame({"a": [None, 3, 3], "b": [1, 2, 3]})) == ["a"], "useless: ignore missing values when you look for a constant"
_s = strength(_d[["age", "months", "bed", "call"]], _y)
assert _s == {"age": 1.956, "months": 1.932, "bed": 0.0, "call": 86.603}, "strength: absolute difference of means over the root of the average variance"
assert strength(pd.DataFrame({"x": [5, 6, 7, 1, 2, 3]}), [0, 0, 0, 1, 1, 1]) == {"x": 4.0}, "strength: use the absolute value"
assert suspicious({"b": 3.0, "a": 3.1, "c": 9}) == ["a", "c"], "suspicious: strictly above the limit, sorted"
assert suspicious({"b": 3.0, "a": 3.1}, limit=2) == ["a", "b"], "suspicious: the limit can change"
assert drop_twins(_d[["months", "age", "bed"]], {"months": 1.9, "age": 1.96, "bed": 0}) == ["age", "bed"], "drop_twins: keep the stronger twin"
assert drop_twins(pd.DataFrame({"b": [1, 2, 3, 4], "a": [4, 3, 2, 1], "c": [1, 3, 2, 1]}), {"a": 1.0, "b": 1.0, "c": 0.5}) == ["a", "c"], "drop_twins: ties by name; a strong negative correlation counts"
assert drop_twins(_d[["age", "months"]], {"age": 1, "months": 2}, limit=1.0) == ["months", "age"], "drop_twins: the limit can change"
assert report(_d.drop(columns="half"), _y) == {"useless": ["fax", "hospital"], "suspicious": ["call"], "keep": ["age", "bed"]}, "report: all steps in order"
assert _d.equals(_copy), "do not change the input table"
'''
STARTER = r'''import pandas as pd

def useless(df):
    pass

def strength(df, y):
    pass

def suspicious(scores, limit=3.0):
    pass

def drop_twins(df, scores, limit=0.9):
    pass

def report(df, y):
    pass
'''
