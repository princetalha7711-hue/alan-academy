PROJECT_TESTS = r'''
import pandas as pd
import numpy as np
raw = pd.DataFrame({"pid": ["P1", "P2", "P2", "P3", "P4", "P5", "P6"],
                    "ward": [" b-2", "A1 ", "A1 ", "b2", "c3", "A1", "B2"],
                    "age": ["34", "71", "71", "250", "29", "n/a", "66"],
                    "days": ["3", "9", "9", "12", "2", "5", "x"],
                    "cost": [45000, 120000, 120000, np.nan, 18000, 60000, 98000]})
orig = raw.copy()
c = clean(raw)
assert raw.equals(orig), "clean must not change the table it is given"
assert c["pid"].tolist() == ["P1", "P2", "P4", "P5", "P6"], "clean: drop the duplicate row and the row with no cost, in order"
assert c.index.tolist() == [0, 1, 2, 3, 4], "clean: a fresh 0, 1, 2 index"
assert c["ward"].tolist() == ["B2", "A1", "C3", "A1", "B2"], "clean: wards stripped, upper case, no dashes"
assert c["days"].iloc[:4].tolist() == [3, 9, 2, 5] and pd.isna(c["days"].iloc[4]), "clean: days as numbers, unreadable values NaN"
assert c["age"].tolist() == [34, 71, 29, 50.0, 66], "clean: P5's missing age is the median (50) of the remaining ages"
r = report(c)
assert r == {"rows": 5, "wards": ["A1", "B2", "C3"], "median_cost": 60000.0} and type(r["rows"]) is int and type(r["median_cost"]) is float, "report: rows, sorted wards, median cost"
'''
STARTER = r'''import pandas as pd
import numpy as np

def clean(df):
    pass

def report(df):
    pass
'''
