PROJECT_TESTS = r'''
import pandas as pd
df = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4"], "name": ["Asha Khan", "Bilal Ahmed", "Chen Li", "Dana Obi"],
                   "age": [34, 71, 58, 40], "ward": ["A1", "B2", "A1", "C3"],
                   "notes": ["Diabetic", "post-op", "type 2 DIABETES", "asthma"],
                   "admitted": ["2026-03-07", "2026-03-02", "2026-03-04", "2026-03-08"],
                   "discharged": ["2026-03-10", "2026-03-11", None, "2026-03-09"]})
orig = df.copy()
f = features(df)
assert df.equals(orig), "features must not change df"
assert f["days"].iloc[[0, 1, 3]].tolist() == [3, 9, 1] and pd.isna(f["days"].iloc[2]), "days: length of stay, NaN if not discharged"
assert f["age_group"].tolist() == ["under 40", "65+", "40-64", "40-64"], "age_group: bins [0, 39, 64, 120]"
assert f["diabetic"].tolist() == [True, False, True, False], "diabetic: notes contain 'diabet' in any capitals"
assert f["weekend"].tolist() == [True, False, False, True], "weekend: admitted on a Saturday or Sunday"
assert f["surname"].tolist() == ["KHAN", "AHMED", "LI", "OBI"], "surname: last word, upper case"
assert "ward" not in f.columns and f[["ward_A1", "ward_B2", "ward_C3"]].sum().tolist() == [2, 1, 1], "one 0/1 column per ward, replacing ward"
'''
STARTER = r'''import pandas as pd
import numpy as np

def features(df):
    pass
'''
