PROJECT_TESTS = r'''
import pandas as pd
text = """patient;ward;age;admitted
P1;A1;34;01/03/2026
P2;B2;n/a;02/03/2026
P3;A1;81;13/03/2026
P4;C3;29;04/03/2026
"""
df = load(text)
assert df.index.tolist() == ["P1", "P2", "P3", "P4"], "load: patient should be the index"
assert df["age"].isna().sum() == 1, "load: n/a should be read as missing"
assert str(df["admitted"].dtype).startswith("datetime64") and df["admitted"].iloc[0].month == 3 and df["admitted"].iloc[2].day == 13, "load: admitted as dates, day first"
o = overview(df)
assert o["rows"] == 4 and o["columns"] == ["ward", "age", "admitted"], "overview: rows and column names (the index is not a column)"
assert o["missing"] == {"ward": 0, "age": 1, "admitted": 0} and all(type(v) is int for v in o["missing"].values()), "overview: missing values per column, as ints"
assert ward_counts(df) == {"A1": 2, "B2": 1, "C3": 1}, "ward_counts"
assert oldest(df) == "P3", "oldest: the id of the oldest patient"
out = save(df)
assert out.splitlines()[0].startswith("patient,") and "P2" in out, "save: CSV text that keeps the patient ids"
'''
STARTER = r'''import pandas as pd
import io

def load(text):
    pass

def overview(df):
    pass

def ward_counts(df):
    pass

def oldest(df):
    pass

def save(df):
    pass
'''
