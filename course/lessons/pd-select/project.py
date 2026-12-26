PROJECT_TESTS = r'''
import pandas as pd
df = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4", "P5"], "ward": ["A1", "B2", "A1", "C3", "B2"],
                   "age": [34, 71, 58, 80, 66], "days": [3, 9, 12, 2, 9], "cost": [45000, 120000, 98000, 18000, 60000]})
orig = df.copy()
c = columns_for(df, ["days", "patient"])
assert c.columns.tolist() == ["days", "patient"] and len(c) == 5, "columns_for: those columns, in that order"
assert ward_patients(df, "B2") == ["P2", "P5"], "ward_patients: ids in that ward, as a list"
o = older_long(df, 60, 9)
assert o["patient"].tolist() == ["P2", "P5"], "older_long: age above 60 and at least 9 days"
t = top_cost(df, 2)
assert t["patient"].tolist() == ["P2", "P3"], "top_cost: most expensive first"
assert first_row_after_sort(df) == "P3", "first_row_after_sort: the longest stay"
assert df.equals(orig), "only transfer may change df"
transfer(df, "P4", "ICU")
assert df.loc[df["patient"] == "P4", "ward"].tolist() == ["ICU"] and (df["ward"] == "ICU").sum() == 1, "transfer: change that patient's ward in df"
'''
STARTER = r'''import pandas as pd

def columns_for(df, names):
    pass

def ward_patients(df, ward):
    pass

def older_long(df, age, days):
    pass

def top_cost(df, n):
    pass

def first_row_after_sort(df):
    pass

def transfer(df, patient, ward):
    pass
'''
