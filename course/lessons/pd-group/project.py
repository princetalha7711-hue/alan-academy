PROJECT_TESTS = r'''
import pandas as pd
df = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4", "P5", "P6", "P7"],
                   "ward": ["A1", "B2", "A1", "C3", "B2", "A1", "C3"],
                   "doctor": ["Ali", "Sara", "Ali", "Omar", "Sara", "Hina", "Omar"],
                   "month": ["Jan", "Jan", "Feb", "Feb", "Feb", "Mar", "Mar"],
                   "days": [3, 9, 12, 2, 5, 4, 7],
                   "cost": [45000, 120000, 98000, 18000, 60000, 52000, 30000],
                   "readmitted": [False, True, False, True, False, True, True]})
orig = df.copy()
r = ward_report(df)
assert r.index.tolist() == ["A1", "B2", "C3"] and r.columns.tolist() == ["patients", "avg_days", "total_cost"], "ward_report: wards by total cost, three columns"
assert r.loc["A1", "patients"] == 3 and r.loc["A1", "avg_days"] == 6.3 and r.loc["B2", "total_cost"] == 180000, "ward_report values"
d = doctor_rates(df, 2)
assert d.index.tolist() == ["Omar", "Sara", "Ali"] and d.tolist() == [1.0, 0.5, 0.0], "doctor_rates: doctors with at least 2 patients, highest rate first"
assert len(doctor_rates(df, 1)) == 4 and doctor_rates(df, 1).iloc[0] == 1.0, "doctor_rates: every doctor with min_patients=1"
w = with_ward_avg(df)
assert w["vs_ward"].tolist() == [-20000.0, 30000.0, 33000.0, -6000.0, -30000.0, -13000.0, 6000.0], "with_ward_avg: cost minus the ward average"
g = monthly_grid(df)
assert g.loc["C3", "Jan"] == 0 and g.loc["A1", "Feb"] == 98000 and g.shape == (3, 3), "monthly_grid: wards by months, 0 for missing"
assert top_per_ward(df) == {"A1": "P3", "B2": "P2", "C3": "P7"}, "top_per_ward: longest stay in each ward"
assert df.equals(orig), "none of the functions may change df"
'''
STARTER = r'''import pandas as pd

def ward_report(df):
    pass

def doctor_rates(df, min_patients):
    pass

def with_ward_avg(df):
    pass

def monthly_grid(df):
    pass

def top_per_ward(df):
    pass
'''
