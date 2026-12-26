PROJECT_TESTS = r'''
import pandas as pd
text = """clinic,hour,wait_min,visit_id
North,9,12,1
north ,10,35,2
 South,9,,3
South,11,95,4
East,14,48,5
East,14,48,5
South,15,70,6
East,16,-5,7
North,15,64,8
"""
df = load(text)
assert len(df) == 9 and list(df.columns) == ["clinic", "hour", "wait_min", "visit_id"], "load reads every row and column"
c = clean(df)
assert len(df) == 9, "clean should not change the table it is given"
assert len(c) == 7 and sorted(c["clinic"].unique().tolist()) == ["East", "North", "South"], "clean: 3 clinic names, duplicate visit 5 and the negative wait removed, the missing wait kept"
assert int(left_unseen(c)) == 1, "left_unseen counts missing waits"
s = summary(c)
assert list(s.index) == ["South", "East", "North"] and list(s.columns) == ["visits", "avg_wait", "over_60"], "summary columns and order"
assert s.loc["South", "visits"] == 3 and s.loc["South", "avg_wait"] == 82.5 and s.loc["South", "over_60"] == 1.0, "South: 3 visits, average 82.5, all known waits over 60"
assert s.loc["North", "over_60"] == 0.33 and s.loc["North", "avg_wait"] == 37.0, "North: average 37.0, one of three over 60"
assert int(worst_hour(c)) == 11, "hour 11 has the highest average wait (95)"
assert headline(c) == "South has the longest average wait: 82.5 minutes.", "headline sentence"
'''
STARTER = r'''import pandas as pd
import io

def load(text):
    pass

def clean(df):
    pass

def left_unseen(df):
    pass

def summary(df):
    pass

def worst_hour(df):
    pass

def headline(df):
    pass
'''
if __name__ == '__main__':
    from answers import REFERENCE
    ns = {}; exec(REFERENCE, ns); exec(PROJECT_TESTS, ns); print('project reference passes')
    ns = {}
    try: exec(STARTER, ns); exec(PROJECT_TESTS, ns); print('BAD: starter passes')
    except Exception as e: print('starter fails:', type(e).__name__)
