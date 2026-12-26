PROJECT_TESTS = r'''
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import pandas as pd
plt.close("all")
visits = pd.DataFrame({"day": [1, 1, 2, 3, 3, 3, 4, 5, 5, 6, 7, 7], "ward": ["A1", "B2", "A1", "B2", "C3", "A1", "B2", "C3", "C3", "A1", "B2", "B2"],
                       "wait": [12, 30, 18, 45, 60, 15, 25, 50, 70, 10, 35, 40]})
orig = visits.copy()
fig = dashboard(visits)
assert fig is not None and len(fig.axes) == 3, "dashboard should return a figure with three charts"
a, b, c = fig.axes
assert a.get_title() == "Visits per day" and list(a.lines[0].get_ydata()) == [2, 1, 3, 1, 2, 1, 2], "chart 1: a line of visits per day"
assert b.get_title() == "Average wait by ward" and [round(p.get_height(), 1) for p in b.patches] == [60.0, 35.0, 13.8], "chart 2: average wait per ward, longest first"
assert c.get_title() == "Waiting times" and len(c.patches) == 10, "chart 3: a histogram of waits with 10 bins"
assert all(ax.get_xlabel() and ax.get_ylabel() for ax in fig.axes), "every chart needs an x label and a y label"
assert visits.equals(orig), "do not change visits"
'''
STARTER = r'''import matplotlib.pyplot as plt
import pandas as pd

def dashboard(visits):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 3.5))
    # chart 1: visits per day
    # chart 2: average wait by ward, longest first
    # chart 3: histogram of waits, 10 bins
    return fig
'''
if __name__ == '__main__':
    from answers import REFERENCE
    ns = {}; exec(REFERENCE, ns); exec(PROJECT_TESTS, ns); print('project reference passes')
    ns = {}
    try: exec(STARTER, ns); exec(PROJECT_TESTS, ns); print('BAD: starter passes')
    except Exception as e: print('starter fails:', type(e).__name__)
