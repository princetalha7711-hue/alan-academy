PROJECT_TESTS = r'''
import numpy as np
t = np.array([[70 + (h * 7 + p * 13) % 60 for h in range(24)] for p in range(4)])
t[1, 3] = 150; t[2, 20] = 160
ages = np.array([40, 70, 80, 30])
orig, oages = t.copy(), ages.copy()
assert night(t).shape == (4, 6) and night(t).tolist() == t[:, :6].tolist(), "night: hours 0 to 5 for every patient"
assert last_hours(t, 3).tolist() == t[:, -3:].tolist(), "last_hours: the last n columns"
a = alerts(t, 140)
assert a == [(1, 3), (2, 20)] and all(type(x) is int for p in a for x in p), "alerts: (patient, hour) pairs of Python ints, in row order"
oh = older_high(t, ages, 140)
assert oh.shape == (2, 24) and oh.tolist() == t[[1, 2]].tolist(), "older_high: patients over 65 whose maximum is above the limit"
c = capped(t, 120)
assert c.max() == 120 and c[0, 0] == t[0, 0], "capped: readings above the limit become the limit"
c[0, 0] = -5
assert np.array_equal(t, orig) and np.array_equal(ages, oages), "your functions changed the arrays they were given"
'''
STARTER = r'''import numpy as np

def night(t):
    pass

def last_hours(t, n):
    pass

def alerts(t, limit):
    pass

def older_high(t, ages, limit):
    pass

def capped(t, limit):
    pass
'''
