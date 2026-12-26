PROJECT_TESTS = r'''
assert weighted_mean([(7.2, 1000), (8.6, 200), (9.4, 10)]) == 7.45, "weighted by patients"
assert weighted_mean([(5, 1), (7, 1)]) == 6.0, "equal weights give the plain mean"
assert sample_sd([25, 28, 30, 32, 35]) == 3.808, "variance 14.5, divide by n - 1"
assert sample_sd([4, 4, 4]) == 0.0, "no spread"
R = [{"phone": True, "missed": True}, {"phone": True, "missed": False}, {"phone": True, "missed": True},
     {"phone": False, "missed": False}, {"phone": False, "missed": True}, {"phone": False, "missed": False}]
assert conditional(R, "missed", "phone") == 0.667, "2 of 3 phone bookings missed"
assert conditional(R, "phone", "missed") == 0.667, "2 of 3 misses were phone bookings"
assert conditional(R[3:], "phone", "missed") == 0.0, "no phone bookings among these"
assert ppv(0.99, 0.99, 0.001) == 0.09, "the screening surprise"
assert ppv(0.99, 0.99, 0.1) == 0.917, "higher base rate"
assert expected_value([(-80, 0.12), (120, 0.88)]) == 96.0, "weighted sum"
try:
    expected_value([(1, 0.5), (2, 0.4)]); raise AssertionError("probabilities that do not add to 1 must raise ValueError")
except ValueError:
    pass
'''
STARTER = r'''import math

def weighted_mean(pairs):
    pass

def sample_sd(xs):
    pass

def conditional(rows, a, b):
    pass

def ppv(sens, spec, prev):
    pass

def expected_value(outcomes):
    pass
'''
