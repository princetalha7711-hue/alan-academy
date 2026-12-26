PROJECT_TESTS = r'''
R = [{"dept": "ortho", "readmitted": 6, "patients": 120}, {"dept": "cardio", "readmitted": 12, "patients": 150},
     {"dept": "neuro", "readmitted": 3, "patients": 100}, {"dept": "renal", "readmitted": 7, "patients": 140}]
assert rates(R) == [("cardio", 0.08), ("ortho", 0.05), ("renal", 0.05), ("neuro", 0.03)], "sorted highest first; ties keep their order"
P = [("a", 0.5), ("b", 0.2), ("c", 0.15), ("d", 0.1), ("e", 0.05)]
assert top_with_other(P, 2) == [("a", 0.5), ("b", 0.2), ("other", 0.3)], "keep 2, group the rest"
assert top_with_other([("x", 1), ("y", 3)], 3) == [("y", 3), ("x", 1)], "no 'other' when there are k or fewer"
assert index_100([20000, 24000, 38000]) == [100.0, 120.0, 190.0], "index to the first value"
assert ci_half_width(2, 10) == 0.248, "p = 0.2, n = 10"
assert ci_half_width(40, 500) == 0.024, "p = 0.08, n = 500"
assert action_title(rates(R)) == "Cardio has the highest readmission rate: 8%", "the title states the finding"
assert action_title([("neuro", 0.031), ("ortho", 0.125)]) == "Ortho has the highest readmission rate: 12%", "use the highest, whatever the order"
'''
STARTER = r'''import math

def rates(rows):
    pass

def top_with_other(pairs, k):
    pass

def index_100(xs):
    pass

def ci_half_width(k, n):
    pass

def action_title(pairs):
    pass
'''
