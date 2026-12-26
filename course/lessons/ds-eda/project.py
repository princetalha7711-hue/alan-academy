PROJECT_TESTS = r'''
B = [{"order": 1, "region": "city", "days": 2}, {"order": 2, "region": "city", "days": 5}, {"order": 3, "region": "north", "days": 4},
     {"order": 4, "region": "north", "days": 6}, {"order": 5, "region": "city", "days": 1}]
A = [{"order": 6, "region": "city", "days": 6}, {"order": 7, "region": "mountain", "days": 12}, {"order": 8, "region": "mountain", "days": 9},
     {"order": 9, "region": "north", "days": 3}, {"order": 10, "region": "city", "days": 2}, {"order": 11, "region": "mountain", "days": 14}]
assert quartiles([1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 12, 14]) == (2.0, 3.0, 4.25), "quartiles with the inclusive method"
assert quartiles([10, 20, 30, 40, 50]) == (20.0, 30.0, 40.0), "five values"
assert outliers([1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 12, 14]) == [12, 14], "fences are -1.375 and 7.625"
assert outliers([10, 20, 30, 40, 50]) == [], "no outliers"
assert median_by(A, "region") == {"city": 4.0, "mountain": 12, "north": 3}, "medians per region"
assert late_counts(A, 4) == {"city": 1, "mountain": 3, "north": 0}, "late means more than the limit"
assert late_counts(B, 4) == {"city": 1, "north": 1}, "4 days is not late"
assert contributions(B, A, 4) == {"city": 0.0, "north": -0.5, "mountain": 1.5}, "change: city 0, north -1, mountain +3, total +2"
'''
STARTER = r'''import statistics

def quartiles(xs):
    pass

def outliers(xs):
    pass

def median_by(rows, key):
    pass

def late_counts(rows, limit):
    pass

def contributions(before, after, limit):
    pass
'''
