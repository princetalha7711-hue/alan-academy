PROJECT_TESTS = r'''
R = [{"patient": " p1", "site": "north", "age": 52, "hba1c": 7.1},
     {"patient": "P2", "site": "north", "age": 0, "hba1c": 0},
     {"patient": "p1 ", "site": "north", "age": 52, "hba1c": 7.3},
     {"patient": "P3", "site": "south", "age": 130, "hba1c": 45},
     {"patient": "P4", "site": "south", "age": 67, "hba1c": -1},
     {"patient": "p4", "site": "south", "age": 67, "hba1c": 9.2}]
assert clean_key(" p1") == "P1" and clean_key("p4 ") == "P4", "strip and upper case"
R2 = to_missing(R, "hba1c", [0, -1])
assert [r["hba1c"] for r in R2] == [7.1, None, 7.3, 45, None, 9.2], "0 and -1 become None"
assert R[1]["hba1c"] == 0, "the original rows must not change"
assert R2[0] is not R[0], "return new dictionaries"
assert missing_share(R2, "hba1c") == 0.333, "2 of 6 missing"
assert missing_share(R, "hba1c") == 0.0, "no None in the raw data"
R3 = to_missing(R2, "age", [0])
assert rule_failures(R3) == {"age": 1, "hba1c": 1}, "age 130 and HbA1c 45; None is not a failure"
assert rule_failures(R) == {"age": 2, "hba1c": 3}, "0 age, 130 age; 0, 45 and -1 HbA1c"
assert duplicates(R) == 2, "p1 and p4 appear twice after cleaning"
assert duplicates(R[:2]) == 0, "no repeats"
'''
STARTER = r'''def clean_key(s):
    pass

def to_missing(rows, col, codes):
    pass

def missing_share(rows, col):
    pass

def rule_failures(rows):
    pass

def duplicates(rows):
    pass
'''
