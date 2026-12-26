PROJECT_TESTS = r'''
assert fever(39.0) == "high" and fever(38.9) == "mild" and fever(37.5) == "mild" and fever(37.4) == "none", "fever: 39 or more high, 37.5 up to 39 mild"
assert priority(37, 80, False) == 1, "not conscious is priority 1"
assert priority(37, 131, True) == 1 and priority(37, 39, True) == 1, "heart rate above 130 or below 40 is priority 1"
assert priority(37, 130, True) == 2 and priority(37, 111, True) == 2, "heart rate above 110 is priority 2"
assert priority(39.2, 80, True) == 2, "a high fever is priority 2"
assert priority(38, 80, True) == 3 and priority(37, 40, True) == 3, "otherwise priority 3"
assert [label(p) for p in (1, 2, 3, 7)] == ["red", "yellow", "green", "unknown"], "labels: red, yellow, green, unknown"
assert fee(30, 1) == 0 and fee(5, 1) == 0, "priority 1 is free"
assert fee(11, 2) == 200 and fee(65, 3) == 200 and fee(12, 3) == 500 and fee(64, 2) == 500, "children under 12 and adults 65 or older pay 200, others 500"
assert check_in("  Ayesha ", 37.0) == "Ayesha", "check_in should remove spaces"
assert check_in("   ", 37.0) == "Unknown patient" and check_in("", 36.8) == "Unknown patient", "an empty name is Unknown patient"
assert check_in("Bilal", None) == "Bilal (no temperature)", "a missing temperature adds (no temperature)"
assert check_in("Chen", 0) == "Chen", "0 is a reading, not a missing temperature: use is None"
'''
STARTER = r'''def fever(temp):
    pass

def priority(temp, hr, conscious):
    pass

def label(p):
    pass

def fee(age, priority):
    pass

def check_in(name, temp):
    pass
'''
if __name__ == '__main__':
    from answers import REFERENCE
    ns = {}; exec(REFERENCE, ns); exec(PROJECT_TESTS, ns); print('project reference passes')
    ns = {}
    try: exec(STARTER, ns); exec(PROJECT_TESTS, ns); print('BAD: starter passes')
    except Exception as e: print('starter fails:', type(e).__name__)
