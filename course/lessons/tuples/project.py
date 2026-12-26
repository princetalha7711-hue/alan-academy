PROJECT_TESTS = r'''
v = [("Ayesha", "flu", 1), ("Bilal", "covid", 1), ("Ayesha", "covid", 2), ("Chen", "flu", 2), ("Bilal", "flu", 2), ("Dana", "flu", 3)]
orig = list(v)
assert patients(v) == {"Ayesha", "Bilal", "Chen", "Dana"}, "patients should be the set of everyone who visited"
assert first_visits(v) == ["Ayesha", "Bilal", "Chen", "Dana"], "first_visits keeps the order of first arrival, no repeats"
assert got_both(v, "flu", "covid") == {"Ayesha", "Bilal"}, "got_both should be the people with both vaccines"
assert missing(v, ["Emeka", "Ayesha", "Chen", "Alan"]) == ["Alan", "Emeka"], "missing should be booked but never came, A to Z"
assert by_day(v) == {(1, "flu"): 1, (1, "covid"): 1, (2, "covid"): 1, (2, "flu"): 2, (3, "flu"): 1}, "by_day counts doses per (day, vaccine)"
assert busiest(v) == (2, 3), "day 2 had 3 doses"
assert busiest([("a", "flu", 4), ("b", "flu", 3)]) == (3, 1), "a tie goes to the earlier day"
assert v == orig, "your functions changed the visits they were given"
'''
STARTER = r'''def patients(visits):
    pass

def first_visits(visits):
    pass

def got_both(visits, a, b):
    pass

def missing(visits, register):
    pass

def by_day(visits):
    pass

def busiest(visits):
    pass
'''
if __name__ == '__main__':
    from answers import REFERENCE
    ns = {}; exec(REFERENCE, ns); exec(PROJECT_TESTS, ns); print('project reference passes')
    ns = {}
    try: exec(STARTER, ns); exec(PROJECT_TESTS, ns); print('BAD: starter passes')
    except Exception as e: print('starter fails:', type(e).__name__)
