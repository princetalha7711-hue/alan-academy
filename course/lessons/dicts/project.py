PROJECT_TESTS = r'''
s = {"insulin": 12, "warfarin": 3, "ibuprofen": 25}
orig = dict(s)
assert receive(s, "warfarin", 10) == {"insulin": 12, "warfarin": 13, "ibuprofen": 25}, "receive should add boxes to an existing medicine"
assert receive(s, "aspirin", 5)["aspirin"] == 5, "receive should start a new medicine from 0"
ok, new = dispense(s, "insulin", 2)
assert ok is True and new["insulin"] == 10, "dispense should take the boxes away and return True"
ok, new = dispense(s, "warfarin", 3)
assert ok and new["warfarin"] == 0, "a medicine that reaches 0 stays with 0"
ok, new = dispense(s, "warfarin", 4)
assert ok is False and new == s and new is not s, "not enough boxes: return False and an unchanged copy"
ok, new = dispense(s, "aspirin", 1)
assert ok is False and new == s, "a medicine we do not have cannot be dispensed"
assert low(s, 13) == ["insulin", "warfarin"], "low should list names under the limit, A to Z"
assert total(s) == 40, "total should add every box"
assert combine({"insulin": 2, "a": 1}, {"insulin": 3, "b": 4}) == {"insulin": 5, "a": 1, "b": 4}, "combine should add boxes of the same medicine"
assert top_sellers(["b", "a", "b", "c", "a", "b", "c"], 2) == ["b", "a"], "b sold 3; a and c tie on 2, so a comes first"
assert s == orig, "your functions changed the stock they were given"
'''
STARTER = r'''def receive(stock, med, boxes):
    pass

def dispense(stock, med, boxes):
    pass

def low(stock, limit):
    pass

def total(stock):
    pass

def combine(a, b):
    pass

def top_sellers(sales, n):
    pass
'''

if __name__ == '__main__':
    from answers import REFERENCE
    ns = {}; exec(REFERENCE, ns); exec(PROJECT_TESTS, ns); print('project reference passes')
    ns = {}
    try: exec(STARTER, ns); exec(PROJECT_TESTS, ns); print('BAD: starter passes')
    except Exception as e: print('starter fails:', type(e).__name__)
