PROJECT_TESTS = r'''
assert months_to_goal(10000, 5000, 30000) == 4, "10,000 + 4 months of 5,000 reaches 30,000"
assert months_to_goal(50000, 1000, 40000) == 0, "already at the goal: 0 months"
assert months_to_goal(0, 3000, 10000) == 4, "4 months of 3,000 is 12,000, the first total at least 10,000"
assert with_interest(10000, 5, 2) == 11025.0, "10,000 growing 5% a month for 2 months is 11,025"
assert with_interest(5000, 0, 6) == 5000, "0% growth keeps the balance"
e = [("food", 1200), ("rent", 25000), ("food", 800), ("transport", 1500), ("food", 600)]
orig = list(e)
assert spending(e) == {"food": 2600, "rent": 25000, "transport": 1500}, "spending adds up each category"
assert first_overspend(e, 1000) == 1 and first_overspend(e, 2000) == 2, "first_overspend gives the position from 1"
assert first_overspend(e, 30000) is None, "no expense above the limit: None"
assert best_streak([100, 120, 130, 90, 95]) == 2, "120 and 130 each went up: a streak of 2"
assert best_streak([5, 4, 3]) == 0 and best_streak([1, 2, 3, 4]) == 3, "best_streak counts rises in a row"
assert e == orig, "your functions changed the list they were given"
'''
STARTER = r'''def months_to_goal(start, monthly, goal):
    pass

def with_interest(start, rate, months):
    pass

def spending(expenses):
    pass

def first_overspend(expenses, limit):
    pass

def best_streak(balances):
    pass
'''
if __name__ == '__main__':
    from answers import REFERENCE
    ns = {}; exec(REFERENCE, ns); exec(PROJECT_TESTS, ns); print('project reference passes')
    ns = {}
    try: exec(STARTER, ns); exec(PROJECT_TESTS, ns); print('BAD: starter passes')
    except Exception as e: print('starter fails:', type(e).__name__)
