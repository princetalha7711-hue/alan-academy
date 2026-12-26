PROJECT_TESTS = r'''
assert boxes(50, 12) == 4 and boxes(48, 12) == 4 and boxes(5, 12) == 0, "boxes counts full boxes only"
assert left_over(50, 12) == 2 and left_over(48, 12) == 0, "left_over is the remainder"
assert hours_minutes(135) == "2 h 15 min" and hours_minutes(45) == "0 h 45 min" and hours_minutes(120) == "2 h 0 min", "hours_minutes formats like '2 h 15 min'"
assert average3(72, 95, 64) == 77.0 and average3(1, 2, 2) == 1.7, "average3 is the rounded average"
assert bmi(70, 1.75) == 22.9, "bmi(70, 1.75) is 22.9"
assert is_even(4) is True and is_even(7) is False and is_even(0) is True, "is_even uses % 2"
'''
STARTER = r'''def boxes(items, per_box):
    return 0

def left_over(items, per_box):
    return 0

def hours_minutes(minutes):
    h = 0
    m = 0
    return f"{h} h {m} min"

def average3(a, b, c):
    return 0

def bmi(weight, height):
    return 0

def is_even(n):
    return False
'''
if __name__ == '__main__':
    from answers import REFERENCE
    ns = {}; exec(REFERENCE, ns); exec(PROJECT_TESTS, ns); print('project reference passes')
    ns = {}
    try: exec(STARTER, ns); exec(PROJECT_TESTS, ns); print('BAD: starter passes')
    except Exception as e: print('starter fails:', type(e).__name__)
