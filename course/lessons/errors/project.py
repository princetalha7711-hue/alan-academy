PROJECT_TESTS = r'''
def raises(f, *a):
    try:
        f(*a)
    except ValueError:
        return True
    return False
assert to_age(" 34 ") == 34, "to_age should allow spaces at the ends"
assert raises(to_age, "34.5") and raises(to_age, "abc") and raises(to_age, ""), "to_age: not a whole number raises ValueError"
assert raises(to_age, "-1") and raises(to_age, "121") and to_age("0") == 0 and to_age("120") == 120, "to_age: 0 to 120 only"
assert to_temp("37.24") == 37.2 and to_temp("45") == 45.0, "to_temp gives a float rounded to 1 decimal"
assert raises(to_temp, "98.6") and raises(to_temp, "hot"), "to_temp: outside 30 to 45, or not a number, raises ValueError"
assert safe(to_age, "50") == 50 and safe(to_age, "fifty") is None, "safe returns None when fn raises ValueError"
forms = [{"name": "Ayesha", "age": "34", "temp": "37.2"}, {"name": "Bilal", "age": "", "temp": "38"}, {"name": "Chen", "age": "71", "temp": "36.8"},
         {"name": "Dana", "age": "29"}, {"name": "Emeka", "age": "40", "temp": "102"}]
assert clean_forms(forms) == ([("Ayesha", 34, 37.2), ("Chen", 71, 36.8)], 3), "clean_forms keeps valid forms and counts the 3 bad ones"
'''
STARTER = r'''def to_age(text):
    pass

def to_temp(text):
    pass

def safe(fn, text):
    pass

def clean_forms(forms):
    pass
'''
if __name__ == '__main__':
    from answers import REFERENCE
    ns = {}; exec(REFERENCE, ns); exec(PROJECT_TESTS, ns); print('project reference passes')
    ns = {}
    try: exec(STARTER, ns); exec(PROJECT_TESTS, ns); print('BAD: starter passes')
    except Exception as e: print('starter fails:', type(e).__name__)
