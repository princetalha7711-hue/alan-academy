PROJECT_TESTS = r'''
import io, contextlib
prices = {"consult": 2000, "xray": 1800, "blood test": 950, "ECG": 1100}
items = [("consult", 1), ("blood test", 2), ("xray", 1)]
orig_p, orig_i = dict(prices), list(items)
out = io.StringIO()
with contextlib.redirect_stdout(out):
    assert clean_name("  ayesha khan ") == "Ayesha Khan", "clean_name should strip spaces and capitalise each word"
    assert line_total(950) == 950 and line_total(950, 3) == 2850, "line_total: price times qty, qty defaults to 1"
    assert bill(items, prices) == 5700, "bill: 2000 + 2 x 950 + 1800 = 5700"
    assert bill(items, prices, discount=0.1) == 5130.0, "bill with a 10% discount is 5130.0"
    assert receipt(" bilal  ahmed", items, prices) == ("Bilal Ahmed", 3, 5700), "receipt gives (name, lines, total)"
    assert apply_all([100, 250], lambda a: a * 2) == [200, 500], "apply_all applies the rule to each amount"
    assert most_expensive(prices) == ["consult"] and most_expensive(prices, 2) == ["consult", "xray"], "most_expensive gives names, dearest first"
assert out.getvalue() == "", "your functions should return values, not print"
assert prices == orig_p and items == orig_i, "your functions changed what they were given"
'''
STARTER = r'''def clean_name(name):
    pass

def line_total(price, qty=1):
    pass

def bill(items, prices, discount=0):
    pass

def receipt(name, items, prices):
    pass

def apply_all(amounts, rule):
    pass

def most_expensive(prices, n=1):
    pass
'''
if __name__ == '__main__':
    from answers import REFERENCE
    ns = {}; exec(REFERENCE, ns); exec(PROJECT_TESTS, ns); print('project reference passes')
    ns = {}
    try: exec(STARTER, ns); exec(PROJECT_TESTS, ns); print('BAD: starter passes')
    except Exception as e: print('starter fails:', type(e).__name__)
