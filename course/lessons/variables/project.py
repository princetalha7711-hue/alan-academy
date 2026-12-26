PROJECT_TESTS = r'''
assert to_price(" 450.50 ") == 450.5 and type(to_price("12")) is float, "to_price gives a float"
assert line_cost("450.5", "2") == 901.0 and line_cost("19.99", "3") == 59.97, "line_cost: price times qty, rounded to 2 decimals"
assert change_due(1000, 901.0) == 99.0 and change_due(100, 59.97) == 40.03, "change_due is paid minus cost, rounded"
assert receipt_line("tea", 901.0) == "tea: 901.0", "receipt_line gives 'item: cost'"
assert after_day(5000, 12000, 450) == 16550, "after_day adds sales and takes away refunds"
'''
STARTER = r'''def to_price(text):
    return 0

def line_cost(price_text, qty_text):
    return 0

def change_due(paid, cost):
    return 0

def receipt_line(item, cost):
    return ""

def after_day(start, sales, refunds):
    return 0
'''
if __name__ == '__main__':
    from answers import REFERENCE
    ns = {}; exec(REFERENCE, ns); exec(PROJECT_TESTS, ns); print('project reference passes')
    ns = {}
    try: exec(STARTER, ns); exec(PROJECT_TESTS, ns); print('BAD: starter passes')
    except Exception as e: print('starter fails:', type(e).__name__)
