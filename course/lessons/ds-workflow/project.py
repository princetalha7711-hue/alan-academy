PROJECT_TESTS = r'''
R = [{"user": "u1", "channel": "ads", "did_welcome": False, "cancelled_30d": True},
     {"user": "u2", "channel": "ads", "did_welcome": True, "cancelled_30d": False},
     {"user": "u3", "channel": "ads", "did_welcome": False, "cancelled_30d": False},
     {"user": "u4", "channel": "friend", "did_welcome": False, "cancelled_30d": True},
     {"user": "u5", "channel": "friend", "did_welcome": True, "cancelled_30d": False},
     {"user": "u6", "channel": "friend", "did_welcome": True, "cancelled_30d": True},
     {"user": "u7", "channel": "search", "did_welcome": True, "cancelled_30d": False},
     {"user": "u8", "channel": "search", "did_welcome": False, "cancelled_30d": True}]
assert cancel_rate(R) == 0.5, "4 of 8 cancelled"
assert cancel_rate(R[:3]) == 0.333, "1 of 3, rounded to 3 decimals"
assert rate_by(R, "channel") == {"ads": 0.333, "friend": 0.667, "search": 0.5}, "rates per channel"
assert rate_by(R, "did_welcome") == {False: 0.75, True: 0.25}, "rates by did_welcome"
assert change(0.12, 0.09) == (-3.0, -0.25), "0.12 to 0.09 is -3 points and -25%"
assert change(0.04, 0.05) == (1.0, 0.25), "0.04 to 0.05 is +1 point and +25%"
assert consistent(R, "channel") is True, "skippers cancel more in every channel"
R2 = R + [{"user": "u9", "channel": "store", "did_welcome": True, "cancelled_30d": False}]
assert consistent(R2, "channel") is False, "store has no skippers, so it is not consistent"
R3 = R[:6] + [{"user": "u7", "channel": "search", "did_welcome": True, "cancelled_30d": True}, {"user": "u8", "channel": "search", "did_welcome": False, "cancelled_30d": False}]
assert consistent(R3, "channel") is False, "in search the skipper did not cancel"
assert monthly_value(50000, 0.12, 0.09, 9.99) == 14985.0, "1,500 customers x 9.99"
'''
STARTER = r'''def cancel_rate(rows):
    pass

def rate_by(rows, key):
    pass

def change(before, after):
    pass

def consistent(rows, key):
    pass

def monthly_value(n_users, rate_before, rate_after, price):
    pass
'''
