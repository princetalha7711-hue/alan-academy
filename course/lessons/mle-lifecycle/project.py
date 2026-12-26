PROJECT_TESTS = r'''
L = [{"id": "a", "ms": 40, "ok": True, "age": 70, "score": .9}, {"id": "b", "ms": 55, "ok": True, "age": 60, "score": .2},
     {"id": "c", "ms": 900, "ok": False, "age": 99, "score": .99}, {"id": "d", "ms": 48, "ok": True, "age": 80, "score": .7},
     {"id": "e", "ms": 52, "ok": True, "age": 50, "score": .6}]
assert p95([{"ms": m} for m in range(1, 21)]) == 19, "p95 of 1..20 by nearest rank is 19"
assert p95(L) == 900, "p95 of five requests is the largest"
assert success_rate(L) == 0.8, "4 of 5 requests succeeded"
assert meets_slo(L, 1000, 0.8) is True, "p95 900 <= 1000 and success 0.8 >= 0.8"
assert meets_slo(L, 500, 0.8) is False, "p95 900 is over 500"
assert meets_slo(L, 1000, 0.9) is False, "success 0.8 is under 0.9"
assert skew_alert(L, 65) is False, "mean age of successful requests is 65: no alert"
assert skew_alert(L, 40) is True, "65 is more than 20% above 40"
assert skew_alert(L, 65, tolerance=0) is False, "exactly equal is not an alert"
assert top_k_precision(L, {"a", "e"}, 2) == 0.5, "top 2 successful are a and d; only a was readmitted"
assert top_k_precision(L, {"c"}, 1) == 0.0, "failed requests are ignored"
'''
STARTER = r'''import math

def p95(logs):
    pass

def success_rate(logs):
    pass

def meets_slo(logs, p95_ms, success):
    pass

def skew_alert(logs, train_mean_age, tolerance=0.2):
    pass

def top_k_precision(logs, readmitted, k):
    pass
'''
