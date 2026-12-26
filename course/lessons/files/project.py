PROJECT_TESTS = r'''
import json, os
with open("lab.csv", "w") as f:
    f.write("patient,test,value\nAyesha,glucose,110\nBilal,glucose,182.5\nAyesha,ldl,95\nChen,glucose,99\nChen,ldl,171\nDana,hba1c,6.1\n")
r = load_results("lab.csv")
assert r[0] == ("Ayesha", "glucose", 110.0) and len(r) == 6 and isinstance(r[1][2], float), "load_results gives (patient, test, value) with value as a float"
assert average_by_test(r) == {"glucose": 130.5, "ldl": 133.0, "hba1c": 6.1}, "average_by_test: glucose (110 + 182.5 + 99) / 3 = 130.5"
limits = {"glucose": 140, "ldl": 160}
assert flag_high(r, limits) == ["Bilal", "Chen"], "flag_high: Bilal's glucose and Chen's ldl are high; hba1c has no limit"
save_report(r, limits, "report.json")
assert json.load(open("report.json")) == {"averages": {"glucose": 130.5, "ldl": 133.0, "hba1c": 6.1}, "flagged": ["Bilal", "Chen"]}, "report.json should hold averages and flagged"
if os.path.exists("log.txt"): os.remove("log.txt")
log_line("log.txt", "run 1"); log_line("log.txt", "run 2")
assert open("log.txt").read().splitlines() == ["run 1", "run 2"], "log_line adds a line and keeps the old ones"
'''
STARTER = r'''import csv, json

def load_results(path):
    pass

def average_by_test(results):
    pass

def flag_high(results, limits):
    pass

def save_report(results, limits, path):
    pass

def log_line(path, text):
    pass
'''
if __name__ == '__main__':
    import os, tempfile; os.chdir(tempfile.mkdtemp())
    from answers import REFERENCE
    ns = {}; exec(REFERENCE, ns); exec(PROJECT_TESTS, ns); print('project reference passes')
    ns = {}
    try: exec(STARTER, ns); exec(PROJECT_TESTS, ns); print('BAD: starter passes')
    except Exception as e: print('starter fails:', type(e).__name__)
