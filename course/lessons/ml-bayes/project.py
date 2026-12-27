PROJECT_TESTS = r'''
_T = ["No power, no lights!", "Power cut in our street", "My bill is wrong, wrong", "Please send the bill again", "A refund on my bill", "We move in June: new address"]
_L = ["outage", "outage", "billing", "billing", "billing", "moving"]
def _d(x): return {k: float(v) for k, v in x.items()}
def _near(a, b): return set(a) == set(b) and all(abs(float(a[k]) - b[k]) < 0.0011 for k in b)
assert words("Don't pay 2 bills!") == ["don", "pay", "bills"], "lower case, letters only, at least two letters"
assert words("NO power, no x-ray 4U") == ["no", "power", "no", "ray"], "keep the order and the repeats"
assert words("123 ?!") == [], "a text without words gives an empty list"
_m = train(_T, _L)
assert {k: int(v) for k, v in _m["n"].items()} == {"outage": 2, "billing": 3, "moving": 1}, "messages per label"
assert {k: int(v) for k, v in _m["counts"]["billing"].items()} == {"my": 2, "bill": 3, "is": 1, "wrong": 2, "please": 1, "send": 1, "the": 1, "again": 1, "refund": 1, "on": 1}, "word counts of a label, repeats included, no zeros"
assert list(_m["vocab"]) == sorted(_m["vocab"]) and len(_m["vocab"]) == 22, "the vocabulary: sorted, each word once"
assert float(share(_m, "power", "outage")) == 0.0968, "smoothed share of a word that the label used"
assert float(share(_m, "refund", "outage")) == 0.0323, "a word that this label never used"
assert float(share(_m, "bill", "billing", 0.5)) == 0.14, "alpha is also in the total"
assert _near(_d(scores(_m, "Power cut again, power!")), {"outage": -11.944, "billing": -14.334, "moving": -15.121}), "log prior plus log shares, a repeated word counts twice"
assert _near(_d(scores(_m, "zzz 123")), {"outage": -1.099, "billing": -0.693, "moving": -1.792}), "without known words only the prior is left"
assert _near(_d(scores(_m, "my heating bill", 0.1)), _d(scores(_m, "my bill", 0.1))), "skip unknown words"
assert _near(_d(probabilities(_m, "my heating bill")), {"outage": 0.067, "billing": 0.892, "moving": 0.041}), "posteriors that add up to 1"
assert _near(_d(probabilities(_m, "send " * 2000 + "june " * 2000)), {"outage": 0.0, "billing": 0.0, "moving": 1.0}), "a very long text must not break the calculation"
assert sort_message(_m, "my heating bill") == "billing" and sort_message(_m, "Power cut again, power!") == "outage", "clear messages go to a team"
assert sort_message(_m, "power bill", 0.1) == "person", "an unclear message goes to a person"
assert sort_message(_m, "power bill", 0.1, 0.4) == "billing", "a lower minimum lets it through"
assert sort_message(_m, "zzz 123", minimum=0.1) == "person", "no known word: a person"
_e = train(["red cat", "red dog"], ["west", "east"])
assert sort_message(_e, "red", minimum=0.4) == "east", "ties: first label in alphabetical order"
'''
STARTER = r'''import math
import re

def words(text):
    pass

def train(messages, labels):
    pass

def share(model, word, label, alpha=1):
    pass

def scores(model, text, alpha=1):
    pass

def probabilities(model, text, alpha=1):
    pass

def sort_message(model, text, alpha=1, minimum=0.8):
    pass
'''
