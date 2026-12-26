# Classes lesson: question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

PEOPLE = ["Ayesha", "Bilal", "Chen", "Dana", "Emeka", "Farah"]
MED = "class Medicine:\n    def __init__(self, name, boxes):\n        self.name = name\n        self.boxes = boxes\n    def sell(self, n):\n        self.boxes -= n\n    def low(self, limit=5):\n        return self.boxes < limit\n"

# ---------------- multiple choice ----------------
@mcq_t("classdef")
def m_attr(rng):
    a, b = rng.randint(1, 20), rng.randint(1, 20); setup = f"class Box:\n    def __init__(self, n):\n        self.n = n\nx = Box({a})\ny = Box({b})\nx.n += 1"
    e = rng.choice(["x.n", "y.n"])
    return finish(rng, "m_attr", f"What is `{e}`?", setup, run(setup, e), [repr(a), repr(b + 1), repr(a + b)], "Each object has its own attributes; changing x does not change y.")
@mcq_t("classdef")
def m_noparen(rng):
    return finish(rng, "m_noparen", "`class Patient:` takes a name in `__init__`. Which line makes a Patient object?", "", "p = Patient('Ayesha')", ["p = Patient", "p = new Patient('Ayesha')", "p = Patient.__init__()"], "Call the class with brackets and the arguments __init__ needs.")
@mcq_t("classdef")
def m_default(rng):
    setup = "class Bed:\n    def __init__(self, ward, free=True):\n        self.ward = ward\n        self.free = free\nb = Bed('B2')"
    e = rng.choice(["b.free", "b.ward"])
    return finish(rng, "m_default", f"What is `{e}`?", setup, run(setup, e), ["None", "'free'", "AttributeError"], "A parameter left out uses its default, and __init__ stores both on self.")
@mcq_t("methods")
def m_sell(rng):
    n, s = rng.randint(6, 20), rng.randint(1, 5); setup = MED + f"m = Medicine('insulin', {n})\nm.sell({s})"
    e = rng.choice(["m.boxes", "m.low()", "m.low(20)"])
    return finish(rng, "m_sell", f"What is `{e}`?", setup, run(setup, e), [repr(n), repr(n + s), "None"], "sell changes the object's boxes; low compares it with the limit.")
@mcq_t("methods")
def m_self(rng):
    return finish(rng, "m_self", "`m.sell(2)` calls `def sell(self, n)`. What are `self` and `n`?", "", "self is m and n is 2", ["self is 2 and n is m", "self is the class and n is 2", "self is None and n is 2"],
                  "Python passes the object as self automatically; your argument goes to n.")
@mcq_t("methods")
def m_acc(rng):
    s, d, w = rng.choice([1000, 5000]), rng.choice([500, 1500]), rng.choice([800, 7000]); setup = f"class Acc:\n    def __init__(self, b):\n        self.b = b\n    def out(self, x):\n        if x > self.b:\n            return False\n        self.b -= x\n        return True\na = Acc({s})\na.b += {d}\nok = a.out({w})"
    e = rng.choice(["ok", "a.b"])
    return finish(rng, "m_acc", f"What is `{e}`?", setup, run(setup, e), [repr(s + d), repr(s - w), "None"] if e == "a.b" else ["None", "0"], "out refuses a withdrawal larger than the balance and leaves the balance alone.")
@mcq_t("dunder")
def m_repr(rng):
    n = rng.choice(PEOPLE); setup = f"class P:\n    def __init__(self, n):\n        self.n = n\n    def __repr__(self):\n        return f'P({{self.n!r}})'\ns = repr([P({n!r})])"
    return finish(rng, "m_repr", "What is `s`?", setup, run(setup, "s"), [repr(f"[{n}]"), repr(f"['{n}']"), repr("[<P object>]")], "Lists show their items with __repr__.")
@mcq_t("dunder")
def m_eq(rng):
    has = rng.choice([True, False]); setup = "class P:\n    def __init__(self, pid):\n        self.pid = pid\n" + ("    def __eq__(self, o):\n        return self.pid == o.pid\n" if has else "") + "r = P('P01') == P('P01')"
    return finish(rng, "m_eq", f"This class {'defines' if has else 'does not define'} `__eq__`. What is `r`?", setup, run(setup, "r"), ["None", "TypeError"], "Without __eq__, == checks whether they are the same object; with it, your rule decides.")
@mcq_t("dunder")
def m_dc(rng):
    h = rng.randint(55, 140); setup = f"from dataclasses import dataclass\n@dataclass\nclass R:\n    pid: str\n    hr: int\n    temp: float = 37.0\nr = R('P01', {h})"
    e = rng.choice(["r.temp", "r == R('P01', " + str(h) + ")", "repr(r)"])
    return finish(rng, "m_dc", f"What is `{e}`?", setup, run(setup, e), ["None", "TypeError", repr(f"R('P01', {h})")], "A dataclass writes __init__, __repr__ and __eq__ from the fields; temp has a default.")
@mcq_t("inherit")
def m_over(rng):
    h, r, f = rng.randint(5, 12), rng.choice([900, 1200]), rng.choice([2000, 5000]); setup = f"class Staff:\n    def __init__(self, rate):\n        self.rate = rate\n    def pay(self, h):\n        return h * self.rate\nclass Doc(Staff):\n    def pay(self, h):\n        return super().pay(h) + {f}\nx = Doc({r}).pay({h})"
    return finish(rng, "m_over", "What is `x`?", setup, run(setup, "x"), [repr(h * r), repr(f), repr(h * r * 2)], "Doc's pay runs; it calls the parent's pay with super() and adds the fee.")
@mcq_t("inherit")
def m_isinst(rng):
    setup = "class A:\n    pass\nclass B(A):\n    pass\nb = B()"; e = rng.choice(["isinstance(b, A)", "isinstance(A(), B)", "isinstance(b, B)"])
    return finish(rng, "m_isinst", f"What is `{e}`?", setup, run(setup, e), ["None", "TypeError"], "An object of a subclass is also an instance of the parent, but not the other way round.")
@mcq_t("inherit")
def m_has(rng):
    return finish(rng, "m_has", "A ward contains beds. How should a `Ward` class relate to `Bed`?", "", "Ward keeps a list of Bed objects", ["Ward inherits from Bed", "Bed inherits from Ward", "They must be one class"],
                  "A ward has beds; it is not a kind of bed. Store them as an attribute (composition).")

# ---------------- coding tasks ----------------
@code_t("classdef")
def k_med(rng):
    n, b, p = rng.choice(["insulin", "warfarin", "aspirin"]), rng.randint(1, 40), rng.choice([450, 1200, 2450])
    return task("k_med", "A Medicine class", f"Write a class `Medicine` whose `__init__` takes `name`, `boxes` and `price` and stores them. Then make `m` with {n!r}, {b} and {p}.",
                "", "class Medicine:\n    pass\n", [["(m.name, m.boxes, m.price)", (n, b, p), "m should hold the name, boxes and price."], ["Medicine('x', 1, 2).boxes", 1, "Each object should store its own values."]],
                "self.name = name, and so on; then m = Medicine(...)", f"class Medicine:\n    def __init__(self, name, boxes, price):\n        self.name = name\n        self.boxes = boxes\n        self.price = price\nm = Medicine({n!r}, {b}, {p})")
@code_t("classdef")
def k_beds(rng):
    k = rng.randint(3, 6)
    return task("k_beds", "Many objects", f"Write a class `Bed` with `ward`, `number` and `free` (default `True`). Then set `beds` to a list of {k} beds in ward `'A1'`, numbered 1 to {k}.",
                "", "class Bed:\n    pass\n", [["[b.number for b in beds]", list(range(1, k + 1)), f"Beds should be numbered 1 to {k}."], ["all(b.free and b.ward == 'A1' for b in beds)", True, "Every bed should be free and in A1."]],
                "beds = [Bed('A1', n) for n in range(1, k + 1)]", f"class Bed:\n    def __init__(self, ward, number, free=True):\n        self.ward = ward\n        self.number = number\n        self.free = free\nbeds = [Bed('A1', n) for n in range(1, {k + 1})]")
@code_t("methods")
def k_sell(rng):
    return task("k_sell", "Protect the stock", "Add a method `sell(n)` to `Medicine` that takes `n` boxes away, and raises `ValueError` if there are not enough. Add `low(limit=5)` returning whether boxes are below the limit.",
                "def raises(f, *a):\n    try:\n        f(*a)\n    except ValueError:\n        return True\n    return False", "class Medicine:\n    def __init__(self, name, boxes):\n        self.name = name\n        self.boxes = boxes\n",
                [["(lambda m: (m.sell(2), m.boxes)[1])(Medicine('a', 6))", 4, "sell(2) on 6 boxes should leave 4."], ["raises(Medicine('a', 3).sell, 5)", True, "Selling more than there is should raise ValueError."], ["(Medicine('a', 4).low(), Medicine('a', 5).low(), Medicine('a', 9).low(10))", (True, False, True), "low(limit=5): boxes < limit."]],
                "def sell(self, n): if n > self.boxes: raise ValueError(...); self.boxes -= n",
                "class Medicine:\n    def __init__(self, name, boxes):\n        self.name = name\n        self.boxes = boxes\n    def sell(self, n):\n        if n > self.boxes:\n            raise ValueError('not enough')\n        self.boxes -= n\n    def low(self, limit=5):\n        return self.boxes < limit")
@code_t("methods")
def k_account(rng):
    return task("k_account", "A bank account", "Write `Account(owner, balance=0)` with `deposit(amount)` and `withdraw(amount)`. `withdraw` returns `False` and changes nothing if the amount is more than the balance, otherwise takes it away and returns `True`. Each account keeps its own `history` list of amounts deposited (positive) and withdrawn (negative).",
                "", "class Account:\n    pass\n",
                [["(lambda a: (a.deposit(500), a.withdraw(2000), a.withdraw(300), a.balance, a.history)[1:])(Account('A', 1000))", (False, True, 1200, [500, -300]), "Check deposit, a refused withdraw, an allowed withdraw, the balance and the history."], ["Account('B').history is not Account('C').history", True, "Each account needs its own history list."]],
                "self.history = [] inside __init__", "class Account:\n    def __init__(self, owner, balance=0):\n        self.owner = owner\n        self.balance = balance\n        self.history = []\n    def deposit(self, amount):\n        self.balance += amount\n        self.history.append(amount)\n    def withdraw(self, amount):\n        if amount > self.balance:\n            return False\n        self.balance -= amount\n        self.history.append(-amount)\n        return True")
@code_t("dunder")
def k_repr(rng):
    return task("k_repr", "Show and compare", "Give `Patient` a `__repr__` that returns text like `Patient('P01', 'Ayesha')` and an `__eq__` that makes two patients equal when their `pid` is the same.",
                "", "class Patient:\n    def __init__(self, pid, name):\n        self.pid = pid\n        self.name = name\n",
                [["repr(Patient('P01', 'Ayesha'))", "Patient('P01', 'Ayesha')", "repr should look like Patient('P01', 'Ayesha')."], ["Patient('P01', 'A') == Patient('P01', 'B')", True, "Same pid should be equal."], ["Patient('P01', 'A') == Patient('P02', 'A')", False, "Different pid should not be equal."]],
                "return f'Patient({self.pid!r}, {self.name!r})'; return self.pid == other.pid",
                "class Patient:\n    def __init__(self, pid, name):\n        self.pid = pid\n        self.name = name\n    def __repr__(self):\n        return f'Patient({self.pid!r}, {self.name!r})'\n    def __eq__(self, other):\n        return self.pid == other.pid")
@code_t("dunder")
def k_dataclass(rng):
    xs = [(f"P0{i}", rng.randint(55, 150)) for i in range(1, 5)]; top = max(xs, key=lambda x: x[1])[0]
    return task("k_dataclass", "A data class", "Make a `@dataclass` called `Reading` with fields `pid: str`, `hr: int` and `temp: float = 37.0`. Turn `raw` into a list `readings`, then set `fastest` to the pid of the reading with the highest heart rate.",
                f"raw = {xs!r}", "from dataclasses import dataclass\n", [["[r.temp for r in readings]", [37.0] * 4, "Every reading should get temp 37.0 by default."], ["fastest", top, f"`fastest` should be {top!r}."], ["readings[0] == Reading(*raw[0])", True, "Readings with the same fields should be equal."]],
                "readings = [Reading(p, h) for p, h in raw]; max(readings, key=lambda r: r.hr).pid",
                "from dataclasses import dataclass\n@dataclass\nclass Reading:\n    pid: str\n    hr: int\n    temp: float = 37.0\nreadings = [Reading(p, h) for p, h in raw]\nfastest = max(readings, key=lambda r: r.hr).pid")
@code_t("inherit")
def k_doctor(rng):
    f = rng.choice([2000, 5000])
    return task("k_doctor", "A subclass", f"Write `Doctor(Staff)` that also takes `on_call_fee` and whose `pay(hours)` is the normal pay plus the fee. Use `super()`.",
                "class Staff:\n    def __init__(self, name, rate):\n        self.name = name\n        self.rate = rate\n    def pay(self, hours):\n        return hours * self.rate", "class Doctor(Staff):\n    pass\n",
                [[f"Doctor('Chen', 2500, {f}).pay(10)", 25000 + f, f"pay(10) should be {25000 + f}."], [f"isinstance(Doctor('C', 1, {f}), Staff)", True, "Doctor should be a Staff."], [f"Doctor('C', 100, {f}).name", "C", "Use super().__init__ to set name and rate."]],
                "super().__init__(name, rate); return super().pay(hours) + self.on_call_fee",
                "class Doctor(Staff):\n    def __init__(self, name, rate, on_call_fee):\n        super().__init__(name, rate)\n        self.on_call_fee = on_call_fee\n    def pay(self, hours):\n        return super().pay(hours) + self.on_call_fee")
@code_t("inherit")
def k_payroll(rng):
    h = rng.randint(6, 12)
    return task("k_payroll", "Pay everyone", f"`team` mixes Staff and Doctor objects. Set `bill` to the total pay for {h} hours each, letting each object use its own `pay`.",
                "class Staff:\n    def __init__(self, name, rate):\n        self.name = name\n        self.rate = rate\n    def pay(self, hours):\n        return hours * self.rate\nclass Doctor(Staff):\n    def __init__(self, name, rate, fee):\n        super().__init__(name, rate)\n        self.fee = fee\n    def pay(self, hours):\n        return super().pay(hours) + self.fee\nteam = [Staff('Dana', 900), Doctor('Chen', 2500, 5000), Staff('Emeka', 1100)]",
                "bill = ", [["bill", h * 900 + h * 2500 + 5000 + h * 1100, f"`bill` should be {h * 900 + h * 2500 + 5000 + h * 1100}."]], "sum(s.pay(hours) for s in team)", f"bill = sum(s.pay({h}) for s in team)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
