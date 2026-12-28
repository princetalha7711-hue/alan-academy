# Shared question tools for every lesson; lesson files add templates with @mcq_t / @code_t.
# Every call builds a new question from random real-world data, so tests never repeat.
#   mcq(sub, rng)  -> {"key","q","code","o":[4 options],"a":index,"why"}
#   code(sub, rng) -> {"key","title","prompt","setup","starter","checks","hint","solution"}
# Answers are computed by running Python, never typed by hand.
import random

# ---------- real-world scenes ----------
SCENES = [
    dict(name="clinic", var="patients", thing="patient", things="patients", where="the clinic's waiting list",
         items=["Ayesha", "Bilal", "Chen", "Dana", "Emeka", "Farah", "Gita", "Hamza", "Ines", "Jamal", "Kiran", "Lena"]),
    dict(name="pharmacy", var="meds", thing="medicine", things="medicines", where="today's prescription list",
         items=["metformin", "amoxicillin", "insulin", "atorvastatin", "omeprazole", "amlodipine", "salbutamol", "paracetamol", "ibuprofen", "warfarin"]),
    dict(name="delivery", var="stops", thing="stop", things="stops", where="a courier's route for the day",
         items=["Lahore", "Karachi", "Islamabad", "Multan", "Peshawar", "Quetta", "Faisalabad", "Sialkot", "Hyderabad", "Gujranwala"]),
    dict(name="shop", var="orders", thing="order", things="orders", where="an online shop's order queue",
         items=["ORD-101", "ORD-102", "ORD-103", "ORD-104", "ORD-105", "ORD-106", "ORD-107", "ORD-108", "ORD-109", "ORD-110"]),
    dict(name="airport", var="flights", thing="flight", things="flights", where="the departures board",
         items=["PK301", "EK623", "QR611", "TK715", "PK785", "EY232", "SV735", "FZ338", "WY324", "GF771"]),
]
NUMS = [
    dict(var="hr", who="The ward doctor", what="heart rate", unit="bpm", lo=55, hi=150, where="a patient's heart rate, one reading per hour"),
    dict(var="sales", who="The store manager", what="daily sales", unit="units", lo=10, hi=300, where="a shop's sales for each day this week"),
    dict(var="temps", who="The triage nurse", what="temperature", unit="°C", lo=35, hi=41, where="body temperatures of patients in the emergency room", dec=True),
    dict(var="scores", who="The teacher", what="exam score", unit="marks", lo=30, hi=100, where="the scores of a class in a statistics exam"),
    dict(var="glucose", who="The diabetes specialist", what="glucose", unit="mg/dL", lo=70, hi=250, where="a diabetic patient's glucose readings this week"),
]
def scene(rng): return rng.choice(SCENES)
def nums(rng, n=None):
    s = rng.choice(NUMS); n = n or rng.randint(6, 9)
    xs = [round(rng.uniform(s["lo"], s["hi"]), 1) for _ in range(n)] if s.get("dec") else [rng.randint(s["lo"], s["hi"]) for _ in range(n)]
    return s, xs

def run(setup, expr):
    ns = {}; exec(setup, ns)
    try: return repr(eval(expr, ns))
    except Exception as e: return type(e).__name__

def finish(rng, key, q, code, right, wrongs, why):
    opts = [right]
    for w in wrongs:
        if w not in opts: opts.append(w)
    filler = ["None", "[]", "IndexError", "ValueError", "TypeError", "True", "False", "0", "1"]
    rng.shuffle(filler)
    for f in filler:
        if len(opts) >= 4: break
        if f not in opts: opts.append(f)
    opts = opts[:4]; order = list(range(4)); rng.shuffle(order)
    return dict(key=key, q=q, code=code, o=[opts[i] for i in order], a=order.index(0), why=why)

# ---------- multiple-choice templates, by subtopic ----------

MCQ = {}
def mcq_t(sub):
    def wrap(f): MCQ.setdefault(sub, []).append(f); return f
    return wrap

CODE = {}
def code_t(sub):
    def wrap(f): CODE.setdefault(sub, []).append(f); return f
    return wrap
def task(key, title, prompt, setup, starter, checks, hint, solution):
    fixed = []
    for expr, want, msg in checks:   # sets cannot travel through JSON: compare them sorted, and check the type
        if isinstance(want, (set, frozenset)): fixed += [[f"type({expr}).__name__", "set", f"`{expr}` should be a set."], [f"sorted({expr})", sorted(want), msg]]
        else: fixed.append([expr, want, msg])
    return dict(key=key, title=title, prompt=prompt, setup=setup, starter=starter, checks=fixed, hint=hint, solution=solution)

DRILL_SUB = {}
def make_test(subs, kind, n, seed, seen=()):
    """Build a fresh test: topics in turn, so none is skipped; templates used least and not seen before come first; no question twice."""
    rng = random.Random(seed); out = []; seen = set(seen); topic = {s: 0 for s in subs}; used = {}; asked = set()
    kinds = ["mcq"] * n if kind == "mcq" else ["code"] * n if kind == "code" else [("mcq" if i % 2 == 0 else "code") for i in range(n)]
    for k in kinds:
        pool = [(s, f) for s in subs for f in (MCQ if k == "mcq" else CODE).get(s, [])]
        rng.shuffle(pool); pool.sort(key=lambda p: (topic[p[0]], used.get(p[1], 0), p[1].__name__ in seen))
        for t in range(60):   # draw again while the same question is already in this test, then try the next template
            s, f = pool[t // 10 % len(pool)]; q = f(random.Random(rng.random()))
            same = (q.get("q") or q.get("prompt"), q.get("code") or q.get("setup"), tuple(sorted(map(str, q.get("o", [])))))
            if same not in asked: break
        asked.add(same); topic[s] += 1; used[f] = used.get(f, 0) + 1
        q["kind"] = k; q["sub"] = s; q["uid"] = f"{f.__name__}:{rng.random():.12f}"; out.append(q)
    return out

def make(name, seed):
    rng = random.Random(seed); sub = DRILL_SUB.get(name, name); f = rng.choice(CODE[sub]); ex = f(random.Random(rng.random())); return ex

def grade(ex, code): return grade_code(ex, code)

def _norm(v):   # answers travel through JSON, which turns tuples into lists
    if isinstance(v, (list, tuple)): return [_norm(x) for x in v]
    if isinstance(v, dict): return {str(k): _norm(x) for k, x in v.items()}   # and number keys into text
    return v

def _same(a, b):
    """Equal, or one unit apart in the last digit: 0.80225 may be rounded to 0.8022 or 0.8023, and both are right."""
    if isinstance(a, list) and isinstance(b, list): return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict): return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if a == b: return True
    if not isinstance(b, float) or not isinstance(a, float): return False
    d = max(len(repr(float(v)).partition(".")[2]) for v in (a, b)) if "e" not in repr(float(a)) + repr(float(b)) else 0
    return 3 <= d <= 8 and abs(a - b) < 1.01 * 10 ** -d

def grade_code(q, code):
    import io, contextlib
    ns = {}; out = io.StringIO()
    try:
        exec(q["setup"], ns)
        with contextlib.redirect_stdout(out): exec(code, ns)
    except Exception as e:
        return False, f"Your code stopped with an error: {type(e).__name__}: {e}", out.getvalue()
    ns["__out__"] = out.getvalue()   # lets a check look at what the code printed
    for expr, want, msg in q["checks"]:
        try: got = eval(expr, ns)
        except NameError as e: return False, f"I can't find {e.name!r}. Did you create it with that exact name?", out.getvalue()
        except Exception as e: return False, f"Checking `{expr}` stopped with {type(e).__name__}: {e}", out.getvalue()
        if not _same(_norm(got), _norm(want)): return False, msg + f" Yours is {got!r}.", out.getvalue()
    return True, "Correct!", out.getvalue()


def selfcheck(SUBS, DRILLS=(), seeds=400):
    import json; bad = 0
    for s in SUBS:
        assert s in MCQ and s in CODE, s
    for s, fs in MCQ.items():
        for f in fs:
            for seed in range(seeds):
                q = f(random.Random(seed))
                if len(set(q["o"])) != 4: bad += 1; print("DUP OPTIONS", f.__name__, seed, q["o"]); break
                if not (0 <= q["a"] < 4): bad += 1; print("BAD ANSWER", f.__name__); break
    for s, fs in CODE.items():
        for f in fs:
            for seed in range(seeds):
                q = json.loads(json.dumps(f(random.Random(seed))))   # questions reach the page as JSON
                if not grade_code(q, q["solution"])[0]: bad += 1; print("SOLUTION FAILS", f.__name__, seed, grade_code(q, q["solution"])); break
                if grade_code(q, q["starter"])[0]: bad += 1; print("STARTER PASSES", f.__name__, seed); break
    for s in SUBS:
        for f in CODE[s] + MCQ[s]: json.dumps(f(random.Random(1)))
    t = make_test(SUBS, "both", 10, 1); assert len(t) == 10 and len({q["key"] for q in t}) >= 8
    for d in DRILLS:
        for seed in range(min(seeds, 200)):
            ex = make(d, seed)
            if not grade_code(ex, ex["solution"])[0] or grade_code(ex, ex["starter"])[0]: bad += 1; print("DRILL", d, seed); break
    print(sum(len(v) for v in MCQ.values()), "MCQ templates,", sum(len(v) for v in CODE.values()), "coding templates:", "all good" if not bad else f"{bad} problems")

    return bad
