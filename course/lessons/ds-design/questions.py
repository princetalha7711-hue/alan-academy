# Data Science lesson 14 (experimental and survey design): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m

PD = "import math\nimport numpy as np\nimport pandas as pd\n"
def ev(setup, expr): return eval(run(setup, expr))
def pick(rng, right, wrongs, k=3): return rng.sample([w for w in dict.fromkeys(wrongs) if w != right], k)
SITES = ["City", "Port", "Hill", "Lake", "North", "Park", "Mill", "Vale"]
def ids(rng, n): return [f"P{v}" for v in rng.sample(range(100, 999), n)]

# ---------------- multiple choice ----------------
@mcq_t("experiment")
def m_random(rng):
    who, bad = rng.choice([("patients", ["The nurse picks the patients who seem to need it most", "Everybody who comes before noon gets it", "Patients who ask for it get it"]),
                           ("shops", ["The managers who want it get it first", "The shops in the north get it, the others do not", "The shops with the lowest sales get it"]),
                           ("pupils", ["The first pupils to arrive get it", "Pupils whose family name starts with A to K get it", "Parents decide for their own child"]),
                           ("drivers", ["Drivers who work at night get it", "Drivers with the best records get it", "Each team leader chooses two drivers"])])
    n = rng.choice([40, 60, 120, 200])
    return finish(rng, "m_random", f"You have {n} {who} and want a fair test. Which rule is a random assignment?", "", f"A computer draws {n // 2} of them by chance", bad, "Only a draw gives every unit the same chance, whatever it is like.")
@mcq_t("experiment")
def m_unit(rng):
    k, m, u, s = rng.choice([(8, 40, "schools", "pupils"), (12, 25, "wards", "patients"), (6, 90, "shops", "customers"), (10, 30, "teams", "call centre agents"), (14, 20, "villages", "families")])
    k += rng.choice([0, 2, 4]); 
    return finish(rng, "m_unit", f"{k} {u} are assigned by chance, and {m} {s} are measured in each. How many units does this experiment have?", "", f"{k}", [f"{k * m}", f"{m}", f"{k * m + k}"], f"Chance made {k} decisions, one for each of the {u}. The {s} inside share their treatment.")
@mcq_t("experiment")
def m_placebo(rng):
    a = rng.randint(5, 12); b = a + rng.randint(4, 9); c = b + rng.choice([2, 3, 10, 11]); w = rng.choice(["Pain", "Stress", "Itching"])
    return finish(rng, "m_placebo", f"{w} falls by {a} points without treatment, by {b} with a placebo and by {c} with the active medicine. How much does the **active part** add?", "", f"{c - b} points", [f"{c} points", f"{c - a} points", f"{b - a} points", f"{c + 1} points"], f"The placebo group differs only in the active part: {c} − {b} = {c - b}.")
@mcq_t("experiment")
def m_itt(rng):
    n = rng.choice([200, 400, 600, 1000]); out = rng.randrange(n // 10, n // 3, 5); w = rng.choice(["never opened the app", "stopped the exercises", "did not read the letter"])
    return finish(rng, "m_itt", f"{n} people were assigned to a programme, and {out} of them {w}. How many people are in the programme arm of an intention-to-treat analysis?", "", f"{n}", [f"{n - out}", f"{out}", f"{n + out}"], "Everybody stays in the arm where chance put them. The people who follow the plan are a special group.")
@mcq_t("blocks")
def m_blockon(rng):
    y, good, bad = rng.choice([("exam marks", "last year's marks", ["the colour of the school bag", "birth month", "the first letter of the name"]), ("weekly sales of a shop", "sales in the month before", ["the first letter of the street", "the colour of the front door", "phone number"]),
                               ("waiting time in clinics", "the usual waiting time of the clinic", ["the first letter of the clinic's name", "the colour of the waiting room chairs", "paint colour"]), ("blood pressure after 3 months", "blood pressure at the start", ["birth month", "the last digit of the patient number", "the first letter of the family name"])])
    return finish(rng, "m_blockon", f"The outcome of your trial is {y}. Which property is the best one to block on?", "", good[0].upper() + good[1:], [b[0].upper() + b[1:] for b in bad], "Block on what is strongly linked to the outcome. Other properties do not reduce the noise.")
@mcq_t("blocks")
def m_varratio(rng):
    a, b = rng.choice([(6, 2), (6, 3), (4, 2), (9, 3), (8, 2), (5, 2), (10, 4)]); r = (a / b) ** 2
    return finish(rng, "m_varratio", f"In a simulation the estimate has an SD of {a} with simple randomisation and {b} with blocks. How many times as many units would the simple design need for the same precision?", "", f"{r:g} times", [f"{a / b:g} times", f"{a - b + r:g} times", f"{round(_m.sqrt(a / b), 1):g} times", f"{r * 2:g} times"], f"The number of units goes with the variance: ({a} / {b})² = {r:g}.")
@mcq_t("blocks")
def m_strat(rng):
    n = rng.choice([(900, 100), (800, 200), (700, 300), (600, 400)]); a, b = rng.choice([(-2, -10), (-4, -12), (-1, -6), (-3, 5), (-8, 2)]); N = 1000; r = (n[0] * a + n[1] * b) / N
    return finish(rng, "m_strat", f"In clinic A ({n[0]} patients) the effect is {a} points. In clinic B ({n[1]} patients) it is {b:+d} points. What is the effect for all patients?".replace("-", "−"), "", f"{r:g} points".replace("-", "−"), [f"{v:g} points".replace("-", "−") for v in ((a + b) / 2, a + b, (n[1] * a + n[0] * b) / N, b)], f"Weight by size: {n[0] / N:g} × ({a}) + {n[1] / N:g} × ({b}) = {r:g}.".replace("-", "−"))
@mcq_t("blocks")
def m_smd(rng):
    s = rng.choice([0.02, -0.04, 0.05, 0.31, -0.45, 0.6]); v = rng.choice(["age", "number of visits", "weight", "income"]); big = abs(s) > .1
    A, B = "The arms differ clearly here, so adjust for it if the plan says so", "The arms are nearly equal on this property"
    return finish(rng, "m_smd", f"After a random draw, the SMD for {v} is {s:+.2f}. What is a fair reading?".replace("-", "−"), "", A if big else B, [B if big else A, "The draw was not random, so the trial has to be thrown away and started again", f"The treatment changes the {v} by {abs(s):.0%}, and this effect is certain"], "The SMD is the gap in standard deviations. Many analysts look closer beyond ±0.1. A gap does not prove a bad draw.")
def cells(rng):
    a = rng.choice([40, 50, 60, 80]); x, y = rng.randrange(4, 14, 2), rng.randrange(5, 16, 2); i = rng.choice([-8, -4, 4, 6, 8, 10]); return a, a + x, a + y, a + x + y + i, x, y, i
@mcq_t("factorial")
def m_main(rng):
    a, b, c, d, x, y, i = cells(rng); r = ((b - a) + (d - c)) / 2; f, g = rng.choice([("sign", "music"), ("photo", "coupon"), ("text", "call")])
    return finish(rng, "m_main", f"Sales are {a} with nothing, {b} with the {f} only, {c} with the {g} only and {d} with both. What is the **main effect** of the {f}?", "", f"{r:g}", [f"{d - a:g}", f"{((c - a) + (d - b)) / 2:g}", f"{(d - c) - (b - a):g}", f"{(b - a) + (d - c):g}", f"{d:g}"], f"Without the {g}: {b - a}. With it: {d - c}. The average is {r:g}.")
@mcq_t("factorial")
def m_inter(rng):
    a, b, c, d, x, y, i = cells(rng); f, g = rng.choice([("sign", "music"), ("photo", "coupon"), ("email", "discount")])
    return finish(rng, "m_inter", f"Sales are {a} with nothing, {b} with the {f} only, {c} with the {g} only and {d} with both. What is the **interaction**?", "", f"{i:+d}", [f"{d - a:+d}", f"{-i:+d}", f"{x + y:+d}", f"{d - b:+d}"], f"Effect of the {f} with the {g}: {d - c}. Without it: {b - a}. The difference is {i:+d}.")
@mcq_t("factorial")
def m_deff(rng):
    m, icc = rng.choice([(21, .05), (41, .1), (51, .02), (11, .2), (101, .01), (26, .04), (31, .1), (21, .1)]); k = rng.choice([10, 20, 30]); d = 1 + (m - 1) * icc
    return finish(rng, "m_deff", f"A trial assigns {k} clinics with {m} patients each. The ICC is {icc}. What is the design effect?", "", f"{d:g}", [f"{m * icc:g}", f"{1 + k * icc:g}", f"{round(m / d, 1):g}", f"{d + 1:g}", f"{m}"], f"1 + ({m} − 1) × {icc} = {d:g}.")
@mcq_t("factorial")
def m_more(rng):
    k, m = rng.choice([(10, 60), (12, 50), (8, 100), (20, 40)]); w, p = rng.choice([("clinics", "patients"), ("schools", "pupils"), ("villages", "families")])
    return finish(rng, "m_more", f"You assign whole {w}. Your plan has {k} {w} with {m} {p} each, and you can afford twice as many {p}. What gains the most precision?", "", f"{2 * k} {w} with {m} {p}", [f"{k} {w} with {2 * m} {p}", f"{k // 2} {w} with {4 * m} {p}", f"{k} {w}, with every one of the {m} {p} measured twice"], f"{p.capitalize()} in one group are alike, so more groups add more information than larger groups.")
@mcq_t("survey")
def m_stage(rng):
    c, a = rng.choice([("The patient list leaves out everybody without an email address", "Undercoverage of the frame"), ("Angry customers answer the survey more often than happy ones", "Nonresponse bias"), ("Two random samples of 500 people give 41% and 44%", "Sampling error"), ("An interviewer fills a quota with people who look friendly", "Selection by a person, not by chance"),
                       ("The phone list has no people who moved here this year", "Undercoverage of the frame"), ("People with long working hours do not reply", "Nonresponse bias")])
    o = ["Undercoverage of the frame", "Nonresponse bias", "Sampling error", "Selection by a person, not by chance"]
    return finish(rng, "m_stage", f"{c}. What is the name of this problem?", "", a, [x for x in o if x != a], "Ask where people were lost: on the list, in the draw or in the answers.")
@mcq_t("survey")
def m_invite(rng):
    n, r = rng.choice([200, 300, 400, 600]), rng.choice([20, 25, 40, 50, 80])
    return finish(rng, "m_invite", f"You need {n} answers and expect {r}% of people to respond. How many people do you invite?", "", f"{round(n * 100 / r):,}", [f"{round(n * (1 + r / 100)):,}", f"{round(n * r / 100):,}", f"{round(n * (2 - r / 100)):,}", f"{n + r:,}"], f"{n} / {r / 100:g} = {n * 100 / r:,.0f}.")
@mcq_t("survey")
def m_nonresp(rng):
    s = rng.choice([20, 40, 60, 80]); a = rng.choice([70, 80, 90]); b = a - rng.choice([10, 20, 30]); bias = (100 - s) / 100 * (a - b)
    return finish(rng, "m_nonresp", f"{s}% of customers answer, and {a}% of them are satisfied. Among those who do not answer, {b}% are satisfied. How much too high is the survey result?", "", f"{bias:g} points", [f"{a - b:g} points", f"{s / 100 * (a - b) + (0 if s != 60 and s != 40 else 0):g} points", f"{100 - s} points", "0 points"], f"Bias = share who are silent × difference = {(100 - s) / 100:g} × {a - b} = {bias:g}.")
@mcq_t("survey")
def m_weight(rng):
    p, s = rng.choice([(50, 25), (20, 40), (30, 20), (10, 40), (60, 40), (45, 30), (12, 30)]); g = rng.choice(["Men", "Night staff", "People under 30", "Rural patients"])
    return finish(rng, "m_weight", f"{g} are {p}% of the population and {s}% of the answers. Which weight does each of their answers get?", "", f"{p / s:g}", [f"{round(s / p, 2):g}", f"{abs(p - s) / 100:g}", "1", f"{p / 100:g}"], f"Population share ÷ answer share = {p} / {s} = {p / s:g}.")
@mcq_t("questions")
def m_wording(rng):
    q, a = rng.choice([("How much do you like our excellent new menu?", "It is leading"), ("Was the staff friendly and fast?", "It asks two things at once"), ("Do you exercise regularly?", "It is vague"), ("Was the room clean and quiet?", "It asks two things at once"),
                       ("Would you agree that our helpful team did well?", "It is leading"), ("Do you often feel tired?", "It is vague"), ("How many cups of coffee did you drink in 2023?", "Nobody can remember this"), ("How many emails did you read last spring?", "Nobody can remember this")])
    return finish(rng, "m_wording", f"What is the main problem with this question? *“{q}”*", "", a, [x for x in ["It is leading", "It asks two things at once", "It is vague", "Nobody can remember this"] if x != a], "Ask about one thing, in neutral words, for a fixed and recent period.")
@mcq_t("questions")
def m_order(rng):
    t = rng.choice(["which of six services matters most", "which of five reasons made them leave", "which of seven brands they know", "which of eight topics interests them"])
    return finish(rng, "m_order", f"An online survey asks people {t}. How do you deal with the order effect?", "", "Show the options in a new random order for each person", ["Put the option that you expect to win at the top", "Sort the options by alphabet, because that order is fair to all of them", "Make the survey larger, so that the effect of the order becomes smaller"], "A random order spreads the advantage of the first place evenly. More people do not remove it.")
@mcq_t("questions")
def m_pilot(rng):
    p, n = rng.choice([.05, .1, .15, .2]), rng.choice([8, 10, 12, 15, 20]); r = 1 - (1 - p) ** n; w = [f"{(1 - p) ** n:.0%}", f"{p:.0%}", f"{min(p * n, 1.0):.0%}", f"{1 - (1 - p) ** (n // 2):.0%}"]
    return finish(rng, "m_pilot", f"A question confuses {p:.0%} of people. How likely is it that at least one of {n} pilot testers is confused?", "", f"{r:.0%}", [x for x in w if x != f"{r:.0%}"], f"1 − (1 − {p})^{n} = {r:.3f}.")
@mcq_t("questions")
def m_plan(rng):
    f = rng.choice(["for men under 30", "on Mondays", "for patients of one clinic", "in the second week", "for people with two children"]); v = rng.choice(["A new diet", "A shorter form", "A new price page", "A training course"])
    return finish(rng, "m_plan", f"{v} shows no effect in the planned analysis. Later someone finds an effect only {f}. What is the honest report?", "", "The planned result, and the late finding as an idea to test again", ["Only the late finding, because it is the one that is significant", f"A new plan, written today, that names the group {f}, so that the finding counts as planned", "The late finding as the main result, with the planned one in a footnote"], "Among many possible groups, one often looks special by chance. Only a new study can test it.")

# ---------------- coding ----------------
@code_t("experiment")
def k_assign(rng):
    n = rng.choice([8, 10, 12]); p = ids(rng, n); s = rng.randint(1, 999); a, b = rng.choice([("text", "letter"), ("new", "old"), ("active", "placebo")])
    setup = PD + f"patients = {p}\nrng = np.random.default_rng({s})"
    return task("k_assign", "A fair draw", f"Mix `patients` with `rng.permutation` (call it once). Set `arms` to a dictionary: the first half of the mixed list gets `'{a}'`, the second half `'{b}'`.", setup, "arms = ",
                [["{str(k): v for k, v in arms.items()}", ev(setup, f"{{str(p): '{a}' if i < {n // 2} else '{b}' for i, p in enumerate(rng.permutation(patients))}}"), "arms is wrong: call rng.permutation(patients) once and split in the middle."]], "mixed = rng.permutation(patients)",
                f"mixed = rng.permutation(patients)\nhalf = len(mixed) // 2\narms = {{str(p): '{a}' if i < half else '{b}' for i, p in enumerate(mixed)}}")
@code_t("experiment")
def k_unit(rng):
    k = rng.choice([4, 5, 6]); rows = []
    for i in range(2 * k):
        base = rng.randint(110, 150)
        for _ in range(rng.randint(2, 4)): rows.append((f"P{i + 1}", "new" if i % 2 else "old", base + rng.randint(-5, 5)))
    rng.shuffle(rows); setup = PD + f"df = pd.DataFrame({rows}, columns=['patient', 'arm', 'bp'])"; g = "df.groupby(['arm', 'patient'])['bp'].mean()"
    return task("k_unit", "One number per unit", "Each patient was measured several times, and patients were assigned. First take the mean `bp` of each patient. Set `diff` to the mean of the patient means in `new` minus the same in `old`, and `se` to √(s²/n of new + s²/n of old), calculated from the patient means (sample variance). Round both to 2.", setup, "diff = \nse = ",
                [["float(diff)", ev(setup, f"(lambda g: float(round(g['new'].mean() - g['old'].mean(), 2)))({g})"), "diff is wrong: average the patients, not the rows."], ["float(se)", ev(setup, f"(lambda g: float(round(math.sqrt(g['new'].var() / {k} + g['old'].var() / {k}), 2)))({g})"), "se is wrong: n is the number of patients."]],
                "g = df.groupby(['arm', 'patient'])['bp'].mean(); g['new'] has one value per patient", "g = df.groupby(['arm', 'patient'])['bp'].mean()\nn, o = g['new'], g['old']\ndiff = round(n.mean() - o.mean(), 2)\nse = round(math.sqrt(n.var() / len(n) + o.var() / len(o)), 2)")
@code_t("experiment")
def k_itt(rng):
    n = 12; rows = []
    for i in range(2 * n):
        t = i % 2; u = t and rng.random() < .6; rows.append(("text" if t else "letter", bool(u), int(rng.random() < (.2 if u else .5))))
    rows[1], rows[3] = ("text", True, 0), ("text", False, 1); rows[0], rows[2] = ("letter", False, 1), ("letter", False, 0); rng.shuffle(rows)
    setup = PD + f"df = pd.DataFrame({rows}, columns=['assigned', 'read_it', 'missed'])"
    return task("k_itt", "As assigned", "Set `itt` to the share missed among people assigned to `text` minus the share missed among `letter`, in percentage points, rounded to 1. Set `readers` to the same comparison with only the people who read the text (against all of `letter`). This second number is the misleading one.", setup, "itt = \nreaders = ",
                [["float(itt)", ev(setup, "float(round((df[df.assigned == 'text'].missed.mean() - df[df.assigned == 'letter'].missed.mean()) * 100, 1))"), "itt is wrong: use everybody who was assigned."], ["float(readers)", ev(setup, "float(round((df[df.read_it].missed.mean() - df[df.assigned == 'letter'].missed.mean()) * 100, 1))"), "readers is wrong."]],
                "df[df['assigned'] == 'text']['missed'].mean()", "c = df[df['assigned'] == 'letter']['missed'].mean()\nitt = round((df[df['assigned'] == 'text']['missed'].mean() - c) * 100, 1)\nreaders = round((df[df['read_it']]['missed'].mean() - c) * 100, 1)")
@code_t("blocks")
def k_block(rng):
    c = rng.sample(SITES, 3); sizes = [rng.choice([2, 4, 6]) for _ in c]; cl = [x for x, s in zip(c, sizes) for _ in range(s)]; rng.shuffle(cl); s = rng.randint(1, 999)
    setup = PD + f"df = pd.DataFrame({{'patient': {ids(rng, len(cl))}, 'clinic': {cl}}})\nrng = np.random.default_rng({s})"
    e = "(lambda f: {k: v for c in sorted(set(df.clinic)) for k, v in f(rng.permutation(sorted(df.patient[df.clinic == c])))})(lambda m: [(str(p), 'new' if i < len(m) // 2 else 'old') for i, p in enumerate(m)])"
    return task("k_block", "Randomise inside blocks", "Go through the clinics in alphabetical order. In each clinic, sort the patient ids, mix them with `rng.permutation`, and give the first half `'new'` and the rest `'old'`. Set `arms` to a dictionary from patient id to arm.", setup, "arms = {}\n",
                [["{str(k): v for k, v in arms.items()}", ev(setup, e), "arms is wrong: one permutation per clinic, clinics in alphabetical order, ids sorted first."]], "for clinic in sorted(df['clinic'].unique()):", "arms = {}\nfor clinic in sorted(df['clinic'].unique()):\n    mixed = rng.permutation(sorted(df.loc[df['clinic'] == clinic, 'patient']))\n    for i, p in enumerate(mixed):\n        arms[str(p)] = 'new' if i < len(mixed) // 2 else 'old'")
@code_t("blocks")
def k_pairs(rng):
    n = rng.randint(6, 9); o = [rng.randint(20, 70) for _ in range(n)]; w = [v - rng.randint(0, 9) for v in o]; w[0] = o[0] - 12; w[1] = o[1] + 1
    setup = PD + f"old = np.array({o})\nnew = np.array({w})"
    return task("k_pairs", "Differences inside pairs", "Each position is one matched pair. Set `change` to the mean of new − old, `se_pairs` to the SD of the differences (n − 1) ÷ √n, and `se_groups` to √(s²/n of old + s²/n of new), as if there were no pairs. Round all three to 2.", setup, "change = \nse_pairs = \nse_groups = ",
                [["float(change)", ev(setup, "float(round((new - old).mean(), 2))"), "change is wrong."], ["float(se_pairs)", ev(setup, "float(round((new - old).std(ddof=1) / len(old) ** 0.5, 2))"), "se_pairs is wrong: use ddof=1."], ["float(se_groups)", ev(setup, "float(round((old.var(ddof=1) / len(old) + new.var(ddof=1) / len(old)) ** 0.5, 2))"), "se_groups is wrong."]],
                "d = new - old; d.std(ddof=1)", "d = new - old\nn = len(d)\nchange = round(d.mean(), 2)\nse_pairs = round(d.std(ddof=1) / n ** 0.5, 2)\nse_groups = round((old.var(ddof=1) / n + new.var(ddof=1) / n) ** 0.5, 2)")
@code_t("blocks")
def k_strat(rng):
    k = rng.choice([3, 4]); c = rng.sample(SITES, k); N = [rng.randrange(60, 900, 20) for _ in c]; o = [round(rng.uniform(.15, .35), 2) for _ in c]; w = [round(v - rng.uniform(-.02, .1), 2) for v in o]
    setup = PD + f"df = pd.DataFrame({{'clinic': {c}, 'patients': {N}, 'new': {w}, 'old': {o}}})"
    return task("k_strat", "Combine the blocks", "`new` and `old` are the shares of missed appointments. Set `effect` to the average of new − old, weighted by the number of patients, in percentage points, rounded to 2. Set `best` to the name of the clinic with the largest fall.", setup, "effect = \nbest = ",
                [["float(effect)", ev(setup, "float(round(((df.new - df.old) * df.patients).sum() / df.patients.sum() * 100, 2))"), "effect is wrong: weight by patients."], ["best", ev(setup, "df.clinic[(df.new - df.old).idxmin()]"), "best is wrong."]], "np.average(diff, weights=df['patients'])", "d = df['new'] - df['old']\neffect = round((d * df['patients']).sum() / df['patients'].sum() * 100, 2)\nbest = df.loc[d.idxmin(), 'clinic']")
@code_t("factorial")
def k_two(rng):
    f, g = rng.choice([("sign", "music"), ("text", "call"), ("photo", "coupon")]); b = rng.randint(40, 80); x, y, i = rng.randint(2, 12), rng.randint(3, 14), rng.choice([-6, -3, 4, 7, 9]); rows = []
    for u in (0, 1):
        for v in (0, 1):
            for _ in range(3): rows.append((u, v, b + x * u + y * v + i * u * v + rng.randint(-3, 3)))
    rng.shuffle(rows); setup = PD + f"df = pd.DataFrame({rows}, columns=['{f}', '{g}', 'sales'])"; m = f"df.groupby(['{f}', '{g}'])['sales'].mean()"
    return task("k_two", "Main effect and interaction", f"`{f}` and `{g}` are 0 or 1. From the four cell means, set `main` to the main effect of `{f}` (the average of its two effects) and `inter` to its effect with `{g}` = 1 minus its effect with `{g}` = 0. Round both to 2.", setup, "main = \ninter = ",
                [["float(main) + 0.0", ev(setup, f"(lambda m: float(round(((m[1, 0] - m[0, 0]) + (m[1, 1] - m[0, 1])) / 2, 2)))({m}) + 0.0"), "main is wrong."], ["float(inter) + 0.0", ev(setup, f"(lambda m: float(round((m[1, 1] - m[0, 1]) - (m[1, 0] - m[0, 0]), 2)))({m}) + 0.0"), "inter is wrong."]],
                f"m = df.groupby(['{f}', '{g}'])['sales'].mean(); m[1, 0] is the mean with {f} only", f"m = df.groupby(['{f}', '{g}'])['sales'].mean()\ne0 = m[1, 0] - m[0, 0]\ne1 = m[1, 1] - m[0, 1]\nmain = round((e0 + e1) / 2, 2)\ninter = round(e1 - e0, 2)")
@code_t("factorial")
def k_worth(rng):
    q = [(rng.randint(8, 40), rng.randint(10, 120), rng.choice([.01, .02, .05, .1, .15])) for _ in range(3)] + [(rng.randint(5, 20), 1, .2)]
    def f(k, m, r): return int(k * m / (1 + (m - 1) * r) + 1e-9)
    return task("k_worth", "What are the patients worth?", "Write `worth(clusters, m, icc)`: the number of independent patients that `clusters` groups of `m` patients are worth. Divide all patients by the design effect 1 + (m − 1) × icc and round **down** to a whole number.", "", "def worth(clusters, m, icc):\n    pass",
                [[f"[worth(*x) for x in {q}]", [f(*x) for x in q], "worth is wrong."]], "design effect = 1 + (m - 1) * icc", "def worth(clusters, m, icc):\n    return int(clusters * m / (1 + (m - 1) * icc) + 1e-9)")
@code_t("factorial")
def k_clmeans(rng):
    k = rng.choice([3, 4]); c = rng.sample(SITES, 2 * k); rows = []
    for i, name in enumerate(c):
        b = rng.randint(40, 70)
        for _ in range(rng.randint(2, 5)): rows.append((name, "new" if i < k else "old", b + rng.randint(-6, 6)))
    rng.shuffle(rows); setup = PD + f"from scipy import stats\ndf = pd.DataFrame({rows}, columns=['clinic', 'arm', 'score'])"; g = "df.groupby(['arm', 'clinic'])['score'].mean()"
    return task("k_clmeans", "Analyse the clinics", "Whole clinics were assigned. Take the mean score of each clinic. Set `diff` to the mean of the clinic means in `new` minus the same in `old`, rounded to 2, and `p` to the p-value of `stats.ttest_ind` on the clinic means, rounded to 3.", setup, "diff = \np = ",
                [["float(diff)", ev(setup, f"(lambda g: float(round(g['new'].mean() - g['old'].mean(), 2)))({g})"), "diff is wrong: every clinic counts once."], ["float(p)", ev(setup, f"(lambda g: float(round(stats.ttest_ind(g['new'], g['old']).pvalue, 3)))({g})"), "p is wrong: test the clinic means."]],
                "g = df.groupby(['arm', 'clinic'])['score'].mean()", "g = df.groupby(['arm', 'clinic'])['score'].mean()\ndiff = round(g['new'].mean() - g['old'].mean(), 2)\np = round(stats.ttest_ind(g['new'], g['old']).pvalue, 3)")
@code_t("survey")
def k_invite(rng):
    q = [(rng.choice([.03, .04, .05, .1]), rng.choice([500, 1200, 3000, 20000]), rng.choice([1.0, 1.3, 1.5, 2.0]), rng.choice([.2, .35, .5, .8])) for _ in range(3)]
    def f(e, N, d, r): n = 1.96 ** 2 * .25 / e ** 2; return _m.ceil(n / (1 + (n - 1) / N) * d / r)
    return task("k_invite", "How many invitations?", "Write `invite(margin, population, deff, response)`. Start with n = 1.96² × 0.25 / margin². Correct it for the population: n / (1 + (n − 1) / population). Multiply by `deff`, divide by `response`, and round **up** once, at the end.", "import math", "def invite(margin, population, deff, response):\n    pass",
                [[f"[invite(*x) for x in {q}]", [f(*x) for x in q], "invite is wrong."]], "n = 1.96 ** 2 * 0.25 / margin ** 2", "def invite(margin, population, deff, response):\n    n = 1.96 ** 2 * 0.25 / margin ** 2\n    n = n / (1 + (n - 1) / population)\n    return math.ceil(n * deff / response)")
@code_t("survey")
def k_weights(rng):
    g = rng.choice([["under 40", "40 to 64", "65+"], ["city", "suburb", "village"], ["day shift", "late shift", "night shift"]]); pop = rng.choice([[.5, .3, .2], [.4, .35, .25], [.6, .25, .15], [.45, .35, .2]]); n = rng.sample(range(20, 300, 5), 3); s = [round(rng.uniform(.3, .9), 2) for _ in g]
    tie = lambda w: abs(sum(x * y for x, y in zip(w, s)) / sum(w) * 1000 % 1 - .5) < 1e-3
    while tie(n) or tie(pop): s = [round(rng.uniform(.3, .9), 2) for _ in g]
    setup = PD + f"d = pd.DataFrame({{'answers': {n}, 'satisfied': {s}, 'population': {pop}}}, index={g})"
    return task("k_weights", "Weight the answers", "`satisfied` is the share of satisfied people in each group of answers, and `population` is the group's true share. Set `raw` to the overall share if every answer counts the same, `weighted` to the share with the true group sizes (both in percent, rounded to 1), and `weights` to the list of population share ÷ answer share, rounded to 2.", setup, "raw = \nweighted = \nweights = ",
                [["float(raw)", ev(setup, "float(round((d.answers * d.satisfied).sum() / d.answers.sum() * 100, 1))"), "raw is wrong."], ["float(weighted)", ev(setup, "float(round((d.population * d.satisfied).sum() * 100, 1))"), "weighted is wrong."], ["[float(v) for v in weights]", ev(setup, "[float(v) for v in (d.population / (d.answers / d.answers.sum())).round(2)]"), "weights is wrong."]],
                "share = d['answers'] / d['answers'].sum()", "share = d['answers'] / d['answers'].sum()\nraw = round((share * d['satisfied']).sum() * 100, 1)\nweighted = round((d['population'] * d['satisfied']).sum() * 100, 1)\nweights = (d['population'] / share).round(2).tolist()")
@code_t("survey")
def k_alloc(rng):
    size = rng.sample(range(500, 9000, 500), 3); sd = rng.sample([5, 8, 12, 20, 30, 45, 60], 3); n = rng.choice([200, 300, 500]); setup = PD + f"s = pd.DataFrame({{'size': {size}, 'sd': {sd}}}, index=['basic', 'plus', 'business'])\nn = {n}"
    return task("k_alloc", "Share out the interviews", "Set `prop` to the list of group sample sizes in proportion to `size`, and `neyman` to the list in proportion to `size` × `sd`. Both start from `n` people in total. Round each number to a whole number with `.round()`.", setup, "prop = \nneyman = ",
                [["[int(v) for v in prop]", ev(setup, "[int(v) for v in (n * s['size'] / s['size'].sum()).round()]"), "prop is wrong."], ["[int(v) for v in neyman]", ev(setup, "[int(v) for v in (n * (s['size'] * s['sd']) / (s['size'] * s['sd']).sum()).round()]"), "neyman is wrong."]],
                "w = s['size'] * s['sd']", "prop = (n * s['size'] / s['size'].sum()).round().astype(int).tolist()\nw = s['size'] * s['sd']\nneyman = (n * w / w.sum()).round().astype(int).tolist()")
@code_t("questions")
def k_likert(rng):
    n = rng.randint(12, 20); v = [rng.choice([1, 2, 3, 4, 4, 5, 5]) for _ in range(n)] + [None] * rng.randint(1, 3); rng.shuffle(v); setup = PD + f"answers = pd.Series({v}, dtype=float)"
    return task("k_likert", "More than the mean", "The answers go from 1 to 5, and some are missing. Leave the missing ones out everywhere. Set `top` to the share of 4 and 5, `low` to the share of 1 and 2 (both in percent of the **given** answers) and `missing` to the share of missing answers in percent of everybody. Round to 1.", setup, "top = \nlow = \nmissing = ",
                [["float(top)", ev(setup, "float(round((answers.dropna() >= 4).mean() * 100, 1))"), "top is wrong: leave out missing answers first."], ["float(low)", ev(setup, "float(round((answers.dropna() <= 2).mean() * 100, 1))"), "low is wrong."], ["float(missing)", ev(setup, "float(round(answers.isna().mean() * 100, 1))"), "missing is wrong."]],
                "given = answers.dropna()", "given = answers.dropna()\ntop = round((given >= 4).mean() * 100, 1)\nlow = round((given <= 2).mean() * 100, 1)\nmissing = round(answers.isna().mean() * 100, 1)")
@code_t("questions")
def k_careless(rng):
    n = rng.randint(7, 9); lim = rng.choice([45, 60, 90]); rows = []
    for i in range(n):
        a = [rng.randint(1, 5) for _ in range(4)]; a[1] = a[0] % 5 + 1; rows.append(a + [rng.randint(lim + 20, 400)])
    j, k, l = rng.sample(range(n), 3); v = rng.randint(1, 5); rows[j] = [v] * 4 + [rng.randint(15, lim - 5)]; rows[k] = [rng.randint(3, 4)] * 4 + [rng.randint(lim + 50, 400)]; rows[l][4] = rng.randint(15, lim - 5)
    setup = PD + f"p = pd.DataFrame({rows}, columns=['q1', 'q2', 'q3', 'q4', 'seconds'], index={ids(rng, n)})"; e = f"(p[['q1', 'q2', 'q3', 'q4']].nunique(axis=1) == 1) & (p.seconds < {lim})"
    return task("k_careless", "Find careless answers", f"The plan says: remove a person who gave the **same answer to all four questions and** needed fewer than {lim} seconds. Set `out` to the list of index labels of these people, and `kept_mean` to the mean of `q1` among the others, rounded to 2.", setup, "out = \nkept_mean = ",
                [["list(out)", ev(setup, f"list(p.index[{e}])"), "out is wrong: both conditions must hold."], ["float(kept_mean)", ev(setup, f"float(round(p.q1[~({e})].mean(), 2))"), "kept_mean is wrong."]], "p[['q1', 'q2', 'q3', 'q4']].nunique(axis=1) == 1",
                f"bad = (p[['q1', 'q2', 'q3', 'q4']].nunique(axis=1) == 1) & (p['seconds'] < {lim})\nout = p.index[bad].tolist()\nkept_mean = round(p.loc[~bad, 'q1'].mean(), 2)")
@code_t("questions")
def k_rule(rng):
    g = rng.choice([1, 2, 3]); q = [(-g - 3.0, -g - 1.0), (-g - 4.0, 1.5), (-g + .4, 1.0), (-g - 1.0, -g / 2), (round(-g - rng.uniform(.5, 5), 1), round(rng.uniform(.5, 3), 1)), (round(-g + rng.uniform(.1, .8), 1), round(rng.uniform(.5, 4), 1)), (round(-g - rng.uniform(5, 8), 1), round(-g - rng.uniform(.2, 2), 1))]; rng.shuffle(q)
    def f(lo, hi): return "buy" if hi < -g else "do not buy" if lo > -g else "not clear yet"
    return task("k_rule", "A decision rule from the plan", f"The change is measured in points, and a **fall** is good. Write `decide(low, high)` for a confidence interval: `'buy'` if the whole interval is below −{g}, `'do not buy'` if the whole interval is above −{g}, and `'not clear yet'` otherwise.", "", "def decide(low, high):\n    pass",
                [[f"[decide(*x) for x in {q}]", [f(*x) for x in q], "decide is wrong."]], "the whole interval is below a value when its high end is below it", f"def decide(low, high):\n    if high < -{g}:\n        return 'buy'\n    if low > -{g}:\n        return 'do not buy'\n    return 'not clear yet'")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
