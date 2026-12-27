# Data Science lesson 18 (data ethics, privacy and governance): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import datetime as _d

PD = "import numpy as np\nimport pandas as pd\n"
def ev(setup, expr): return eval(run(setup, expr))
def groups(rng):
    """rows with two quasi-identifiers and a sensitive column; some groups are small, one may have a single diagnosis."""
    cells = rng.sample([(b, a) for b in ["20-29", "30-39", "40-49", "60-69"] for a in ["10", "21", "35"]], 4); rows = []
    for i, (b, a) in enumerate(cells):
        ill = rng.sample(["flu", "asthma", "cancer", "diabetes", "HIV"], rng.choice([1, 2, 3])); rows += [(b, a, rng.choice(ill)) for _ in range(rng.randint(1, 3) if i == 0 else rng.randint(3, 7))]
    rng.shuffle(rows); return PD + f"df = pd.DataFrame({rows}, columns=['age_band', 'area', 'diagnosis'])"
def model(rng):
    """one row per person: group, real need and the model's choice (0/1)."""
    rows = []
    for g in "AB":
        yes, no = rng.randint(8, 16), rng.randint(12, 24); a, b = rng.randint(3, yes - 1), rng.randint(1, no // 2); rows += [(g, 1, 1)] * a + [(g, 1, 0)] * (yes - a) + [(g, 0, 1)] * b + [(g, 0, 0)] * (no - b)
    rng.shuffle(rows); return PD + f"t = pd.DataFrame({rows}, columns=['group', 'need', 'chosen'])"

# ---------------- multiple choice ----------------
@mcq_t("harm")
def m_avg(rng):
    s, a, b = rng.choice([("under 70", "saves", "70 and over"), ("in the city", "saves", "in villages"), ("with a smartphone", "saves", "without a smartphone")]); x, y = rng.randint(5, 15), rng.randint(20, 50); n = rng.choice([800, 900])
    avg = (n * x - (1000 - n) * y) / 1000
    return finish(rng, "m_avg", f"A new booking system saves {x} minutes for the {n} patients {s} and costs {y} minutes for the {1000 - n} patients {b}. The average is {avg:+.1f} minutes. What should the report say?", "", f"The average, and that patients {b} lose {y} minutes",
                  [f"Only the average of {avg:+.1f} minutes, because it already includes all of the patients", f"Only that patients {s} save {x} minutes", "That the system has no effect on anybody"], "An average can hide a small group that pays the price. Show both.")
@mcq_t("harm")
def m_consent(rng):
    p, q = rng.sample(["research", "text reminders", "a newsletter", "a staff training video"], 2)
    case, a = rng.choice([(f"said yes to {p} in January and no to {p} in June", "No, the latest answer is no"), (f"said yes to {q} and was never asked about {p}", "No, there is no answer for this purpose"), (f"said no to {p} in March and yes to {p} in August", "Yes, the latest answer is yes")])
    return finish(rng, "m_consent", f"A patient {case}. May the data be used for **{p}** on the basis of consent?", "", a, [o for o in ["No, the latest answer is no", "No, there is no answer for this purpose", "Yes, the latest answer is yes", "Yes, because one yes counts for every purpose"] if o != a], "Consent belongs to one purpose, the latest answer counts, and no record means no.")
@mcq_t("harm")
def m_least(rng):
    aim, good, bad = rng.choice([("compare waiting times between age groups", "Age in 10-year bands", ["Exact date of birth", "Name and age", "Date of birth, address and telephone number"]), ("find the busiest hour of the day", "Arrival hour of each visit", ["Name and arrival hour", "Arrival hour and diagnosis", "Patient number, arrival time and home address"]),
                                 ("compare sales between regions", "Region of each order", ["Full delivery address", "Customer name and region", "Email address and full delivery address"]), ("count visits on each day of the week", "Date of each visit", ["Name and date of each visit", "Date of each visit and diagnosis", "Patient number, date and telephone number"]), ("compare pay between departments", "Department and pay", ["Name, department and pay", "Staff number, department and pay", "Pay, bank account and department"])])
    return finish(rng, "m_least", f"A study wants to **{aim}**. Which data should it ask for?", "", good, bad, "Data minimisation: only what the purpose needs, in the least exact form that works.")
@mcq_t("harm")
def m_works(rng):
    m, a, w = rng.choice([("which patients will miss an appointment", "Booking them last every time", "Offering them free transport"), ("which customers will soon have money problems", "Offering them expensive loans", "Offering them a payment plan"), ("which pupils will fail an exam", "Asking them to leave the school", "Giving them extra lessons"), ("which employees may soon resign", "Leaving them out of every training", "Asking them how work could improve"), ("which tenants may pay late", "Ending their contracts early", "Offering them a later payment day")])
    return finish(rng, "m_works", f"A model predicts correctly **{m}**. Which use harms the people in the data?", "", a, [w, "Testing the results for each group", "Writing down the purpose before the model is used by anybody"], "A correct model can still be used against people. Ask what happens if it works as planned.")
@mcq_t("privacy")
def m_kind(rng):
    c, a = rng.choice([("telephone number", "Direct identifier"), ("email address", "Direct identifier"), ("year of birth", "Quasi-identifier"), ("postcode", "Quasi-identifier"), ("date of the visit", "Quasi-identifier"), ("diagnosis", "Sensitive value"), ("salary", "Sensitive value")])
    return finish(rng, "m_kind", f"A staff clinic exports a file. What kind of column is **{c}**?", "", a, [o for o in ["Direct identifier", "Quasi-identifier", "Sensitive value", "Random noise"] if o != a], "Direct: points to one person alone. Quasi: only in combination. Sensitive: what must be protected.")
@mcq_t("privacy")
def m_k(rng):
    s = rng.sample(range(2, 25), 5)
    return finish(rng, "m_k", f"Grouped by all quasi-identifiers, a file has groups of {', '.join(map(str, s[:-1]))} and {s[-1]} rows. What is k?", "", f"{min(s)}", [f"{max(s)}", f"{sum(s)}", f"{sum(s) / 5:.1f}"], "k is the size of the smallest group.")
@mcq_t("privacy")
def m_hash(rng):
    d = rng.choice([4, 5, 6]); w = rng.choice(["staff", "patient", "member"])
    return finish(rng, "m_hash", f"A file shows the plain hash of each {d}-digit {w} number. How can an attacker find the numbers?", "", f"Hash all {10 ** d:,} possible numbers and compare", ["Calculate the hash function backwards, one step at a time", "Sort the hashes from the smallest to the largest", "It is impossible, since a hash can never be reversed by anyone"], "With few possible inputs, all of them can be tried. A secret key stops this.")
@mcq_t("privacy")
def m_ldiv(rng):
    k = rng.randint(6, 40); ill = rng.choice(["cancer", "diabetes", "HIV", "epilepsy"])
    return finish(rng, "m_ldiv", f"All {k} patients in one group of a shared file have {ill}. What is the problem?", "", f"Anyone known to be in the group is known to have {ill}", ["None, because the group is large enough to hide everyone", f"The file is not {k}-anonymous for this group", f"The names of all {k} patients can be calculated from the size of the group"], "Here l = 1: all rows give the same answer, so nobody has to find the right row.")
@mcq_t("noise")
def m_rr(rng):
    y = rng.randint(27, 60); t = 2 * y - 50
    return finish(rng, "m_rr", f"Heads: tell the truth. Tails: throw again and say yes for heads. In a survey with this method, {y}% say yes. What is the estimated true rate?", "", f"{t}%", [f"{y}%", f"{y - 25}%" if y - 25 != t else f"{y - 20}%", f"{min(2 * y, 99)}%"], f"2 × {y / 100:.2f} − 0.5 = {t / 100:.2f}.")
@mcq_t("noise")
def m_budget(rng):
    tot = rng.choice([1.0, 2.0]); u = rng.sample([.1, .2, .3, .15, .25], 3); left = round(tot - sum(u), 2)
    return finish(rng, "m_budget", f"The privacy budget of a data set is ε = {tot:g}. Three published reports used {u[0]}, {u[1]} and {u[2]}. How much is left?", "", f"{left:g}", [f"{sum(u):g}"[:4], f"{tot:g}, each report has its own budget", f"{round(tot - max(u), 2):g}"], f"The epsilons add up: {tot:g} − ({' + '.join(map(str, u))}).")
@mcq_t("noise")
def m_scale(rng):
    e = rng.choice([.1, .2, .25, .4, .5, .8, 2])
    return finish(rng, "m_scale", f"You publish a count with ε = {e} (one person changes it by at most 1). What is the scale of the Laplace noise?", "", f"{1 / e:g}", [f"{e:g}", f"{10 / e:g}", f"{1 + e:g}"], f"Scale = sensitivity / ε = 1 / {e}.")
@mcq_t("noise")
def m_diff(rng):
    n = rng.randint(6, 12); a = rng.randrange(2500, 3500, 50); x = rng.randrange(4000, 7000, 100); tot = n * a; o = f"{x:,}"
    return finish(rng, "m_diff", f"The total pay of a team was {tot:,} in May with {n} people. In June one person has left, and the total is {tot - x:,}. The other salaries did not change. What does a reader learn?", "", f"The person who left earned {o}", ["Nothing, since both of the groups have more than five people", f"Everybody in the team earned {a:,}", f"The person who left earned {tot // n + x:,}"], f"{tot:,} − {tot - x:,} = {o}. This is a differencing attack.")
@mcq_t("fairness")
def m_ratio(rng):
    n1, n2 = rng.choice([50, 100, 200]), rng.choice([50, 100, 200]); r1, r2 = rng.choice([40, 50, 60, 80]), rng.choice([10, 20, 30]); w = rng.choice(["A loan model accepts", "A hiring test passes", "A clinic model chooses"])
    return finish(rng, "m_ratio", f"{w} {n1 * r1 // 100} of {n1} people in group A and {n2 * r2 // 100} of {n2} in group B. What is the ratio of the lower to the higher selection rate?", "", f"{r2 / r1:.2f}", [f"{r1 / r2:.2f}", f"{(r1 - r2) / 100:.2f}" if r1 - r2 != round(r2 / r1 * 100) else f"{r2 / r1 / 2:.2f}", f"{r2 / 100 + .01:.2f}"], f"Rates: {r1}% and {r2}%. Ratio: {r2} / {r1}.")
@mcq_t("fairness")
def m_tpr(rng):
    na, nb = rng.choice([40, 50, 60, 80]), rng.choice([10, 20, 30]); ta, tb = rng.choice([80, 90]), rng.choice([50, 60, 70]); flip = rng.random() < .5; ga, gb = ("B", "A") if flip else ("A", "B")
    return finish(rng, "m_tpr", f"Of the people who need help, a model finds {na * ta // 100} of {na} in group {ga} and {nb * tb // 100} of {nb} in group {gb}. What does this show?", "", f"Need is found less often in {gb}: {tb}% against {ta}%", [f"Need is found less often in {ga}: {tb}% against {ta}%", "Equal opportunity holds, because the same model is used for both", f"Group {ga} has the larger number, so {gb} cannot be compared with it"], "Compare true positive rates: found ÷ all who need help, in each group.")
@mcq_t("fairness")
def m_force(rng):
    need, want = rng.choice([10, 20, 30]), rng.choice([40, 50, 60])
    return finish(rng, "m_force", f"In a group of 100 people, {need} need a programme. A rule demands that {want} of them are chosen. What is the best possible precision?", "", f"{need / want:.0%}", [f"{need}%", f"{want}%" if want != round(need / want * 100) else "95%", "100%"], f"At most {need} of the {want} chosen people can need it: {need} / {want}.")
@mcq_t("fairness")
def m_proxy(rng):
    c, p = rng.choice([("nationality", "postcode"), ("sex", "the kind of job"), ("age", "the year of the first job"), ("religion", "the name of the school"), ("sex", "the size of the shoes"), ("disability", "the entrance used"), ("country of birth", "the first language")])
    return finish(rng, "m_proxy", f"A team removes **{c}** from a model and keeps **{p}**. What is true?", "", f"{p[0].upper() + p[1:]} may still act as a proxy for {c}", [f"The model is now fair, because it never sees {c} in the data", f"Without {c}, the team can test the fairness of the model more easily", f"The model can no longer make any mistakes about people"], "A proxy carries much of the same information. Keep the removed column, protected, for testing.")
@mcq_t("fairness")
def m_measure(rng):
    c, a = rng.choice([("Both groups have the same share of chosen people", "Demographic parity"), ("People in need have the same chance to be chosen in both groups", "Equal opportunity"), (lambda s: (f"In both groups, {s}% of the people with a score of {s / 100:g} have the result", "Calibration"))(rng.randrange(20, 95, 5)), ("The model chooses %d%% of group A and %d%% of group B" % ((rng.randrange(10, 60, 5),) * 2), "Demographic parity"), ("The true positive rate is %d%% in group A and in group B" % rng.randrange(60, 95), "Equal opportunity")])
    return finish(rng, "m_measure", f"{c}. Which measure of fairness holds?", "", a, [o for o in ["Demographic parity", "Equal opportunity", "Calibration", "Data minimisation"] if o != a], "Parity looks at selection, equal opportunity at people in need, calibration at the meaning of a score.")
@mcq_t("governance")
def m_role(rng):
    a, b = rng.sample(["nurse", "receptionist", "data analyst", "billing clerk", "ward manager"], 2)
    return finish(rng, "m_role", f"A {a} moves to a new job as {b} in the same hospital. What should happen to the access rights?", "", f"The {a} rights end and the {b} rights begin", [f"The {a} rights stay and the {b} rights are added to them", "All rights stay as they were on the first day of work", "Full access for one year, so that no work is delayed"], "Least privilege: rights follow the current role.")
@mcq_t("governance")
def m_retain(rng):
    k, y = rng.choice([("job application", 1), ("visit log", 10), ("claim", 7), ("camera recording", 2)]); now = 2026; c = now - y - rng.randint(1, 3); hold = rng.random() < .5; young = rng.random() < .33
    if young: c, hold = now - y + 1 if y > 1 else now, False
    a = "Keep it: the period has not ended" if young else "Keep it: there is a documented hold" if hold else "Delete it: the period has ended"
    return finish(rng, "m_retain", f"Rule: keep a {k} for {y} year{'s' * (y > 1)}. One was created on 1 January {c}. Today is 1 December {now}. {'A court case needs it, and a hold is recorded.' if hold else 'No hold is recorded.'} What do you do?", "", a,
                  [o for o in ["Keep it: the period has not ended", "Keep it: there is a documented hold", "Delete it: the period has ended", "Keep it: old data may be useful one day"] if o != a], "Compare the end date with today, and then look for a hold.")
@mcq_t("governance")
def m_log(rng):
    e = rng.choice(["a receptionist opened a diagnosis", "an analyst exported 60,000 rows at night", "a doctor opened the record of a colleague", f"a nurse opened {rng.randint(150, 900)} records in one hour", f"the account of a former employee was used {rng.randint(2, 9)} times"])
    return finish(rng, "m_log", f"The audit log shows that **{e}**. What is the best first step?", "", "Ask for the reason and check the rights", ["Dismiss the person on the same day", "Delete the entry, since it is only one", "Stop recording access, so that staff feel trusted again"], "A log shows what happened, not why. The rights in the system may also be wrong.")
@mcq_t("governance")
def m_principle(rng):
    c, a = rng.choice([("An app for bus times asks for your religion", "Data minimisation"), ("Addresses collected for deliveries are used for a political survey", "Purpose limitation"), ("A shop keeps job applications for 15 years without a reason", "Storage limitation"), ("Any employee can open the salary file", "Confidentiality"), ("A clinic never corrects a wrong birth date, although the patient asked", "Accuracy")])
    return finish(rng, "m_principle", f"{c}. Which principle is broken most clearly?", "", a, rng.sample([o for o in ["Data minimisation", "Purpose limitation", "Storage limitation", "Confidentiality", "Accuracy"] if o != a], 3), "Ask what went wrong: too much data, a new purpose, too long, too open, or not correct.")

# ---------------- coding ----------------
@code_t("harm")
def k_worst(rng):
    n = rng.sample(["under 30", "30 to 69", "70 and over", "without internet", "in villages"], 3); p = [rng.randrange(300, 900, 10), rng.randrange(200, 700, 10), rng.randrange(40, 150, 10)]; v = [rng.randint(6, 20), rng.randint(2, 15), -rng.randint(10, 50)]; o = rng.sample(range(3), 3)
    setup = PD + f"d = pd.DataFrame({{'people': {[p[i] for i in o]}, 'minutes_saved': {[v[i] for i in o]}}}, index={[n[i] for i in o]})"
    return task("k_worst", "Who pays for the average?", "Set `average` to the minutes saved per person over **all** people (groups have different sizes), rounded to 2. Set `losers` to the sorted list of groups that lose time.", setup, "average = \nlosers = ",
                [["float(average)", ev(setup, "float(round((d.people * d.minutes_saved).sum() / d.people.sum(), 2))"), "average is wrong: weight by people."], ["list(losers)", ev(setup, "sorted(d.index[d.minutes_saved < 0])"), "losers is wrong."]], "(d['people'] * d['minutes_saved']).sum()",
                "average = round((d['people'] * d['minutes_saved']).sum() / d['people'].sum(), 2)\nlosers = sorted(d.index[d['minutes_saved'] < 0])")
@code_t("harm")
def k_consent(rng):
    pur = ["research", "reminders"]; rows = []; days = rng.sample(range(1, 340), 14)
    for i in range(14): rows.append((f"P{rng.randint(1, 6)}", rng.choice(pur), rng.random() < .55, str(_d.date(2026, 1, 1) + _d.timedelta(days=days[i]))))
    rows += [("P7", "research", True, "2026-01-01"), ("P8", "research", True, "2026-02-01"), ("P8", "research", False, "2026-12-20")]; rng.shuffle(rows); w = rng.choice(pur)
    setup = PD + f"log = pd.DataFrame({rows}, columns=['patient', 'purpose', 'given', 'date'])"
    return task("k_consent", "The latest answer counts", f"Set `ok` to the sorted list of patients whose **latest** answer for the purpose `'{w}'` is yes. Patients without an answer for this purpose are not included.", setup, "ok = ",
                [["list(ok)", ev(setup, f"(lambda x: sorted(x.loc[x.groupby('patient').date.idxmax()].query('given').patient))(log[log.purpose == '{w}'])"), "ok is wrong."]], "sort_values('date').drop_duplicates('patient', keep='last')",
                f"x = log[log['purpose'] == '{w}'].sort_values('date').drop_duplicates('patient', keep='last')\nok = sorted(x[x['given']]['patient'])")
@code_t("harm")
def k_min(rng):
    n = 6; ages = [rng.randint(18, 89) for _ in range(n)]; pc = [str(rng.randint(10000, 49999)) for _ in range(n)]; w = [rng.randint(5, 90) for _ in range(n)]; d = rng.choice([2, 3]); s = rng.choice([10, 20])
    setup = PD + f"df = pd.DataFrame({{'name': {rng.sample(['Ana', 'Tom', 'Li', 'Omar', 'Ines', 'Lena', 'Raj'], n)}, 'age': {ages}, 'postcode': {pc}, 'waited': {w}}})"
    return task("k_min", "Keep only what is needed", f"Make `small`, a DataFrame with exactly three columns: `band` (the start of the {s}-year age band as a number, for example {47 // s * s} for age 47), `area` (the first {d} characters of the postcode) and `waited`.", setup, "small = ",
                [["sorted(small.columns)", ["area", "band", "waited"], "small has the wrong columns."], ["[int(v) for v in small['band']]", [a // s * s for a in ages], "band is wrong."], ["list(small['area'])", [p[:d] for p in pc], "area is wrong."], ["[int(v) for v in small['waited']]", w, "waited is wrong."]],
                f"df['age'] // {s} * {s} and df['postcode'].str[:{d}]", f"small = pd.DataFrame({{'band': df['age'] // {s} * {s}, 'area': df['postcode'].str[:{d}], 'waited': df['waited']}})")
@code_t("privacy")
def k_kl(rng):
    setup = groups(rng); g = "df.groupby(['age_band', 'area'])"
    return task("k_kl", "Measure k and l", "Group by `age_band` and `area`. Set `k` to the number of rows in the smallest group, and `l` to the smallest number of different diagnoses in any group.", setup, "k = \nl = ",
                [["int(k)", ev(setup, f"int({g}.size().min())"), "k is wrong."], ["int(l)", ev(setup, f"int({g}.diagnosis.nunique().min())"), "l is wrong."]], "g.size().min() and g['diagnosis'].nunique().min()", "g = df.groupby(['age_band', 'area'])\nk = g.size().min()\nl = g['diagnosis'].nunique().min()")
@code_t("privacy")
def k_suppress(rng):
    setup = groups(rng); k = rng.choice([3, 4, 5]); s = "df.groupby(['age_band', 'area'])['area'].transform('size')"
    return task("k_suppress", "Remove the rows that stand out", f"Set `safe` to the rows of `df` whose group (by `age_band` and `area`) has at least {k} rows. Set `lost` to the percentage of rows that were removed, rounded to 1.", setup, "safe = \nlost = ",
                [["sorted(int(i) for i in safe.index)", ev(setup, f"[int(i) for i in df.index[{s} >= {k}]]"), "safe is wrong."], ["float(lost)", ev(setup, f"float(round(({s} < {k}).mean() * 100, 1))"), "lost is wrong."]], "df.groupby([...])['area'].transform('size')",
                f"size = df.groupby(['age_band', 'area'])['area'].transform('size')\nsafe = df[size >= {k}]\nlost = round((size < {k}).mean() * 100, 1)")
@code_t("privacy")
def k_link(rng):
    names = rng.sample(["Ana", "Bruno", "Clara", "Dev", "Emma", "Farid", "Grace"], 5); key = rng.sample([(p, y) for p in (104, 107, 211) for y in (1951, 1964, 1988, 1990)], 5); ill = ["flu", "asthma", "cancer", "diabetes", "HIV"]
    h = [(p, y, rng.choice(ill)) for p, y in key[:3]] + [(*key[3], rng.choice(ill)), (*key[3], rng.choice(ill))] + [(213, 1977, "flu")]; c = [(n, p, y) for n, (p, y) in zip(names, key)]; rng.shuffle(h); rng.shuffle(c)
    setup = PD + f"hospital = pd.DataFrame({h}, columns=['postcode', 'born', 'diagnosis'])\nclub = pd.DataFrame({c}, columns=['name', 'postcode', 'born'])"
    e = "(lambda m: {r.name_: r.diagnosis for r in m.rename(columns={'name': 'name_'}).itertuples()})((lambda x: x[x.groupby('name').name.transform('size') == 1])(club.merge(hospital, on=['postcode', 'born'])))"
    return task("k_link", "Test a linking attack", "Join the two lists on `postcode` and `born`. Set `known` to a dictionary from name to diagnosis, only for club members who match **exactly one** hospital row.", setup, "known = ",
                [["dict(known)", ev(setup, e), "known is wrong: leave out names with several matches or none."]], "m = club.merge(hospital, on=['postcode', 'born'])", "m = club.merge(hospital, on=['postcode', 'born'])\nm = m[m.groupby('name')['name'].transform('size') == 1]\nknown = dict(zip(m['name'], m['diagnosis']))")
@code_t("noise")
def k_diff(rng):
    n = rng.randint(6, 10); pay = [rng.randrange(2400, 4000, 100) for _ in range(n)]; x = rng.randrange(4500, 8000, 100); a, b = sum(pay) + x, sum(pay)
    setup = f"n_before, mean_before = {n + 1}, {a / (n + 1)!r}\nn_after, mean_after = {n}, {b / n!r}     # one person left"
    return task("k_diff", "A differencing attack", "Two reports give the number of people and their average pay. Between them, one person left and nothing else changed. Set `pay` to the pay of that person, rounded to a whole number.", setup, "pay = ", [["round(pay)", x, "pay is wrong: subtract the two totals."]], "total = number * mean", "pay = round(n_before * mean_before - n_after * mean_after)")
@code_t("noise")
def k_rr(rng):
    p = rng.choice([.5, .6, .7, .8]); n = rng.choice([200, 300, 400]); y = rng.randint(int(n * ((1 - p) / 2 + .05)), int(n * .55)); q = 1 - p
    setup = f"n, yes = {n}, {y}\np_truth = {p}"
    return task("k_rr", "Estimate through the noise", "Each person tells the truth with probability `p_truth`. Otherwise a fair coin decides between yes and no. So yes rate = p_truth × true rate + (1 − p_truth) × 0.5. Set `estimate` to the estimated true rate, rounded to 3.", setup, "estimate = ",
                [["float(estimate)", ev(setup, "round((yes / n - (1 - p_truth) * 0.5) / p_truth, 3)"), "estimate is wrong."]], "solve the equation for the true rate", "estimate = round((yes / n - (1 - p_truth) * 0.5) / p_truth, 3)")
@code_t("noise")
def k_budget(rng):
    tot = rng.choice([100, 150, 200]); q = [rng.choice([10, 20, 25, 30, 40, 50]) for _ in range(9)]; left = tot; ok = []
    for i, e in enumerate(q):
        if e <= left: ok.append(i); left -= e
    return task("k_budget", "Keep the privacy budget", "The epsilons are given in hundredths, so 25 means 0.25. Go through `requests` in order. Answer a request if its epsilon still fits in what is left of `budget`; otherwise refuse it and go on with the next one. Set `answered` to the list of positions of the answered requests and `left` to what remains.", f"budget = {tot}\nrequests = {q}", "answered = \nleft = ",
                [["list(answered)", ok, "answered is wrong."], ["int(left)", left, "left is wrong."]], "loop with enumerate and subtract from left", "answered, left = [], budget\nfor i, e in enumerate(requests):\n    if e <= left:\n        answered.append(i)\n        left -= e")
@code_t("fairness")
def k_select(rng):
    setup = model(rng); r = "t.groupby('group').chosen.mean()"
    return task("k_select", "Selection rates and their ratio", "Set `rates` to a dictionary from group to its selection rate, rounded to 3. Set `ratio` to the lowest rate ÷ the highest rate, from the unrounded rates, rounded to 3. Set `look_closer` to True if the unrounded ratio is below 0.8.", setup, "rates = \nratio = \nlook_closer = ",
                [["{k: float(v) for k, v in rates.items()}", ev(setup, f"{{k: float(round(v, 3)) for k, v in {r}.items()}}"), "rates is wrong."], ["float(ratio)", ev(setup, f"float(round({r}.min() / {r}.max(), 3))"), "ratio is wrong."], ["bool(look_closer)", ev(setup, f"bool({r}.min() / {r}.max() < 0.8)"), "look_closer is wrong."]],
                "t.groupby('group')['chosen'].mean()", "r = t.groupby('group')['chosen'].mean()\nrates = r.round(3).to_dict()\nratio = round(r.min() / r.max(), 3)\nlook_closer = r.min() / r.max() < 0.8")
@code_t("fairness")
def k_errors(rng):
    setup = model(rng); f = lambda c, v, m: f"{{k: float(round(v, 3)) for k, v in t[t.{c} == {v}].groupby('group').{m}.mean().items()}}"
    return task("k_errors", "Three rates for each group", "Set `tpr` (share chosen among those in need), `fpr` (share chosen among those **not** in need) and `precision` (share in need among the chosen) to dictionaries from group to rate, rounded to 3.", setup, "tpr = \nfpr = \nprecision = ",
                [["{k: float(v) for k, v in tpr.items()}", ev(setup, f("need", 1, "chosen")), "tpr is wrong."], ["{k: float(v) for k, v in fpr.items()}", ev(setup, f("need", 0, "chosen")), "fpr is wrong."], ["{k: float(v) for k, v in precision.items()}", ev(setup, f("chosen", 1, "need")), "precision is wrong."]],
                "t[t['need'] == 1].groupby('group')['chosen'].mean()", "tpr = t[t['need'] == 1].groupby('group')['chosen'].mean().round(3).to_dict()\nfpr = t[t['need'] == 0].groupby('group')['chosen'].mean().round(3).to_dict()\nprecision = t[t['chosen'] == 1].groupby('group')['need'].mean().round(3).to_dict()")
@code_t("fairness")
def k_calib(rng):
    seed = rng.randint(1, 9999); d = rng.choice([.15, .2, .25]); lo = rng.choice([.3, .4]); hi = round(lo + .3, 1); w = rng.choice(["A", "B"])
    setup = PD + f"rng = np.random.default_rng({seed})\nt = pd.DataFrame({{'group': np.repeat(['A', 'B'], 200), 'score': rng.uniform(0.1, 0.75, 400).round(2)}})\nt['need'] = (rng.random(400) < t['score'] + {d} * (t['group'] == '{w}')).astype(int)"
    s = f"t[(t.score >= {lo}) & (t.score < {hi})].groupby('group')"
    return task("k_calib", "Does the score mean the same?", f"Use only people with a score of at least {lo} and below {hi}. Set `gap` to a dictionary from group to (share in need − mean score), rounded to 3. Set `too_low` to the group with the larger gap: its scores are too low compared with the other group.", setup, "gap = \ntoo_low = ",
                [["sorted(gap)", ["A", "B"], "gap needs one entry per group."], [f"[abs(float(gap[k]) - v) < 0.0011 for k, v in {ev(setup, f'{{k: float(v) for k, v in ({s}.need.mean() - {s}.score.mean()).items()}}')}.items()]", [True, True], "gap is wrong."], ["too_low", ev(setup, f"({s}.need.mean() - {s}.score.mean()).idxmax()"), "too_low is wrong."]], "g['need'].mean() - g['score'].mean() after groupby('group')",
                f"g = t[(t['score'] >= {lo}) & (t['score'] < {hi})].groupby('group')\nd = g['need'].mean() - g['score'].mean()\ngap = d.round(3).to_dict()\ntoo_low = d.idxmax()")
@code_t("governance")
def k_view(rng):
    cols = ["name", "phone", "diagnosis", "age", "salary"]; roles = rng.sample(["doctor", "reception", "analyst", "billing"], 3); r = {x: sorted(rng.sample(cols, rng.randint(1, 4))) for x in roles}; order = rng.sample(cols, 5); ask = roles + ["visitor"]; rng.shuffle(ask)
    return task("k_view", "Show only what the role may see", "Write `visible(role)`: return the list of names in `columns`, in the same order, that the role may see according to `rights`. A role that is not in `rights` sees nothing: return an empty list.", f"columns = {order}\nrights = {r}", "def visible(role):\n    pass",
                [[f"[visible(x) for x in {ask}]", [[c for c in order if c in r.get(x, [])] for x in ask], "visible is wrong."]], "rights.get(role, [])", "def visible(role):\n    allowed = rights.get(role, [])\n    return [c for c in columns if c in allowed]")
@code_t("governance")
def k_retain(rng):
    kinds = {"application": rng.choice([1, 2]), "visit log": rng.choice([5, 8]), "claim": rng.choice([6, 7])}; rows = []
    for i in range(8):
        k = rng.choice(list(kinds)); past = rng.random() < .6; y = 2026 - kinds[k] - (rng.randint(1, 3) if past else -1); rows.append((f"F{i + 1}", k, f"{y}-{rng.randint(1, 5):02}-{rng.randint(1, 28):02}", rng.random() < .3))
    rows += [("F9", "claim", f"{2025 - kinds['claim']}-03-01", False), ("F10", "claim", f"{2025 - kinds['claim']}-04-01", True)]; rng.shuffle(rows)
    setup = PD + f"files = pd.DataFrame({rows}, columns=['file', 'kind', 'created', 'hold'])\nfiles['created'] = pd.to_datetime(files['created'])\nkeep_years = {kinds}\ntoday = pd.Timestamp('2026-06-15')"
    return task("k_retain", "What may be deleted?", "The end date of a file is `created` plus the years in `keep_years` for its `kind` (use `pd.DateOffset(years=...)`). Set `delete` to the sorted list of names of files whose end date is before `today` and that have no `hold`.", setup, "delete = ",
                [["list(delete)", ev(setup, "sorted(f.file for f in files.itertuples() if f.created + pd.DateOffset(years=keep_years[f.kind]) < today and not f.hold)"), "delete is wrong."]], "loop with files.itertuples()", "delete = sorted(f.file for f in files.itertuples()\n                if f.created + pd.DateOffset(years=keep_years[f.kind]) < today and not f.hold)")
@code_t("governance")
def k_audit(rng):
    r = {"doctor": ["diagnosis", "phone"], "reception": ["phone"], "analyst": ["diagnosis"]}; lim = rng.choice([1000, 5000, 10000]); u = dict(zip(rng.sample(["Ines", "Omar", "Lena", "Raj", "Mia", "Paul"], 5), ["doctor", "reception", "analyst", "guest", "reception"])); rows = []
    for n, role in u.items():
        for _ in range(2): rows.append((n, role, rng.choice(["diagnosis", "phone"]), rng.choice([1, 12, 40, 300, lim, lim + rng.randint(1, 9000)])))
    rng.shuffle(rows); setup = PD + f"log = pd.DataFrame({rows}, columns=['user', 'role', 'column', 'rows'])\nrights = {r}"
    e = f"[int(i) for i, x in enumerate(log.itertuples()) if x.column not in rights.get(x.role, []) or x[4] > {lim}]"
    return task("k_audit", "Read the audit log", f"An entry needs a question if the role has no right to the column (a role that is not in `rights` has no rights at all), or if more than {lim:,} rows were read. Set `check` to the list of index labels of these entries, in the order of the log.", setup, "check = ",
                [["[int(i) for i in check]", ev(setup, e), "check is wrong."]], "rights.get(role, [])", f"bad = [c not in rights.get(r, []) or n > {lim} for r, c, n in zip(log['role'], log['column'], log['rows'])]\ncheck = log.index[bad].tolist()")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
