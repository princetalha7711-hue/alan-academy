# Data Science lesson 16 (healthcare analytics): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m
import datetime as _dt

PD = "import math\nimport numpy as np\nimport pandas as pd\nfrom scipy import stats\n"
def ev(setup, expr): return eval(run(setup, expr))
def day(d): return f"{d.day} {d:%B}"
def date(rng): return _dt.date(2026, 1, 1) + _dt.timedelta(rng.randint(0, 240))
def km_data(rng, n):
    """distinct-looking follow-up times with some censored patients; S never lands exactly on 0.5."""
    while True:
        t = sorted(rng.randint(1, 20) for _ in range(n)); e = [rng.random() < .65 for _ in range(n)]
        s, seen = 1.0, []
        for u in sorted({a for a, b in zip(t, e) if b}):
            s *= 1 - sum(a == u and b for a, b in zip(t, e)) / sum(a >= u for a in t); seen.append(s)
        if 3 <= sum(e) <= n - 2 and seen[-1] < .5 and all(abs(v - .5) > .01 for v in seen): break
    z = list(zip(t, e)); rng.shuffle(z); return [a for a, b in z], [b for a, b in z]
HOSP = ["Hillview", "Lakeside", "Oakwood", "Central", "Riverside", "Northgate"]

# ---------------- multiple choice ----------------
@mcq_t("data")
def m_gap(rng):
    kind = rng.choice(["yes", "late", "planned", "transfer"]); d = date(rng); g = {"yes": rng.randint(2, 29), "late": rng.randint(33, 55), "planned": rng.randint(5, 25), "transfer": 0}[kind]; n = d + _dt.timedelta(g)
    o = {"yes": "It counts as a readmission", "late": "No readmission: the gap is too long", "planned": "No readmission: the stay was planned", "transfer": "The first stay is left out: it is a transfer"}
    return finish(rng, "m_gap", f"A patient leaves on {day(d)}. The next stay starts on {day(n)} and was {'planned' if kind == 'planned' else 'not planned'}. What does this lesson's 30-day rule say?", "", o[kind], [v for k, v in o.items() if k != kind],
                  f"The gap is {g} days. A readmission is an unplanned next stay after 1 to 30 days; a gap of 0 days is a transfer.")
@mcq_t("data")
def m_index(rng):
    good = rng.choice(["The patient went home alive two months before the data ends", "The patient went home alive in January; the data ends in December"])
    bad = ["The patient died on the last day of the stay", "The patient was moved to another hospital on the day of discharge", "The patient went home alive nine days before the data ends", "The patient has not been discharged yet"]
    return finish(rng, "m_index", "Which stay can be an **index stay** for a 30-day readmission rate?", "", good, rng.sample(bad, 3), "The patient must go home alive, and 30 days of follow-up must be complete.")
@mcq_t("data")
def m_follow(rng):
    e = _dt.date(2026, rng.randint(3, 12), rng.randint(5, 28)); a = e - _dt.timedelta(30)
    return finish(rng, "m_follow", f"The data ends on {day(e)}. Which is the last discharge date with a complete follow-up of 30 days?", "", day(a), [day(e), day(a + _dt.timedelta(rng.randint(8, 16))), day(a + _dt.timedelta(rng.randint(3, 6)))], f"{day(a)} + 30 days = {day(e)}. Later discharges are not followed for long enough.")
@mcq_t("data")
def m_feature(rng):
    out = rng.choice(["readmission after discharge", "falls after discharge", "death within a year of discharge"])
    good = rng.choice(["Number of stays in the year before admission", "Age on the day of discharge", "Diabetes recorded two years earlier"])
    return finish(rng, "m_feature", f"You study {out}. Which column may describe the patient at the start?", "", good, ["Number of clinic visits in the month after discharge", "A drug that was started three weeks after discharge", "Total cost of care in the 90 days after discharge"], "Patient features come from before or at the index date. The other columns look into the follow-up.")
@mcq_t("data")
def m_rows(rng):
    p = rng.randint(200, 900); s = p + rng.randint(50, 300)
    return finish(rng, "m_rows", f"A table has {s} rows, one per hospital stay, and {p} different patient numbers. Which sentence is right?", "", f"{p} patients had {s} stays", [f"{s} patients had {p} stays", f"{s} patients had one stay each", f"{s - p} patients had more than one stay each, and {p} had one"], "One row is a stay. Different patient numbers count the people. The difference does not tell how many people came more than once.")
@mcq_t("rates")
def m_which(rng):
    q, a = rng.choice([("How many places does our diabetes clinic need now?", "Prevalence"), ("How many people live with asthma today?", "Prevalence"), ("Does the new vaccine prevent new infections?", "Incidence"), ("Do smokers get heart disease more often than others?", "Incidence"), ("How many beds for people with dementia does the region need this year?", "Prevalence"), ("What share of our patients has high blood pressure today?", "Prevalence"), ("Did the clean-water project lead to fewer new cases of cholera?", "Incidence"), ("How fast is the flu spreading this month?", "Incidence")])
    return finish(rng, "m_which", f"Which measure answers this question best? *“{q}”*", "", a, [x for x in ["Prevalence", "Incidence"] if x != a] + ["Sensitivity", "Median survival time"], "Prevalence counts people who have the condition now. Incidence counts new cases.")
@mcq_t("rates")
def m_inc(rng):
    n = rng.choice([2000, 5000, 8000]); have = n // rng.choice([5, 10, 4]); new = round((n - have) * rng.choice([.01, .02, .03])); r = new / (n - have) * 100
    return finish(rng, "m_inc", f"{n:,} people live in a district. {have:,} have the disease on 1 January, and {new} others get it during the year. What is the incidence in the year?", "", f"{r:.2f}%", [f"{new / n * 100:.2f}%", f"{(have + new) / n * 100:.2f}%", f"{have / n * 100:.2f}%"], f"{new} new cases ÷ {n - have:,} people who could still get it.")
@mcq_t("rates")
def m_pt(rng):
    c = rng.randint(4, 18); t = rng.choice([1500, 2500, 4000, 6000]); u = rng.choice(["patient-days", "person-years"]); r = c / t * 1000
    return finish(rng, "m_pt", f"{c} new cases were seen in {t:,} {u}. What is the rate per 1,000 {u}?", "", f"{r:.2f}", [f"{r / 10:.2f}", f"{t / c / 1000 + (3 if abs(t / c / 1000 - r) < .02 else 0):.2f}", f"{r * 10:.2f}"], f"{c} ÷ {t:,} × 1,000.")
@mcq_t("rates")
def m_std(rng):
    a, b = rng.sample(["Seaside", "Newtown", "Hill", "Port", "Lake"], 2); c1, c2 = rng.randint(11, 16), rng.randint(5, 8); s1 = rng.randint(6, 8); s2 = rng.randint(9, 11)
    return finish(rng, "m_std", f"Heart stays per 1,000 people: {a} {c1}, {b} {c2}. After age standardisation: {a} {s1}, {b} {s2}. What is the best explanation?", "", f"{a} has older people, but less risk at the same ages", [f"{a} has younger people and more risk at the same ages", f"{b} has older people and less risk at the same ages", "The standard population was wrong, because the order must not change"], "The crude rate mixes age and risk. With equal ages the order turned round.")
@mcq_t("rates")
def m_flow(rng):
    q, a = rng.choice([("a drug that keeps patients alive longer without curing them", "Prevalence rises, incidence stays"), ("a drug that cures the disease faster", "Prevalence falls, incidence stays")])
    d, n = rng.choice(["asthma", "diabetes", "epilepsy", "arthritis", "kidney disease"]), rng.randint(2, 9)
    return finish(rng, "m_flow", f"Each year {n} in 1,000 people get {d}, and this does not change. Doctors start to use **{q}**. What do you expect?", "", a, [x for x in ["Prevalence rises, incidence stays", "Prevalence falls, incidence stays", "Prevalence stays, incidence rises", "Prevalence stays, incidence falls"] if x != a], "Prevalence ≈ incidence × duration. The drug changes the duration, not the number of new cases.")
@mcq_t("diagnostic")
def m_sens(rng):
    tp, fn, fp, tn = rng.randint(40, 95), rng.randint(5, 35), rng.randint(20, 90), rng.randint(150, 700)
    d = {"sensitivity": (tp / (tp + fn), f"{tp} / ({tp} + {fn})"), "specificity": (tn / (tn + fp), f"{tn} / ({tn} + {fp})"), "positive predictive value": (tp / (tp + fp), f"{tp} / ({tp} + {fp})"), "negative predictive value": (tn / (tn + fn), f"{tn} / ({tn} + {fn})")}
    k = rng.choice(list(d)); return finish(rng, "m_sens", f"TP = {tp}, FN = {fn}, FP = {fp}, TN = {tn}. What is the **{k}**?", "", f"{d[k][0] * 100:.1f}%", [f"{v[0] * 100:.1f}%" for n, v in d.items() if n != k] + [f"{(tp + tn) / (tp + fn + fp + tn) * 100:.1f}%"], f"{k.capitalize()} = {d[k][1]}.")
@mcq_t("diagnostic")
def m_ppv(rng):
    n = 10_000; prev = rng.choice([1, 2, 5]); se, sp = rng.choice([80, 90, 95]), rng.choice([90, 95, 98]); ill = n * prev // 100; tp, fp = ill * se / 100, (n - ill) * (100 - sp) / 100
    return finish(rng, "m_ppv", f"A test has sensitivity {se}% and specificity {sp}%. In a population, {prev}% are ill. About what share of the positive tests is ill?", "", f"{tp / (tp + fp) * 100:.0f}%", [f"{se}%", f"{sp + (1 if sp == se else 0)}%", f"{prev}%"], f"Of {n:,} people: {tp:.0f} true and {fp:.0f} false positives. {tp:.0f} / {tp + fp:.0f}.")
@mcq_t("diagnostic")
def m_words(rng):
    q, a = rng.choice([(f"Of the people with the disease, {rng.randint(70, 98)}% test positive", "Sensitivity"), (f"Of the people without the disease, {rng.randint(70, 98)}% test negative", "Specificity"), (f"Of the people with a positive test, {rng.randint(8, 80)}% have the disease", "Positive predictive value"), (f"Of the people with a negative test, {rng.randint(85, 99)}% are healthy", "Negative predictive value")])
    return finish(rng, "m_words", f"*“{q}.”* Which measure is this?", "", a, [x for x in ["Sensitivity", "Specificity", "Positive predictive value", "Negative predictive value"] if x != a], "Look at the group named first: it is the bottom number.")
@mcq_t("diagnostic")
def m_move(rng):
    up = rng.random() < .5; a, b = "Fewer false alarms, more missed cases", "More false alarms, fewer missed cases"
    x = rng.choice([20, 35, 50, 80, 120]); y = x + rng.choice([5, 10, 15]) * (1 if up else -1); w = rng.choice(["blood test", "risk score", "breath test"])
    return finish(rng, "m_move", f"High values of a {w} point to disease. You change the threshold for a positive result from {x} to {y}. What do you expect?", "", a if up else b, [b if up else a, "Fewer false alarms, fewer missed cases", "The same errors, but a higher AUC"], "A threshold trades one error for the other. The AUC belongs to the whole curve and does not move.")
@mcq_t("diagnostic")
def m_cost(rng):
    al, ms = rng.choice([(100, 900), (50, 950), (200, 800), (300, 700), (600, 400), (100, 1900), (400, 1600)]); p = al / (al + ms) * 100
    return finish(rng, "m_cost", f"A false alarm costs {al} and a missed case costs {ms:,}. From which probability of disease should you act?", "", f"{p:g}%", [f"{100 - p:g}%", "50%", f"{p / 2:g}%"], f"{al} / ({al} + {ms:,}) = {p / 100:g}.")
@mcq_t("survival")
def m_step(rng):
    s = rng.choice([.9, .8, .75, .6]); n = rng.choice([8, 10, 12, 20, 25]); d = rng.randint(1, 3); r = s * (1 - d / n)
    return finish(rng, "m_step", f"The survival curve is at {s}. At the next event time {n} patients are at risk and {d} {'has' if d == 1 else 'have'} the event. What is the new value?", "", f"{r:.3f}", [f"{s - d / n:.3f}", f"{1 - d / n:.3f}", f"{s * d / n:.3f}"], f"{s} × (1 − {d}/{n}).")
@mcq_t("survival")
def m_cens(rng):
    m = rng.randint(3, 20); c, a = rng.choice([(f"was still well when the study ended in month {m}", "Censored at the last visit"), (f"moved to another country in month {m} and was well until then", "Censored at the last visit"), (f"had a relapse in month {m}", f"An event in month {m}")])
    return finish(rng, "m_cens", f"You study the time to relapse. A patient **{c}**. How do you record this?", "", a, [x for x in ["Censored at the last visit", f"An event in month {m}"] if x != a] + ["Remove the patient from the data", "A relapse on the last day of the study"], "A patient without an event counts as at risk until last seen. Removing such patients makes the time look too short.")
@mcq_t("survival")
def m_median(rng):
    t = sorted(rng.sample(range(2, 30), 4)); s = [round(rng.uniform(.82, .93), 2), round(rng.uniform(.55, .7), 2), round(rng.uniform(.35, .48), 2), round(rng.uniform(.1, .3), 2)]
    return finish(rng, "m_median", "A survival curve steps down to these values. What is the median time?", "\n".join(f"month {a:2}: S = {b}" for a, b in zip(t, s)), f"{t[2]} months", [f"{t[1]} months", f"{t[3]} months", f"{t[0]} months"], f"The median is the first time at which S is 0.5 or less: month {t[2]}.")
@mcq_t("survival")
def m_hr(rng):
    h = rng.choice([.5, .6, .7, .8]); ev_ = rng.choice(["relapse", "infection", "second heart attack"]); p = round((1 - h) * 100)
    return finish(rng, "m_hr", f"A new treatment has a hazard ratio of {h} for {ev_}. What does it mean?", "", f"At any moment, {p}% less risk for those still at risk", [f"{p}% fewer patients have the event by the end", f"The time until the event is {p}% longer for each patient", f"{h:.0%} of the patients never have the event during the study"], "The hazard is the risk right now among those still at risk. It is not the share of patients.")
@mcq_t("survival")
def m_bias(rng):
    k, n = rng.choice(["relapse", "infection", "second stroke"]), rng.randint(15, 60); w, a = rng.choice([("Patients who feel very ill stop coming to the check-ups", "Too good"), ("Patients who feel fully healthy stop coming to the check-ups", "Too bad")])
    return finish(rng, "m_bias", f"A study of the time to {k}: {n} patients leave early. {w} and are censored. How does the survival curve look compared with the truth?", "", a, [x for x in ["Too good", "Too bad"] if x != a] + ["Correct", "Flat at 100%"], "Kaplan-Meier assumes that patients who left would do as well as those who stayed.")
@mcq_t("risk")
def m_nnt(rng):
    n = 1000; b, d = rng.choice([(100, 30), (80, 30), (200, 60), (150, 40), (60, 15), (90, 35), (120, 70)]); a = b - d; k = _m.ceil(n / d)
    return finish(rng, "m_nnt", f"A treatment lowers a risk from {b / 10:g}% to {a / 10:g}%. What is the number needed to treat, rounded up?", "", f"{k}", [f"{_m.ceil(b / d)}", f"{_m.ceil(n / b)}", f"{_m.ceil(d / 10) + (100 if _m.ceil(d / 10) in (k, _m.ceil(b / d), _m.ceil(n / b)) else 0)}"], f"1 / ({b / n:g} − {a / n:g}) = {n / d:.1f}, rounded up.")
@mcq_t("risk")
def m_or(rng):
    common = rng.random() < .5; p = rng.choice([(60, 80), (50, 75), (45, 70)]) if common else rng.choice([(1, 2), (2, 3), (1, 3)])
    return finish(rng, "m_or", f"The risks in two groups are {p[0]}% and {p[1]}%. How does the odds ratio compare with the risk ratio?", "", "It is much further from 1" if common else "It is almost the same", ["It is almost the same" if common else "It is much further from 1", "It is exactly the same", "It is closer to 1"], f"RR = {p[0] / p[1]:.2f}, OR = {(p[0] / (100 - p[0])) / (p[1] / (100 - p[1])):.2f}. They agree only when the outcome is rare.")
@mcq_t("risk")
def m_oe(rng):
    e = rng.choice([40, 50, 80, 100, 200]); r = rng.choice([.7, .8, .9, 1.1, 1.2, 1.3]); o = round(e * r); p = round(abs(r - 1) * 100)
    return finish(rng, "m_oe", f"A hospital has {o} readmissions and {e} were expected for its patients. How do you read this?", "", f"{p}% {'more' if r > 1 else 'fewer'} than expected", [f"{p}% {'fewer' if r > 1 else 'more'} than expected", f"{o / (o + e) * 100:.0f}% of the patients came back", f"{abs(o - e)}{'%' if abs(o - e) != p else ' percentage points'} above the best hospital in the whole group"], f"O/E = {o} / {e} = {r}.")
@mcq_t("risk")
def m_small(rng):
    n = rng.randint(15, 40)
    return finish(rng, "m_small", f"In a league table of {n} hospitals, the top three and the bottom three are all very small. What do you conclude first?", "", "Small numbers vary more by chance", ["Small hospitals are either very good or very bad", "Large hospitals hide their results", "The small hospitals should be closed, since their quality is not stable"], "With few patients, one or two cases move the rate a lot. Use a funnel plot or intervals.")
@mcq_t("risk")
def m_adjust(rng):
    good = rng.choice(["An infection caught during the stay", "A fall on the ward during the stay", "A second operation to correct an error"])
    return finish(rng, "m_adjust", "You compare how well hospitals treat hip fractures. Which column should **not** be used for risk adjustment?", "", good, rng.sample(["The age of the patient at arrival", "Heart disease recorded before the fracture", "The need for a wheelchair before the fracture happened", "Kidney disease recorded in the year before the stay"], 3), "It happened under the hospital's care, so it is part of the result.")
@mcq_t("risk")
def m_hide(rng):
    v = [rng.randint(20, 90) for _ in range(2)]; h = rng.randint(1, 4); n = rng.sample(HOSP, 3)
    return finish(rng, "m_hide", f"A published table shows {n[0]} {v[0]}, {n[1]} {v[1]}, {n[2]} “below 5” and the total {sum(v) + h}. What is the problem?", "", f"Anyone can work out that {n[2]} had {h}", ["None, the small count is hidden", "The total must be larger than 100 to be published", f"The numbers of {n[0]} and {n[1]} show the names of single patients"], f"{sum(v) + h} − {v[0]} − {v[1]} = {h}. Hide a second cell or leave out the total.")

# ---------------- coding ----------------
@code_t("data")
def k_codes(rng):
    pre, name = rng.choice([("I50", "heart failure"), ("E11", "type 2 diabetes"), ("J44", "chronic lung disease")]); other = [c for c in ["I50", "E11", "J44", "I10"] if c != pre]
    def form(c): d = str(rng.randint(0, 9)); return rng.choice([f"{c}.{d}", f"{c}{d}", f"{c.lower()}.{d}", f"{c.lower()}{d}"])
    k = rng.randint(4, 5); c = [form(pre) for _ in range(k)] + [form(rng.choice(other)) for _ in range(9 - k)]; c[0] = pre.lower() + "9"; c[1] = pre + ".1"; pt = [f"P{rng.randint(1, 6)}" for _ in range(9)]; pt[1] = pt[0]; o = list(range(9)); rng.shuffle(o)
    setup = PD + f"stays = pd.DataFrame({{'patient': {[pt[i] for i in o]}, 'code': {[c[i] for i in o]}}})"; f = f"stays[stays.code.str.upper().str.replace('.', '', regex=False).str.startswith('{pre}')]"
    return task("k_codes", "Stays or patients?", f"Codes that start with {pre} mean {name}, but they are written with and without a dot and in small or capital letters. Set `n_stays` to the number of {name} stays and `n_patients` to the number of different patients with such a stay.", setup, "n_stays = \nn_patients = ",
                [["int(n_stays)", ev(setup, f"len({f})"), "n_stays is wrong."], ["int(n_patients)", ev(setup, f"{f}.patient.nunique()"), "n_patients is wrong: count different patients."]], ".str.upper() makes the letters equal; .str.startswith(...) finds the codes",
                f"hit = stays['code'].str.upper().str.startswith('{pre}')\nn_stays = int(hit.sum())\nn_patients = stays.loc[hit, 'patient'].nunique()")
@code_t("data")
def k_gap(rng):
    rows = []; d0 = _dt.date(2026, 1, 1)
    for p in ("P1", "P2", "P3"):
        d = d0 + _dt.timedelta(rng.randint(0, 20))
        for g in rng.sample([3, 12, 25, 30, 31, 44, 60], rng.randint(2, 3)) + [0]:
            e = d + _dt.timedelta(rng.randint(1, 8)); rows.append((p, str(d), str(e))); d = e + _dt.timedelta(g)
    rng.shuffle(rows); setup = PD + f"s = pd.DataFrame({rows}, columns=['patient', 'admit', 'discharge'])\ns['admit'], s['discharge'] = pd.to_datetime(s['admit']), pd.to_datetime(s['discharge'])"
    e = "(lambda t: (t.groupby('patient')['admit'].shift(-1) - t['discharge']).dt.days)(s.sort_values(['patient', 'admit']))"
    return task("k_gap", "Days until the next stay", "Sort the stays by patient and admission date. Set `gaps` to the list of days from each discharge to the **same patient's** next admission, in that order, leaving out each patient's last stay. Set `back` to how many of these gaps are 1 to 30 days.", setup, "gaps = \nback = ",
                [["[int(v) for v in gaps]", ev(setup, f"[int(v) for v in {e}.dropna()]"), "gaps is wrong: check the order and use shift within each patient."], ["int(back)", ev(setup, f"int({e}.between(1, 30).sum())"), "back is wrong."]], "s.groupby('patient')['admit'].shift(-1)",
                "s = s.sort_values(['patient', 'admit'])\ng = (s.groupby('patient')['admit'].shift(-1) - s['discharge']).dt.days\ngaps = [int(v) for v in g.dropna()]\nback = int(g.between(1, 30).sum())")
@code_t("data")
def k_follow(rng):
    end = _dt.date(2026, rng.randint(6, 9), rng.randint(5, 25)); off = [30, 31, 29] + [rng.randint(0, 90) for _ in range(6)]; rng.shuffle(off); died = [rng.random() < .25 for _ in off]; died[off.index(30)] = False
    setup = PD + f"s = pd.DataFrame({{'stay': {[f'S{i}' for i in range(1, 10)]}, 'discharge': pd.to_datetime({[str(end - _dt.timedelta(x)) for x in off]}), 'died': {died}}})\nend = pd.Timestamp('{end}')"
    return task("k_follow", "Who can be followed?", "Set `usable` to the list of names of the stays where the patient did **not** die and discharge + 30 days is not later than `end`, in the order of the table.", setup, "usable = ",
                [["list(usable)", ev(setup, "s[~s.died & (s.discharge + pd.Timedelta(days=30) <= end)].stay.tolist()"), "usable is wrong: day 30 may fall exactly on the last day of the data."]], "s['discharge'] + pd.Timedelta(days=30) <= end",
                "ok = ~s['died'] & (s['discharge'] + pd.Timedelta(days=30) <= end)\nusable = s.loc[ok, 'stay'].tolist()")
@code_t("rates")
def k_prev(rng):
    n = rng.randint(12, 16); y = [rng.choice([None, None, None, 2023, 2024, 2025, 2026, 2026]) for _ in range(n)]; y[0], y[1], y[2] = 2024, 2026, None; rng.shuffle(y)
    setup = PD + f"year = pd.Series({y}, dtype='float')      # year of diagnosis, empty if never diagnosed"
    return task("k_prev", "Prevalence and incidence", "Everyone in the table was alive and in the town for all of 2026. Set `prevalence` to the percentage who already had the disease when 2026 began (diagnosed before 2026). Set `incidence` to the percentage of the people still at risk who were diagnosed in 2026. Round both to 2.", setup, "prevalence = \nincidence = ",
                [["float(prevalence)", ev(setup, "float(round((year < 2026).sum() / len(year) * 100, 2))"), "prevalence is wrong."], ["float(incidence)", ev(setup, "float(round((year == 2026).sum() / (len(year) - (year < 2026).sum()) * 100, 2))"), "incidence is wrong: leave out those who already had it."]], "at_risk = len(year) - had",
                "had = int((year < 2026).sum())\nprevalence = round(had / len(year) * 100, 2)\nincidence = round(int((year == 2026).sum()) / (len(year) - had) * 100, 2)")
@code_t("rates")
def k_rate(rng):
    n = rng.randint(7, 10); w = [rng.choice(["ICU", "Surgery"]) for _ in range(n)]; w[0], w[1] = "ICU", "Surgery"; d = [rng.randint(2, 30) for _ in range(n)]; i = [int(rng.random() < .4) for _ in range(n)]; i[0] = i[1] = 1
    setup = PD + f"df = pd.DataFrame({{'ward': {w}, 'days': {d}, 'infection': {i}}})"
    return task("k_rate", "Infections per 1,000 patient-days", "`days` is how long each patient was observed before an infection or discharge. Set `rates` to a dictionary from ward to infections ÷ patient-days × 1,000, rounded to 1.", setup, "rates = ",
                [["{k: float(v) for k, v in rates.items()}", ev(setup, "{k: float(round(g.infection.sum() / g.days.sum() * 1000, 1)) for k, g in df.groupby('ward')}"), "rates is wrong: divide the sum of infections by the sum of days."]], "t = df.groupby('ward')[['days', 'infection']].sum()",
                "t = df.groupby('ward')[['days', 'infection']].sum()\nrates = {k: float(round(v, 1)) for k, v in (t['infection'] / t['days'] * 1000).items()}")
@code_t("rates")
def k_std(rng):
    p = [rng.randrange(1000, 9000, 500) for _ in range(3)]; c = [round(p[0] * rng.uniform(.001, .003)), round(p[1] * rng.uniform(.004, .009)), round(p[2] * rng.uniform(.015, .03))]; w = rng.choice([[.4, .35, .25], [.5, .3, .2], [.45, .35, .2]])
    setup = PD + f"t = pd.DataFrame({{'people': {p}, 'cases': {c}, 'standard': {w}}}, index=['under 50', '50 to 69', '70+'])"
    return task("k_std", "Crude and standardised", "Set `crude` to all cases ÷ all people and `fair` to the age-standardised rate (each age group's rate × its `standard` share, added up). Give both per 1,000 people, rounded to 2.", setup, "crude = \nfair = ",
                [["float(crude)", ev(setup, "float(round(t.cases.sum() / t.people.sum() * 1000, 2))"), "crude is wrong."], ["float(fair)", ev(setup, "float(round((t.cases / t.people * t.standard).sum() * 1000, 2))"), "fair is wrong."]], "(t['cases'] / t['people'] * t['standard']).sum()",
                "crude = round(t['cases'].sum() / t['people'].sum() * 1000, 2)\nfair = round((t['cases'] / t['people'] * t['standard']).sum() * 1000, 2)")
@code_t("diagnostic")
def k_2x2(rng):
    n = rng.randint(14, 20); ill = [i < rng.randint(5, 7) for i in range(n)]; pos = [rng.random() < (.8 if x else .3) for x in ill]; ill[:2], pos[:2] = [True, True], [True, False]; ill[-2:], pos[-2:] = [False, False], [True, False]; o = list(range(n)); rng.shuffle(o)
    setup = PD + f"ill = np.array({[int(ill[i]) for i in o]})\npositive = np.array({[int(pos[i]) for i in o]})"
    return task("k_2x2", "Judge a test", "1 means yes. Set `sens`, `spec` and `ppv` to the sensitivity, the specificity and the positive predictive value, as proportions rounded to 3.", setup, "sens = \nspec = \nppv = ",
                [["float(sens)", ev(setup, "float(round(positive[ill == 1].mean(), 3))"), "sens is wrong: look only at the ill."], ["float(spec)", ev(setup, "float(round((positive[ill == 0] == 0).mean(), 3))"), "spec is wrong: look only at those who are not ill."], ["float(ppv)", ev(setup, "float(round(ill[positive == 1].mean(), 3))"), "ppv is wrong: look only at the positive tests."]],
                "positive[ill == 1].mean()", "sens = round(positive[ill == 1].mean(), 3)\nspec = round((positive[ill == 0] == 0).mean(), 3)\nppv = round(ill[positive == 1].mean(), 3)")
@code_t("diagnostic")
def k_ppv(rng):
    q = [(rng.choice([.8, .9, .95]), rng.choice([.9, .95, .99]), p) for p in (.01, rng.choice([.05, .1]), rng.choice([.3, .4]))]
    f = lambda a, b, p: round(a * p / (a * p + (1 - b) * (1 - p)), 3)
    return task("k_ppv", "The same test in different places", "Write `ppv(sens, spec, prev)`: the positive predictive value of a test, from its sensitivity, its specificity and the share of ill people, all as proportions. Round to 3.", "", "def ppv(sens, spec, prev):\n    pass",
                [[f"[float(ppv(*x)) for x in {q}]", [f(*x) for x in q], "ppv is wrong."]], "true positives: sens * prev; false positives: (1 - spec) * (1 - prev)", "def ppv(sens, spec, prev):\n    tp = sens * prev\n    fp = (1 - spec) * (1 - prev)\n    return round(tp / (tp + fp), 3)")
@code_t("diagnostic")
def k_cut(rng):
    h = [rng.randint(20, 65) for _ in range(12)]; s = [rng.randint(40, 90) for _ in range(6)]; ms, al = rng.choice([(1000, 150), (2000, 100), (300, 400), (500, 500)])
    setup = PD + f"healthy = np.array({h})\nill = np.array({s})\ncost_miss, cost_alarm = {ms}, {al}\nthresholds = [30, 40, 50, 60, 70, 80]"
    e = "{t: int((ill < t).sum() * cost_miss + (healthy >= t).sum() * cost_alarm) for t in thresholds}"
    return task("k_cut", "Choose the threshold by cost", "A value at or above the threshold is positive. Set `cost` to a dictionary from each threshold to missed cases × `cost_miss` + false alarms × `cost_alarm`. Set `best` to the threshold with the lowest cost; if there is a tie, take the lowest threshold.", setup, "cost = \nbest = ",
                [["{int(k): int(v) for k, v in cost.items()}", ev(setup, e), "cost is wrong."], ["int(best)", ev(setup, f"(lambda c: min(c, key=lambda t: (c[t], t)))({e})"), "best is wrong."]], "(ill < t).sum() counts the missed cases", f"cost = {e}\nbest = min(cost, key=cost.get)")
@code_t("survival")
def k_km(rng):
    t, e = km_data(rng, rng.randint(8, 10)); setup = PD + f"time = np.array({t})\nevent = np.array({e})      # False = censored"
    sol = "curve, s = {}, 1.0\nfor t in np.unique(time[event]):\n    s = s * (1 - ((time == t) & event).sum() / (time >= t).sum())\n    curve[int(t)] = float(round(s, 3))\nmedian = min(t for t, v in curve.items() if v <= 0.5)"
    return task("k_km", "Kaplan-Meier from the start", "Set `curve` to a dictionary from each time with an event to the Kaplan-Meier estimate after it, rounded to 3 (do not round in between). Set `median` to the first of these times at which the estimate is 0.5 or less.", setup, "curve = {}\nmedian = ",
                [["{int(k): float(v) for k, v in curve.items()}", ev(setup + "\n" + sol, "curve"), "curve is wrong: at risk means time >= t."], ["int(median)", ev(setup + "\n" + sol, "int(median)"), "median is wrong."]], "for t in np.unique(time[event]): at risk is (time >= t).sum()", sol)
@code_t("survival")
def k_naive(rng):
    t, e = km_data(rng, rng.randint(9, 12)); setup = PD + f"time = np.array({t})\nevent = np.array({e})      # False = censored"
    return task("k_naive", "Two wrong answers and a fair rate", "Set `only_events` to the median time of the patients with an event, and `all_times` to the median of all times. Then set `hazard` to events ÷ total observed time, rounded to 4.", setup, "only_events = \nall_times = \nhazard = ",
                [["float(only_events)", ev(setup, "float(np.median(time[event]))"), "only_events is wrong."], ["float(all_times)", ev(setup, "float(np.median(time))"), "all_times is wrong."], ["float(hazard)", ev(setup, "float(round(event.sum() / time.sum(), 4))"), "hazard is wrong: censored patients add their time too."]], "event.sum() / time.sum()", "only_events = np.median(time[event])\nall_times = np.median(time)\nhazard = round(event.sum() / time.sum(), 4)")
@code_t("survival")
def k_logrank(rng):
    (a, x), (b, y) = km_data(rng, 8), km_data(rng, 8); setup = PD + f"t1, e1 = np.array({a}), np.array({x})      # new treatment\nt0, e0 = np.array({b}), np.array({y})      # usual care"
    sol = "observed = int(e1.sum())\ntotal = 0.0\nfor t in np.unique(np.r_[t1[e1], t0[e0]]):\n    n1, n0 = (t1 >= t).sum(), (t0 >= t).sum()\n    d = ((t1 == t) & e1).sum() + ((t0 == t) & e0).sum()\n    total += d * n1 / (n1 + n0)\nexpected = float(round(total, 3))"
    return task("k_logrank", "Observed and expected events", "Set `observed` to the number of events in the new group. Set `expected` to the sum, over all times with an event in either group, of all events at that time × the new group's share of the patients at risk. Round `expected` to 3.", setup, "observed = \nexpected = ",
                [["int(observed)", ev(setup, "int(e1.sum())"), "observed is wrong."], ["float(expected)", ev(setup + "\n" + sol, "expected"), "expected is wrong."]], "np.unique(np.r_[t1[e1], t0[e0]]) gives all event times", sol)
@code_t("risk")
def k_effect(rng):
    while True:
        n1, n0 = rng.choice([400, 500, 800]), rng.choice([400, 500, 800]); a, c = rng.randint(20, 60), rng.randint(70, 160); x = 1 / (c / n0 - a / n1) if c / n0 > a / n1 else 0
        if x and abs(x - round(x)) > .02 and x < 200: break
    setup = PD + f"a, n1 = {a}, {n1}      # events and patients with the treatment\nc, n0 = {c}, {n0}      # events and patients without it"
    return task("k_effect", "Four ways to say one effect", "Set `rr` to the risk ratio (treated ÷ untreated) and `odds_ratio` to the odds ratio, both rounded to 3. Set `points` to the fall in risk in percentage points, rounded to 2, and `nnt` to the number needed to treat, rounded **up** to a whole number.", setup, "rr = \nodds_ratio = \npoints = \nnnt = ",
                [["float(rr)", ev(setup, "round((a / n1) / (c / n0), 3)"), "rr is wrong."], ["float(odds_ratio)", ev(setup, "round((a / (n1 - a)) / (c / (n0 - c)), 3)"), "odds_ratio is wrong: odds are p / (1 - p)."], ["float(points)", ev(setup, "round((c / n0 - a / n1) * 100, 2)"), "points is wrong."], ["int(nnt)", _m.ceil(x), "nnt is wrong: 1 ÷ the difference of the proportions, rounded up."]],
                "math.ceil rounds up", "p1, p0 = a / n1, c / n0\nrr = round(p1 / p0, 3)\nodds_ratio = round((a / (n1 - a)) / (c / (n0 - c)), 3)\npoints = round((p0 - p1) * 100, 2)\nnnt = math.ceil(1 / (p0 - p1))")
@code_t("risk")
def k_oe(rng):
    h = sorted(rng.sample(HOSP, 3)); rows = []
    for x in h:
        f = rng.uniform(.75, 1.3)
        for r, p in (("low", .05), ("high", .2)): n = rng.randrange(100, 900, 50); rows.append((x, r, n, round(n * p * f)))
    rng.shuffle(rows); setup = PD + f"df = pd.DataFrame({rows}, columns=['hospital', 'risk', 'stays', 'back'])"
    e = "(lambda g: (lambda d: (d.groupby('hospital')['back'].sum() / d.groupby('hospital')['e'].sum()))(df.assign(e=df.stays * df.risk.map(g.back / g.stays))))(df.groupby('risk')[['stays', 'back']].sum())"
    return task("k_oe", "Observed against expected", "For each risk group, work out the return rate of all hospitals together. A hospital's expected returns are its stays × these rates, added up. Set `oe` to a dictionary from hospital to observed ÷ expected, rounded to 3, and `worst` to the hospital with the highest ratio.", setup, "oe = \nworst = ",
                [["{k: float(v) for k, v in oe.items()}", ev(setup, f"{{k: float(round(v, 3)) for k, v in {e}.items()}}"), "oe is wrong."], ["worst", ev(setup, f"{e}.idxmax()"), "worst is wrong."]], "g = df.groupby('risk')[['stays', 'back']].sum(); df['risk'].map(g['back'] / g['stays'])",
                "g = df.groupby('risk')[['stays', 'back']].sum()\ndf['expected'] = df['stays'] * df['risk'].map(g['back'] / g['stays'])\nt = df.groupby('hospital')[['back', 'expected']].sum()\nr = t['back'] / t['expected']\noe = {k: float(round(v, 3)) for k, v in r.items()}\nworst = r.idxmax()")
@code_t("risk")
def k_hide(rng):
    n = rng.sample(HOSP, 5); lim = rng.choice([5, 10]); v = [rng.randint(1, lim - 1), 0, lim, rng.randint(12, 90), rng.randint(12, 90)]; rng.shuffle(v); setup = f"counts = {dict(zip(n, v))}\nlimit = {lim}"
    e = "{k: f'1 to {limit - 1}' if 1 <= v < limit else str(v) for k, v in counts.items()}"
    return task("k_hide", "Hide the small counts", "Set `shown` to a dictionary with the same keys. A count from 1 to `limit` − 1 becomes a text such as `\"1 to 4\"` (for a limit of 5). All other counts, also 0, become the number as a text. Set `leak` to the total of all counts minus the counts that are shown as numbers: what a reader could work out if you published the total.", setup, "shown = \nleak = ",
                [["dict(shown)", ev(setup, e), "shown is wrong."], ["int(leak)", ev(setup, "sum(v for v in counts.values() if 1 <= v < limit)"), "leak is wrong."]], "if 1 <= v < limit", f"shown = {e}\nleak = sum(counts.values()) - sum(v for v in counts.values() if not 1 <= v < limit)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
