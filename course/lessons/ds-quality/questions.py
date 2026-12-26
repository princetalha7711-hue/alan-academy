# Data Science lesson 2 (data quality and tidy data): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

PD = "import pandas as pd\nimport numpy as np\n"
SITES = ["north", "south", "east"]
NAMES = ["Ayesha Khan", "Bilal Ahmed", "Hina Raza", "Omar Farooq", "Sara Malik", "Zain Ali"]

def recs(rng, n=None, codes=True):
    n = n or rng.randint(7, 10)
    h = [round(rng.uniform(5.5, 11), 1) for _ in range(n)]
    if codes:
        for i in rng.sample(range(n), rng.randint(1, 3)): h[i] = rng.choice([0, -1])
    age = [rng.randint(20, 85) for _ in range(n)]
    for i in rng.sample(range(n), rng.randint(0, 2)): age[i] = rng.choice([0, 130, 999])
    return {"patient": [f"P{i + 1}" for i in range(n)], "site": [rng.choice(SITES[:2]) for _ in range(n)], "age": age, "hba1c": h}
def nan_list(xs): return [None if x != x else x for x in xs]

# ---------------- multiple choice ----------------
DIMS = [("12% of patients have no recorded weight", "completeness"), ("an HbA1c of 45%", "validity"), ("discharge date before admission date", "consistency"),
        ("the same customer registered three times", "uniqueness"), ("addresses last updated in 2019", "timeliness"), ("a weight in pounds typed into a kg field", "accuracy"),
        ("a country code 'PKN' that is not in the country list", "validity"), ("an order total that does not equal the sum of its lines", "consistency")]
@mcq_t("dimensions")
def m_dim(rng):
    case, d = rng.choice(DIMS)
    return finish(rng, "m_dim", f"Which data quality dimension does this problem break? *{case}*", "", d, rng.sample([x for x in ["completeness", "validity", "consistency", "uniqueness", "timeliness", "accuracy"] if x != d], 3),
                  "Completeness: present. Validity: follows rules. Consistency: agrees with other fields. Uniqueness: recorded once. Timeliness: recent. Accuracy: true.")
@mcq_t("dimensions")
def m_norm(rng):
    picks = rng.sample(NAMES, 3); variants = [picks[0], picks[0].lower() + " ", picks[0].replace(" ", "  "), picks[1], picks[2].upper()]
    rng.shuffle(variants); setup = PD + f"c = pd.DataFrame({{'name': {variants!r}}})\nkey = c['name'].str.lower().str.strip().str.split().str.join(' ')"
    n = len(set(" ".join(v.lower().split()) for v in variants))
    return finish(rng, "m_norm", "How many different customers are there after normalising the names?", setup + "\nkey.nunique()", str(n), [str(len(variants)), str(n + 1), str(n - 1)],
                  "Lower case, strip and collapse spaces: the three versions of the same name become one key.")
@mcq_t("dimensions")
def m_accuracy(rng):
    return finish(rng, "m_accuracy", "A value passes every range and format rule. What does that prove?", "", "That it is valid, not that it is accurate",
                  ["That it is accurate", "That it is both valid and accurate", "Nothing at all about the value"], "Validity means following the rules; accuracy means matching reality, which needs another source.")
@mcq_t("missing")
def m_type(rng):
    case, t = rng.choice([("the lab machine broke on a few random days", "MCAR"), ("older patients skip the online survey more often, and age is recorded", "MAR"),
                          ("people with very high incomes skip the income question", "MNAR"), ("the sickest patients miss their follow-up visit", "MNAR"),
                          ("a random 5% of forms were lost in the post", "MCAR"), ("night-shift wards record vital signs less often, and ward is recorded", "MAR")])
    return finish(rng, "m_type", f"What kind of missingness is this? *{case}*", "", t, [x for x in ["MCAR", "MAR", "MNAR", "not missing data"] if x != t],
                  "MCAR: unrelated to anything. MAR: depends on another recorded column. MNAR: depends on the missing value itself.")
@mcq_t("missing")
def m_codes(rng):
    d = recs(rng); setup = PD + f"lab = pd.DataFrame({d!r})\nlab['hba1c'] = lab['hba1c'].replace({{0: np.nan, -1: np.nan}})"
    good = [x for x in d["hba1c"] if x > 0]; m = run(setup, "float(round(lab['hba1c'].mean(), 2))"); raw = round(sum(d["hba1c"]) / len(d["hba1c"]), 2)
    return finish(rng, "m_codes", "What is `round(lab['hba1c'].mean(), 2)` after the replace?", setup + "\nround(lab['hba1c'].mean(), 2)", m, [str(raw), str(round(float(m) + 0.3, 2)), "nan"],
                  "After 0 and -1 become NaN, mean() skips them, so only real results are averaged.")
@mcq_t("missing")
def m_group(rng):
    a, b = rng.choice([(0.05, 0.6), (0.1, 0.7), (0.02, 0.45)])
    return finish(rng, "m_group", f"A column is missing {a:.0%} of values at one site and {b:.0%} at another. What does this suggest?", "",
                  "The gaps are not random; investigate that site", ["The data is missing completely at random", "Fill all gaps with the overall mean", "Drop the column straight away"],
                  "Missingness that differs by group is not random, so averages of what remains are biased towards the complete site.")
@mcq_t("missing")
def m_fill(rng):
    return finish(rng, "m_fill", "Most missing results are at the site whose patients are much sicker. Which fill is most reasonable?", "", "The median within each site, plus a flag",
                  ["The overall mean of all patients", "Zero, so the gap is obvious", "The largest value in the column"], "The gaps depend on site, so a guess from the same site is closer; the flag records it was a guess.")
@mcq_t("rules")
def m_isin(rng):
    allowed = ["F", "M", "X"]; vals = [rng.choice(allowed + ["female", "m", "?"]) for _ in range(6)]
    setup = PD + f"v = pd.DataFrame({{'sex': {vals!r}}})"; n = sum(x not in allowed for x in vals)
    return finish(rng, "m_isin", "How many rows does `(~v['sex'].isin(['F', 'M', 'X'])).sum()` count?", setup + "\n(~v['sex'].isin(['F', 'M', 'X'])).sum()", str(n),
                  [str(len(vals) - n), str(len(vals)), str(n + 1)], "isin is True for allowed values; ~ flips it, so the sum counts values that are not allowed.")
@mcq_t("rules")
def m_any(rng):
    return finish(rng, "m_any", "`rules` has one True/False column per rule and one row per record. What does `rules.any(axis=1)` return?", "",
                  "For each record: did it break any rule?", ["For each rule: did any record break it?", "The total of broken rules", "The first rule broken"],
                  "axis=1 combines the columns of each row, giving one answer per record.")
@mcq_t("rules")
def m_orphan(rng):
    reg = [f"P{i}" for i in range(1, rng.randint(4, 6))]; labs = reg[:2] + [f"P{rng.randint(7, 9)}", f"P{rng.randint(10, 12)}"]
    setup = PD + f"patients = pd.DataFrame({{'patient': {reg!r}}})\nlabs = pd.DataFrame({{'patient': {labs!r}}})"
    want = [p for p in labs if p not in reg]
    return finish(rng, "m_orphan", "Which lab results have no matching patient?", setup + "\nlabs[~labs['patient'].isin(patients['patient'])]['patient'].tolist()", str(want),
                  [str(labs[:2]), str(reg), "[]"], "Referential integrity: every key in labs must exist in patients. These do not.")
@mcq_t("rules")
def m_silent(rng):
    return finish(rng, "m_silent", "A record breaks a validation rule. What is the best practice?", "", "Keep the original and write a cleaned value with a note",
                  ["Overwrite it with a guess in the same column", "Delete the row without mentioning it", "Ignore it if it is only one row"], "Never change data silently: keep originals and log decisions so others can check them.")
@mcq_t("tidy")
def m_untidy(rng):
    t, fix = rng.choice([("one column per month: Jan, Feb, Mar", "melt"), ("a column with values like 'F_35-44'", "split the column into two"),
                         ("rows 'min' and 'max' for each day, needed as a daily range", "pivot"), ("a 'Total' row at the bottom", "remove the total row")])
    return finish(rng, "m_untidy", f"What is the tidy fix for this table? *{t}*", "", fix, [x for x in ["melt", "split the column into two", "pivot", "remove the total row"] if x != fix],
                  "melt: variable in column names. split: two variables in one column. pivot: one variable spread over rows. Totals: remove.")
@mcq_t("tidy")
def m_melt(rng):
    cl = rng.sample(["North", "South", "East", "West"], rng.randint(2, 3)); ms = ["Jan", "Feb", "Mar", "Apr"][:rng.randint(2, 4)]
    d = {"clinic": cl, **{m: [rng.randint(80, 140) for _ in cl] for m in ms}}
    setup = PD + f"wide = pd.DataFrame({d!r})\nlong = wide.melt(id_vars='clinic', var_name='month', value_name='visits')"
    return finish(rng, "m_melt", "How many rows does `long` have?", setup + "\nlen(long)", str(len(cl) * len(ms)), [str(len(cl)), str(len(ms)), str(len(cl) + len(ms))],
                  f"One row per clinic per month: {len(cl)} × {len(ms)}.")
@mcq_t("tidy")
def m_obs(rng):
    return finish(rng, "m_obs", "In tidy data, what is each row?", "", "One observation", ["One variable", "One table", "One summary"],
                  "Each variable is a column, each observation is a row, each kind of unit is its own table.")
@mcq_t("report")
def m_log(rng):
    good = rng.choice(["Set 61 HbA1c zeros to missing, because 0 is not a possible result", "Merged 12 duplicate patients after normalising names, keeping the newest record"])
    return finish(rng, "m_log", "Which line belongs in a decision log?", "", good, ["Cleaned the data", "Fixed some problems in the data", "Data is fine now"],
                  "A useful log says what was found, what was done and why.")
@mcq_t("report")
def m_share(rng):
    n = rng.randint(6, 9); k = rng.randint(1, n - 2); col = [None] * k + [round(rng.uniform(5, 9), 1) for _ in range(n - k)]; rng.shuffle(col)
    setup = PD + f"df = pd.DataFrame({{'hba1c': {col!r}}})"
    return finish(rng, "m_share", "What is `round(df['hba1c'].isna().mean(), 2)`?", setup + "\nround(df['hba1c'].isna().mean(), 2)", str(round(k / n, 2)),
                  [str(k), str(round((n - k) / n, 2)), str(round(k / n * 100))], "isna() gives True/False; the mean of that is the share missing.")
@mcq_t("report")
def m_gate(rng):
    return finish(rng, "m_gate", "A quality gate fails on a new batch of data. What should happen next?", "", "Read the listed problems before analysing",
                  ["Run the analysis anyway", "Lower the threshold until it passes", "Delete the rows it complains about"], "The gate exists to stop analysis on bad data until someone has looked and decided.")

# ---------------- coding ----------------
@code_t("dimensions")
def k_norm(rng):
    picks = rng.sample(NAMES, 3); v = [picks[0], " " + picks[0].lower(), picks[0].replace(" ", "  "), picks[1], picks[1].upper() + " ", picks[2]]; rng.shuffle(v)
    keys = [" ".join(x.lower().split()) for x in v]
    return task("k_norm", "Normalise and count duplicates", "Add a column `key` to `c`: the name in lower case, stripped, with inner spaces collapsed to one. Set `dups` to the number of rows whose key repeats an earlier one.",
                PD + f"c = pd.DataFrame({{'name': {v!r}}})", "c['key'] = \ndups = ", [["c['key'].tolist()", keys, "key is wrong."], ["int(dups)", len(keys) - len(set(keys)), "dups is wrong."]],
                "c['name'].str.lower().str.strip().str.split().str.join(' ')", "c['key'] = c['name'].str.lower().str.strip().str.split().str.join(' ')\ndups = c['key'].duplicated().sum()")
@code_t("dimensions")
def k_ratio(rng):
    lm = [rng.randint(55, 95) for _ in range(6)]; td = [x + rng.randint(-2, 2) for x in lm]; i = rng.randrange(6); td[i] = round(lm[i] * 2.2)
    pts = [f"P{k + 1}" for k in range(6)]
    return task("k_ratio", "Find units typed wrong", "Weights should barely change in a month. Set `suspect` to the list of patients whose `today / last_month` ratio is above 1.5 or below 0.67.",
                PD + f"w = pd.DataFrame({{'patient': {pts!r}, 'last_month': {lm}, 'today': {td}}})", "suspect = ", [["list(suspect)", [pts[i]], "suspect is wrong."]],
                "r = w['today'] / w['last_month']; w.loc[(r > 1.5) | (r < 0.67), 'patient'].tolist()", "r = w['today'] / w['last_month']\nsuspect = w.loc[(r > 1.5) | (r < 0.67), 'patient'].tolist()")
@code_t("missing")
def k_codes(rng):
    d = recs(rng); good = [x for x in d["hba1c"] if x > 0]
    return task("k_codes", "Turn codes into missing values", "In `lab`, 0 and -1 in `hba1c` mean 'not tested'. Replace them with NaN in that column, then set `n_missing` to how many are missing and `avg` to the mean HbA1c rounded to 2.",
                PD + f"lab = pd.DataFrame({d!r})", "lab['hba1c'] = \nn_missing = \navg = ", [["int(n_missing)", len(d["hba1c"]) - len(good), "n_missing is wrong."], ["avg", float(run(PD + f"lab = pd.DataFrame({d!r})\nlab['hba1c'] = lab['hba1c'].replace({{0: np.nan, -1: np.nan}})", "float(round(lab['hba1c'].mean(), 2))")), "avg is wrong: did the codes become NaN?"]],
                "lab['hba1c'].replace({0: np.nan, -1: np.nan})", "lab['hba1c'] = lab['hba1c'].replace({0: np.nan, -1: np.nan})\nn_missing = lab['hba1c'].isna().sum()\navg = round(lab['hba1c'].mean(), 2)")
@code_t("missing")
def k_bysite(rng):
    n = 10; site = ["north"] * 5 + ["south"] * 5; h = [round(rng.uniform(6, 10), 1) for _ in range(n)]
    for i in rng.sample(range(5), rng.randint(0, 2)) + rng.sample(range(5, 10), rng.randint(2, 4)): h[i] = None
    want = {s: round(sum(x is None for x, y in zip(h, site) if y == s) / 5, 2) for s in ["north", "south"]}
    return task("k_bysite", "Missing share by site", "Set `share` to a dictionary from site to the share of missing `hba1c` values, rounded to 2.",
                PD + f"s = pd.DataFrame({{'site': {site!r}, 'hba1c': {h!r}}})", "share = ", [["{k: float(v) for k, v in share.items()}", want, "share is wrong."]],
                "s.groupby('site')['hba1c'].apply(lambda x: x.isna().mean())", "share = s['hba1c'].isna().groupby(s['site']).mean().round(2).to_dict()")
@code_t("missing")
def k_fill(rng):
    site = ["north"] * 4 + ["south"] * 4; h = [round(rng.uniform(6, 7.6), 1) for _ in range(4)] + [round(rng.uniform(8.4, 10), 1) for _ in range(4)]
    gaps = [rng.randrange(4), 4 + rng.randrange(4)]
    for g in gaps: h[g] = None
    import statistics as st
    med = {s: st.median([x for x, y in zip(h, site) if y == s and x is not None]) for s in ["north", "south"]}
    filled = [round(med[y], 2) if x is None else x for x, y in zip(h, site)]
    return task("k_fill", "Fill within the group, with a flag", "Add `was_missing` (True where hba1c is missing) and then fill `hba1c` with the **median of its own site**, rounded to 2.",
                PD + f"s = pd.DataFrame({{'site': {site!r}, 'hba1c': {h!r}}})", "s['was_missing'] = \ns['hba1c'] = ", [["s['was_missing'].tolist()", [x is None for x in h], "was_missing is wrong (make it before filling)."], ["s['hba1c'].round(2).tolist()", filled, "hba1c is not filled with each site's median."]],
                "s['hba1c'].fillna(s.groupby('site')['hba1c'].transform('median'))", "s['was_missing'] = s['hba1c'].isna()\ns['hba1c'] = s['hba1c'].fillna(s.groupby('site')['hba1c'].transform('median')).round(2)")
@code_t("rules")
def k_rules(rng):
    d = recs(rng, codes=False); stay = [rng.randint(1, 9) for _ in d["patient"]]
    for i in rng.sample(range(len(stay)), rng.randint(1, 2)): stay[i] = -rng.randint(1, 3)
    d["stay"] = stay; bad_age = [not (1 <= a <= 119) for a in d["age"]]; bad_stay = [s < 0 for s in stay]
    return task("k_rules", "A table of rule failures", "Make `rules`, a DataFrame with two True/False columns: `bad_age` (age outside 1 to 119) and `bad_stay` (stay below 0). Set `flagged` to the list of patients that break any rule.",
                PD + f"v = pd.DataFrame({d!r})", "rules = \nflagged = ", [["rules.sum().to_dict()", {"bad_age": sum(bad_age), "bad_stay": sum(bad_stay)}, "rules is wrong."], ["list(flagged)", [p for p, a, b in zip(d["patient"], bad_age, bad_stay) if a or b], "flagged is wrong."]],
                "pd.DataFrame({'bad_age': ~v['age'].between(1, 119), 'bad_stay': v['stay'] < 0}); v.loc[rules.any(axis=1), 'patient']",
                "rules = pd.DataFrame({'bad_age': ~v['age'].between(1, 119), 'bad_stay': v['stay'] < 0})\nflagged = v.loc[rules.any(axis=1), 'patient'].tolist()")
@code_t("rules")
def k_orphans(rng):
    reg = [f"P{i}" for i in range(1, 6)]; labs = [rng.choice(reg) for _ in range(5)] + [f"P{rng.randint(6, 9)}" for _ in range(rng.randint(1, 3))]; rng.shuffle(labs)
    return task("k_orphans", "Results with no patient", "Set `orphans` to the sorted list of distinct patient keys in `labs` that are not in `patients`.",
                PD + f"patients = pd.DataFrame({{'patient': {reg!r}}})\nlabs = pd.DataFrame({{'patient': {labs!r}}})", "orphans = ", [["list(orphans)", sorted(set(p for p in labs if p not in reg)), "orphans is wrong."]],
                "labs[~labs['patient'].isin(patients['patient'])]", "orphans = sorted(labs.loc[~labs['patient'].isin(patients['patient']), 'patient'].unique())")
@code_t("rules")
def k_keep(rng):
    ages = [rng.randint(20, 80) for _ in range(5)]
    for i in rng.sample(range(5), 2): ages[i] = rng.choice([0, 130, 150])
    return task("k_keep", "Clean without losing the original", "Add `age_clean`: the age where it is between 1 and 119, otherwise NaN. Leave `age` unchanged.",
                PD + f"v = pd.DataFrame({{'age': {ages}}})", "v['age_clean'] = ", [["v['age'].tolist()", ages, "age must not change."], ["[None if x != x else x for x in v['age_clean'].tolist()]", [a if 1 <= a <= 119 else None for a in ages], "age_clean is wrong."]],
                "v['age'].where(v['age'].between(1, 119))", "v['age_clean'] = v['age'].where(v['age'].between(1, 119))")
@code_t("tidy")
def k_melt(rng):
    cl = rng.sample(["North", "South", "East", "West"], 3); ms = ["Jan", "Feb", "Mar"]
    d = {"clinic": cl, **{m: [rng.randint(80, 140) for _ in cl] for m in ms}}
    tot = {m: sum(d[m]) for m in ms}
    return task("k_melt", "Melt, then summarise", "Set `long` to `wide` melted into columns clinic, month, visits. Then set `per_month` to a dictionary from month to total visits.",
                PD + f"wide = pd.DataFrame({d!r})", "long = \nper_month = ", [["long.columns.tolist()", ["clinic", "month", "visits"], "long should have columns clinic, month, visits."], ["len(long)", 9, "long should have 9 rows."], ["{k: int(v) for k, v in per_month.items()}", tot, "per_month is wrong."]],
                "wide.melt(id_vars='clinic', var_name='month', value_name='visits')", "long = wide.melt(id_vars='clinic', var_name='month', value_name='visits')\nper_month = long.groupby('month')['visits'].sum().to_dict()")
@code_t("tidy")
def k_split(rng):
    g = [f"{rng.choice('FM')}_{rng.choice(['25-34', '35-44', '45-54'])}" for _ in range(4)]; n = [rng.randint(20, 60) for _ in g]
    return task("k_split", "Two variables in one column", "Remove the 'Total' row, then split `group` into new columns `sex` and `age_band`. Set `total` to the sum of `patients` you computed yourself.",
                PD + f"d = pd.DataFrame({{'group': {g + ['Total']!r}, 'patients': {n + [sum(n)]}}})", "", [["d['sex'].tolist()", [x[0] for x in g], "sex is wrong (or the Total row is still there)."], ["d['age_band'].tolist()", [x[2:] for x in g], "age_band is wrong."], ["int(total)", sum(n), "total is wrong."]],
                "d = d[d['group'] != 'Total'].copy(); d[['sex', 'age_band']] = d['group'].str.split('_', expand=True)",
                "d = d[d['group'] != 'Total'].copy()\nd[['sex', 'age_band']] = d['group'].str.split('_', expand=True)\ntotal = d['patients'].sum()")
@code_t("tidy")
def k_pivot(rng):
    days = ["Mon", "Tue", "Wed"]; lo = [rng.randint(10, 18) for _ in days]; hi = [x + rng.randint(6, 15) for x in lo]
    rows = {"day": [d for d in days for _ in (0, 1)], "measure": ["min", "max"] * 3, "temp": [v for p in zip(lo, hi) for v in p]}
    return task("k_pivot", "Pivot to compute a range", "Pivot `t` so each day is one row with `min` and `max` columns, then set `rng_by_day` to a dictionary from day to max minus min.",
                PD + f"t = pd.DataFrame({rows!r})", "rng_by_day = ", [["{k: int(v) for k, v in rng_by_day.items()}", {d: h - l for d, l, h in zip(days, lo, hi)}, "rng_by_day is wrong."]],
                "w = t.pivot(index='day', columns='measure', values='temp'); (w['max'] - w['min']).to_dict()", "w = t.pivot(index='day', columns='measure', values='temp')\nrng_by_day = (w['max'] - w['min']).to_dict()")
@code_t("report")
def k_profile(rng):
    d = recs(rng, codes=False); n = len(d["patient"])
    for c in ["age", "hba1c"]:
        for i in rng.sample(range(n), rng.randint(0, 3)): d[c][i] = None
    want = {c: round(sum(x is None for x in d[c]) / n, 2) for c in d}
    return task("k_profile", "Missing share per column", "Set `share` to a dictionary from column name to its share of missing values, rounded to 2.",
                PD + f"df = pd.DataFrame({d!r})", "share = ", [["{k: float(v) for k, v in share.items()}", want, "share is wrong."]],
                "df.isna().mean().round(2).to_dict()", "share = df.isna().mean().round(2).to_dict()")
@code_t("report")
def k_gate(rng):
    n = 8; d = {"age": [rng.randint(20, 80) for _ in range(n)], "hba1c": [round(rng.uniform(5, 9), 1) for _ in range(n)]}
    for c in d:
        for i in rng.sample(range(n), rng.randint(0, 2)): d[c][i] = None
    lim = rng.choice([0.1, 0.2])
    bad = sorted(c for c in d if sum(x is None for x in d[c]) / n > lim)
    return task("k_gate", "A quality gate", f"Set `too_missing` to the sorted list of columns with more than {lim:.0%} missing, and `ok` to True only if that list is empty.",
                PD + f"df = pd.DataFrame({d!r})\nmax_missing = {lim}", "too_missing = \nok = ", [["list(too_missing)", bad, "too_missing is wrong."], ["ok", not bad, "ok is wrong."]],
                "s = df.isna().mean(); sorted(s[s > max_missing].index)", "s = df.isna().mean()\ntoo_missing = sorted(s[s > max_missing].index)\nok = len(too_missing) == 0")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
