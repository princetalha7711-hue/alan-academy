# pandas lesson 5 (grouping and summarising): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

WARDS = ["A1", "B2", "C3"]
DOCS = ["Ali", "Sara", "Omar", "Hina"]
PD = "import pandas as pd\nimport numpy as np\n"

def adm(rng, n=None):
    n = n or rng.randint(6, 8)
    w = [rng.choice(WARDS) for _ in range(n)]
    for i, x in enumerate(WARDS): w[i] = x            # every ward appears
    rng.shuffle(w)
    return {"patient": [f"P{i + 1}" for i in range(n)], "ward": w, "doctor": [rng.choice(DOCS) for _ in range(n)],
            "days": rng.sample(range(1, 20), n), "cost": [rng.randint(10, 150) * 1000 for _ in range(n)], "readmitted": [True, False] + [rng.random() < 0.4 for _ in range(n - 2)]}
def src(d): return PD + f"df = pd.DataFrame({d!r})"
def grp(d, key, col, f):
    out = {}
    for k, v in zip(d[key], d[col]): out.setdefault(k, []).append(v)
    return {k: f(v) for k, v in sorted(out.items())}

# ---------------- multiple choice ----------------
@mcq_t("basic")
def m_sum(rng):
    d = adm(rng); f = rng.choice(["sum", "max", "size", "nunique"]); w = rng.choice(WARDS); setup = src(d)
    e = {"sum": f"int(df.groupby('ward')['days'].sum()[{w!r}])", "max": f"int(df.groupby('ward')['days'].max()[{w!r}])", "size": f"int(df.groupby('ward').size()[{w!r}])", "nunique": f"int(df.groupby('ward')['doctor'].nunique()[{w!r}])"}[f]
    days = [x for x, y in zip(d["days"], d["ward"]) if y == w]
    return finish(rng, "m_sum", f"Wards {d['ward']}, days {d['days']}, doctors {d['doctor']}. What is `{e[4:-1]}`?", setup, run(setup, e), [repr(sum(days)), repr(max(days)), repr(len(days)), repr(sum(d["days"])), repr(len(d["days"]))], "groupby computes the function separately for each ward.")
@mcq_t("basic")
def m_sizecount(rng):
    setup = PD + "df = pd.DataFrame({'ward': ['A1', 'B2', 'B2', 'B2', 'A1'], 'days': [3, np.nan, 5, np.nan, 2]})"; e = rng.choice(["int(df.groupby('ward').size()['B2'])", "int(df.groupby('ward')['days'].count()['B2'])"])
    return finish(rng, "m_sizecount", f"Wards ['A1', 'B2', 'B2', 'B2', 'A1'], days [3, NaN, 5, NaN, 2]. What is `{e[4:-1]}`?", setup, run(setup, e), ["1", "2", "3", "0"], "size counts rows; count counts non-missing values.")
@mcq_t("basic")
def m_index(rng):
    e = rng.choice(["df.groupby(['ward', 'sex'])['days'].mean().index.nlevels", "df.groupby(['ward', 'sex'], as_index=False)['days'].mean().shape[1]", "df.groupby('ward')['days'].mean().reset_index().shape[1]"])
    setup = PD + "df = pd.DataFrame({'ward': ['A1', 'B2', 'A1'], 'sex': ['F', 'M', 'M'], 'days': [3, 9, 12]})"
    return finish(rng, "m_index", f"What is `{e}`?", setup, run(setup, e), ["1", "2", "3", "4"], "Two keys give a two-level index; as_index=False or reset_index turn the keys into columns.")
@mcq_t("agg")
def m_named(rng):
    return finish(rng, "m_named", "Which gives a table with columns `patients` and `avg_days`, one row per ward?", "", "df.groupby('ward').agg(patients=('days', 'size'), avg_days=('days', 'mean'))", ["df.groupby('ward')['days'].agg(['size', 'mean'])", "df.agg(patients='size', avg_days='mean')", "df.groupby('ward').size().mean()"], "Named aggregation, new_name=(column, function), sets the result's column names.")
@mcq_t("agg")
def m_rate(rng):
    d = adm(rng); doc = rng.choice(d["doctor"]); setup = src(d); e = f"round(float(df.groupby('doctor')['readmitted'].mean()[{doc!r}]), 2)"
    vals = [r for r, x in zip(d["readmitted"], d["doctor"]) if x == doc]
    return finish(rng, "m_rate", f"Doctors {d['doctor']}, readmitted {d['readmitted']}. What is {doc}'s readmission rate, `df.groupby('doctor')['readmitted'].mean()[{doc!r}]`, rounded to 2?", setup, run(setup, e), [repr(float(sum(vals))), repr(round(sum(d["readmitted"]) / len(d["readmitted"]), 2)), "1.0", "0.0", "0.5"], "The mean of True/False values is the share that are True.")
@mcq_t("agg")
def m_lambda(rng):
    d = adm(rng); w = rng.choice(WARDS); setup = src(d); e = f"int(df.groupby('ward')['days'].agg(lambda s: s.max() - s.min())[{w!r}])"
    days = [x for x, y in zip(d["days"], d["ward"]) if y == w]
    return finish(rng, "m_lambda", f"Wards {d['ward']}, days {d['days']}. What is the range (max − min) of days in {w}, from `agg(lambda s: s.max() - s.min())`?", setup, run(setup, e), [repr(max(days)), repr(max(d["days"]) - min(d["days"])), "0", repr(len(days))], "A custom function receives each group's values and returns one number.")
@mcq_t("transform")
def m_len(rng):
    n, k = rng.choice([(1000, 5), (200, 4), (60, 3)]); f = rng.choice(["transform", "agg"])
    return finish(rng, "m_len", f"`df` has {n} rows in {k} wards. How many values does `df.groupby('ward')['cost'].{f}('mean')` return?", "", repr(n if f == "transform" else k), [repr(k if f == "transform" else n), "1", repr(n * k)], "agg gives one value per group; transform gives one value per original row.")
@mcq_t("transform")
def m_tval(rng):
    d = adm(rng); i = rng.randint(0, len(d["patient"]) - 1); setup = src(d); e = f"round(float(df.groupby('ward')['days'].transform('mean').iloc[{i}]), 2)"
    w = d["ward"][i]; days = [x for x, y in zip(d["days"], d["ward"]) if y == w]
    return finish(rng, "m_tval", f"Wards {d['ward']}, days {d['days']}. What is `df.groupby('ward')['days'].transform('mean').iloc[{i}]`, rounded to 2?", setup, run(setup, e), [repr(float(d["days"][i])), repr(round(sum(d["days"]) / len(d["days"]), 2)), repr(round(sum(days), 2))], "transform puts each row's group mean on that row.")
@mcq_t("transform")
def m_fillgroup(rng):
    return finish(rng, "m_fillgroup", "Which fills missing costs with each patient's own ward median?", "", "df['cost'].fillna(df.groupby('ward')['cost'].transform('median'))", ["df['cost'].fillna(df['cost'].median())", "df['cost'].fillna(df.groupby('ward')['cost'].median())", "df.groupby('ward')['cost'].fillna(0)"], "transform gives one aligned value per row; the plain group median has one value per ward and does not line up.")
@mcq_t("pivot")
def m_pivot(rng):
    d = {"ward": ["A1", "B2", "A1", "C3", "B2", "A1"], "month": ["Jan", "Jan", "Feb", "Feb", "Feb", "Mar"], "cost": [rng.randint(10, 99) for _ in range(6)]}
    w, m = rng.choice([("A1", "Jan"), ("A1", "Feb"), ("B2", "Feb"), ("C3", "Jan"), ("C3", "Feb")]); setup = PD + f"df = pd.DataFrame({d!r})\np = df.pivot_table(index='ward', columns='month', values='cost', aggfunc='sum', fill_value=0)"
    return finish(rng, "m_pivot", f"Wards {d['ward']}, months {d['month']}, costs {d['cost']}. In `df.pivot_table(index='ward', columns='month', values='cost', aggfunc='sum', fill_value=0)`, what is the cell for {w}, {m}?", setup, run(setup, f"int(p.loc[{w!r}, {m!r}])"), ["0", repr(sum(d["cost"])), repr(d["cost"][0]), repr(max(d["cost"]))], "Each cell is the summary of values for that row key and column key; fill_value replaces missing combinations.")
@mcq_t("pivot")
def m_cross(rng):
    return finish(rng, "m_cross", "In `pd.crosstab(df['ward'], df['readmitted'], normalize='index')`, what adds up to 1?", "", "Each row", ["Each column", "The whole table", "Nothing: it shows counts"], "normalize='index' divides each row by its own total, giving shares within each ward.")

# ---------------- coding tasks ----------------
@code_t("basic")
def k_ward(rng):
    d = adm(rng)
    return task("k_ward", "Totals per ward", "Set `total` to a dictionary from ward to total cost (ints), and `busiest` to the ward with the most patients (rows).",
                src(d), "", [["{k: int(v) for k, v in total.items()}", grp(d, "ward", "cost", sum), "total is wrong."], ["busiest", max(sorted(set(d["ward"])), key=lambda w: d["ward"].count(w)), "busiest is wrong."]],
                "df.groupby('ward')['cost'].sum().to_dict(); df.groupby('ward').size().idxmax()", "total = df.groupby('ward')['cost'].sum().to_dict()\nbusiest = df.groupby('ward').size().idxmax()")
@code_t("basic")
def k_two(rng):
    d = adm(rng, 8)
    exp = {}
    for w, doc, dy in zip(d["ward"], d["doctor"], d["days"]): exp.setdefault((w, doc), []).append(dy)
    flat = sorted([[w, doc, round(sum(v) / len(v), 2)] for (w, doc), v in exp.items()])
    return task("k_two", "Two keys, flat table", "Set `t` to the average days for every ward and doctor pair as a flat table with columns ward, doctor, days (use `as_index=False`), rounded to 2 decimals.",
                src(d), "", [["t.columns.tolist()", ["ward", "doctor", "days"], "t should have columns ward, doctor, days."], ["sorted(t.round(2).values.tolist())", flat, "the averages are wrong."]],
                "df.groupby(['ward', 'doctor'], as_index=False)['days'].mean().round(2)", "t = df.groupby(['ward', 'doctor'], as_index=False)['days'].mean().round(2)")
@code_t("agg")
def k_report(rng):
    d = adm(rng)
    exp = {w: [d["ward"].count(w), round(sum(x for x, y in zip(d["days"], d["ward"]) if y == w) / d["ward"].count(w), 1), sum(x for x, y in zip(d["cost"], d["ward"]) if y == w)] for w in sorted(set(d["ward"]))}
    return task("k_report", "A ward report", "Set `r` to one row per ward with named aggregation: `patients` (size of days), `avg_days` (mean, rounded to 1) and `total_cost` (sum of cost).",
                src(d), "r = ", [["r.columns.tolist()", ["patients", "avg_days", "total_cost"], "r should have columns patients, avg_days, total_cost."], ["{k: [float(x) for x in v] for k, v in zip(r.index, r.values.tolist())}", {k: [float(x) for x in v] for k, v in exp.items()}, "r values are wrong."]],
                "df.groupby('ward').agg(patients=('days', 'size'), avg_days=('days', 'mean'), total_cost=('cost', 'sum')).round(1)", "r = df.groupby('ward').agg(patients=('days', 'size'), avg_days=('days', 'mean'), total_cost=('cost', 'sum')).round(1)")
@code_t("agg")
def k_rates(rng):
    d = adm(rng, 8)
    rates = {k: round(sum(v) / len(v), 2) for k, v in grp(d, "doctor", "readmitted", list).items()}
    return task("k_rates", "Readmission rates", "Set `rate` to each doctor's readmission rate (the mean of `readmitted`), rounded to 2 decimals, sorted highest first.",
                src(d), "rate = ", [["{k: float(v) for k, v in rate.items()}", rates, "rate values are wrong."], ["[round(float(x), 2) for x in rate.tolist()]", sorted(rates.values(), reverse=True), "rate should be sorted highest first."]],
                "df.groupby('doctor')['readmitted'].mean().round(2).sort_values(ascending=False)", "rate = df.groupby('doctor')['readmitted'].mean().round(2).sort_values(ascending=False)")
@code_t("agg")
def k_custom(rng):
    d = adm(rng); lim = rng.choice([7, 10])
    exp = {k: round(sum(x > lim for x in v) / len(v), 2) for k, v in grp(d, "ward", "days", list).items()}
    return task("k_custom", "Share of long stays", f"Set `share` to the share of stays over {lim} days in each ward, rounded to 2, using `agg` with a lambda.",
                src(d), "share = ", [["{k: float(v) for k, v in share.items()}", exp, "share is wrong."]],
                f"df.groupby('ward')['days'].agg(lambda s: (s > {lim}).mean()).round(2)", f"share = df.groupby('ward')['days'].agg(lambda s: (s > {lim}).mean()).round(2)")
@code_t("transform")
def k_vs(rng):
    d = adm(rng); means = grp(d, "ward", "cost", lambda v: sum(v) / len(v))
    return task("k_vs", "Compared with the ward", "Add `ward_avg` to `df` (each row's ward mean cost, with `transform`) and `vs_ward`, cost minus ward_avg, both rounded to 0.",
                src(d), "", [["df['ward_avg'].tolist()", [float(round(means[w])) for w in d["ward"]], "ward_avg is wrong."], ["df['vs_ward'].tolist()", [float(round(c - means[w])) for c, w in zip(d["cost"], d["ward"])], "vs_ward is wrong."]],
                "df.groupby('ward')['cost'].transform('mean').round(0)", "df['ward_avg'] = df.groupby('ward')['cost'].transform('mean').round(0)\ndf['vs_ward'] = (df['cost'] - df.groupby('ward')['cost'].transform('mean')).round(0)")
@code_t("transform")
def k_share(rng):
    d = adm(rng)
    import pandas as _pd
    _df = _pd.DataFrame(d); exp = (_df["cost"] / _df.groupby("ward")["cost"].transform("sum")).round(3).tolist()
    return task("k_share", "Share of the ward's total", "Add `share` to `df`: each cost divided by its ward's total cost (via `transform('sum')`), rounded to 3 decimals.",
                src(d), "", [["df['share'].tolist()", exp, "share is wrong."]],
                "df['cost'] / df.groupby('ward')['cost'].transform('sum')", "df['share'] = (df['cost'] / df.groupby('ward')['cost'].transform('sum')).round(3)")
@code_t("transform")
def k_top(rng):
    d = adm(rng)
    best = {}
    for p, w, dy in zip(d["patient"], d["ward"], d["days"]):
        if w not in best or dy > best[w][1]: best[w] = (p, dy)
    return task("k_top", "Longest stay in each ward", "Set `top` to a dictionary from ward to the patient with the longest stay in that ward. Sort by days, highest first, then take `groupby('ward').head(1)`.",
                src(d), "", [["top", {w: v[0] for w, v in best.items()}, "top is wrong."]],
                "t = df.sort_values('days', ascending=False).groupby('ward').head(1); dict(zip(t['ward'], t['patient']))", "t = df.sort_values('days', ascending=False).groupby('ward').head(1)\ntop = dict(zip(t['ward'], t['patient']))")
@code_t("pivot")
def k_pivot(rng):
    months = ["Jan", "Feb", "Mar"]; d = {"ward": [rng.choice(WARDS) for _ in range(8)], "month": [rng.choice(months) for _ in range(8)], "cost": [rng.randint(10, 99) for _ in range(8)]}
    exp = {w: {m: sum(c for c, x, y in zip(d["cost"], d["ward"], d["month"]) if x == w and y == m) for m in sorted(set(d["month"]))} for w in sorted(set(d["ward"]))}
    return task("k_pivot", "A ward-by-month grid", "Set `p` to a pivot table of total cost with wards as rows and months as columns, filling missing combinations with 0.",
                PD + f"df = pd.DataFrame({d!r})", "p = ", [["{w: {m: int(v) for m, v in row.items()} for w, row in p.to_dict('index').items()}", exp, "p is wrong."]],
                "df.pivot_table(index='ward', columns='month', values='cost', aggfunc='sum', fill_value=0)", "p = df.pivot_table(index='ward', columns='month', values='cost', aggfunc='sum', fill_value=0)")
@code_t("pivot")
def k_cross(rng):
    d = adm(rng, 8)
    exp = {w: round(sum(r for r, x in zip(d["readmitted"], d["ward"]) if x == w) / d["ward"].count(w), 2) for w in sorted(set(d["ward"]))}
    return task("k_cross", "Share readmitted per ward", "Set `c` to `pd.crosstab` of ward against readmitted with `normalize='index'`, and `share` to the column for True as a dictionary of floats rounded to 2.",
                src(d), "", [["share", exp, "share is wrong."]],
                "c = pd.crosstab(df['ward'], df['readmitted'], normalize='index'); c[True].round(2).to_dict()", "c = pd.crosstab(df['ward'], df['readmitted'], normalize='index')\nshare = {k: round(float(v), 2) for k, v in c[True].items()}")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
