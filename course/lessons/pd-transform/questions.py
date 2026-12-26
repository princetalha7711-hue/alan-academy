# pandas lesson 4 (new columns, rules, text and dates): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

WARDS = ["A1", "B2", "C3"]
PEOPLE = ["Asha Khan", "Bilal Ahmed", "Chen Li", "Dana Obi", "Emeka Ade", "Farah Siddiqui"]
PD = "import pandas as pd\nimport numpy as np\n"

# ---------------- multiple choice ----------------
@mcq_t("calc")
def m_arith(rng):
    p, q = [rng.randint(1, 9) * 100 for _ in range(3)], [rng.randint(1, 4) for _ in range(3)]; setup = PD + f"df = pd.DataFrame({{'price': {p}, 'qty': {q}}})"
    e = rng.choice(["(df['price'] * df['qty']).tolist()", "(df['price'] / df['price'].sum()).round(2).tolist()", "int((df['price'] * df['qty']).sum())"])
    return finish(rng, "m_arith", f"Prices {p}, quantities {q}. What is `{e}`?", setup, run(setup, e), [repr([a + b for a, b in zip(p, q)]), repr(sum(p) * sum(q)), repr(p)], "Column arithmetic works row by row; a column against one number broadcasts to every row.")
@mcq_t("calc")
def m_assign(rng):
    setup = PD + "df = pd.DataFrame({'a': [1, 2]})\nout = df.assign(b=lambda d: d['a'] * 10)"; e = rng.choice(["'b' in df.columns", "'b' in out.columns", "out['b'].tolist()"])
    return finish(rng, "m_assign", f"`out = df.assign(b=lambda d: d['a'] * 10)`, with `df['a']` = [1, 2]. What is `{e}`?", setup, run(setup, e), ["True", "False", "[10, 20]", "[1, 2]"], "assign returns a new table with the new column; df is unchanged.")
@mcq_t("calc")
def m_speed(rng):
    return finish(rng, "m_speed", "For a column `a + b` on 5 million rows, which is fastest?", "", "df['a'] + df['b']", ["df.apply(lambda r: r['a'] + r['b'], axis=1)", "[r.a + r.b for r in df.itertuples()]", "df['a'].apply(lambda v: v) + df['b']"], "Column arithmetic is vectorised; apply and loops call Python once per row.")
@mcq_t("rules")
def m_map(rng):
    codes = [rng.choice(["A1", "B2", "C3", "D9"]) for _ in range(5)]; setup = PD + f"s = pd.Series({codes!r}).map({{'A1': 'Cardio', 'B2': 'Surgery', 'C3': 'Maternity'}})"; e = "int(s.isna().sum())"
    return finish(rng, "m_map", f"`pd.Series({codes!r}).map({{'A1': 'Cardio', 'B2': 'Surgery', 'C3': 'Maternity'}})`: how many NaN values?", setup, run(setup, e), ["0", "1", "2", "3", "5"], "Codes missing from the dictionary become NaN.")
@mcq_t("rules")
def m_select(rng):
    s = rng.choice([118, 125, 135, 145, 160]); d = rng.choice([70, 85, 92, 100]); setup = PD + f"df = pd.DataFrame({{'sys': [{s}], 'dia': [{d}]}})\nc = [(df['sys'] >= 140) | (df['dia'] >= 90), df['sys'] >= 120]\nr = np.select(c, ['high', 'elevated'], default='normal')"
    return finish(rng, "m_select", f"For sys = {s} and dia = {d}, what does `np.select([(sys >= 140) | (dia >= 90), sys >= 120], ['high', 'elevated'], default='normal')` give?", setup, run(setup, "str(r[0])"), ["'high'", "'elevated'", "'normal'", "ValueError"], "np.select takes the choice of the first condition that is True.")
@mcq_t("rules")
def m_cut(rng):
    a = rng.choice([17, 18, 39, 40, 64, 65]); right = rng.choice([True, False]); setup = PD + f"g = pd.cut(pd.Series([{a}]), bins=[0, 17, 39, 64, 120], labels=['child', 'young', 'adult', 'older'], right={right})"
    return finish(rng, "m_cut", f"`pd.cut(pd.Series([{a}]), bins=[0, 17, 39, 64, 120], labels=['child', 'young', 'adult', 'older'], right={right})`: what label?", setup, run(setup, "str(g[0])"), ["'child'", "'young'", "'adult'", "'older'"], "With right=True each bin includes its right edge, (17, 39]; with right=False its left edge, [17, 39).")
@mcq_t("rules")
def m_qcut(rng):
    n, q = rng.choice([(8, 4), (12, 4), (10, 5), (9, 3)]); setup = PD + f"g = pd.qcut(pd.Series(range({n})), q={q})"
    return finish(rng, "m_qcut", f"`pd.qcut(pd.Series(range({n})), q={q})`: how many values are in each bin?", setup, run(setup, "int(g.value_counts().max())"), [repr(n // q), repr(q), repr(n), "1"], "qcut chooses the edges so each bin holds about the same number of values.")
@mcq_t("strings")
def m_split(rng):
    n = rng.choice(PEOPLE); i = rng.choice([0, -1]); setup = PD + f"s = pd.Series([{n!r}]).str.split(' ').str[{i}]"
    return finish(rng, "m_split", f"What is `pd.Series([{n!r}]).str.split(' ').str[{i}][0]`?", setup, run(setup, "s[0]"), [repr(n.split()[1 + i if i == -1 else 1]), repr(n), repr(n.split()), "IndexError"], "split makes a list per value; .str[i] takes part i of each list.")
@mcq_t("strings")
def m_contains(rng):
    notes = [rng.choice(["Diabetic", "diabetes type 2", "post-op", "DIABETIC review", "fracture"]) for _ in range(5)]; case = rng.choice([True, False]); setup = PD + f"s = pd.Series({notes!r}).str.contains('diabet', case={case})"
    return finish(rng, "m_contains", f"How many True values does `pd.Series({notes!r}).str.contains('diabet', case={case})` give?", setup, run(setup, "int(s.sum())"), ["0", "1", "2", "3", "4"], "case=False ignores capitals; by default contains is case-sensitive.")
@mcq_t("strings")
def m_dummies(rng):
    w = [rng.choice(WARDS) for _ in range(5)]; setup = PD + f"d = pd.get_dummies(pd.DataFrame({{'ward': {w!r}}}), columns=['ward'], dtype=int)"; e = rng.choice(["d.shape[1]", "int(d.sum().sum())"])
    return finish(rng, "m_dummies", f"Wards {w}. After one-hot encoding with `pd.get_dummies`, what is `{e}`?", setup, run(setup, e), ["3", "5", "1", repr(len(set(w)))], "One column per distinct ward; every row has exactly one 1.")
@mcq_t("dates")
def m_dt(rng):
    d = rng.choice(["2026-03-01", "2026-03-07", "2026-04-12", "2026-12-25"]); f = rng.choice(["month", "day", "dayofweek", "quarter"]); setup = PD + f"t = pd.Series(pd.to_datetime([{d!r}]))"
    return finish(rng, "m_dt", f"For the date {d}, what is `.dt.{f}`?", setup, run(setup, f"int(t.dt.{f}[0])"), ["1", "3", "4", "6", "7", "12", "25"], "month 1–12, day of month, dayofweek 0 = Monday, quarter 1–4.")
@mcq_t("dates")
def m_days(rng):
    a, b = rng.randint(1, 10), rng.randint(11, 28); setup = PD + f"s = pd.to_datetime(pd.Series(['2026-03-{b:02d}'])) - pd.to_datetime(pd.Series(['2026-03-{a:02d}']))"
    return finish(rng, "m_days", f"What is `(pd.to_datetime('2026-03-{b:02d}') - pd.to_datetime('2026-03-{a:02d}'))` as `.dt.days`?", setup, run(setup, "int(s.dt.days[0])"), [repr(b - a + 1), repr(b - a - 1), repr(b)], "Subtracting dates gives a timedelta; .dt.days counts whole days between them.")
@mcq_t("dates")
def m_format(rng):
    return finish(rng, "m_format", "Which format reads '15/03/2026' as 15 March 2026?", "", "format='%d/%m/%Y'", ["format='%m/%d/%Y'", "format='%Y-%m-%d'", "format='%d/%m/%y'"], "%d day, %m month, %Y four-digit year (%y is two digits).")

# ---------------- coding tasks ----------------
@code_t("calc")
def k_bmi(rng):
    w = [rng.randint(45, 110) for _ in range(4)]; h = [round(rng.uniform(1.5, 1.9), 2) for _ in range(4)]
    return task("k_bmi", "BMI column", "Add a column `bmi` to `df`: weight divided by height squared, rounded to 1 decimal.",
                PD + f"df = pd.DataFrame({{'weight': {w}, 'height': {h}}})", "", [["df['bmi'].tolist()", [round(a / b ** 2, 1) for a, b in zip(w, h)], "bmi is wrong."]],
                "df['bmi'] = (df['weight'] / df['height'] ** 2).round(1)", "df['bmi'] = (df['weight'] / df['height'] ** 2).round(1)")
@code_t("calc")
def k_share(rng):
    t = [rng.randint(10, 99) * 100 for _ in range(4)]
    import pandas as _pd
    sh = (_pd.Series(t) / sum(t)).round(3)
    return task("k_share", "Share of the total", "Set `out` to `df` with two new columns made by one `assign`: `share`, each total over the grand total rounded to 3 decimals, and `pct`, share times 100. `df` must not change.",
                PD + f"df = pd.DataFrame({{'total': {t}}})", "out = ", [["out['share'].tolist()", sh.tolist(), "share is wrong."], ["out['pct'].round(1).tolist()", (sh * 100).round(1).tolist(), "pct is wrong."], ["df.columns.tolist()", ["total"], "df should not change."]],
                "df.assign(share=lambda d: (d['total'] / d['total'].sum()).round(3), pct=lambda d: d['share'] * 100)", "out = df.assign(share=lambda d: (d['total'] / d['total'].sum()).round(3), pct=lambda d: d['share'] * 100)")
@code_t("calc")
def k_apply(rng):
    s = [rng.choice([110, 125, 135, 150]) for _ in range(4)]; d = [rng.choice([70, 85, 95]) for _ in range(4)]
    def st(a, b): return "high" if a >= 140 or b >= 90 else ("elevated" if a >= 120 else "normal")
    return task("k_apply", "A rule with apply", "Write `stage(row)`: 'high' if sys ≥ 140 or dia ≥ 90, else 'elevated' if sys ≥ 120, else 'normal'. Set `df['stage']` with `df.apply(stage, axis=1)`.",
                PD + f"df = pd.DataFrame({{'sys': {s}, 'dia': {d}}})", "def stage(row):\n    pass\n", [["df['stage'].tolist()", [st(a, b) for a, b in zip(s, d)], "stage is wrong."]],
                "if row['sys'] >= 140 or row['dia'] >= 90: return 'high' ...", "def stage(row):\n    if row['sys'] >= 140 or row['dia'] >= 90:\n        return 'high'\n    if row['sys'] >= 120:\n        return 'elevated'\n    return 'normal'\ndf['stage'] = df.apply(stage, axis=1)")
@code_t("rules")
def k_where(rng):
    a = [rng.randint(20, 90) for _ in range(5)]
    return task("k_where", "Two groups", "Add `group` to `df`: 'older' for ages 65 and over, 'younger' otherwise, with `np.where`.",
                PD + f"df = pd.DataFrame({{'age': {a}}})", "", [["df['group'].tolist()", ["older" if x >= 65 else "younger" for x in a], "group is wrong."]],
                "np.where(df['age'] >= 65, 'older', 'younger')", "df['group'] = np.where(df['age'] >= 65, 'older', 'younger')")
@code_t("rules")
def k_select(rng):
    t = [round(rng.uniform(35.5, 40.5), 1) for _ in range(6)]
    def lab(x): return "high fever" if x >= 39 else ("fever" if x >= 38 else ("low" if x < 36 else "normal"))
    return task("k_select", "Several rules in order", "Set `df['level']` with `np.select`: 'high fever' for 39 and above, 'fever' for 38 and above, 'low' below 36, otherwise 'normal'.",
                PD + f"df = pd.DataFrame({{'temp': {t}}})", "", [["df['level'].tolist()", [lab(x) for x in t], "level is wrong: check the order of the conditions."]],
                "np.select([df['temp'] >= 39, df['temp'] >= 38, df['temp'] < 36], ['high fever', 'fever', 'low'], default='normal')", "df['level'] = np.select([df['temp'] >= 39, df['temp'] >= 38, df['temp'] < 36], ['high fever', 'fever', 'low'], default='normal')")
@code_t("rules")
def k_cut(rng):
    a = [rng.randint(1, 95) for _ in range(7)]
    def g(x): return "child" if x <= 17 else ("young" if x <= 39 else ("adult" if x <= 64 else "older"))
    return task("k_cut", "Age groups", "Set `df['group']` to `pd.cut` of age with bins [0, 17, 39, 64, 120] and labels child, young, adult, older, then convert it to text with `.astype(str)`. Set `counts` to a dictionary of group sizes (ints).",
                PD + f"df = pd.DataFrame({{'age': {a}}})", "", [["df['group'].tolist()", [g(x) for x in a], "group is wrong."], ["{k: int(v) for k, v in counts.items()}", {k: [g(x) for x in a].count(k) for k in set(g(x) for x in a)}, "counts is wrong."]],
                "pd.cut(df['age'], bins=[...], labels=[...]).astype(str); df['group'].value_counts().to_dict()", "df['group'] = pd.cut(df['age'], bins=[0, 17, 39, 64, 120], labels=['child', 'young', 'adult', 'older']).astype(str)\ncounts = df['group'].value_counts().to_dict()")
@code_t("strings")
def k_names(rng):
    n = rng.sample(PEOPLE, 3)
    return task("k_names", "Split names", "Add `first` and `last` columns to `df` from `name` (split on the space), and `label`, the last name in upper case, a comma and a space, then the first name.",
                PD + f"df = pd.DataFrame({{'name': {n!r}}})", "", [["df['first'].tolist()", [x.split()[0] for x in n], "first is wrong."], ["df['label'].tolist()", [f"{x.split()[1].upper()}, {x.split()[0]}" for x in n], "label is wrong."]],
                "df['name'].str.split(' ').str[0]; df['last'].str.upper() + ', ' + df['first']", "df['first'] = df['name'].str.split(' ').str[0]\ndf['last'] = df['name'].str.split(' ').str[-1]\ndf['label'] = df['last'].str.upper() + ', ' + df['first']")
@code_t("strings")
def k_flag(rng):
    notes = [rng.choice(["Diabetic, insulin", "post-op check", "type 2 DIABETES", "asthma", "diabetic foot"]) for _ in range(5)]
    return task("k_flag", "A flag from notes", "Add `diabetic` to `df`: True if `notes` contains 'diabet' in any capitals. Set `n` to how many are True.",
                PD + f"df = pd.DataFrame({{'notes': {notes!r}}})", "", [["df['diabetic'].tolist()", ["diabet" in x.lower() for x in notes], "diabetic is wrong: use case=False."], ["int(n)", sum("diabet" in x.lower() for x in notes), "n is wrong."]],
                "df['notes'].str.contains('diabet', case=False)", "df['diabetic'] = df['notes'].str.contains('diabet', case=False)\nn = df['diabetic'].sum()")
@code_t("strings")
def k_onehot(rng):
    w = [rng.choice(WARDS) for _ in range(5)]
    return task("k_onehot", "One-hot encode", "Set `X` to `pd.get_dummies(df, columns=['ward'], dtype=int)`, and `cols` to its list of column names.",
                PD + f"df = pd.DataFrame({{'patient': ['P1', 'P2', 'P3', 'P4', 'P5'], 'ward': {w!r}}})", "", [["cols", ["patient"] + [f"ward_{x}" for x in sorted(set(w))], "cols is wrong."], ["int(X.drop(columns=['patient']).sum().sum())", 5, "each row should have one 1."]],
                "pd.get_dummies(df, columns=['ward'], dtype=int)", "X = pd.get_dummies(df, columns=['ward'], dtype=int)\ncols = X.columns.tolist()")
@code_t("dates")
def k_stay(rng):
    a = [rng.randint(1, 10) for _ in range(3)]; b = [x + rng.randint(1, 15) for x in a]
    return task("k_stay", "Length of stay", "Convert `admitted` and `discharged` with `pd.to_datetime`, then add `days`, the length of stay in whole days.",
                PD + f"df = pd.DataFrame({{'admitted': {['2026-03-%02d' % x for x in a]!r}, 'discharged': {['2026-03-%02d' % x for x in b]!r}}})", "", [["df['days'].tolist()", [y - x for x, y in zip(a, b)], "days is wrong."]],
                "df['days'] = (pd.to_datetime(df['discharged']) - pd.to_datetime(df['admitted'])).dt.days", "df['admitted'] = pd.to_datetime(df['admitted'])\ndf['discharged'] = pd.to_datetime(df['discharged'])\ndf['days'] = (df['discharged'] - df['admitted']).dt.days")
@code_t("dates")
def k_parts(rng):
    ds = ["2026-%02d-%02d" % (rng.randint(1, 12), rng.randint(1, 28)) for _ in range(4)]
    import datetime as _d
    dd = [_d.date.fromisoformat(x) for x in ds]
    return task("k_parts", "Parts of dates", "`when` holds dates as text. Set `t` to them as datetimes, `months` to their month numbers as a list, and `weekend` to a list of True/False for Saturday or Sunday.",
                PD + f"when = pd.Series({ds!r})", "", [["months", [x.month for x in dd], "months is wrong."], ["weekend", [x.weekday() >= 5 for x in dd], "weekend is wrong."]],
                "t = pd.to_datetime(when); t.dt.month.tolist(); (t.dt.dayofweek >= 5).tolist()", "t = pd.to_datetime(when)\nmonths = t.dt.month.tolist()\nweekend = (t.dt.dayofweek >= 5).tolist()")
@code_t("dates")
def k_gaps(rng):
    seen = sorted(rng.sample(range(1, 11), 6)); missing = [d for d in range(1, 11) if d not in seen]
    return task("k_gaps", "Days with no admissions", "Set `all_days` to every day from 2026-03-01 to 2026-03-10 with `pd.date_range`, and `quiet` to the list of day numbers (1–31) that are not in `seen`.",
                PD + f"seen = pd.to_datetime({['2026-03-%02d' % d for d in seen]!r})", "", [["len(all_days)", 10, "all_days should have 10 days."], ["quiet", missing, "quiet is wrong."]],
                "pd.date_range('2026-03-01', '2026-03-10'); all_days.difference(seen).day.tolist()", "all_days = pd.date_range('2026-03-01', '2026-03-10')\nquiet = all_days.difference(seen).day.tolist()")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
