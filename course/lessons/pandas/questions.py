# pandas lesson: question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

PEOPLE = ["Ayesha", "Bilal", "Chen", "Dana", "Emeka", "Farah", "Gita", "Hamza"]
WARDS = ["A1", "B2", "C3"]
PD = "import pandas as pd\nimport numpy as np\n"

def table(rng, n=None):
    n = n or rng.randint(5, 7); names = rng.sample(PEOPLE, n)
    return {"name": names, "age": [rng.randint(18, 90) for _ in names], "ward": [rng.choice(WARDS) for _ in names], "temp": [round(rng.uniform(36, 40), 1) for _ in names]}
def df_src(d): return PD + f"df = pd.DataFrame({d!r})"

# ---------------- multiple choice ----------------
@mcq_t("frame")
def m_shape(rng):
    d = table(rng); setup = df_src(d); e = rng.choice(["df.shape", "len(df)", "list(df.columns)"])
    return finish(rng, "m_shape", f"`df` is a patient table. What is `{e}`?", setup, run(setup, e), [repr((4, len(d["name"]))), repr(4), repr(len(d["name"]) * 4)], "shape is (rows, columns); len counts rows.")
@mcq_t("frame")
def m_vc(rng):
    d = table(rng); w = rng.choice(d["ward"]); setup = df_src(d); e = f"int(df['ward'].value_counts()[{w!r}])"
    return finish(rng, "m_vc", f"What is `{e}`?", setup, run(setup, e), [repr(len(d["ward"])), repr(d["ward"].index(w)), "KeyError"], "value_counts counts how many times each value appears.")
@mcq_t("frame")
def m_type(rng):
    return finish(rng, "m_type", "What kind of object is `df['age']`?", "", "A Series", ["A DataFrame", "A list", "A dictionary"], "One column of a DataFrame is a Series; df[['age']] would be a one-column DataFrame.")
@mcq_t("select")
def m_filter(rng):
    d = table(rng); lim = rng.choice([40, 50, 60]); setup = df_src(d); e = rng.choice([f"df[df['age'] > {lim}]['name'].tolist()", f"len(df[df['temp'] >= 38])", f"df.loc[df['ward'] == 'B2', 'name'].tolist()"])
    return finish(rng, "m_filter", f"What is `{e}`?", setup, run(setup, e), [repr(d["name"][:2]), "0" if run(setup, e) != "0" else "1", "[]" if run(setup, e) != "[]" else repr(d["name"][:1])], "A condition on a column keeps the rows where it is True.")
@mcq_t("select")
def m_iloc(rng):
    d = table(rng); setup = df_src(d); e = rng.choice(["df.iloc[0]['name']", "df.iloc[-1]['age']", "df.iloc[1:3]['name'].tolist()"])
    return finish(rng, "m_iloc", f"What is `{e}`?", setup, run(setup, e), [repr(d["name"][1]), repr(d["age"][0]), repr(d["name"][1:4])], "iloc counts positions from 0, like a list.")
@mcq_t("select")
def m_and(rng):
    return finish(rng, "m_and", "Which keeps patients in ward B2 who are over 40?", "", "df[(df['ward'] == 'B2') & (df['age'] > 40)]", ["df[df['ward'] == 'B2' and df['age'] > 40]", "df[df['ward'] == 'B2' & df['age'] > 40]", "df[(df['ward'] == 'B2') and (df['age'] > 40)]"],
                  "Use & with each condition in brackets.")
@mcq_t("clean")
def m_na(rng):
    t = [rng.choice([None, round(rng.uniform(36, 40), 1)]) for _ in range(6)]
    if all(x is None for x in t): t[0] = 37.0
    setup = PD + f"s = pd.Series({t!r}, dtype=float)"; e = rng.choice(["int(s.isna().sum())", "len(s.dropna())", "round(float(s.mean()), 2)"])
    return finish(rng, "m_na", f"`s` holds temperatures with gaps. What is `{e}`?", setup, run(setup, e), [repr(len(t)), "0", "nan"], "isna finds gaps; dropna removes them; mean skips them.")
@mcq_t("clean")
def m_fill(rng):
    t = [37.0, None, 38.0, None]; setup = PD + f"s = pd.Series({t!r}, dtype=float).fillna(0)"; e = "s.tolist()"
    return finish(rng, "m_fill", "What is `s.tolist()`?", setup, run(setup, e), ["[37.0, 38.0]", "[37.0, 37.5, 38.0, 37.5]", "[0.0, 0.0, 0.0, 0.0]"], "fillna replaces only the missing values.")
@mcq_t("clean")
def m_str(rng):
    xs = [rng.choice([" ayesha", "BILAL ", "chen", " Dana "]) for _ in range(3)]; setup = PD + f"s = pd.Series({xs!r})"; e = "s.str.strip().str.title().tolist()"
    return finish(rng, "m_str", f"What is `{e}`?", setup, run(setup, e), [repr([x.title() for x in xs]), repr([x.strip() for x in xs]), "AttributeError"], ".str applies string methods to every value in the column.")
@mcq_t("group")
def m_gmean(rng):
    d = table(rng, 6); setup = df_src(d); w = rng.choice(d["ward"]); e = rng.choice([f"round(float(df.groupby('ward')['age'].mean()[{w!r}]), 1)", f"int(df.groupby('ward').size()[{w!r}])", f"float(df.groupby('ward')['temp'].max()[{w!r}])"])
    return finish(rng, "m_gmean", f"What is `{e}`?", setup, run(setup, e), [repr(round(sum(d["age"]) / len(d["age"]), 1)), repr(len(d["ward"])), repr(max(d["temp"]))], "groupby works out the summary separately for each ward.")
@mcq_t("group")
def m_gsize(rng):
    d = table(rng, 6); setup = df_src(d); e = "len(df.groupby('ward').size())"
    return finish(rng, "m_gsize", f"What is `{e}`?", setup, run(setup, e), [repr(len(d["ward"])), "3" if run(setup, e) != "3" else "2", "1"], "There is one row per different ward value.")
@mcq_t("group")
def m_gmeaning(rng):
    return finish(rng, "m_gmeaning", "What does `df.groupby('ward')['cost'].sum()` give?", "", "The total cost for each ward", ["One total for all wards", "The costs sorted by ward", "The number of wards"], "groupby splits by ward and sum adds the costs inside each group.")
@mcq_t("combine")
def m_newcol(rng):
    w, h = rng.randint(45, 110), round(rng.uniform(1.5, 1.9), 2); setup = PD + f"df = pd.DataFrame({{'w': [{w}], 'h': [{h}]}})\ndf['bmi'] = (df['w'] / df['h'] ** 2).round(1)"
    return finish(rng, "m_newcol", "What is `float(df['bmi'][0])`?", setup, run(setup, "float(df['bmi'][0])"), [repr(round(w / h, 1)), repr(round(w * h ** 2, 1)), "KeyError"], "New columns are built from whole columns, with the power done first.")
@mcq_t("combine")
def m_merge(rng):
    how = rng.choice(["inner", "left"]); setup = PD + f"p = pd.DataFrame({{'pid': ['P1', 'P2'], 'name': ['Ayesha', 'Bilal']}})\nv = pd.DataFrame({{'pid': ['P1', 'P3', 'P1'], 'cost': [2000, 950, 1800]}})\nm = pd.merge(v, p, on='pid', how={how!r})"
    return finish(rng, "m_merge", f"`how={how!r}`. What is `len(m)`?", setup, run(setup, "len(m)"), ["2", "3", "5"], "inner keeps only keys in both tables; left keeps every row of the left table.")
@mcq_t("combine")
def m_sort(rng):
    d = table(rng); setup = df_src(d); e = rng.choice(["df.sort_values('age')['name'].iloc[0]", "df.sort_values('temp', ascending=False)['name'].iloc[0]"])
    return finish(rng, "m_sort", f"What is `{e}`?", setup, run(setup, e), [repr(d["name"][0]), repr(d["name"][-1]), "KeyError"], "sort_values orders rows by a column; ascending=False puts the biggest first.")

# ---------------- coding tasks ----------------
@code_t("frame")
def k_make(rng):
    d = table(rng, 4)
    return task("k_make", "Build and inspect", "Make a DataFrame `df` from the dictionary `data`. Set `rows` to its number of rows and `oldest` to the highest age.",
                PD + f"data = {d!r}", "import pandas as pd\n", [["list(df.columns)", list(d), "df should have the columns of data."], ["int(rows)", 4, "rows should be 4."], ["int(oldest)", max(d["age"]), "oldest is wrong."]],
                "pd.DataFrame(data), len(df), df['age'].max()", "import pandas as pd\ndf = pd.DataFrame(data)\nrows = len(df)\noldest = df['age'].max()")
@code_t("frame")
def k_readcsv(rng):
    d = table(rng, 5); csv = "name,age,ward,temp\n" + "".join(f"{n},{a},{w},{t}\n" for n, a, w, t in zip(d["name"], d["age"], d["ward"], d["temp"]))
    from collections import Counter as _C; top = sorted(_C(d["ward"]).items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    return task("k_readcsv", "Read a CSV", "Read `text` with `pd.read_csv(io.StringIO(text))` into `df`. Set `avg_temp` to the average temperature rounded to 2 decimals, and `wards` to a dictionary from ward to number of patients.",
                PD + f"import io\ntext = {csv!r}", "import pandas as pd\nimport io\n", [["round(float(avg_temp), 2)", round(sum(d["temp"]) / 5, 2), "avg_temp is wrong."], ["{k: int(v) for k, v in wards.items()}", dict(_C(d["ward"])), "wards is wrong."]],
                "df['temp'].mean(); df['ward'].value_counts().to_dict()", "import pandas as pd\nimport io\ndf = pd.read_csv(io.StringIO(text))\navg_temp = round(df['temp'].mean(), 2)\nwards = df['ward'].value_counts().to_dict()")
@code_t("select")
def k_fever(rng):
    d = table(rng, 6); d["temp"][0] = 38.5
    return task("k_fever", "Fever list", "Set `fever` to the names of patients with a temperature of 38 or more, and `older_b2` to the names of patients in ward B2 over 40, both as lists.",
                df_src(d), "", [["fever", [n for n, t in zip(d["name"], d["temp"]) if t >= 38], "fever is wrong."], ["older_b2", [n for n, w, a in zip(d["name"], d["ward"], d["age"]) if w == "B2" and a > 40], "older_b2 is wrong."]],
                "df.loc[df['temp'] >= 38, 'name'].tolist(); use & for two conditions.", "fever = df.loc[df['temp'] >= 38, 'name'].tolist()\nolder_b2 = df.loc[(df['ward'] == 'B2') & (df['age'] > 40), 'name'].tolist()")
@code_t("select")
def k_update(rng):
    d = table(rng, 5); n = rng.choice(d["name"]); w = rng.choice([x for x in WARDS if x != d["ward"][d["name"].index(n)]]); exp = [w if x == n else y for x, y in zip(d["name"], d["ward"])]
    return task("k_update", "Move a patient", f"**{n}** moves to ward **{w}**. Change `df` with `loc` so that patient's ward is {w}.",
                df_src(d), "", [["df['ward'].tolist()", exp, "The ward column is wrong."]], "df.loc[df['name'] == ..., 'ward'] = ...", f"df.loc[df['name'] == {n!r}, 'ward'] = {w!r}")
@code_t("clean")
def k_clean(rng):
    names = [rng.choice([" ayesha", "BILAL ", "chen", " dana "]) for _ in range(4)]; ages = [rng.choice([str(rng.randint(18, 90)), None]) for _ in range(4)]; ages[0] = "40"
    temps = [rng.choice([round(rng.uniform(36, 40), 1), None]) for _ in range(4)]; temps[0] = 37.0
    known = [t for t in temps if t is not None]; mean = sum(known) / len(known)
    return task("k_clean", "Clean a messy table", "Clean `df`: tidy `name` with `.str.strip().str.title()`, turn `age` into numbers with `pd.to_numeric`, and fill missing `temp` values with the average temperature.",
                PD + f"df = pd.DataFrame({{'name': {names!r}, 'age': {ages!r}, 'temp': pd.Series({temps!r}, dtype=float)}})", "",
                [["df['name'].tolist()", [x.strip().title() for x in names], "name is not clean."], ["[None if pd.isna(a) else float(a) for a in df['age']]", [None if a is None else float(a) for a in ages], "age should be numbers, with gaps left as NaN."], ["[round(float(t), 3) for t in df['temp']]", [round(t if t is not None else mean, 3) for t in temps], "temp gaps should be filled with the average."]],
                "df['age'] = pd.to_numeric(df['age']); df['temp'] = df['temp'].fillna(df['temp'].mean())", "df['name'] = df['name'].str.strip().str.title()\ndf['age'] = pd.to_numeric(df['age'])\ndf['temp'] = df['temp'].fillna(df['temp'].mean())")
@code_t("clean")
def k_dupes(rng):
    xs = [(n, rng.choice(WARDS).lower()) for n in rng.sample(PEOPLE, 4)]; rows = xs + [xs[0], xs[2]]
    return task("k_dupes", "Rename and deduplicate", "Rename the columns `'Patient Name'` to `name` and `'Ward'` to `ward`, put ward in upper case, and drop duplicate rows. Keep the result in `df`.",
                PD + f"df = pd.DataFrame({[list(r) for r in rows]!r}, columns=['Patient Name', 'Ward'])", "",
                [["list(df.columns)", ["name", "ward"], "Columns should be name and ward."], ["df.values.tolist()", [[n, w.upper()] for n, w in xs], "Rows should be unique, with wards in upper case."]],
                "rename(columns={...}), .str.upper(), drop_duplicates()", "df = df.rename(columns={'Patient Name': 'name', 'Ward': 'ward'})\ndf['ward'] = df['ward'].str.upper()\ndf = df.drop_duplicates()")
@code_t("group")
def k_ward(rng):
    d = table(rng, 7)
    exp = {w: round(sum(a for a, x in zip(d["age"], d["ward"]) if x == w) / d["ward"].count(w), 1) for w in sorted(set(d["ward"]))}
    cnt = {w: d["ward"].count(w) for w in sorted(set(d["ward"]))}
    return task("k_ward", "Per-ward summary", "Set `mean_age` to the average age per ward (rounded to 1 decimal) and `count` to the number of patients per ward, both with `groupby`.",
                df_src(d), "", [["{k: round(float(v), 1) for k, v in mean_age.items()}", exp, "mean_age is wrong."], ["{k: int(v) for k, v in count.items()}", cnt, "count is wrong."]],
                "df.groupby('ward')['age'].mean().round(1); df.groupby('ward').size()", "mean_age = df.groupby('ward')['age'].mean().round(1)\ncount = df.groupby('ward').size()")
@code_t("group")
def k_top(rng):
    s = {"shop": [rng.choice(["North", "South", "East"]) for _ in range(8)], "sales": [rng.randint(50, 300) for _ in range(8)]}
    tot = {}
    for a, b in zip(s["shop"], s["sales"]): tot[a] = tot.get(a, 0) + b
    best = max(sorted(tot), key=lambda k: tot[k])
    return task("k_top", "Best shop", "`df` holds one row per sale with the columns shop and sales. Set `totals` to total sales per shop and `best` to the name of the shop with the highest total.",
                PD + f"df = pd.DataFrame({s!r})", "", [["{k: int(v) for k, v in totals.items()}", tot, "totals is wrong."], ["best", best, f"best should be {best!r}."]],
                "df.groupby('shop')['sales'].sum(), then .idxmax()", "totals = df.groupby('shop')['sales'].sum()\nbest = totals.idxmax()")
@code_t("combine")
def k_bmi(rng):
    w = [rng.randint(45, 110) for _ in range(4)]; h = [round(rng.uniform(1.5, 1.9), 2) for _ in range(4)]; b = [round(x / y ** 2, 1) for x, y in zip(w, h)]
    return task("k_bmi", "A new column", "Add a column `bmi` (weight / height², rounded to 1) and a column `group` that is `'over'` when bmi is 25 or more and `'healthy'` otherwise.",
                PD + f"df = pd.DataFrame({{'weight': {w}, 'height': {h}}})", "", [["df['bmi'].tolist()", b, "bmi is wrong."], ["df['group'].tolist()", ["over" if x >= 25 else "healthy" for x in b], "group is wrong."]],
                "(df['weight'] / df['height'] ** 2).round(1); .apply(lambda b: ...)", "df['bmi'] = (df['weight'] / df['height'] ** 2).round(1)\ndf['group'] = df['bmi'].apply(lambda b: 'over' if b >= 25 else 'healthy')")
@code_t("combine")
def k_merge(rng):
    pts = {"pid": ["P1", "P2", "P3"], "name": rng.sample(PEOPLE, 3)}; vis = {"pid": [rng.choice(["P1", "P2", "P3"]) for _ in range(5)], "cost": [rng.choice([500, 950, 1800, 2000]) for _ in range(5)]}
    nm = dict(zip(pts["pid"], pts["name"])); tot = {}
    for p, c in zip(vis["pid"], vis["cost"]): tot[nm[p]] = tot.get(nm[p], 0) + c
    return task("k_merge", "Join two tables", "Join `visits` to `patients` on `pid` into `both`, then set `spent` to the total cost per patient name.",
                PD + f"patients = pd.DataFrame({pts!r})\nvisits = pd.DataFrame({vis!r})", "", [["len(both)", 5, "both should have one row per visit."], ["{k: int(v) for k, v in spent.items()}", tot, "spent is wrong."]],
                "pd.merge(visits, patients, on='pid'); both.groupby('name')['cost'].sum()", "both = pd.merge(visits, patients, on='pid')\nspent = both.groupby('name')['cost'].sum()")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
