# pandas lesson 1 (Series, DataFrames, loading data): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

PEOPLE = ["Ayesha", "Bilal", "Chen", "Dana", "Emeka", "Farah", "Gita", "Hamza"]
WARDS = ["A1", "B2", "C3"]
PD = "import pandas as pd\nimport numpy as np\nimport io\n"

def table(rng, n=None):
    n = n or rng.randint(5, 7); names = rng.sample(PEOPLE, n)
    return {"name": names, "age": [rng.randint(18, 90) for _ in names], "ward": [rng.choice(WARDS) for _ in names], "temp": [round(rng.uniform(36, 40), 1) for _ in names]}
def counts(xs):
    c = {}
    for x in xs: c[x] = c.get(x, 0) + 1
    return c

# ---------------- multiple choice ----------------
@mcq_t("series")
def m_align(rng):
    k = rng.sample(["x", "y", "z", "w"], 3); a = {k[0]: rng.randint(1, 9), k[1]: rng.randint(1, 9)}; b = {k[1]: rng.randint(10, 30), k[2]: rng.randint(10, 30)}
    pick = rng.choice([k[0], k[1]]); setup = PD + f"a = pd.Series({a!r})\nb = pd.Series({b!r})"; e = f"(a + b)[{pick!r}]"
    right = "nan" if pick == k[0] else repr(float(a[k[1]] + b[k[1]]))
    return finish(rng, "m_align", f"`a = pd.Series({a!r})`, `b = pd.Series({b!r})`. What is `{e}`?", setup, right, [repr(float(list(a.values())[0] + list(b.values())[0])), "KeyError", "nan" if right != "nan" else repr(float(a[k[0]]))], "pandas adds values with the same label; a label found in only one Series gives NaN.")
@mcq_t("series")
def m_idx(rng):
    v = rng.sample(range(2, 20), 4); lab = ["P1", "P2", "P3", "P4"]; f = rng.choice(["idxmax", "idxmin"]); setup = PD + f"s = pd.Series({v}, index={lab!r})"; e = f"s.{f}()"
    i = v.index(max(v)) if f == "idxmax" else v.index(min(v))
    return finish(rng, "m_idx", f"`s = pd.Series({v}, index={lab!r})`. What is `{e}`?", setup, repr(lab[i]), [repr(max(v) if f == "idxmax" else min(v)), repr(i), repr(lab[3 - i])], "idxmax and idxmin return the label of the largest or smallest value, not the value or a position.")
@mcq_t("series")
def m_vc(rng):
    w = rng.choice([["A1", "B2", "A1", "C3", "A1", "B2"], ["B2", "B2", "C3", "A1", "B2", "C3", "C3", "C3"]]); setup = PD + f"s = pd.Series({w!r})"; f = rng.choice(["vc", "n"])
    c = counts(w); top = max(c, key=c.get)
    if f == "vc": return finish(rng, "m_vc", f"`s = pd.Series({w!r})`. What is `s.value_counts().index[0]`?", setup, repr(top), [repr(w[0]), repr(sorted(c)[0]), repr(c[top])], "value_counts sorts by count, most common first.")
    return finish(rng, "m_vc", f"`s = pd.Series({w!r})`. What is `s.nunique()`?", setup, repr(len(c)), [repr(len(w)), repr(max(c.values())), "1"], "nunique counts distinct values.")
@mcq_t("series")
def m_mask(rng):
    v = rng.sample(range(1, 15), 5); lab = ["a", "b", "c", "d", "e"]; lim = rng.choice([5, 7, 9]); setup = PD + f"s = pd.Series({v}, index={lab!r})"; e = f"s[s > {lim}].index.tolist()"
    return finish(rng, "m_mask", f"`s = pd.Series({v}, index={lab!r})`. What is `{e}`?", setup, run(setup, e), [repr([x for x in v if x > lim]), repr([i for i, x in enumerate(v) if x > lim]), repr([l for l, x in zip(lab, v) if x <= lim])], "A mask keeps the matching values together with their labels.")
@mcq_t("frame")
def m_shape(rng):
    d = table(rng); setup = PD + f"df = pd.DataFrame({d!r})"; e = rng.choice(["df.shape", "len(df)", "len(df.columns)"])
    return finish(rng, "m_shape", f"`df = pd.DataFrame(...)` from a dictionary of 4 lists, each of length {len(d['name'])}. What is `{e}`?", setup, run(setup, e), [repr((4, len(d["name"]))), repr(len(d["name"]) * 4), "4", repr(len(d["name"]))], "Each list becomes a column; shape is (rows, columns); len gives rows.")
@mcq_t("frame")
def m_gap(rng):
    a = [rng.randint(20, 80) for _ in range(3)]; gap = rng.choice([True, False]); src = repr(a[:2] + [None]) if gap else repr(a); setup = PD + f"df = pd.DataFrame({{'age': {src}}})"
    return finish(rng, "m_gap", f"`df = pd.DataFrame({{'age': {src}}})`. What is `df['age'].dtype.kind`? (`'i'` int, `'f'` float, `'O'` object)", setup, run(setup, "df['age'].dtype.kind"), ["'i'", "'f'", "'O'", "'b'"], "A missing value becomes NaN, which is a float, so the whole column becomes float.")
@mcq_t("frame")
def m_rows(rng):
    rows = [{"p": "P1", "age": 34}, {"p": "P2", "age": 71, "ward": "B2"}]
    return finish(rng, "m_rows", "`pd.DataFrame([{'p': 'P1', 'age': 34}, {'p': 'P2', 'age': 71, 'ward': 'B2'}])`: what is in the `ward` column for P1?", PD, "NaN", ["an empty string", "'B2', copied from P2", "a KeyError is raised"], "Each dictionary is a row; a key missing from a row becomes NaN.")
@mcq_t("frame")
def m_setidx(rng):
    d = table(rng, 4); i = rng.randint(0, 3); setup = PD + f"df = pd.DataFrame({d!r}).set_index('name')"; e = f"int(df.loc[{d['name'][i]!r}, 'age'])"
    return finish(rng, "m_setidx", f"After `df = pd.DataFrame(data).set_index('name')`, what is `df.loc[{d['name'][i]!r}, 'age']`? (data: {d})", setup, run(setup, e), [repr(d["age"][(i + 1) % 4]), "KeyError", repr(i)], "set_index makes the names the row labels, so loc can look a row up by name.")
@mcq_t("load")
def m_sep(rng):
    return finish(rng, "m_sep", "A file uses `;` between values. What does plain `pd.read_csv(f)` give?", "", "One column holding each whole line", ["The right columns: pandas guesses the separator", "An error, and nothing is read", "Every second value skipped"], "The default separator is a comma; pass sep=';'.")
@mcq_t("load")
def m_na(rng):
    tok = rng.choice(["n/a", "-", "?"]); a, b = rng.randint(20, 60), rng.randint(20, 60); txt = f"age\\n{a}\\n{tok}\\n{b}\\n"; withna = rng.choice([True, False])
    setup = PD + f"df = pd.read_csv(io.StringIO('{txt}'){', na_values=[' + repr(tok) + ']' if withna else ''})"; e = "df['age'].dtype.kind"
    return finish(rng, "m_na", f"`pd.read_csv(io.StringIO('{txt}'){', na_values=[' + repr(tok) + ']' if withna else ''})`. What is `df['age'].dtype.kind`? (`'i'` int, `'f'` float, `'O'` text)", setup, run(setup, e), ["'i'", "'f'", "'O'", "'b'"], "An unknown marker makes the whole column text; listed in na_values it becomes NaN, so the column is float.")
@mcq_t("load")
def m_dayfirst(rng):
    d, m = rng.randint(1, 12), rng.randint(1, 12)
    while d == m: m = rng.randint(1, 12)
    df_ = rng.choice([True, False]); setup = PD + f"t = pd.read_csv(io.StringIO('when\\n{d:02d}/{m:02d}/2026\\n'), parse_dates=['when']{', dayfirst=True' if df_ else ''})"; e = "int(t['when'][0].month)"
    return finish(rng, "m_dayfirst", f"`pd.read_csv(..., parse_dates=['when']{', dayfirst=True' if df_ else ''})` reads the date `{d:02d}/{m:02d}/2026`. What is its month?", setup, run(setup, e), [repr(d), repr(m), "2026", "1"], "Without dayfirst, pandas reads nn/nn as month/day; with dayfirst=True as day/month.")
@mcq_t("load")
def m_index_false(rng):
    return finish(rng, "m_index_false", "You save with `df.to_csv('out.csv')` and read it back with `pd.read_csv('out.csv')`. What extra column appears?", "", "'Unnamed: 0', the old index", ["None: the file is identical", "'index', with the row count", "A copy of the last column"], "to_csv writes the index unless index=False; reading it back makes it an unnamed column.")
@mcq_t("explore")
def m_explore(rng):
    q, a = rng.choice([("how many values are missing in each column", "df.isna().sum()"), ("the count, mean, std, quartiles, min and max of numeric columns", "df.describe()"), ("each column's type and non-missing count", "df.info()"), ("how many distinct values each column has", "df.nunique()"), ("five random rows", "df.sample(5)")])
    return finish(rng, "m_explore", f"Which call shows {q}?", "", a, [x for x in ["df.isna().sum()", "df.describe()", "df.info()", "df.nunique()", "df.sample(5)", "df.head()"] if x != a][:3], "shape, head, info, describe, isna().sum(), value_counts and nunique make up the first look at a dataset.")
@mcq_t("explore")
def m_desc(rng):
    v = sorted(rng.sample(range(1, 20), 4)) + [rng.randint(60, 99)]; f = rng.choice(["50%", "mean", "max", "count"]); setup = PD + f"s = pd.Series({v})"; e = f"float(s.describe()[{f!r}])"
    return finish(rng, "m_desc", f"`s = pd.Series({v})`. What is `s.describe()['{f}']`?", setup, run(setup, e), [repr(float(sorted(v)[2])), repr(float(sum(v) / 5)), repr(float(max(v))), repr(5.0)], "describe gives count, mean, std, min, 25%, 50% (the median), 75% and max.")
@mcq_t("explore")
def m_unique(rng):
    ids = rng.sample(["P1", "P2", "P3", "P4", "P5"], 4); dup = rng.choice([True, False])
    if dup: ids[-1] = ids[0]
    setup = PD + f"df = pd.DataFrame({{'patient': {ids!r}}})"
    return finish(rng, "m_unique", f"`df['patient']` holds {ids}. What is `df['patient'].is_unique`?", setup, run(setup, "bool(df['patient'].is_unique)"), ["True", "False", "4", "None"], "is_unique is True only when no value repeats.")

# ---------------- coding tasks ----------------
@code_t("series")
def k_series(rng):
    v = rng.sample(range(2, 15), 5); lab = rng.sample(["P1", "P2", "P3", "P4", "P5", "P6"], 5)
    return task("k_series", "A labelled column", "Make `days`, a Series of `stays` with `ids` as its index. Set `long` to the ids of stays above 6 (a list), and `worst` to the id of the longest stay.",
                PD + f"stays = {v}\nids = {lab!r}", "import pandas as pd\n", [["days.index.tolist()", lab, "days should use ids as its index."], ["list(long)", [l for l, x in zip(lab, v) if x > 6], "long is wrong."], ["worst", lab[v.index(max(v))], "worst is wrong."]],
                "pd.Series(stays, index=ids); days[days > 6].index.tolist(); days.idxmax()", "import pandas as pd\ndays = pd.Series(stays, index=ids)\nlong = days[days > 6].index.tolist()\nworst = days.idxmax()")
@code_t("series")
def k_months(rng):
    a = {"A1": rng.randint(50, 150), "B2": rng.randint(50, 150), "C3": rng.randint(50, 150)}; b = {"B2": rng.randint(50, 150), "A1": rng.randint(50, 150), "D4": rng.randint(10, 60)}
    exp = {k: float(a.get(k, 0) + b.get(k, 0)) for k in sorted(set(a) | set(b))}
    return task("k_months", "Add two months by ward", "Set `total` to `jan` plus `feb`, matched by ward, treating a ward missing from one month as 0. Then sort it by ward name.",
                PD + f"jan = pd.Series({a!r})\nfeb = pd.Series({b!r})", "", [["{k: float(v) for k, v in total.items()}", exp, "total is wrong: use jan.add(feb, fill_value=0)."], ["total.index.tolist()", sorted(exp), "total should be sorted by ward."]],
                "jan.add(feb, fill_value=0).sort_index()", "total = jan.add(feb, fill_value=0).sort_index()")
@code_t("series")
def k_vc(rng):
    w = [rng.choice(WARDS) for _ in range(9)]; c = counts(w)
    return task("k_vc", "Count the wards", "Set `n` to a dictionary from ward to number of patients (use `value_counts()` and `.to_dict()`), and `share_a1` to the share of patients in A1, rounded to 3 decimals.",
                PD + f"ward = pd.Series({w!r})", "", [["{k: int(v) for k, v in n.items()}", c, "n is wrong."], ["share_a1", round(c.get("A1", 0) / 9, 3), "share_a1 is wrong."]],
                "ward.value_counts().to_dict(); (ward == 'A1').mean()", "n = ward.value_counts().to_dict()\nshare_a1 = round(float((ward == 'A1').mean()), 3)")
@code_t("frame")
def k_make(rng):
    d = table(rng, 4)
    return task("k_make", "Build and inspect", "Make a DataFrame `df` from the dictionary `data`. Set `rows` to its number of rows and `oldest` to the highest age.",
                PD + f"data = {d!r}", "import pandas as pd\n", [["list(df.columns)", list(d), "df should have the columns of data."], ["int(rows)", 4, "rows should be 4."], ["int(oldest)", max(d["age"]), "oldest is wrong."]],
                "pd.DataFrame(data), len(df), df['age'].max()", "import pandas as pd\ndf = pd.DataFrame(data)\nrows = len(df)\noldest = df['age'].max()")
@code_t("frame")
def k_records(rng):
    recs = [{"id": f"P{i}", "age": rng.randint(20, 80)} for i in range(1, 4)]; recs[rng.randint(0, 2)]["ward"] = rng.choice(WARDS)
    return task("k_records", "From API records", "`records` is a list of dictionaries, one per patient. Set `df` to a DataFrame of them with `id` as the index, and `n_missing_ward` to how many patients have no ward.",
                PD + f"records = {recs!r}", "", [["df.index.tolist()", [r["id"] for r in recs], "df should use id as its index."], ["int(n_missing_ward)", 2, "n_missing_ward is wrong."]],
                "pd.DataFrame(records).set_index('id'); df['ward'].isna().sum()", "df = pd.DataFrame(records).set_index('id')\nn_missing_ward = df['ward'].isna().sum()")
@code_t("frame")
def k_cat(rng):
    w = [rng.choice(WARDS) for _ in range(6)]
    return task("k_cat", "Categories", "Change the `ward` column of `df` to the `category` type, and set `cats` to the list of its categories.",
                PD + f"df = pd.DataFrame({{'ward': {w!r}}})", "", [["str(df['ward'].dtype)", "category", "ward should be a category."], ["cats", sorted(set(w)), "cats is wrong."]],
                "df['ward'] = df['ward'].astype('category'); df['ward'].cat.categories.tolist()", "df['ward'] = df['ward'].astype('category')\ncats = df['ward'].cat.categories.tolist()")
@code_t("load")
def k_readcsv(rng):
    d = table(rng, 5); csv = "name,age,ward,temp\n" + "".join(f"{n},{a},{w},{t}\n" for n, a, w, t in zip(d["name"], d["age"], d["ward"], d["temp"]))
    return task("k_readcsv", "Read a CSV", "Read `text` with `pd.read_csv(io.StringIO(text))` into `df`. Set `avg_temp` to the average temperature rounded to 2 decimals, and `wards` to a dictionary from ward to number of patients.",
                PD + f"text = {csv!r}", "import pandas as pd\nimport io\n", [["round(float(avg_temp), 2)", round(sum(d["temp"]) / 5, 2), "avg_temp is wrong."], ["{k: int(v) for k, v in wards.items()}", counts(d["ward"]), "wards is wrong."]],
                "df['temp'].mean(); df['ward'].value_counts().to_dict()", "import pandas as pd\nimport io\ndf = pd.read_csv(io.StringIO(text))\navg_temp = round(df['temp'].mean(), 2)\nwards = df['ward'].value_counts().to_dict()")
@code_t("load")
def k_options(rng):
    rows = [(f"P{i}", rng.choice(WARDS), rng.choice([str(rng.randint(20, 80)), "n/a"]), f"{rng.randint(1, 28):02d}/0{rng.randint(1, 9)}/2026") for i in range(1, 5)]
    rows[0] = (rows[0][0], rows[0][1], "n/a", rows[0][3])
    txt = "patient;ward;age;admitted\n" + "".join(";".join(r) + "\n" for r in rows)
    return task("k_options", "Load a messy export", "Read `text`: it uses `;`, writes missing values as `n/a`, and dates day first. Use `patient` as the index and parse `admitted` as dates. Set `n_missing` to the number of missing ages and `first_day` to the day of the month of the first admission.",
                PD + f"text = {txt!r}", "import pandas as pd\nimport io\ndf = pd.read_csv(io.StringIO(text), )\n", [["df.index.tolist()", [r[0] for r in rows], "patient should be the index."], ["int(n_missing)", sum(r[2] == "n/a" for r in rows), "n_missing is wrong: did you pass na_values?"], ["int(first_day)", int(rows[0][3][:2]), "first_day is wrong: did you pass dayfirst=True?"]],
                "sep=';', na_values=['n/a'], parse_dates=['admitted'], dayfirst=True, index_col='patient'", "import pandas as pd\nimport io\ndf = pd.read_csv(io.StringIO(text), sep=';', na_values=['n/a'], parse_dates=['admitted'], dayfirst=True, index_col='patient')\nn_missing = df['age'].isna().sum()\nfirst_day = df['admitted'].iloc[0].day")
@code_t("load")
def k_write(rng):
    d = {"patient": ["P1", "P2"], "cost": [rng.randint(1000, 9000), rng.randint(1000, 9000)]}
    return task("k_write", "Write it back", "Set `out` to the CSV text of `df` without the index (use `df.to_csv(index=False)`, which returns a string when given no file).",
                PD + f"df = pd.DataFrame({d!r})", "out = ", [["out.splitlines()", ["patient,cost", f"P1,{d['cost'][0]}", f"P2,{d['cost'][1]}"], "out is wrong: leave out the index."]],
                "df.to_csv(index=False)", "out = df.to_csv(index=False)")
@code_t("explore")
def k_look(rng):
    n = rng.randint(8, 12); seed = rng.randint(0, 99)
    src = PD + f"rng = np.random.default_rng({seed})\ndf = pd.DataFrame({{'ward': rng.choice(['A1', 'B2', 'C3'], {n}), 'age': rng.integers(18, 95, {n}).astype(float)}})\ndf.loc[[1, 4], 'age'] = np.nan"
    ns = {}; exec(src, ns); df = ns["df"]
    return task("k_look", "The first look", "Set `rows` to the number of rows, `missing` to a dictionary of missing values per column (ints), and `median_age` to the median age as a float.",
                src, "", [["int(rows)", n, "rows is wrong."], ["{k: int(v) for k, v in missing.items()}", {k: int(v) for k, v in df.isna().sum().items()}, "missing is wrong."], ["float(median_age)", float(df["age"].median()), "median_age is wrong."]],
                "len(df), df.isna().sum().to_dict(), df['age'].median()", "rows = len(df)\nmissing = df.isna().sum().to_dict()\nmedian_age = float(df['age'].median())")
@code_t("explore")
def k_dupes(rng):
    ids = ["P1", "P2", "P3", "P4"]; ids.insert(rng.randint(1, 4), rng.choice(ids)); d = {"patient": ids, "days": [rng.randint(1, 9) for _ in ids]}
    return task("k_dupes", "Are the ids unique?", "Set `unique` to whether every patient id appears once (a Python bool) and `n_repeat` to how many ids repeat an earlier one.",
                PD + f"df = pd.DataFrame({d!r})", "", [["unique", False, "unique is wrong."], ["int(n_repeat)", 1, "n_repeat is wrong."]],
                "df['patient'].is_unique; df['patient'].duplicated().sum()", "unique = bool(df['patient'].is_unique)\nn_repeat = df['patient'].duplicated().sum()")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
