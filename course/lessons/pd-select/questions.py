# pandas lesson 2 (selecting and filtering): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

PEOPLE = ["Ayesha", "Bilal", "Chen", "Dana", "Emeka", "Farah", "Gita", "Hamza"]
WARDS = ["A1", "B2", "C3"]
PD = "import pandas as pd\nimport numpy as np\n"

def table(rng, n=None):
    n = n or rng.randint(5, 7); names = rng.sample(PEOPLE, n)
    return {"name": names, "age": rng.sample(range(18, 90), n), "ward": [rng.choice(WARDS) for _ in names], "temp": [t / 10 for t in rng.sample(range(360, 400), n)]}   # no ties, so orders are unambiguous
def df_src(d, idx=False): return PD + f"df = pd.DataFrame({d!r})" + (".set_index('name')" if idx else "")

# ---------------- multiple choice ----------------
@mcq_t("cols")
def m_kind(rng):
    e = rng.choice(['df["age"]', 'df[["age"]]', 'df[["age", "ward"]]', 'df.loc[:, "age"]', 'df.iloc[:, [1]]']); d = table(rng); setup = df_src(d)
    return finish(rng, "m_kind", f"What type does `{e}` return?", setup, run(setup, f"type({e}).__name__"), ["'Series'", "'DataFrame'", "'list'", "'ndarray'"], "One name gives a Series; a list of names (even of one) gives a DataFrame.")
@mcq_t("cols")
def m_keyerr(rng):
    col = rng.choice(["Age ", "AGE", "age_years"]); setup = PD + f"df = pd.DataFrame({{{col!r}: [34, 71]}})"
    return finish(rng, "m_keyerr", f"The file's header is `{col!r}`. What does `df['age']` give?", setup, run(setup, "df['age']"), ["KeyError", "[34, 71]", "an empty Series", "None"], "Column names must match exactly, including capitals and spaces.")
@mcq_t("cols")
def m_drop(rng):
    d = table(rng); setup = df_src(d) + "\ndf.drop(columns=['temp'])"
    return finish(rng, "m_drop", "After `df.drop(columns=['temp'])` on its own line, what is `'temp' in df.columns`?", setup, run(setup, "'temp' in df.columns"), ["True", "False", "KeyError", "None"], "drop returns a new table; df is unchanged unless you assign the result back.")
@mcq_t("locs")
def m_loc(rng):
    d = table(rng, 5); setup = df_src(d, idx=True); n = d["name"]; e = rng.choice([f"df.loc[{n[1]!r}, 'age']", f"len(df.loc[{n[1]!r}:{n[3]!r}])", f"df.loc[[{n[0]!r}, {n[4]!r}], 'ward'].tolist()"])
    e2 = f"int({e})" if "age" in e and "len" not in e else e
    return finish(rng, "m_loc", f"`df` has the names as its index (in order {n}). What is `{e}`?", setup, run(setup, e2), [repr(d["age"][2]), "2", repr(d["ward"][:2]), "KeyError"], "loc selects by label; a label slice includes its end.")
@mcq_t("locs")
def m_iloc(rng):
    d = table(rng); setup = df_src(d); e = rng.choice(["df.iloc[0]['name']", "int(df.iloc[-1]['age'])", "df.iloc[1:3]['name'].tolist()", "len(df.iloc[1:3])"])
    return finish(rng, "m_iloc", f"What is `{e}`? (names in order: {d['name']})", setup, run(setup, e), [repr(d["name"][1]), repr(d["age"][0]), repr(d["name"][1:4]), "3"], "iloc counts positions from 0, and its slices exclude the end.")
@mcq_t("locs")
def m_sorted_loc(rng):
    names = rng.sample(PEOPLE, 4); ages = rng.sample(range(20, 90), 4); f = rng.choice(["loc", "iloc"]); setup = PD + f"df = pd.DataFrame({{'name': {names!r}, 'age': {ages}}}).sort_values('age', ascending=False)"
    e = f"df.{f}[0, 'name']" if f == "loc" else "df.iloc[0]['name']"
    return finish(rng, "m_sorted_loc", f"`df` (names {names}, ages {ages}) is sorted by age, oldest first. What is `{e}`?", setup, run(setup, e), [repr(names[0]), repr(names[ages.index(max(ages))]), repr(names[ages.index(min(ages))]), "KeyError"], "After sorting, loc[0] still finds the row labelled 0; iloc[0] is the row now at the top.")
@mcq_t("filter")
def m_filter(rng):
    d = table(rng); lim = rng.choice([40, 50, 60]); setup = df_src(d); e = rng.choice([f"df[df['age'] > {lim}]['name'].tolist()", "len(df[df['temp'] >= 38])", "df.loc[df['ward'] == 'B2', 'name'].tolist()"])
    r = run(setup, e)
    return finish(rng, "m_filter", f"What is `{e}`?", setup, r, [repr(d["name"][:2]), "0" if r != "0" else "1", "[]" if r != "[]" else repr(d["name"][:1])], "A condition on a column keeps the rows where it is True.")
@mcq_t("filter")
def m_and(rng):
    return finish(rng, "m_and", "Which keeps patients in ward B2 who are over 40?", "", "df[(df['ward'] == 'B2') & (df['age'] > 40)]", ["df[df['ward'] == 'B2' and df['age'] > 40]", "df[df['ward'] == 'B2' & df['age'] > 40]", "df[(df['ward'] == 'B2') and (df['age'] > 40)]"], "Use & with each condition in brackets.")
@mcq_t("filter")
def m_isin(rng):
    d = table(rng); pick = rng.sample(WARDS, 2); f = rng.choice(["isin", "between"]); setup = df_src(d)
    e = f"len(df[df['ward'].isin({pick!r})])" if f == "isin" else "len(df[df['age'].between(30, 60)])"
    return finish(rng, "m_isin", f"`df` has wards {d['ward']} and ages {d['age']}. What is `{e}`?", setup, run(setup, e), [repr(len(d["name"])), "0", "1", "2", "3"], "isin tests membership in a list; between keeps values in an inclusive range.")
@mcq_t("filter")
def m_query(rng):
    return finish(rng, "m_query", "Inside `df.query()`, how do you refer to a Python variable called `limit`?", "", "@limit", ["{limit}", "$limit", "limit with no mark"], "Bare names are columns; names with @ are Python variables.")
@mcq_t("sort")
def m_sort(rng):
    d = table(rng); f = rng.choice(["asc", "desc", "nl"]); setup = df_src(d)
    e = {"asc": "df.sort_values('age')['name'].iloc[0]", "desc": "df.sort_values('age', ascending=False)['name'].iloc[0]", "nl": "df.nlargest(2, 'age')['name'].tolist()"}[f]
    young, old = d["name"][d["age"].index(min(d["age"]))], d["name"][d["age"].index(max(d["age"]))]
    return finish(rng, "m_sort", f"Names {d['name']}, ages {d['age']}. What is `{e}`?", setup, run(setup, e), [repr(young), repr(old), repr(d["name"][0]), repr([old, young])], "sort_values is ascending by default; nlargest gives the top rows, largest first.")
@mcq_t("sort")
def m_two(rng):
    return finish(rng, "m_two", "Which sorts by ward A to Z, and within each ward by days, longest first?", "", "df.sort_values(['ward', 'days'], ascending=[True, False])", ["df.sort_values('ward').sort_values('days')", "df.sort_values(['days', 'ward'], ascending=False)", "df.sort_values(['ward', 'days'])"], "List the keys in order of importance and give one ascending value per key.")
@mcq_t("set")
def m_chain(rng):
    return finish(rng, "m_chain", "Which line actually changes `df`?", "", 'df.loc[df["age"] > 65, "group"] = "older"', ['df[df["age"] > 65]["group"] = "older"', 'df.query("age > 65")["group"] = "older"', 'df.copy()[df["age"] > 65] = "older"'], "One loc with the condition and the column writes into df; the others change a temporary copy.")
@mcq_t("set")
def m_setval(rng):
    d = table(rng, 4); n = d["name"][rng.randint(0, 3)]; setup = df_src(d) + f"\ndf.loc[df['name'] == {n!r}, 'ward'] = 'ICU'"
    return finish(rng, "m_setval", f"After `df.loc[df['name'] == {n!r}, 'ward'] = 'ICU'`, how many rows have ward 'ICU'?", setup, run(setup, "int((df['ward'] == 'ICU').sum())"), ["0", "1", "4", "KeyError"], "loc with a condition changes exactly the matching rows.")

# ---------------- coding tasks ----------------
@code_t("cols")
def k_cols(rng):
    d = table(rng, 4)
    return task("k_cols", "Pick and reorder columns", "Set `small` to a DataFrame with just the `ward` and `name` columns, in that order, and `ages` to the age column as a list.",
                df_src(d), "", [["small.columns.tolist()", ["ward", "name"], "small should have ward then name."], ["ages", d["age"], "ages is wrong."]],
                "df[['ward', 'name']]; df['age'].tolist()", "small = df[['ward', 'name']]\nages = df['age'].tolist()")
@code_t("cols")
def k_tidy(rng):
    cols = rng.choice([[" Name", "AGE ", "Ward"], ["NAME ", " Age", " WARD "]])
    return task("k_tidy", "Tidy the column names", "The file's headers have stray spaces and capitals. Replace `df.columns` with the names stripped and in lower case, then drop the `ward` column (assign the result back to `df`).",
                PD + f"df = pd.DataFrame([['Asha', 34, 'A1']], columns={cols!r})", "", [["df.columns.tolist()", ["name", "age"], "df should have the columns name and age."]],
                "df.columns = df.columns.str.strip().str.lower(); df = df.drop(columns=['ward'])", "df.columns = df.columns.str.strip().str.lower()\ndf = df.drop(columns=['ward'])")
@code_t("locs")
def k_loc(rng):
    d = table(rng, 5); n = d["name"]; i = rng.randint(0, 4)
    return task("k_loc", "Look up by label", f"`df` uses names as its index. Set `age` to {n[i]}'s age with `loc`, `pair` to the wards of {n[0]} and {n[4]} as a list, and `first_two` to the first two rows by position.",
                df_src(d, idx=True), "", [["int(age)", d["age"][i], "age is wrong."], ["pair", [d["ward"][0], d["ward"][4]], "pair is wrong."], ["first_two.index.tolist()", n[:2], "first_two is wrong."]],
                f"df.loc[{n[i]!r}, 'age']; df.loc[[...], 'ward'].tolist(); df.iloc[:2]", f"age = df.loc[{n[i]!r}, 'age']\npair = df.loc[[{n[0]!r}, {n[4]!r}], 'ward'].tolist()\nfirst_two = df.iloc[:2]")
@code_t("locs")
def k_top_after(rng):
    d = table(rng, 5)
    return task("k_top_after", "The first row after sorting", "Sort `df` by temperature, highest first, into `s`. Set `hottest` to the name in the first row of `s` (by position), and `s0` to `s` with a fresh 0, 1, 2 index.",
                df_src(d), "", [["hottest", d["name"][d["temp"].index(max(d["temp"]))], "hottest is wrong: use iloc[0]."], ["s0.index.tolist()", list(range(5)), "s0 should have the index 0 to 4."]],
                "s = df.sort_values('temp', ascending=False); s.iloc[0]['name']; s.reset_index(drop=True)", "s = df.sort_values('temp', ascending=False)\nhottest = s.iloc[0]['name']\ns0 = s.reset_index(drop=True)")
@code_t("filter")
def k_fever(rng):
    d = table(rng, 6); d["temp"][0] = 38.5
    return task("k_fever", "Fever list", "Set `fever` to the names of patients with a temperature of 38 or more, and `older_b2` to the names of patients in ward B2 over 40, both as lists.",
                df_src(d), "", [["fever", [n for n, t in zip(d["name"], d["temp"]) if t >= 38], "fever is wrong."], ["older_b2", [n for n, w, a in zip(d["name"], d["ward"], d["age"]) if w == "B2" and a > 40], "older_b2 is wrong."]],
                "df.loc[df['temp'] >= 38, 'name'].tolist(); use & for two conditions.", "fever = df.loc[df['temp'] >= 38, 'name'].tolist()\nolder_b2 = df.loc[(df['ward'] == 'B2') & (df['age'] > 40), 'name'].tolist()")
@code_t("filter")
def k_isin(rng):
    d = table(rng, 6); pick = rng.sample(WARDS, 2)
    return task("k_isin", "Several wards, a range of ages", f"Set `in_wards` to the names of patients in wards {pick[0]} or {pick[1]} (use `isin`), and `middle` to the names of patients aged 30 to 60 inclusive (use `between`).",
                df_src(d), "", [["in_wards", [n for n, w in zip(d["name"], d["ward"]) if w in pick], "in_wards is wrong."], ["middle", [n for n, a in zip(d["name"], d["age"]) if 30 <= a <= 60], "middle is wrong."]],
                "df.loc[df['ward'].isin([...]), 'name'].tolist()", f"in_wards = df.loc[df['ward'].isin({pick!r}), 'name'].tolist()\nmiddle = df.loc[df['age'].between(30, 60), 'name'].tolist()")
@code_t("filter")
def k_query(rng):
    d = table(rng, 6); lim = rng.choice([40, 50, 60]); w = rng.choice(WARDS)
    return task("k_query", "Write it as a query", f"Using `df.query` and the variable `limit`, set `q` to the rows with an age above `limit` that are not in ward {w}.",
                df_src(d) + f"\nlimit = {lim}", "q = ", [["q['name'].tolist()", [n for n, a, x in zip(d["name"], d["age"], d["ward"]) if a > lim and x != w], "q is wrong."]],
                f"df.query(\"age > @limit and ward != '{w}'\")", f"q = df.query(\"age > @limit and ward != '{w}'\")")
@code_t("sort")
def k_sort(rng):
    d = table(rng, 6)
    exp = [n for n, _, _ in sorted(zip(d["name"], d["ward"], d["age"]), key=lambda r: (r[1], -r[2]))]
    return task("k_sort", "Sort by two columns", "Set `order` to the names sorted by ward A to Z, and within each ward by age, oldest first.",
                df_src(d), "", [["order", exp, "order is wrong."]],
                "df.sort_values(['ward', 'age'], ascending=[True, False])['name'].tolist()", "order = df.sort_values(['ward', 'age'], ascending=[True, False])['name'].tolist()")
@code_t("sort")
def k_top(rng):
    d = table(rng, 6); k = rng.choice([2, 3])
    return task("k_top", "The oldest patients", f"Set `oldest` to the names of the {k} oldest patients, oldest first, using `nlargest`.",
                df_src(d), "oldest = ", [["oldest", [n for n, _ in sorted(zip(d["name"], d["age"]), key=lambda r: -r[1])[:k]], "oldest is wrong."]],
                f"df.nlargest({k}, 'age')['name'].tolist()", f"oldest = df.nlargest({k}, 'age')['name'].tolist()")
@code_t("set")
def k_update(rng):
    d = table(rng, 5); n = rng.choice(d["name"]); w = rng.choice([x for x in WARDS if x != d["ward"][d["name"].index(n)]]); exp = [w if x == n else y for x, y in zip(d["name"], d["ward"])]
    return task("k_update", "Move a patient", f"**{n}** moves to ward **{w}**. Change `df` with `loc` so that patient's ward is {w}.",
                df_src(d), "", [["df['ward'].tolist()", exp, "The ward column is wrong."]], "df.loc[df['name'] == ..., 'ward'] = ...", f"df.loc[df['name'] == {n!r}, 'ward'] = {w!r}")
@code_t("set")
def k_cap(rng):
    d = table(rng, 6); d["temp"][1] = 41.7; d["temp"][3] = 42.2
    return task("k_cap", "Cap impossible readings", "Temperatures above 41 are sensor errors. In `df`, set them to 41.0 with one `loc`. Then make `b2`, an independent copy of the B2 rows, and add a column `flag` = True to `b2` only.",
                df_src(d), "", [["df['temp'].max()", 41.0, "df's temperatures should be capped at 41."], ["'flag' in df.columns", False, "flag should be added to the copy only."], ["bool(b2['flag'].all()) if len(b2) else True", True, "b2 should have flag = True."]],
                "df.loc[df['temp'] > 41, 'temp'] = 41.0; b2 = df[df['ward'] == 'B2'].copy()", "df.loc[df['temp'] > 41, 'temp'] = 41.0\nb2 = df[df['ward'] == 'B2'].copy()\nb2['flag'] = True")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
