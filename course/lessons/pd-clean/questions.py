# pandas lesson 3 (cleaning data): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

WARDS = ["A1", "B2", "C3"]
PD = "import pandas as pd\nimport numpy as np\n"
def nanlist(xs): return "[" + ", ".join("np.nan" if x is None else repr(x) for x in xs) + "]"

# ---------------- multiple choice ----------------
@mcq_t("missing")
def m_count(rng):
    a = [rng.randint(20, 80) for _ in range(6)]
    for i in rng.sample(range(6), rng.randint(1, 3)): a[i] = None
    f = rng.choice(["isna().sum()", "count()", "mean()", "notna().sum()"]); setup = PD + f"s = pd.Series({nanlist(a)})"; e = f"float(s.{f})"
    real = [x for x in a if x is not None]
    return finish(rng, "m_count", f"`s = pd.Series({nanlist(a)})`. What is `s.{f}`?", setup, run(setup, f"round({e}, 2)"), [repr(float(len(a))), repr(float(len(real))), repr(float(len(a) - len(real))), "nan", repr(round(sum(real) / len(a), 2))], "pandas summaries skip NaN: count() counts real values, mean() averages them.")
@mcq_t("missing")
def m_dropna(rng):
    setup = PD + "df = pd.DataFrame({'age': [34, np.nan, 58, np.nan], 'cost': [45000, 120000, np.nan, np.nan]})"
    e = rng.choice(["len(df.dropna())", "len(df.dropna(subset=['cost']))", "len(df.dropna(how='all'))", "len(df.dropna(thresh=1))", "df.dropna(axis=1).shape[1]"])
    return finish(rng, "m_dropna", f"`df` has ages [34, NaN, 58, NaN] and costs [45000, 120000, NaN, NaN]. What is `{e}`?", setup, run(setup, e), ["0", "1", "2", "3", "4"], "dropna removes rows with any gap; subset limits the columns checked; how='all' only drops rows that are all gaps; thresh keeps rows with enough real values.")
@mcq_t("missing")
def m_fill(rng):
    a = [float(rng.randint(60, 90)) for _ in range(5)]; i = rng.randint(1, 3); a[i] = None; f = rng.choice(["ffill()", "fillna(0)", "interpolate()"])
    setup = PD + f"s = pd.Series({nanlist(a)})"; e = f"float(s.{f}[{i}])"
    return finish(rng, "m_fill", f"`s = pd.Series({nanlist(a)})`. What is `s.{f}[{i}]`?", setup, run(setup, f"round({e}, 2)"), [repr(a[i - 1]), "0.0", repr(round((a[i - 1] + a[i + 1]) / 2, 2)), repr(a[i + 1])], "ffill copies the previous value; interpolate draws a line between neighbours; fillna(0) puts 0.")
@mcq_t("types")
def m_coerce(rng):
    vals = [str(rng.randint(20, 80)), rng.choice(["n/a", "?", "unknown"]), str(rng.randint(20, 80)), rng.choice(["seventy", "-"])]; f = rng.choice(["isna().sum()", "sum()"])
    setup = PD + f"s = pd.to_numeric(pd.Series({vals!r}), errors='coerce')"; e = f"float(s.{f})"
    return finish(rng, "m_coerce", f"`s = pd.to_numeric(pd.Series({vals!r}), errors='coerce')`. What is `s.{f}`?", setup, run(setup, e), ["2.0", "0.0", repr(float(int(vals[0]) + int(vals[2]))), "ValueError", "4.0"], "coerce turns values that cannot be read into NaN, and summaries skip them.")
@mcq_t("types")
def m_astype(rng):
    vals = [str(rng.randint(20, 80)), "n/a", str(rng.randint(20, 80))]; setup = PD + f"s = pd.Series({vals!r})"
    return finish(rng, "m_astype", f"`s = pd.Series({vals!r})`. What does `s.astype(int)` give?", setup, run(setup, "s.astype(int)"), ["ValueError", "a Series with NaN for 'n/a'", "a Series with 0 for 'n/a'", "TypeError"], "astype needs every value to be valid; use pd.to_numeric with errors='coerce' for messy text.")
@mcq_t("types")
def m_int64(rng):
    return finish(rng, "m_int64", "Which dtype keeps whole numbers and still allows missing values?", "", '"Int64" (capital I)', ["int64", "float64", "bool"], "Plain int64 cannot hold NaN; the nullable Int64 type shows gaps as <NA>.")
@mcq_t("types")
def m_map(rng):
    v = [rng.choice(["yes", "Yes", "no", "NO"]) for _ in range(5)]; setup = PD + f"s = pd.Series({v!r}).str.lower().map({{'yes': True, 'no': False}})"
    return finish(rng, "m_map", f"`pd.Series({v!r}).str.lower().map({{'yes': True, 'no': False}})`: how many True values?", setup, run(setup, "int(s.sum())"), [repr(v.count("yes")), repr(len(v)), "0", repr(sum(x.lower() == "no" for x in v))], "str.lower() makes 'Yes' and 'yes' the same; map then swaps each value for its partner.")
@mcq_t("text")
def m_nunique(rng):
    base = rng.choice(WARDS); v = [f" {base.lower()}", f"{base} ", base, f"{base[0]}-{base[1]}"]; f = rng.choice(["s.nunique()", "s.str.strip().nunique()", "s.str.strip().str.upper().nunique()", "s.str.strip().str.upper().str.replace('-', '').nunique()"])
    setup = PD + f"s = pd.Series({v!r})"
    return finish(rng, "m_nunique", f"`s = pd.Series({v!r})`. What is `{f}`?", setup, run(setup, f), ["1", "2", "3", "4"], "Each cleaning step merges more variants: strip spaces, then capitals, then the dash.")
@mcq_t("text")
def m_extract(rng):
    hr = rng.randint(55, 140); txt = rng.choice([f"BP 120/80, HR {hr}", f"HR {hr}; BP 130/85"]); setup = PD + f"s = pd.Series([{txt!r}])"; e = "s.str.extract(r'HR (\\d+)')[0][0]"
    return finish(rng, "m_extract", f"`s = pd.Series([{txt!r}])`. What is `s.str.extract(r'HR (\\d+)')[0][0]`?", setup, run(setup, e), [repr(hr), "'HR'", "'120'", "nan"], "extract returns the text matched by the part in brackets, as a string.")
@mcq_t("text")
def m_lower(rng):
    return finish(rng, "m_lower", "`s` is a Series of names. What does `s.lower()` give?", "", "AttributeError", ["the names in lower case", "a list of lower-case names", "None"], "String methods on a Series go through the .str accessor: s.str.lower().")
@mcq_t("dupes")
def m_dup(rng):
    p = ["P1", "P2", "P2", "P3", "P3"]; w = ["A1", "B2", "B2", "C3", rng.choice(["A1", "C3"])]; setup = PD + f"df = pd.DataFrame({{'patient': {p!r}, 'ward': {w!r}}})"
    e = rng.choice(["int(df.duplicated().sum())", "int(df.duplicated(subset=['patient']).sum())", "len(df.drop_duplicates())", "len(df.drop_duplicates(subset=['patient']))", "int(df.duplicated(subset=['patient'], keep=False).sum())"])
    return finish(rng, "m_dup", f"Patients {p}, wards {w}. What is `{e}`?", setup, run(setup, e), ["1", "2", "3", "4"], "duplicated marks rows that repeat an earlier one (only the chosen columns with subset); keep=False marks every copy.")
@mcq_t("dupes")
def m_keep(rng):
    return finish(rng, "m_keep", "Which keeps each patient's most recent row, if rows are in date order?", "", "df.drop_duplicates(subset=['patient'], keep='last')", ["df.drop_duplicates(subset=['patient'])", "df.drop_duplicates(keep='last')", "df.duplicated(subset=['patient'])"], "subset compares only the patient; keep='last' keeps the final occurrence.")
@mcq_t("values")
def m_clip(rng):
    a = [rng.randint(-500, 3000) for _ in range(4)]; setup = PD + f"s = pd.Series({a}).clip(lower=0, upper=2000)"
    return finish(rng, "m_clip", f"What is `pd.Series({a}).clip(lower=0, upper=2000).tolist()`?", setup, run(setup, "s.tolist()"), [repr([x for x in a if 0 <= x <= 2000]), repr(a), repr([max(x, 2000) for x in a])], "clip raises values below lower and lowers values above upper; nothing is removed.")
@mcq_t("values")
def m_extreme(rng):
    return finish(rng, "m_extreme", "Which value should be marked missing rather than kept and flagged?", "", "An age of 250", ["A 95-day hospital stay", "A bill of 2 million rupees", "A heart rate of 180 during exercise"], "Impossible values are errors; possible but extreme values are real data.")
@mcq_t("values")
def m_assert(rng):
    return finish(rng, "m_assert", "What happens when `assert df['age'].between(0, 120).all(), 'bad age'` finds an age of 250?", "", "AssertionError: bad age", ["The age is set to 120", "The row is removed", "A warning is printed and code goes on"], "assert stops the program with your message when its condition is False.")

# ---------------- coding tasks ----------------
@code_t("missing")
def k_gaps(rng):
    a = [rng.randint(20, 80) for _ in range(6)]; c = [rng.randint(10, 99) * 1000 for _ in range(6)]
    for i in rng.sample(range(6), 2): a[i] = None
    c[rng.randint(0, 5)] = None
    src = PD + f"df = pd.DataFrame({{'age': {nanlist(a)}, 'cost': {nanlist(c)}}})"; ns = {}; exec(src, ns); df = ns["df"]
    return task("k_gaps", "Count and drop", "Set `gaps` to a dictionary of missing values per column (ints), and `costed` to the rows that have a cost (drop only on that column).",
                src, "", [["{k: int(v) for k, v in gaps.items()}", {k: int(v) for k, v in df.isna().sum().items()}, "gaps is wrong."], ["len(costed)", int(df["cost"].notna().sum()), "costed is wrong: use subset=['cost']."]],
                "df.isna().sum().to_dict(); df.dropna(subset=['cost'])", "gaps = df.isna().sum().to_dict()\ncosted = df.dropna(subset=['cost'])")
@code_t("missing")
def k_fillmix(rng):
    a = [rng.randint(20, 80) for _ in range(5)]; a[rng.randint(0, 4)] = None; w = [rng.choice(WARDS) for _ in range(5)]; w[rng.randint(0, 4)] = None
    src = PD + f"df = pd.DataFrame({{'age': {nanlist(a)}, 'ward': {w!r}}})"; ns = {}; exec(src, ns); df = ns["df"]; med = df["age"].median()
    return task("k_fillmix", "Fill each column its own way", "Set `filled` to `df` with missing ages replaced by the median age and missing wards by 'unknown', using one `fillna` with a dictionary.",
                src, "filled = ", [["filled['age'].tolist()", df["age"].fillna(med).tolist(), "the ages are wrong."], ["filled['ward'].tolist()", df["ward"].fillna("unknown").tolist(), "the wards are wrong."]],
                "df.fillna({'age': df['age'].median(), 'ward': 'unknown'})", "filled = df.fillna({'age': df['age'].median(), 'ward': 'unknown'})")
@code_t("missing")
def k_interp(rng):
    a = [float(rng.randint(60, 90)) for _ in range(6)]; a[2] = None; a[3] = None
    src = PD + f"hr = pd.Series({nanlist(a)})"; ns = {}; exec(src, ns); hr = ns["hr"]
    return task("k_interp", "Fill readings in time order", "Set `carried` to `hr` with gaps filled by the previous reading, and `line` to `hr` with gaps filled by interpolation, rounded to 2 decimals.",
                src, "", [["carried.tolist()", hr.ffill().tolist(), "carried is wrong."], ["line.tolist()", hr.interpolate().round(2).tolist(), "line is wrong."]],
                "hr.ffill(); hr.interpolate().round(2)", "carried = hr.ffill()\nline = hr.interpolate().round(2)")
@code_t("types")
def k_numeric(rng):
    v = [str(rng.randint(20, 80)) for _ in range(5)]; bad = rng.sample(range(5), 2); v[bad[0]] = "n/a"; v[bad[1]] = rng.choice(["?", "seventy"])
    return task("k_numeric", "Numbers stored as text", "Set `age` to `raw` converted to numbers (unreadable values become NaN), `failed` to the list of original values that could not be read, and `avg` to the mean age rounded to 1 decimal.",
                PD + f"raw = pd.Series({v!r})", "", [["age.dtype.kind", "f", "age should be numeric."], ["failed", [v[i] for i in sorted(bad)], "failed is wrong."], ["round(float(avg), 1)", round(sum(int(x) for x in v if x.isdigit()) / 3, 1), "avg is wrong."]],
                "age = pd.to_numeric(raw, errors='coerce'); raw[age.isna()].tolist()", "age = pd.to_numeric(raw, errors='coerce')\nfailed = raw[age.isna()].tolist()\navg = round(age.mean(), 1)")
@code_t("types")
def k_money(rng):
    c = [rng.randint(10, 300) * 1000 for _ in range(4)]; txt = [f"{x:,}" for x in c]; txt[rng.randint(0, 3)] = "-"
    return task("k_money", "Amounts with commas", "`cost` holds text like '45,000' and '-' for unknown. Set `num` to the amounts as numbers: remove the commas with `.str.replace`, then `pd.to_numeric(..., errors='coerce')`. Set `total` to their sum as an int.",
                PD + f"cost = pd.Series({txt!r})", "", [["int(num.notna().sum())", 3, "num should have 3 real amounts."], ["int(total)", sum(int(t.replace(",", "")) for t in txt if t != "-"), "total is wrong."]],
                "pd.to_numeric(cost.str.replace(',', ''), errors='coerce')", "num = pd.to_numeric(cost.str.replace(',', ''), errors='coerce')\ntotal = int(num.sum())")
@code_t("types")
def k_yesno(rng):
    v = [rng.choice(["yes", "Yes", "no", "NO", "YES"]) for _ in range(6)]
    return task("k_yesno", "Yes and no to True and False", "Set `done` to `discharged` as True/False: make the text lower case, then `map` 'yes' to True and 'no' to False. Set `n_done` to how many are True.",
                PD + f"discharged = pd.Series({v!r})", "", [["done.tolist()", [x.lower() == "yes" for x in v], "done is wrong."], ["int(n_done)", sum(x.lower() == "yes" for x in v), "n_done is wrong."]],
                "discharged.str.lower().map({'yes': True, 'no': False})", "done = discharged.str.lower().map({'yes': True, 'no': False})\nn_done = done.sum()")
@code_t("text")
def k_wards(rng):
    v = [rng.choice([" b2", "B2 ", "b-2", " A1", "a1", "C3", "c-3 "]) for _ in range(7)]; clean = [x.strip().upper().replace("-", "") for x in v]
    return task("k_wards", "One spelling per ward", "Set `clean` to `ward` with spaces stripped, upper case and dashes removed, and `n` to its number of distinct wards.",
                PD + f"ward = pd.Series({v!r})", "", [["clean.tolist()", clean, "clean is wrong."], ["int(n)", len(set(clean)), "n is wrong."]],
                "ward.str.strip().str.upper().str.replace('-', '')", "clean = ward.str.strip().str.upper().str.replace('-', '')\nn = clean.nunique()")
@code_t("text")
def k_extract(rng):
    hr = [rng.randint(55, 140) for _ in range(3)]; notes = [f"BP 120/80, HR {hr[0]}", f"HR {hr[1]}; BP 130/85", f"note: HR {hr[2]}"]
    return task("k_extract", "Pull numbers out of notes", "Set `rate` to the heart rate in each note as a number: use `.str.extract(r'HR (\\d+)')`, take column 0, and convert with `astype(int)`.",
                PD + f"notes = pd.Series({notes!r})", "rate = ", [["rate.tolist()", hr, "rate is wrong."]],
                "notes.str.extract(r'HR (\\d+)')[0].astype(int)", "rate = notes.str.extract(r'HR (\\d+)')[0].astype(int)")
@code_t("dupes")
def k_dupes(rng):
    rows = [["P1", "A1"], ["P2", "B2"], ["P3", "C3"], ["P4", "A1"]]; i = rng.randint(0, 3); rows.insert(rng.randint(i + 1, 4), list(rows[i])); df = {"patient": [r[0] for r in rows], "ward": [r[1] for r in rows]}
    return task("k_dupes", "Remove the double export", "Set `n_dup` to the number of exact duplicate rows and `clean` to `df` without them.",
                PD + f"df = pd.DataFrame({df!r})", "", [["int(n_dup)", 1, "n_dup is wrong."], ["len(clean)", 4, "clean should have 4 rows."]],
                "df.duplicated().sum(); df.drop_duplicates()", "n_dup = df.duplicated().sum()\nclean = df.drop_duplicates()")
@code_t("dupes")
def k_latest(rng):
    p = ["P1", "P2", "P1", "P3", "P2"]; w = [rng.choice(WARDS) for _ in p]
    exp = {}
    for a, b in zip(p, w): exp[a] = b
    return task("k_latest", "Each patient's latest ward", "Rows are in date order. Set `latest` to one row per patient, keeping each patient's last row, and `wards` to a dictionary from patient to that latest ward.",
                PD + f"df = pd.DataFrame({{'patient': {p!r}, 'ward': {w!r}}})", "", [["len(latest)", 3, "latest should have one row per patient."], ["wards", exp, "wards is wrong: keep='last'."]],
                "df.drop_duplicates(subset=['patient'], keep='last')", "latest = df.drop_duplicates(subset=['patient'], keep='last')\nwards = dict(zip(latest['patient'], latest['ward']))")
@code_t("values")
def k_ages(rng):
    a = [rng.randint(20, 90) for _ in range(6)]; a[rng.randint(0, 5)] = rng.choice([250, -3, 999])
    return task("k_ages", "Impossible ages", "Ages outside 0 to 120 are errors. Set them to NaN in `df` with `loc` and `between`, then set `n_bad` to how many there were and `median_age` to the median of the rest.",
                PD + f"df = pd.DataFrame({{'age': {a}}})", "", [["int(n_bad)", 1, "n_bad is wrong."], ["int(df['age'].isna().sum())", 1, "the bad age should now be NaN."], ["float(median_age)", float(pd_median([x for x in a if 0 <= x <= 120])), "median_age is wrong."]],
                "bad = ~df['age'].between(0, 120); n_bad = bad.sum(); df.loc[bad, 'age'] = np.nan", "bad = ~df['age'].between(0, 120)\nn_bad = bad.sum()\ndf.loc[bad, 'age'] = np.nan\nmedian_age = df['age'].median()")
@code_t("values")
def k_iqr(rng):
    c = [rng.randint(40, 60) * 1000 for _ in range(7)] + [rng.randint(300, 500) * 1000]
    import numpy as _np
    q1, q3 = _np.percentile(c, [25, 75]); iqr = q3 - q1; flag = [bool((x < q1 - 1.5 * iqr) or (x > q3 + 1.5 * iqr)) for x in c]
    return task("k_iqr", "Flag outliers", "Set `q1, q3` to the 25% and 75% quantiles of `cost`, and `flag` to a True/False Series marking values below q1 − 1.5 × IQR or above q3 + 1.5 × IQR. Set `n_out` to the number flagged.",
                PD + f"cost = pd.Series({c})", "", [["int(n_out)", sum(flag), f"n_out should be {sum(flag)}."], ["flag.tolist()", flag, "flag is wrong."]],
                "q1, q3 = cost.quantile([0.25, 0.75]); iqr = q3 - q1", "q1, q3 = cost.quantile([0.25, 0.75])\niqr = q3 - q1\nflag = (cost < q1 - 1.5 * iqr) | (cost > q3 + 1.5 * iqr)\nn_out = flag.sum()")

def pd_median(xs):
    xs = sorted(xs); n = len(xs); return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
