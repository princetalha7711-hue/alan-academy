# pandas lesson 6 (joining, stacking, reshaping): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

WARDS = ["A1", "B2", "C3"]
PD = "import pandas as pd\nimport numpy as np\n"

def two(rng):
    ids = ["P1", "P2", "P3", "P4", "P5"]
    adm = rng.sample(ids, rng.randint(3, 4)); pat = rng.sample(ids, rng.randint(3, 4))
    if not set(adm) & set(pat): pat[0] = adm[0]
    a = {"pid": adm, "ward": [rng.choice(WARDS) for _ in adm]}; p = {"pid": pat, "age": [rng.randint(20, 90) for _ in pat]}
    return a, p, PD + f"adm = pd.DataFrame({a!r})\npat = pd.DataFrame({p!r})"

# ---------------- multiple choice ----------------
@mcq_t("merge")
def m_how(rng):
    a, p, setup = two(rng); how = rng.choice(["inner", "left", "right", "outer"]); e = f"len(adm.merge(pat, on='pid', how={how!r}))"
    A, B = set(a["pid"]), set(p["pid"])
    return finish(rng, "m_how", f"Admissions have ids {a['pid']}, patients {p['pid']}. What is `{e}`?", setup, run(setup, e), [repr(len(A & B)), repr(len(A)), repr(len(B)), repr(len(A | B))], "inner: keys in both; left: all left rows; right: all right rows; outer: every key.")
@mcq_t("merge")
def m_nan(rng):
    a, p, setup = two(rng); setup2 = setup + "\nm = adm.merge(pat, on='pid', how='left')"; e = "int(m['age'].isna().sum())"
    return finish(rng, "m_nan", f"Admissions have ids {a['pid']}, patients {p['pid']}. After a left join of admissions with patients, how many ages are NaN?", setup2, run(setup2, e), ["0", "1", "2", "3"], "A left join keeps every admission; those with no matching patient get NaN for the patient's columns.")
@mcq_t("merge")
def m_indicator(rng):
    which = rng.choice(["left_only", "right_only", "both"]); mean = {"left_only": "the row is only in the left table", "right_only": "the row is only in the right table", "both": "the key matched in both tables"}
    return finish(rng, "m_indicator", f"With `indicator=True`, what does `_merge == '{which}'` mean?", "", mean[which].capitalize(), [v.capitalize() for k, v in mean.items() if k != which] + ["The key was missing in both"], "indicator adds a _merge column saying where each row came from.")
@mcq_t("merge")
def m_multiply(rng):
    m, n = rng.randint(2, 4), rng.randint(2, 3); setup = PD + f"a = pd.DataFrame({{'k': ['x'] * {m}, 'v': range({m})}})\nb = pd.DataFrame({{'k': ['x'] * {n}, 'w': range({n})}})"
    return finish(rng, "m_multiply", f"`a` has {m} rows with key 'x' and `b` has {n} rows with key 'x'. How many rows does `a.merge(b, on='k')` have?", setup, run(setup, "len(a.merge(b, on='k'))"), [repr(m + n), repr(max(m, n)), repr(m), "1"], "Every pair of matching rows is returned: m × n.")
@mcq_t("merge")
def m_validate(rng):
    return finish(rng, "m_validate", "You add ward names from a lookup table that should have each ward once. Which merge stops with an error if it does not?", "", "adm.merge(wards, on='ward', validate='many_to_one')", ["adm.merge(wards, on='ward', how='left')", "adm.merge(wards, on='ward', indicator=True)", "adm.merge(wards, on='ward', validate='one_to_many')"], "many_to_one checks that the right table has each key only once.")
@mcq_t("merge")
def m_keys(rng):
    return finish(rng, "m_keys", "Admissions call the key `patient_id`, patients call it `pid`. Which merge?", "", "adm.merge(pat, left_on='patient_id', right_on='pid')", ["adm.merge(pat, on='pid')", "adm.merge(pat, on=['patient_id', 'pid'])", "adm.merge(pat, key='patient_id')"], "left_on and right_on name the key in each table.")
@mcq_t("concat")
def m_concat(rng):
    r1, r2 = rng.randint(1, 4), rng.randint(1, 4); f = rng.choice(["len", "index", "nan"]); setup = PD + f"a = pd.DataFrame({{'x': range({r1})}})\nb = pd.DataFrame({{'x': range({r2}), 'y': range({r2})}})\nc = pd.concat([a, b])"
    e = {"len": "len(c)", "index": "c.index.tolist()", "nan": "int(c['y'].isna().sum())"}[f]
    return finish(rng, "m_concat", f"`a` has {r1} rows and column x; `b` has {r2} rows and columns x and y. After `c = pd.concat([a, b])`, what is `{e}`?", setup, run(setup, e), [repr(r1 + r2), repr(list(range(r1 + r2))), repr(r1), repr(r2), "0"], "concat stacks rows, keeps each table's index labels, and fills missing columns with NaN.")
@mcq_t("concat")
def m_ignore(rng):
    return finish(rng, "m_ignore", "`pd.concat([a, b])` gives the index 0, 1, 2, 0, 1. Which gives 0 to 4?", "", "pd.concat([a, b], ignore_index=True)", ["pd.concat([a, b]).sort_index()", "pd.concat([a, b], axis=1)", "pd.concat([a, b], keys=[0, 1])"], "ignore_index=True numbers the result afresh.")
@mcq_t("reshape")
def m_melt(rng):
    k = rng.randint(2, 3); m = rng.randint(2, 4); cols = ["Jan", "Feb", "Mar", "Apr"][:m]; setup = PD + f"w = pd.DataFrame({{'ward': {WARDS[:k]!r}, " + ", ".join(f"{c!r}: [1] * {k}" for c in cols) + "})"
    return finish(rng, "m_melt", f"A wide table has {k} wards and {m} month columns. How many rows does `w.melt(id_vars='ward')` have?", setup, run(setup, "len(w.melt(id_vars='ward'))"), [repr(k), repr(m), repr(k + m), repr(k * m)], "melt makes one row per ward and month: rows × value columns.")
@mcq_t("reshape")
def m_which(rng):
    q, a = rng.choice([("one row per ward and month, from a table with one column per month", "melt"), ("one column per month, from a table with one row per ward and month", "pivot"), ("rows of two tables with the same columns, one under the other", "concat"), ("patient ages added to admissions, matched by patient id", "merge")])
    return finish(rng, "m_which", f"Which tool gives {q}?", "", a, [x for x in ["melt", "pivot", "concat", "merge"] if x != a], "merge joins by key, concat stacks, melt goes wide to long, pivot goes long to wide.")
@mcq_t("reshape")
def m_dup(rng):
    return finish(rng, "m_dup", "`long.pivot(index='ward', columns='month', values='cost')` raises 'Index contains duplicate entries'. What is the fix?", "", "Use pivot_table with an aggfunc", ["Use melt instead", "Pass ignore_index=True", "Sort the table first"], "pivot needs each pair once; pivot_table combines repeated pairs.")

# ---------------- coding tasks ----------------
@code_t("merge")
def k_left(rng):
    a, p, setup = two(rng); age = dict(zip(p["pid"], p["age"]))
    return task("k_left", "Add the patient's age", "Set `m` to every admission with the patient's age added (a left join on pid), and `missing` to the list of admission ids with no patient record.",
                setup, "", [["len(m)", len(a["pid"]), "m should keep every admission."], ["m['pid'].tolist()", a["pid"], "m should keep the admissions' order."], ["missing", [x for x in a["pid"] if x not in age], "missing is wrong."]],
                "adm.merge(pat, on='pid', how='left'); m.loc[m['age'].isna(), 'pid'].tolist()", "m = adm.merge(pat, on='pid', how='left')\nmissing = m.loc[m['age'].isna(), 'pid'].tolist()")
@code_t("merge")
def k_names(rng):
    w = [rng.choice(WARDS) for _ in range(4)]; names = {"A1": "Cardiology", "B2": "Surgery", "C3": "Maternity"}
    return task("k_names", "Ward names from a lookup", "Add the ward name to `adm` from `wards` (its key is `code`) with a left join that validates many-to-one, then drop the `code` column. Set the result to `m`.",
                PD + f"adm = pd.DataFrame({{'pid': ['P1', 'P2', 'P3', 'P4'], 'ward': {w!r}}})\nwards = pd.DataFrame({{'code': ['A1', 'B2', 'C3'], 'ward_name': ['Cardiology', 'Surgery', 'Maternity']}})", "",
                [["m['ward_name'].tolist()", [names[x] for x in w], "ward_name is wrong."], ["'code' in m.columns", False, "drop the code column."]],
                "adm.merge(wards, left_on='ward', right_on='code', how='left', validate='many_to_one').drop(columns=['code'])", "m = adm.merge(wards, left_on='ward', right_on='code', how='left', validate='many_to_one').drop(columns=['code'])")
@code_t("merge")
def k_audit(rng):
    a, p, setup = two(rng); A, B = set(a["pid"]), set(p["pid"])
    return task("k_audit", "Who failed to match?", "Do an outer merge of `adm` and `pat` on pid with `indicator=True`. Set `no_patient` to the sorted ids that are only in adm, and `no_admission` to the sorted ids only in pat.",
                setup, "", [["no_patient", sorted(A - B), "no_patient is wrong."], ["no_admission", sorted(B - A), "no_admission is wrong."]],
                "m = adm.merge(pat, on='pid', how='outer', indicator=True); m.loc[m['_merge'] == 'left_only', 'pid']", "m = adm.merge(pat, on='pid', how='outer', indicator=True)\nno_patient = sorted(m.loc[m['_merge'] == 'left_only', 'pid'])\nno_admission = sorted(m.loc[m['_merge'] == 'right_only', 'pid'])")
@code_t("merge")
def k_count(rng):
    k = rng.randint(2, 3)
    return task("k_count", "Spot row multiplication", f"`bills` has 3 rows for P1; `notes` has {k} rows for P1. Set `before` to the total cost in bills, `after` to the total cost after merging them on pid, and `grew` to whether the row count went up.",
                PD + f"bills = pd.DataFrame({{'pid': ['P1'] * 3, 'cost': [100, 200, 300]}})\nnotes = pd.DataFrame({{'pid': ['P1'] * {k}, 'note': list('abc'[:{k}])}})", "", [["int(before)", 600, "before is wrong."], ["int(after)", 600 * k, "after is wrong."], ["bool(grew)", True, "grew is wrong."]],
                "m = bills.merge(notes, on='pid'); m['cost'].sum(); len(m) > len(bills)", "before = bills['cost'].sum()\nm = bills.merge(notes, on='pid')\nafter = m['cost'].sum()\ngrew = len(m) > len(bills)")
@code_t("concat")
def k_stack(rng):
    a, b = [rng.randint(10, 99) for _ in range(2)], [rng.randint(10, 99) for _ in range(rng.randint(1, 3))]
    return task("k_stack", "Stack two months", "Set `both` to February under January with a fresh index, and `total` to the sum of its cost column.",
                PD + f"jan = pd.DataFrame({{'cost': {a}}})\nfeb = pd.DataFrame({{'cost': {b}}})", "", [["both.index.tolist()", list(range(len(a) + len(b))), "both should have a fresh index."], ["int(total)", sum(a) + sum(b), "total is wrong."]],
                "pd.concat([jan, feb], ignore_index=True)", "both = pd.concat([jan, feb], ignore_index=True)\ntotal = both['cost'].sum()")
@code_t("concat")
def k_loop(rng):
    months = ["jan", "feb", "mar"]; texts = {m: "ward,cost\n" + "".join(f"{rng.choice(WARDS)},{rng.randint(10, 99)}\n" for _ in range(rng.randint(1, 3))) for m in months}
    n = sum(t.count("\n") - 1 for t in texts.values())
    return task("k_loop", "Read and stack many files", "`files` maps month to CSV text. Read each with `pd.read_csv(io.StringIO(text))`, add a `month` column, collect the parts in a list, and set `year` to them joined once with a fresh index.",
                PD + f"import io\nfiles = {texts!r}", "import io\nparts = []\n", [["len(year)", n, "year has the wrong number of rows."], ["year['month'].tolist()", [m for m in months for _ in range(texts[m].count("\n") - 1)], "the month column is wrong."], ["year.index.tolist()", list(range(n)), "use ignore_index=True."]],
                "for month, text in files.items(): part = pd.read_csv(...); part['month'] = month; parts.append(part)", "import io\nparts = []\nfor month, text in files.items():\n    part = pd.read_csv(io.StringIO(text))\n    part['month'] = month\n    parts.append(part)\nyear = pd.concat(parts, ignore_index=True)")
@code_t("reshape")
def k_melt(rng):
    w = rng.sample(WARDS, 2); v = {m: [rng.randint(10, 99) for _ in w] for m in ["Jan", "Feb"]}
    return task("k_melt", "Wide to long", "Set `long` to `wide` melted with `ward` kept, `var_name='month'` and `value_name='cost'`, and `by_month` to a dictionary of total cost per month (ints).",
                PD + f"wide = pd.DataFrame({{'ward': {w!r}, 'Jan': {v['Jan']}, 'Feb': {v['Feb']}}})", "", [["long.columns.tolist()", ["ward", "month", "cost"], "long should have columns ward, month, cost."], ["len(long)", 4, "long should have 4 rows."], ["{k: int(x) for k, x in by_month.items()}", {"Feb": sum(v["Feb"]), "Jan": sum(v["Jan"])}, "by_month is wrong."]],
                "wide.melt(id_vars='ward', var_name='month', value_name='cost'); long.groupby('month')['cost'].sum().to_dict()", "long = wide.melt(id_vars='ward', var_name='month', value_name='cost')\nby_month = long.groupby('month')['cost'].sum().to_dict()")
@code_t("reshape")
def k_pivot(rng):
    rows = [[w, m, rng.randint(10, 99)] for w in ["A1", "B2"] for m in ["Jan", "Feb"]]
    return task("k_pivot", "Long to wide", "Set `wide` to `long` with wards as the index and one column per month, holding cost. Then set `a1_feb` to A1's February cost.",
                PD + f"long = pd.DataFrame({rows!r}, columns=['ward', 'month', 'cost'])", "", [["sorted(wide.columns.tolist())", ["Feb", "Jan"], "wide should have one column per month."], ["int(a1_feb)", rows[1][2], "a1_feb is wrong."]],
                "long.pivot(index='ward', columns='month', values='cost'); wide.loc['A1', 'Feb']", "wide = long.pivot(index='ward', columns='month', values='cost')\na1_feb = wide.loc['A1', 'Feb']")
@code_t("reshape")
def k_unstack(rng):
    d = {"ward": ["A1", "A1", "B2", "B2"], "sex": ["F", "M", "F", "M"], "days": [rng.randint(1, 15) for _ in range(4)]}
    return task("k_unstack", "Spread a group across columns", "Set `g` to the mean days by ward and sex, then `grid` to `g.unstack()` (sex across the columns), and `b2_f` to the value for B2 and F.",
                PD + f"df = pd.DataFrame({d!r})", "", [["grid.columns.tolist()", ["F", "M"], "grid should have F and M as columns."], ["float(b2_f)", float(d["days"][2]), "b2_f is wrong."]],
                "g = df.groupby(['ward', 'sex'])['days'].mean(); grid = g.unstack()", "g = df.groupby(['ward', 'sex'])['days'].mean()\ngrid = g.unstack()\nb2_f = grid.loc['B2', 'F']")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
