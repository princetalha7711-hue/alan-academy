# Data Science lesson 3 (exploratory data analysis): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

PD = "import pandas as pd\nimport numpy as np\n"
REGIONS = ["city", "north", "south", "mountain"]
def ev(setup, expr): return eval(run(setup, expr))   # expected answers come from the same pandas call the student uses

def days_list(rng, n=None, tail=True):
    n = n or rng.randint(10, 14)
    xs = [rng.randint(1, 5) for _ in range(n)]
    if tail:
        for i in rng.sample(range(n), rng.randint(1, 2)): xs[i] = rng.randint(10, 16)
    return xs
def orders(rng, n=None):
    n = n or rng.randint(10, 14)
    reg = [rng.choice(REGIONS[:3]) for _ in range(n)]
    for i in rng.sample(range(n), 2): reg[i] = "mountain"
    days = [rng.randint(8, 14) if r == "mountain" else rng.randint(1, 4) for r in reg]
    return {"order": list(range(1, n + 1)), "region": reg, "days": days, "value": [rng.randint(5, 30) * 5 for _ in range(n)]}

# ---------------- multiple choice ----------------
@mcq_t("first")
def m_count(rng):
    d = orders(rng); miss = rng.sample(range(len(d["order"])), rng.randint(1, 3))
    d["value"] = [None if i in miss else v for i, v in enumerate(d["value"])]
    setup = PD + f"d = pd.DataFrame({d!r})"; n = len(d["order"]) - len(miss)
    return finish(rng, "m_count", "What does the `count` row of `d.describe()` show for `value`?", setup + "\nd.describe().loc['count', 'value']", f"{float(n)}",
                  [f"{float(len(d['order']))}", f"{float(len(miss))}", f"{float(n + 1)}"], "count is the number of non-missing values, so it is lower than the number of rows when values are missing.")
@mcq_t("first")
def m_skewsign(rng):
    mean, med = rng.choice([(410, 85), (9.2, 3.0), (52000, 31000)])
    return finish(rng, "m_skewsign", f"`describe()` shows a mean of {mean} and a median of {med}. What does this suggest?", "", "A few large values pull the mean up",
                  ["The data has no outliers at all", f"Most values are close to {mean}", "The median was computed wrongly"], "A mean well above the median means a long right tail: a few large values.")
@mcq_t("first")
def m_vc(rng):
    vals = [rng.choice(["card", "cash", "Card", "card ", "wallet"]) for _ in range(8)]
    setup = PD + f"paid = pd.Series({vals!r})"; n = len(set(v.strip().lower() for v in vals))
    return finish(rng, "m_vc", "How many categories does `paid.str.strip().str.lower().value_counts()` show?", setup + "\nlen(paid.str.strip().str.lower().value_counts())", str(n),
                  [str(len(set(vals))), str(n + 1), str(len(vals))], "Stripping spaces and lower-casing merges 'Card', 'card ' and 'card' into one category.")
@mcq_t("first")
def m_std0(rng):
    return finish(rng, "m_std0", "A column has a standard deviation of 0 in `describe()`. What does that mean?", "", "Every value is the same",
                  ["The column is all missing", "The values are perfectly symmetric", "The mean equals zero"], "A std of 0 means no spread at all: the column holds one value and carries no information.")
@mcq_t("univariate")
def m_median(rng):
    xs = days_list(rng); setup = PD + f"days = pd.Series({xs!r})"
    med = ev(setup, "float(days.median())"); mean = ev(setup, "round(float(days.mean()), 2)")
    return finish(rng, "m_median", "What is `days.median()`?", setup + "\ndays.median()", str(med), [str(mean), str(float(max(xs))), str(med + 1)],
                  "The median is the middle value of the sorted data; the slow tail pulls the mean, not the median.")
@mcq_t("univariate")
def m_typical(rng):
    thing = rng.choice(["hospital stays", "household incomes", "delivery times", "house prices"])
    return finish(rng, "m_typical", f"For {thing}, which have a long right tail, which summary best describes a typical case?", "", "The median",
                  ["The mean", "The maximum", "The standard deviation"], "The tail pulls the mean up; the median is the middle case and is not moved by a few extremes.")
@mcq_t("univariate")
def m_iqr(rng):
    xs = sorted(days_list(rng)); setup = PD + f"days = pd.Series({xs!r})"
    iqr = ev(setup, "float(days.quantile(0.75) - days.quantile(0.25))")
    return finish(rng, "m_iqr", "What is the interquartile range, `days.quantile(0.75) - days.quantile(0.25)`?", setup + "\ndays.quantile(0.75) - days.quantile(0.25)", str(iqr),
                  [str(float(max(xs) - min(xs))), str(round(iqr + 1, 2)), str(ev(setup, "round(float(days.std()), 2)"))], "IQR is Q3 minus Q1: the spread of the middle half of the data.")
@mcq_t("univariate")
def m_rare(rng):
    return finish(rng, "m_rare", "A region appears in only 2 of 1,000 orders. What should you do?", "", "Check it is not a typo, and treat its numbers with care",
                  ["Report its average like any other", "Delete it, rare values are errors", "Give it extra weight"], "A tiny group may be a typo or real; either way an average from two rows is unreliable.")
@mcq_t("outliers")
def m_fence(rng):
    q1 = rng.choice([10, 20, 30]); q3 = q1 + rng.choice([10, 20, 40]); iqr = q3 - q1; up = q3 + 1.5 * iqr
    return finish(rng, "m_fence", f"Q1 is {q1} and Q3 is {q3}. Above which value does Tukey's rule flag outliers?", "", f"{up:g}",
                  [f"{q3 + iqr:g}", f"{q3 + 3 * iqr:g}", f"{q1 + 1.5 * iqr:g}"], f"IQR = {iqr}; upper fence = Q3 + 1.5 × IQR = {q3} + {1.5 * iqr:g} = {up:g}.")
@mcq_t("outliers")
def m_flag(rng):
    xs = days_list(rng); setup = PD + f"days = pd.Series({xs!r})\nq1, q3 = days.quantile([0.25, 0.75])\niqr = q3 - q1"
    out = ev(setup, "sorted(days[(days < q1 - 1.5 * iqr) | (days > q3 + 1.5 * iqr)].tolist())")
    return finish(rng, "m_flag", "Which values does Tukey's rule flag?", setup + "\nsorted(days[(days < q1 - 1.5 * iqr) | (days > q3 + 1.5 * iqr)].tolist())", str(out),
                  [str(sorted(xs)[-3:]), "[]", str([max(xs)]) if out != [max(xs)] else str(sorted(xs)[:1])], "Values below Q1 − 1.5 IQR or above Q3 + 1.5 IQR are flagged.")
@mcq_t("outliers")
def m_z(rng):
    return finish(rng, "m_z", "Why can z-scores miss an outlier in a sample of four values?", "", "The outlier inflates the std it is measured with",
                  ["z-scores only work on whole numbers", "Small samples cannot have outliers", "z-scores ignore values above the mean"], "An extreme value pulls the mean and std towards itself, shrinking its own z.")
@mcq_t("outliers")
def m_what(rng):
    case, a = rng.choice([("a patient weight of −70 kg", "Impossible: fix from the source or set to missing"), ("an order of 10,000 units in a shop that sells about 3 per order", "Suspicious: check the source system"),
                          ("a real hospital stay of 210 days, confirmed by the ward", "Real: keep it and report it")])
    opts = ["Impossible: fix from the source or set to missing", "Suspicious: check the source system", "Real: keep it and report it", "Delete it, since it is an outlier"]
    return finish(rng, "m_what", f"A flagged value: {case}. What is the right call?", "", a, [o for o in opts if o != a], "Impossible values are errors, suspicious ones need checking, real ones stay.")
@mcq_t("bivariate")
def m_corr0(rng):
    return finish(rng, "m_corr0", "Two variables have a correlation of 0.02. What can you conclude?", "", "No straight-line pattern; a curve is still possible",
                  ["They are completely unrelated", "One causes the other", "The data must contain errors"], "Correlation measures straight lines only. Look at a scatter plot.")
@mcq_t("bivariate")
def m_tool(rng):
    a, b, t = rng.choice([("delivery distance", "delivery days", "a scatter plot and correlation"), ("booking channel", "whether the patient came", "a crosstab with shares"),
                          ("region", "delivery days", "groupby with median and n")])
    opts = ["a scatter plot and correlation", "a crosstab with shares", "groupby with median and n", "a pie chart of each column"]
    return finish(rng, "m_tool", f"Which tool fits the relationship between **{a}** and **{b}**?", "", t, [o for o in opts if o != t],
                  "Number and number: scatter and correlation. Category and number: groupby. Category and category: crosstab.")
@mcq_t("bivariate")
def m_ct(rng):
    ch = ["online", "phone"]; rows = [(rng.choice(ch), rng.choice(["yes", "no"])) for _ in range(10)]
    for c in ch: rows += [(c, "yes"), (c, "no")]
    b, s = [r[0] for r in rows], [r[1] for r in rows]
    setup = PD + f"a = pd.DataFrame({{'booked': {b!r}, 'showed': {s!r}}})\nt = pd.crosstab(a['booked'], a['showed'], normalize='index')"
    v = ev(setup, "round(float(t.loc['phone', 'no']), 2)"); cnt = sum(x == "phone" and y == "no" for x, y in rows)
    return finish(rng, "m_ct", "What is `round(t.loc['phone', 'no'], 2)`: the share of phone bookings that were no-shows?", setup + "\nround(t.loc['phone', 'no'], 2)", str(v),
                  [str(cnt), str(round(cnt / len(rows), 2)), str(round(1 - v, 2))], "normalize='index' divides each row by its total, so this is phone no-shows over all phone bookings.")
@mcq_t("bivariate")
def m_n(rng):
    return finish(rng, "m_n", "Why put the number of rows next to each group's average?", "", "Averages from few rows can swing by chance",
                  ["pandas needs it for the mean", "It makes the averages more accurate", "Tables need at least four columns"], "n tells the reader how much to trust each group's number.")
@mcq_t("segments")
def m_contrib(rng):
    ch = {r: rng.randint(0, 30) for r in "ABC"}; big = rng.choice("ABC"); ch[big] = rng.randint(120, 200); tot = sum(ch.values())
    return finish(rng, "m_contrib", f"Complaints rose by {tot}: region A by {ch['A']}, B by {ch['B']}, C by {ch['C']}. What is {big}'s contribution?", "",
                  f"{ch[big] / tot:.2f}", [f"{ch[big] / 100:.2f}", f"{1 / 3:.2f}", f"{ch[big] / (tot + ch[big]):.2f}"], f"{big}'s change divided by the total change: {ch[big]} / {tot}.")
@mcq_t("segments")
def m_pareto(rng):
    v = sorted(rng.sample(range(10, 600), 5), reverse=True); tot = sum(v); cum = [round(sum(v[:i + 1]) / tot, 2) for i in range(5)]
    k = rng.choice([1, 2, 3])
    return finish(rng, "m_pareto", f"Sorted causes have cumulative shares {cum}. What share do the first {k} explain?", "", f"{cum[k - 1]:.0%}",
                  [f"{round(sum(cum[:k]), 2):.0%}" if round(sum(cum[:k]), 2) != cum[k - 1] else f"{cum[k]:.0%}", f"{round(v[k - 1] / tot, 2):.0%}" if k > 1 else f"{cum[1]:.0%}", f"{k * 20}%"],
                  "The cumulative share after k causes is the share those k explain together.")
@mcq_t("segments")
def m_both(rng):
    return finish(rng, "m_both", "A small region has a very high late rate but few orders. What should a report show?", "", "Its rate and its share of all late orders",
                  ["Only its rate", "Only its count", "Nothing, it is too small to matter"], "The rate says how bad it is there; the share says how much it matters to the total.")

# ---------------- coding ----------------
@code_t("first")
def k_first(rng):
    d = orders(rng)
    while sorted([d["region"].count(r) for r in set(d["region"])])[-2:].count(max(d["region"].count(r) for r in set(d["region"]))) > 1: d = orders(rng)
    miss = rng.sample(range(len(d["order"])), rng.randint(1, 3)); d["value"] = [None if i in miss else v for i, v in enumerate(d["value"])]
    return task("k_first", "The first look", "Set `n_rows` and `n_cols` from the table's shape, `missing` to a dictionary from column to its number of missing values, and `top_region` to the most common region.",
                PD + f"d = pd.DataFrame({d!r})", "n_rows, n_cols = \nmissing = \ntop_region = ",
                [["(n_rows, n_cols)", [len(d["order"]), 4], "the shape is wrong."], ["{k: int(v) for k, v in missing.items()}", {"order": 0, "region": 0, "days": 0, "value": len(miss)}, "missing is wrong."],
                 ["top_region", ev(PD + f"d = pd.DataFrame({d!r})", "d['region'].value_counts().idxmax()"), "top_region is wrong."]],
                "d.shape, d.isna().sum().to_dict(), d['region'].value_counts().idxmax()", "n_rows, n_cols = d.shape\nmissing = d.isna().sum().to_dict()\ntop_region = d['region'].value_counts().idxmax()")
@code_t("first")
def k_shares(rng):
    vals = [rng.choice(["card", "cash", "Card", "card ", "wallet", "CASH"]) for _ in range(10)]
    setup = PD + f"paid = pd.Series({vals!r})"; want = ev(setup, "{k: float(v) for k, v in paid.str.strip().str.lower().value_counts(normalize=True).round(2).items()}")
    return task("k_shares", "Clean categories, then shares", "Set `shares` to a dictionary from each payment method to its share of rows, after stripping spaces and lower-casing, rounded to 2.",
                setup, "shares = ", [["{k: float(v) for k, v in shares.items()}", want, "shares is wrong: clean the text first, then value_counts(normalize=True)."]],
                "paid.str.strip().str.lower().value_counts(normalize=True).round(2)", "shares = paid.str.strip().str.lower().value_counts(normalize=True).round(2).to_dict()")
@code_t("univariate")
def k_quart(rng):
    xs = days_list(rng); setup = PD + f"days = pd.Series({xs!r})"
    q = ev(setup, "[float(x) for x in days.quantile([0.25, 0.5, 0.75])]")
    return task("k_quart", "Quartiles and IQR", "Set `q1`, `med` and `q3` to the quartiles of `days` (with `quantile`) and `iqr` to Q3 minus Q1.",
                setup, "q1, med, q3 = \niqr = ", [["[float(q1), float(med), float(q3)]", q, "the quartiles are wrong."], ["float(iqr)", ev(setup, "float(days.quantile(0.75) - days.quantile(0.25))"), "iqr is wrong."]],
                "days.quantile([0.25, 0.5, 0.75])", "q1, med, q3 = days.quantile([0.25, 0.5, 0.75])\niqr = q3 - q1")
@code_t("univariate")
def k_gap(rng):
    xs = days_list(rng); setup = PD + f"days = pd.Series({xs!r})"
    return task("k_gap", "Mean against median", "Set `gap` to the mean minus the median of `days`, rounded to 2, and `right_skewed` to True if the mean is above the median.",
                setup, "gap = \nright_skewed = ", [["float(gap)", ev(setup, "float(round(days.mean() - days.median(), 2))"), "gap is wrong."], ["bool(right_skewed)", ev(setup, "bool(days.mean() > days.median())"), "right_skewed is wrong."]],
                "round(days.mean() - days.median(), 2)", "gap = round(days.mean() - days.median(), 2)\nright_skewed = days.mean() > days.median()")
@code_t("univariate")
def k_rare(rng):
    counts = {"city": rng.randint(60, 80), "north": rng.randint(12, 20), "south": rng.randint(6, 12), "mountain": rng.randint(1, 3), "citty": 1}
    vals = [k for k, v in counts.items() for _ in range(v)]; tot = len(vals); lim = 0.05
    return task("k_rare", "Find rare categories", f"Set `rare` to the sorted list of regions that make up less than {lim:.0%} of rows.",
                PD + f"region = pd.Series({vals!r})", "rare = ", [["list(rare)", sorted(k for k, v in counts.items() if v / tot < lim), "rare is wrong."]],
                "s = region.value_counts(normalize=True); sorted(s[s < 0.05].index)", "s = region.value_counts(normalize=True)\nrare = sorted(s[s < 0.05].index)")
@code_t("outliers")
def k_fences(rng):
    xs = days_list(rng); setup = PD + f"days = pd.Series({xs!r})"
    lo, hi = ev(setup, "[float(days.quantile(0.25) - 1.5 * (days.quantile(0.75) - days.quantile(0.25))), float(days.quantile(0.75) + 1.5 * (days.quantile(0.75) - days.quantile(0.25)))]")
    return task("k_fences", "Tukey's fences", "Set `low` and `high` to Tukey's fences and `out` to the sorted list of values outside them.",
                setup, "low = \nhigh = \nout = ", [["[float(low), float(high)]", [lo, hi], "the fences are wrong."], ["sorted(out)", sorted(x for x in xs if x < lo or x > hi), "out is wrong."]],
                "q1, q3 = days.quantile([0.25, 0.75]); iqr = q3 - q1", "q1, q3 = days.quantile([0.25, 0.75])\niqr = q3 - q1\nlow, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr\nout = sorted(days[(days < low) | (days > high)].tolist())")
@code_t("outliers")
def k_z(rng):
    xs = [rng.randint(45, 55) for _ in range(rng.randint(18, 24))]; xs[rng.randrange(len(xs))] = rng.randint(85, 100)
    setup = PD + f"x = pd.Series({xs!r})"
    return task("k_z", "z-scores", "Set `z` to the z-score of every value, `(x - x.mean()) / x.std()`, and `flagged` to the list of values with an absolute z above 3.",
                setup, "z = \nflagged = ", [["round(float(z.abs().max()), 3)", ev(setup, "round(float(((x - x.mean()) / x.std()).abs().max()), 3)"), "z is wrong."], ["list(flagged)", ev(setup, "x[((x - x.mean()) / x.std()).abs() > 3].tolist()"), "flagged is wrong."]],
                "x[z.abs() > 3]", "z = (x - x.mean()) / x.std()\nflagged = x[z.abs() > 3].tolist()")
@code_t("outliers")
def k_classify(rng):
    u = [rng.randint(1, 8) for _ in range(6)]; u[rng.randrange(6)] = -rng.randint(1, 5); u[rng.randrange(6)] = rng.randint(600, 9000)
    want = ["impossible" if x < 0 else "suspicious" if x > 500 else "fine" for x in u]
    return task("k_classify", "Errors, suspicious or fine", "Add a column `status` to `o`: 'impossible' for negative units, 'suspicious' for more than 500, otherwise 'fine'.",
                PD + f"o = pd.DataFrame({{'units': {u}}})", "", [["o['status'].tolist()", want, "status is wrong."]],
                "Write a function and use o['units'].apply(...)", "def classify(u):\n    if u < 0: return 'impossible'\n    if u > 500: return 'suspicious'\n    return 'fine'\no['status'] = o['units'].apply(classify)")
@code_t("bivariate")
def k_corr(rng):
    dist = sorted(rng.sample(range(2, 40), 8)); days = [round(x / 7 + rng.uniform(0, 1.2)) for x in dist]; val = [rng.randint(5, 20) * 5 for _ in dist]
    setup = PD + f"d = pd.DataFrame({{'distance_km': {dist}, 'days': {days}, 'value': {val}}})"
    return task("k_corr", "Correlations", "Set `r_dist` to the correlation of distance_km with days and `r_value` to the correlation of value with days, both rounded to 2.",
                setup, "r_dist = \nr_value = ", [["float(r_dist)", ev(setup, "float(round(d['distance_km'].corr(d['days']), 2))"), "r_dist is wrong."], ["float(r_value)", ev(setup, "float(round(d['value'].corr(d['days']), 2))"), "r_value is wrong."]],
                "d['distance_km'].corr(d['days'])", "r_dist = round(d['distance_km'].corr(d['days']), 2)\nr_value = round(d['value'].corr(d['days']), 2)")
@code_t("bivariate")
def k_group(rng):
    d = orders(rng, 14); setup = PD + f"d = pd.DataFrame({d!r})"
    want = ev(setup, "{k: [int(a), float(b)] for k, (a, b) in d.groupby('region')['days'].agg(['size', 'median']).iterrows()}")
    return task("k_group", "Median and n by group", "Set `s` to one row per region with columns `n` (number of orders) and `median` (median days), using named aggregation.",
                setup, "s = ", [["s.columns.tolist()", ["n", "median"], "s should have columns n and median."], ["{k: [int(a), float(b)] for k, (a, b) in s.iterrows()}", want, "s values are wrong."]],
                "d.groupby('region').agg(n=('days', 'size'), median=('days', 'median'))", "s = d.groupby('region').agg(n=('days', 'size'), median=('days', 'median'))")
@code_t("bivariate")
def k_ct(rng):
    ch = ["online", "phone", "walk-in"]; rows = [(rng.choice(ch), rng.choice(["yes", "no"])) for _ in range(12)]
    for c in ch: rows += [(c, "yes"), (c, "no")]
    b, s = [r[0] for r in rows], [r[1] for r in rows]; setup = PD + f"a = pd.DataFrame({{'booked': {b!r}, 'showed': {s!r}}})"
    want = ev(setup, "{k: float(v) for k, v in pd.crosstab(a['booked'], a['showed'], normalize='index')['no'].round(2).items()}")
    return task("k_ct", "No-show share by channel", "Set `no_show` to a dictionary from booking channel to its share of no-shows ('no'), using `pd.crosstab` with `normalize='index'`, rounded to 2.",
                setup, "no_show = ", [["{k: float(v) for k, v in no_show.items()}", want, "no_show is wrong."]],
                "pd.crosstab(a['booked'], a['showed'], normalize='index')['no']", "no_show = pd.crosstab(a['booked'], a['showed'], normalize='index')['no'].round(2).to_dict()")
@code_t("segments")
def k_contrib(rng):
    may = {r: rng.randint(5, 40) for r in REGIONS}; jun = {r: may[r] + rng.randint(0, 5) for r in REGIONS}; big = rng.choice(REGIONS); jun[big] += rng.randint(60, 150)
    st = PD + f"late = pd.DataFrame({{'May': {list(may.values())}, 'Jun': {list(jun.values())}}}, index={REGIONS!r})"
    return task("k_contrib", "Contribution to a change", "`late` has late orders per region in May and June. Set `share` to a dictionary from region to its contribution to the total change (its change / total change, rounded to 3) and `driver` to the region with the biggest contribution.",
                PD + f"late = pd.DataFrame({{'May': {list(may.values())}, 'Jun': {list(jun.values())}}}, index={REGIONS!r})", "share = \ndriver = ",
                [["{k: float(v) for k, v in share.items()}", ev(st, "{k: float(v) for k, v in ((late['Jun'] - late['May']) / (late['Jun'] - late['May']).sum()).round(3).items()}"), "share is wrong."], ["driver", big, "driver is wrong."]],
                "c = late['Jun'] - late['May']; (c / c.sum()).round(3)", "c = late['Jun'] - late['May']\nshare = (c / c.sum()).round(3).to_dict()\ndriver = max(share, key=share.get)")
@code_t("segments")
def k_rates(rng):
    o = {r: rng.randint(2, 20) * 100 for r in REGIONS}; o["mountain"] = rng.randint(1, 3) * 100; l = {r: rng.randint(1, 5) * o[r] // 100 for r in REGIONS}; l["mountain"] = o["mountain"] * rng.choice([6, 7, 8]) // 10
    st = PD + f"d = pd.DataFrame({{'region': {REGIONS!r}, 'late': {list(l.values())}, 'orders': {list(o.values())}}})"
    return task("k_rates", "Rate and share of late orders", "Add `rate` (late / orders) and `share` (late / total late) to `d`, both rounded to 3. Set `worst` to the region with the highest rate.",
                st, "",
                [["d['rate'].tolist()", ev(st, "(d['late'] / d['orders']).round(3).tolist()"), "rate is wrong."], ["d['share'].tolist()", ev(st, "(d['late'] / d['late'].sum()).round(3).tolist()"), "share is wrong."], ["worst", max(REGIONS, key=lambda r: l[r] / o[r]), "worst is wrong."]],
                "d['late'] / d['orders'] and d['late'] / d['late'].sum()", "d['rate'] = (d['late'] / d['orders']).round(3)\nd['share'] = (d['late'] / d['late'].sum()).round(3)\nworst = d.loc[d['rate'].idxmax(), 'region']")
@code_t("segments")
def k_pareto(rng):
    names = ["address wrong", "courier late", "out of stock", "weather", "customer away", "other"]; v = sorted(rng.sample(range(10, 600), 6), reverse=True)
    c = dict(zip(rng.sample(names, 6), v)); tot = sum(v); lim = rng.choice([0.7, 0.8])
    cumr = ev(PD + f"causes = pd.Series({c!r})", "[float(x) for x in (causes.sort_values(ascending=False) / causes.sum()).cumsum().round(3)]")
    k = next(i + 1 for i, x in enumerate(cumr) if x >= lim)
    return task("k_pareto", "How few causes explain most?", f"Set `cum` to the cumulative share of the causes sorted from largest to smallest (rounded to 3), and `k` to how many causes are needed to reach at least {lim:.0%}.",
                PD + f"causes = pd.Series({c!r})", "cum = \nk = ", [["[float(x) for x in cum.tolist()]", ev(PD + f"causes = pd.Series({c!r})", "[float(x) for x in (causes.sort_values(ascending=False) / causes.sum()).cumsum().round(3)]"), "cum is wrong."], ["int(k)", k, "k is wrong."]],
                "(causes.sort_values(ascending=False) / causes.sum()).cumsum().round(3)", f"cum = (causes.sort_values(ascending=False) / causes.sum()).cumsum().round(3)\nk = int((cum < {lim}).sum()) + 1")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
