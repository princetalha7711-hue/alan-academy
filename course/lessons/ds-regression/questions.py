# Data Science lesson 11 (regression analysis and interpretation): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m

PD = "import numpy as np\nimport pandas as pd\nfrom scipy import stats\n"
def ev(setup, expr): return eval(run(setup, expr))
THINGS = [("km", "delivery time", "minutes", "kilometre"), ("staff", "daily sales", "euros", "extra member of staff"), ("age", "blood pressure", "mmHg", "year of age"),
          ("size", "monthly rent", "euros", "square metre"), ("ads", "weekly orders", "orders", "euro of advertising")]
def two(rng, n=None):
    """setup with two related columns and an outcome, as numpy arrays."""
    n = n or rng.choice([40, 60, 80]); seed = rng.randint(1, 9999); a, b, c = rng.choice([2, 3, -4, 5]), rng.choice([6, 8, -7, 9]), rng.choice([0.8, 1.5, -1.2])
    return PD + f"rng = np.random.default_rng({seed})\nx1 = rng.uniform(0, 10, {n}).round(1)\nx2 = ({c} * x1 + rng.normal(0, 3, {n})).round(1)\ny = (50 + {a} * x1 + {b} * x2 + rng.normal(0, 8, {n})).round(1)"
LS = "np.linalg.lstsq(np.column_stack([np.ones(len(y)), x1, x2]), y, rcond=None)[0]"

# ---------------- multiple choice ----------------
@mcq_t("line")
def m_read(rng):
    col, out, unit, per = rng.choice(THINGS); b = round(rng.uniform(0.4, 9), 1); a = rng.randint(10, 90)
    return finish(rng, "m_read", f"A line gives {out} = {a} + {b} × {col} (in {unit}). What does {b} mean?", "", f"{b} more {unit} are expected for each {per}",
                  [f"The {out} is always {b} {unit}", f"The line covers {b}% of the variation in {out}", f"The expected {out} is {b} {unit} when {col} is 0"], "The slope is the change in the outcome for one more unit of the column.")
@mcq_t("line")
def m_resid(rng):
    a, b, x = rng.randint(5, 30), rng.randint(2, 9), rng.randint(3, 12); e = rng.choice([-7, -5, -3, 3, 4, 6]); y = a + b * x + e
    return finish(rng, "m_resid", f"The line is y = {a} + {b}x. A row has x = {x} and y = {y}. What is its residual?", "", f"{e:+d}", [f"{-e:+d}", f"{y:+d}", f"{y + a + b * x:+d}"],
                  f"Expected: {a} + {b} × {x} = {a + b * x}. Residual = real − expected = {y} − {a + b * x}.")
@mcq_t("line")
def m_r2(rng):
    sst = rng.choice([200, 400, 500, 800]); share = rng.choice([0.1, 0.2, 0.3, 0.35, 0.4]); sse = round(sst * share)
    return finish(rng, "m_r2", f"SSE is {sse} and SST is {sst}. What is R²?", "", f"{1 - sse / sst:g}", [f"{sse / sst:g}", f"{round(sst / sse, 2):g}", f"{round(_m.sqrt(sse / sst), 3):g}"], f"R² = 1 − SSE / SST = 1 − {sse}/{sst}.")
@mcq_t("line")
def m_lowr2(rng):
    r = rng.choice([0.03, 0.05, 0.08])
    return finish(rng, "m_lowr2", f"A trial finds a clear, useful drop in pain with R² = {r}. What is a fair reading?", "", "Pain varies for many other reasons, and the drug still matters",
                  ["The drug does nothing", f"The drug works for {r:.0%} of patients", "The slope must be close to zero, because R² measures the size of the slope"], "R² is about how much of the total variation is covered, not about whether an effect is real or useful.")
@mcq_t("multiple")
def m_hold(rng):
    a, b = rng.randint(3, 40), rng.randint(2, 12)
    return finish(rng, "m_hold", f"rent = 400 − {a} × km + {b} × m². How do you read −{a}?", "", f"One more km goes with {a} less rent, for flats of the same size",
                  [f"Every flat is {a} cheaper than the average flat", f"Distance explains {a}% of the rent", f"One more km goes with {a} less rent, whatever happens to the size"], "Each coefficient compares rows that are equal in the other columns.")
@mcq_t("multiple")
def m_ovb(rng):
    long, eff, d = rng.choice([-30, -20, 10, 15]), rng.choice([4, 5, 8]), rng.choice([2, 3, -2])
    return finish(rng, "m_ovb", f"With size in the model, the slope of distance is {long}. Size has coefficient {eff}, and flats get {d} m² bigger per km. What is the slope of distance **without** size?", "", f"{long + eff * d}",
                  [f"{long - eff * d}", f"{long}", f"{eff * d}"] + [f"{long + eff + d}"], f"Short = long + missing effect × how it moves: {long} + {eff} × {d}.".replace("× -", "× −"))
@mcq_t("multiple")
def m_role(rng):
    case, a = rng.choice([("experience, which makes people take the course and also sell more", "Include it: it is a confounder"), ("the number of calls, which the course increases and which raises sales", "Leave it out: it is part of how the course works"),
                          ("the bonus paid for high sales", "Leave it out: it is a result of the outcome")])
    opts = ["Include it: it is a confounder", "Leave it out: it is part of how the course works", "Leave it out: it is a result of the outcome", "Include it only if its p-value is small"]
    return finish(rng, "m_role", f"You want the whole effect of a sales course on sales. What about this column: **{case}**?", "", a, [o for o in opts if o != a], "Include what affects both the factor and the outcome. Leave out steps on the way and results of the outcome.")
@mcq_t("multiple")
def m_dummies(rng):
    k = rng.randint(3, 8); w = rng.choice(["districts", "wards", "shops", "payment types"])
    return finish(rng, "m_dummies", f"A column has {k} {w}. How many dummy columns go into a model with an intercept?", "", f"{k - 1}", [f"{k}", "1", f"{k + 1}"], "k − 1: the category left out is the baseline. All k plus an intercept has no single answer.")
@mcq_t("multiple")
def m_base(rng):
    names = rng.sample(["North", "Port", "West", "Old Town", "Lakeside"], 3); v = rng.choice([80, 120, 200, 260])
    return finish(rng, "m_base", f"{names[0]} is the baseline district, and {names[1]} has coefficient +{v} in a rent model with size. What does it mean?", "", f"{names[1]} is {v} dearer than {names[0]}, for the same size",
                  [f"Rent in {names[1]} is {v}", f"{names[1]} is {v} dearer than {names[2]}, for the same size", f"{names[1]} is {v} above the average of all districts"], "A dummy's coefficient is the difference from the baseline.")
@mcq_t("uncertainty")
def m_ci(rng):
    b = rng.choice([4, 6, 10, 12]); se = rng.choice([1, 1.5, 2]); lo, hi = round(b - 2 * se, 1), round(b + 2 * se, 1)
    return finish(rng, "m_ci", f"A coefficient is {b} with standard error {se}, from a large sample. What is the rough 95% interval?", "", f"{lo:g} to {hi:g}", [f"{b - se:g} to {b + se:g}", f"0 to {b:g}", f"{b - 4 * se:g} to {b + 4 * se:g}"], "Estimate ± about 2 standard errors.")
@mcq_t("uncertainty")
def m_zero(rng):
    b = rng.randint(2, 6); lo, hi = -rng.randint(1, 3), 2 * b + 2
    return finish(rng, "m_zero", f"A coefficient has a 95% interval from {lo} to {hi}. What should you report?", "", "The data cannot tell yet: no effect and a clear rise both fit",
                  ["There is no effect", f"The effect is exactly {(lo + hi) / 2:g}", "The effect is certainly positive, because most of the interval is above zero"], "Zero is inside, but so are large values. Not significant is not the same as no effect.")
@mcq_t("uncertainty")
def m_which(rng):
    case, a = rng.choice([("one patient's stay after surgery", "Prediction interval"), ("the rent of one particular flat", "Prediction interval"), ("the average stay of all patients aged 60", "Confidence interval for the average"), ("the mean rent of all 60 m² flats", "Confidence interval for the average")])
    return finish(rng, "m_which", f"Which range fits this question: **{case}**?", "", a, [x for x in ["Prediction interval", "Confidence interval for the average", "Standard error of the slope", "R²"] if x != a], "One case varies more than an average, so it needs the wider prediction interval.")
@mcq_t("uncertainty")
def m_se(rng):
    good, bad = rng.choice([("Collect rows with a wider spread of x", ["Collect fewer rows", "Measure all rows at nearly the same x", "Add a near copy of the column"]), ("Collect more rows", ["Round the outcome to the nearest hundred", "Keep only rows close to the mean of x", "Add a near copy of the column"])])
    return finish(rng, "m_se", "Which step makes the standard error of a slope smaller?", "", good, bad, "More rows, less noise and a wider spread of x all help. A near copy makes it larger.")
@mcq_t("forms")
def m_log(rng):
    b = rng.choice([0.2, 0.3, 0.4, 0.5, 0.7, -0.3, -0.5]); w = rng.choice(["a balcony", "a lift", "a new kitchen"]); p = (_m.exp(b) - 1) * 100
    return finish(rng, "m_log", f"In a model of log(rent), {w} has coefficient {b}. What is its effect on the rent?", "", f"{p:+.0f}%", [f"{b * 100:+.0f}%", f"{b:+g} euros", f"{(_m.exp(-b) - 1) * 100:+.0f}%"], f"(e^b − 1) × 100% = {p:.1f}%.")
@mcq_t("forms")
def m_elast(rng):
    e = rng.choice([-0.3, -0.5, -0.7, -1.4, -1.8, -2.2]); up = e > -1
    return finish(rng, "m_elast", f"The price elasticity is {e}. What happens to revenue after a small price rise?", "", "It rises, because units fall by less than the price goes up" if up else "It falls, because units fall by more than the price goes up",
                  ["It falls, because units fall by more than the price goes up" if up else "It rises, because units fall by less than the price goes up", "It stays exactly the same", "It cannot change, because revenue does not depend on price"], "Between 0 and −1 a price rise earns more; below −1 it earns less.")
@mcq_t("forms")
def m_inter(rng):
    a, b, c = rng.randint(1, 6), rng.randint(20, 60), rng.randint(1, 7)
    return finish(rng, "m_inter", f"sales = 200 + {a} × discount + {b} × weekend + {c} × discount × weekend. What does one more point of discount add at the **weekend**?", "", f"{a + c}", [f"{a}", f"{a + b + c}", f"{b + c}"], f"With weekend = 1 the slope is {a} + {c}.")
@mcq_t("forms")
def m_units(rng):
    f, u1, u2, k = rng.choice([("Distance", "kilometres", "metres", 1000), ("Weight", "kilograms", "grams", 1000), ("Height", "metres", "centimetres", 100)])
    return finish(rng, "m_units", f"{f} is changed from {u1} to {u2} in a regression. What changes?", "", f"Its coefficient becomes {k:,} times smaller; predictions stay", [f"R² becomes {k:,} times smaller", f"Its coefficient becomes {k:,} times larger; predictions stay", "Its p-value becomes smaller, because the numbers are larger"], "Units change the coefficient, not the model.")
@mcq_t("checks")
def m_plot(rng):
    pic, a = rng.choice([("a clear U shape", "The relation is curved"), ("a funnel that gets wider", "The noise grows with the outcome"), ("a shapeless cloud around zero", "Nothing clear is left to explain"), ("two bands, one for each hospital", "A category is missing")])
    return finish(rng, "m_plot", f"A residual plot shows **{pic}**. What does it suggest?", "", a, [x for x in ["The relation is curved", "The noise grows with the outcome", "Nothing clear is left to explain", "A category is missing"] if x != a], "A pattern in the residuals is information the model did not use.")
@mcq_t("checks")
def m_robust(rng):
    return finish(rng, "m_robust", "What do robust (HC3) standard errors change in a regression?", "", "The intervals and p-values, not the coefficients", ["The coefficients, not the intervals", "The number of rows used", "The residuals, which all become equal"], "They correct the uncertainty when the noise is not equally large everywhere.")
@mcq_t("checks")
def m_extra(rng):
    lo, hi = rng.choice([(1, 15), (2, 20), (5, 40)]); q = hi * rng.choice([2, 3])
    return finish(rng, "m_extra", f"A model was fitted on flats {lo} to {hi} km from the centre. Someone asks about a flat at {q} km. What is the problem?", "", "It is outside the data, so the pattern may not hold", ["None, since a line continues for ever", "The standard error is zero there", "The model needs a dummy column for that flat"], "This is extrapolation: nothing in the data can confirm the pattern there.")
@mcq_t("checks")
def m_cause(rng):
    x, y, d = rng.choice([("exercise more", "lower blood pressure", "for the same age and weight"), ("sleep longer", "better exam marks", "for the same study time"), ("use the app daily", "higher spending", "for the same age and income")])
    return finish(rng, "m_cause", "Which sentence is fair for a regression on **survey** data?", "", f"People who {x} have {y}, {d}", [f"If you {x}, you will get {y}", f"To {x} causes {y}", f"Everyone who starts to {x} gets {y}"], "Name the comparison and what was held constant. A survey cannot rule out factors nobody measured.")

# ---------------- coding ----------------
@code_t("line")
def k_line(rng):
    n = rng.randint(6, 9); x = rng.sample(range(1, 25), n); b = rng.choice([2, 3, 4, 5]); y = [10 + b * v + rng.randint(-6, 6) for v in x]
    setup = PD + f"km = np.array({x})\nminutes = np.array({y})"
    return task("k_line", "Slope and intercept by hand", "Set `slope` to Σ(x − x̄)(y − ȳ) / Σ(x − x̄)² and `intercept` to ȳ − slope × x̄, both rounded to 3 (round only at the end).", setup, "slope = \nintercept = ",
                [["[float(slope), float(intercept)]", ev(setup, "(lambda dx: (lambda s: [float(round(s, 3)), float(round(minutes.mean() - s * km.mean(), 3))])((dx * (minutes - minutes.mean())).sum() / (dx ** 2).sum()))(km - km.mean())"), "slope or intercept is wrong."]], "dx = km - km.mean(); (dx * (minutes - minutes.mean())).sum() / (dx ** 2).sum()",
                "dx = km - km.mean()\ns = (dx * (minutes - minutes.mean())).sum() / (dx ** 2).sum()\nintercept = round(minutes.mean() - s * km.mean(), 3)\nslope = round(s, 3)")
@code_t("line")
def k_r2(rng):
    n = rng.randint(6, 9); x = rng.sample(range(1, 25), n); b = rng.choice([2, 3, 4]); y = [20 + b * v + rng.randint(-9, 9) for v in x]
    setup = PD + f"x = np.array({x})\ny = np.array({y})\nslope, intercept = np.polyfit(x, y, 1)"
    return task("k_r2", "R² and the typical miss", "Set `r2` to 1 − SSE / SST (rounded to 3) and `miss` to the residual standard error √(SSE / (n − 2)) (rounded to 2).", setup, "r2 = \nmiss = ",
                [["float(r2)", ev(setup, "float(round(1 - ((y - intercept - slope * x) ** 2).sum() / ((y - y.mean()) ** 2).sum(), 3))"), "r2 is wrong."], ["float(miss)", ev(setup, "float(round((((y - intercept - slope * x) ** 2).sum() / (len(x) - 2)) ** 0.5, 2))"), "miss is wrong."]],
                "resid = y - (intercept + slope * x)", "resid = y - (intercept + slope * x)\nsse = (resid ** 2).sum()\nr2 = round(1 - sse / ((y - y.mean()) ** 2).sum(), 3)\nmiss = round((sse / (len(x) - 2)) ** 0.5, 2)")
@code_t("line")
def k_worst(rng):
    n = 7; x = rng.sample(range(2, 30), n); y = [15 + 3 * v + rng.randint(-3, 3) for v in x]; i = rng.randrange(n); y[i] += rng.choice([-40, 40])
    ids = rng.sample(["A12", "B07", "C33", "D41", "E05", "F28", "G19", "H02"], n); setup = PD + f"df = pd.DataFrame({{'km': {x}, 'minutes': {y}}}, index={ids})"
    e = "(lambda r: r.abs().idxmax())(df.minutes - np.polyval(np.polyfit(df.km, df.minutes, 1), df.km))"
    return task("k_worst", "The most surprising delivery", "Fit minutes on km. Set `worst` to the index label of the delivery with the largest absolute residual, and `late` to True if it took **longer** than expected.", setup, "worst = \nlate = ",
                [["worst", ev(setup, e), "worst is wrong."], ["bool(late)", ev(setup, f"bool((df.minutes - np.polyval(np.polyfit(df.km, df.minutes, 1), df.km))[{e}] > 0)"), "late is wrong."]], "resid = df.minutes - (intercept + slope * df.km); resid.abs().idxmax()",
                "slope, intercept = np.polyfit(df.km, df.minutes, 1)\nresid = df.minutes - (intercept + slope * df.km)\nworst = resid.abs().idxmax()\nlate = bool(resid[worst] > 0)")
@code_t("multiple")
def k_multi(rng):
    setup = two(rng)
    return task("k_multi", "Fit two columns at once", "Build `X` with a column of ones, `x1` and `x2`, in that order. Set `b` to the least squares coefficients of `y`, as a list rounded to 2.", setup, "X = \nb = ",
                [["[float(v) for v in b]", ev(setup, f"[float(v) for v in {LS}.round(2)]"), "b is wrong: check the column of ones and the order."]], "np.column_stack([np.ones(len(y)), x1, x2]) and np.linalg.lstsq(X, y, rcond=None)[0]",
                "X = np.column_stack([np.ones(len(y)), x1, x2])\nb = np.linalg.lstsq(X, y, rcond=None)[0].round(2).tolist()")
@code_t("multiple")
def k_ovb(rng):
    setup = two(rng)
    return task("k_ovb", "The slope with and without a column", "Set `short` to the slope of `x1` when it is alone in the model (with an intercept), and `long` to its slope when `x2` is also in the model. Set `hidden` to short − long. Round all three to 2, from the unrounded slopes.", setup, "short = \nlong = \nhidden = ",
                [["[float(short), float(long)]", ev(setup, f"[float(round(np.polyfit(x1, y, 1)[0], 2)), float(round({LS}[1], 2))]"), "short or long is wrong."], ["float(hidden)", ev(setup, f"float(round(np.polyfit(x1, y, 1)[0] - {LS}[1], 2))"), "hidden is wrong."]],
                "np.polyfit(x1, y, 1)[0] is the short slope", "s = np.polyfit(x1, y, 1)[0]\nl = np.linalg.lstsq(np.column_stack([np.ones(len(y)), x1, x2]), y, rcond=None)[0][1]\nshort, long, hidden = round(s, 2), round(l, 2), round(s - l, 2)")
@code_t("multiple")
def k_dummy(rng):
    cats = sorted(rng.sample(["North", "Port", "West", "Lakeside", "Centre"], 3)); rows = [c for c in cats for _ in range(rng.randint(2, 4))]; rng.shuffle(rows); base = {c: rng.randrange(600, 1300, 50) for c in cats}
    setup = PD + f"df = pd.DataFrame({{'district': {rows}, 'rent': {[base[c] + rng.randrange(-40, 45, 10) for c in rows]}}})"
    e = "(lambda m: {'intercept': float(round(m.iloc[0], 1)), **{k: float(round(m[k] - m.iloc[0], 1)) for k in m.index[1:]}})(df.groupby('district')['rent'].mean())"
    return task("k_dummy", "Categories in a regression", "Make dummies for `district` with `drop_first=True, dtype=float`, add a column of ones and fit `rent`. Set `effects` to a dictionary with `'intercept'` and each dummy column's name, values rounded to 1.", setup, "effects = ",
                [["{k: abs(float(v)) if float(v) == 0 else float(v) for k, v in effects.items()}", ev(setup, e), "effects is wrong."]], "d = pd.get_dummies(df['district'], drop_first=True, dtype=float)",
                "d = pd.get_dummies(df['district'], drop_first=True, dtype=float)\nX = np.column_stack([np.ones(len(df)), d])\nb = np.linalg.lstsq(X, df['rent'], rcond=None)[0]\neffects = {k: round(float(v), 1) for k, v in zip(['intercept'] + list(d.columns), b)}")
@code_t("uncertainty")
def k_se(rng):
    setup = two(rng) + "\nX = np.column_stack([np.ones(len(y)), x1, x2])\nb = np.linalg.lstsq(X, y, rcond=None)[0]"
    s = "np.sqrt(np.diag(((y - X @ b) ** 2).sum() / (len(y) - 3) * np.linalg.inv(X.T @ X)))"
    return task("k_se", "Standard errors and intervals", "Set `se` to the list of the three standard errors (rounded to 3): the square roots of the diagonal of s²(XᵀX)⁻¹, with s² = SSE / (n − 3). Set `ci` to the 95% interval of `x1`'s coefficient, using `stats.t.ppf(0.975, n - 3)`, as (low, high) rounded to 2.", setup, "se = \nci = ",
                [["[float(v) for v in se]", ev(setup, f"[float(v) for v in {s}.round(3)]"), "se is wrong."], ["[float(v) for v in ci]", ev(setup, f"[float(round(b[1] + k * stats.t.ppf(0.975, len(y) - 3) * {s}[1], 2)) for k in (-1, 1)]"), "ci is wrong."]],
                "s2 = resid @ resid / (len(y) - 3); np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))", "resid = y - X @ b\ns2 = resid @ resid / (len(y) - 3)\ne = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))\nq = stats.t.ppf(0.975, len(y) - 3)\nse = e.round(3).tolist()\nci = (round(b[1] - q * e[1], 2), round(b[1] + q * e[1], 2))")
@code_t("uncertainty")
def k_pred(rng):
    a, c = rng.randint(2, 8), rng.randint(0, 8); setup = two(rng) + f"\nX = np.column_stack([np.ones(len(y)), x1, x2])\nb = np.linalg.lstsq(X, y, rcond=None)[0]\ns2 = ((y - X @ b) ** 2).sum() / (len(y) - 3)\nq = stats.t.ppf(0.975, len(y) - 3)\nnew = np.array([1, {a}, {c}])"
    L = "(new @ np.linalg.inv(X.T @ X) @ new)"
    return task("k_pred", "The average, or one case?", "Set `lev` to new · (XᵀX)⁻¹ · new. Set `m_avg` to the margin for the average, q√(s² × lev), and `m_one` to the margin for one new case, q√(s² × (1 + lev)). Round the margins to 2.", setup, "lev = \nm_avg = \nm_one = ",
                [["float(m_avg)", ev(setup, f"float(round(q * np.sqrt(s2 * {L}), 2))"), "m_avg is wrong."], ["float(m_one)", ev(setup, f"float(round(q * np.sqrt(s2 * (1 + {L})), 2))"), "m_one is wrong."]],
                "lev = new @ np.linalg.inv(X.T @ X) @ new", "lev = new @ np.linalg.inv(X.T @ X) @ new\nm_avg = round(q * np.sqrt(s2 * lev), 2)\nm_one = round(q * np.sqrt(s2 * (1 + lev)), 2)")
@code_t("forms")
def k_log(rng):
    seed = rng.randint(1, 9999); b = rng.choice([0.03, 0.05, 0.08, 0.12]); yrs = rng.choice([5, 10])
    setup = PD + f"rng = np.random.default_rng({seed})\nyears = rng.integers(0, 21, 60)\nsalary = np.exp(10 + {b} * years + rng.normal(0, 0.1, 60)).round(-1)"
    return task("k_log", "A percentage effect", f"Fit log(salary) on years. Set `per_year` to the percentage change for one more year, (eᵇ − 1) × 100, and `per_{yrs}` to the percentage change for {yrs} more years. Round both to 1.", setup, f"per_year = \nper_{yrs} = ",
                [["float(per_year)", ev(setup, "float(round((np.exp(np.polyfit(years, np.log(salary), 1)[0]) - 1) * 100, 1))"), "per_year is wrong."], [f"float(per_{yrs})", ev(setup, f"float(round((np.exp({yrs} * np.polyfit(years, np.log(salary), 1)[0]) - 1) * 100, 1))"), f"per_{yrs} is wrong: use e to the power {yrs}b."]],
                "b = np.polyfit(years, np.log(salary), 1)[0]", f"b = np.polyfit(years, np.log(salary), 1)[0]\nper_year = round((np.exp(b) - 1) * 100, 1)\nper_{yrs} = round((np.exp({yrs} * b) - 1) * 100, 1)")
@code_t("forms")
def k_elast(rng):
    seed = rng.randint(1, 9999); e = rng.choice([-0.4, -0.6, -1.5, -2.0]); up = rng.choice([5, 10, 20])
    setup = PD + f"rng = np.random.default_rng({seed})\nprice = rng.uniform(2, 10, 60).round(2)\nsold = np.exp(6 + {e} * np.log(price) + rng.normal(0, 0.1, 60)).round()"
    return task("k_elast", "Price elasticity", f"Set `elasticity` to the slope of log(sold) on log(price), rounded to 2. Set `revenue` to the percentage change in revenue after a {up}% price rise, ({1 + up / 100:g} × {1 + up / 100:g}^e − 1) × 100 with the unrounded slope e, rounded to 1.", setup, "elasticity = \nrevenue = ",
                [["float(elasticity)", ev(setup, "float(round(np.polyfit(np.log(price), np.log(sold), 1)[0], 2))"), "elasticity is wrong."], ["float(revenue)", ev(setup, f"float(round(({1 + up / 100} * {1 + up / 100} ** np.polyfit(np.log(price), np.log(sold), 1)[0] - 1) * 100, 1))"), "revenue is wrong."]],
                "np.polyfit(np.log(price), np.log(sold), 1)[0]", f"e = np.polyfit(np.log(price), np.log(sold), 1)[0]\nelasticity = round(e, 2)\nrevenue = round(({1 + up / 100} * {1 + up / 100} ** e - 1) * 100, 1)")
@code_t("forms")
def k_inter(rng):
    seed = rng.randint(1, 9999); a, c = rng.choice([2, 3, 4]), rng.choice([3, 5, -2])
    setup = PD + f"rng = np.random.default_rng({seed})\ndisc = rng.integers(0, 31, 80)\nwk = rng.integers(0, 2, 80)\nsales = (200 + {a} * disc + 30 * wk + {c} * disc * wk + rng.normal(0, 15, 80)).round()"
    e = "np.linalg.lstsq(np.column_stack([np.ones(80), disc, wk, disc * wk]), sales, rcond=None)[0]"
    return task("k_inter", "An effect that depends on the day", "Fit sales on ones, `disc`, `wk` and `disc * wk`. Set `weekday` and `weekend` to the change in sales for one more point of discount on each kind of day, rounded to 2 from the unrounded coefficients.", setup, "weekday = \nweekend = ",
                [["float(weekday)", ev(setup, f"float(round({e}[1], 2))"), "weekday is wrong."], ["float(weekend)", ev(setup, f"float(round({e}[1] + {e}[3], 2))"), "weekend is wrong: add the interaction."]], "weekend slope = b[1] + b[3]",
                "X = np.column_stack([np.ones(len(sales)), disc, wk, disc * wk])\nb = np.linalg.lstsq(X, sales, rcond=None)[0]\nweekday = round(b[1], 2)\nweekend = round(b[1] + b[3], 2)")
@code_t("checks")
def k_drop(rng):
    x = rng.sample(range(2, 12), 6) + [rng.randint(24, 32)]; y = [10 * v + rng.randint(-6, 6) for v in x[:-1]] + [rng.randint(60, 110)]; o = list(range(7)); rng.shuffle(o)
    setup = PD + f"staff = np.array({[x[i] for i in o]})\nsales = np.array({[y[i] for i in o]})"
    e = "(lambda full: int(np.argmax([abs(np.polyfit(np.delete(staff, i), np.delete(sales, i), 1)[0] - full) for i in range(7)])))(np.polyfit(staff, sales, 1)[0])"
    return task("k_drop", "Which shop decides the answer?", "Leave out each shop in turn and fit sales on staff again. Set `most` to the position (0 to 6) of the shop whose removal changes the slope the most, and `slope_without` to the slope without it, rounded to 2.", setup, "most = \nslope_without = ",
                [["int(most)", ev(setup, e), "most is wrong."], ["float(slope_without)", ev(setup, f"float(round(np.polyfit(np.delete(staff, {e}), np.delete(sales, {e}), 1)[0], 2))"), "slope_without is wrong."]], "np.polyfit(np.delete(staff, i), np.delete(sales, i), 1)[0]",
                "full = np.polyfit(staff, sales, 1)[0]\nslopes = [np.polyfit(np.delete(staff, i), np.delete(sales, i), 1)[0] for i in range(7)]\nmost = max(range(7), key=lambda i: abs(slopes[i] - full))\nslope_without = round(slopes[most], 2)")
@code_t("checks")
def k_robust(rng):
    seed = rng.randint(1, 9999)
    setup = PD + f"rng = np.random.default_rng({seed})\nx = rng.uniform(1, 10, 80)\ny = 5 + 2 * x + rng.normal(0, 0.5 * x)\nX = np.column_stack([np.ones(80), x])\nA = np.linalg.inv(X.T @ X)\nb = A @ X.T @ y\nr = y - X @ b\nh = (X @ A * X).sum(axis=1)"
    return task("k_robust", "Usual and robust standard errors", "Set `usual` to the standard error of the slope from √diag(s² A), with s² = SSE / (n − 2). Set `robust` to the slope's HC3 error from √diag(A (Xᵀ × (r / (1 − h))²) X A). Round both to 4.", setup, "usual = \nrobust = ",
                [["float(usual)", ev(setup, "float(round(np.sqrt(r @ r / 78 * A[1, 1]), 4))"), "usual is wrong."], ["float(robust)", ev(setup, "float(round(np.sqrt((A @ (X.T * (r / (1 - h)) ** 2) @ X @ A)[1, 1]), 4))"), "robust is wrong."]], "np.sqrt(np.diag(A @ (X.T * (r / (1 - h)) ** 2) @ X @ A))[1]",
                "usual = round(np.sqrt(np.diag(r @ r / (len(y) - 2) * A))[1], 4)\nrobust = round(np.sqrt(np.diag(A @ (X.T * (r / (1 - h)) ** 2) @ X @ A))[1], 4)")
@code_t("checks")
def k_range(rng):
    x = [round(rng.uniform(1, 15), 1) for _ in range(12)]; ask = [round(rng.uniform(1, 15), 1) for _ in range(3)] + [rng.randint(18, 30), rng.randint(31, 60)]; rng.shuffle(ask); a, b = rng.randint(700, 1100), rng.randint(15, 40)
    lo, hi = min(x), max(x)
    return task("k_range", "Refuse to go outside the data", f"The model is rent = {a} − {b} × km, fitted on `km`. Write `predict(q)`: return the rent rounded to 0 decimals as a number if q lies between the smallest and largest `km` (both included), otherwise return `None`.", f"km = {x}", "def predict(q):\n    pass",
                [[f"[predict(q) for q in {ask + [lo, hi]}]", [round(a - b * q) if lo <= q <= hi else None for q in ask + [lo, hi]], "predict is wrong."]], "if min(km) <= q <= max(km)", f"def predict(q):\n    if min(km) <= q <= max(km):\n        return round({a} - {b} * q)\n    return None")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
