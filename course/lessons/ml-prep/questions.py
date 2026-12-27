# Machine Learning lesson 5 (preparing data for models): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m, statistics as _s

PD = "import numpy as np\nimport pandas as pd\n"
def ev(setup, expr): return eval(run(setup, expr))
def g(v, d=2): return f"{round(v, d) + 0.0:g}".replace("-", "−")
COLS = [("age", "years", 20, 80), ("waiting time", "minutes", 5, 90), ("floor area", "m²", 30, 160), ("monthly income", "hundred euros", 12, 70), ("milk yield", "litres a day", 12, 40)]
NAMES = {"town": ["Hill", "Lake", "Mill", "Port", "Vale"], "soil": ["chalk", "clay", "loam", "peat", "sand"], "fuel": ["diesel", "electric", "gas", "hybrid", "petrol"], "crop": ["barley", "maize", "oats", "rice", "wheat"]}
def pick(rng, k): n = rng.choice(list(NAMES)); return n, sorted(rng.sample(NAMES[n], k))
def gappy(rng, n, lo, hi, k=1):
    """n numbers between lo and hi, with k of them replaced by a gap."""
    v = [rng.randint(lo, hi) for _ in range(n)]
    for i in rng.sample(range(n), k): v[i] = None
    return v
def arr(v): return "np.array([" + ", ".join("np.nan" if x is None else str(x) for x in v) + "])"

# ---------------- multiple choice ----------------
@mcq_t("missing")
def m_kind(rng):
    A, B, C = "Missing completely at random", "Missing at random, given the recorded columns", "Missing not at random"
    case, a = rng.choice([("a few sample tubes broke on the way to the laboratory", A), ("a computer lost every record whose number ended in 7", A), ("a scale ran out of battery for one hour, unrelated to who was weighed", A),
        ("older customers skip the email box more often, and age is recorded", B), ("one ward measures weight less often than the others, and the ward is recorded", B), ("small farms report their yield less often, and farm size is recorded", B),
        ("people with very high incomes leave the income box empty", C), ("patients who feel worst do not return the pain survey", C), ("a sensor fails to record when the temperature is extremely high", C)])
    return finish(rng, "m_kind", f"Why are the values missing here: **{case}**?", "", a, [x for x in (A, B, C) if x != a] + ["Missing because the wrong model was chosen"], "Ask what the chance of a gap depends on: nothing, a recorded column, or the missing value itself.")
@mcq_t("missing")
def m_fill(rng):
    name, unit, lo, hi = rng.choice(COLS); tr = sorted(rng.sample(range(lo, (lo + hi) // 2), 3) + rng.sample(range((lo + hi) // 2, hi), 2)); new = rng.sample([x for x in range(lo, hi) if x not in tr], 3); med = tr[2]; rng.shuffle(tr)
    return finish(rng, "m_fill", f"Training values of {name} ({unit}): {', '.join(map(str, tr))}. New rows: {', '.join(map(str, new))} and one gap. Which value fills the gap with median imputation?", "", str(med),
                  [str(sorted(new)[1]), "0", g(_s.median(tr + new)) if _s.median(tr + new) != med else str(max(tr)), str(max(tr) + 1)], "The median is learned from the training rows only.")
@mcq_t("missing")
def m_flag(rng):
    a = rng.randint(5, 14); same = rng.random() < .5; b = a + (rng.choice([0, 1]) if same else rng.randint(18, 40)); what = rng.choice(["loan default", "missed appointment", "late payment", "machine failure"])
    y, n = "Yes: the gap itself says something about the outcome", "Probably not: the gap says little about the outcome"
    r = n if same else y
    return finish(rng, "m_flag", f"In a large table, the rate of {what} is {a}% where a column is filled in and {b}% where it is missing. Is a missing indicator likely to help?", "", r, [y if same else n, "No, because indicators only work for text columns", "Yes, because an indicator corrects the values that were filled in"], "An indicator helps when missingness is related to the outcome.")
@mcq_t("missing")
def m_complete(rng):
    p, k = rng.choice([2, 3, 5, 10]), rng.choice([6, 8, 12, 15]); r = (1 - p / 100) ** k * 100
    return finish(rng, "m_complete", f"A table has {k} columns. In each, {p}% of the values are missing, independently. About how many rows are complete?", "", f"{r:.0f}%", [f"{100 - p}%", f"{100 - r + (3 if abs(r - 50) < 2 else 0):.0f}%", f"{p}%"], f"{1 - p / 100:g} to the power {k} is {r / 100:.2f}.")
@mcq_t("scale")
def m_need(rng):
    yes = ["A 5-nearest-neighbours model", "A support vector machine", "Ridge regression", "Lasso regression", "k-means clustering"]; no = ["A decision tree", "A random forest", "Gradient-boosted trees"]
    if rng.random() < .5: a, w, q = rng.choice(no), rng.sample(yes, 3), "Which model can be used **without** scaling, with no harm to its predictions?"
    else: a, w, q = rng.choice(yes), rng.sample(no, 3), "Which model should get **scaled** columns?"
    x, y = rng.choice([("age in years", "income in euros"), ("rooms", "energy use in kWh"), ("visits a month", "distance in metres"), ("dose in grams", "weight in grams")])
    return finish(rng, "m_need", f"The columns are {x} and {y}. {q}", "", a, w, "Trees use only the order of the values. Distances and penalties depend on the units.")
@mcq_t("scale")
def m_z(rng):
    name, unit, lo, hi = rng.choice(COLS); mean, sd = rng.randint(lo + 10, hi), rng.choice([4, 5, 8, 10]); z = rng.choice([-2, -1.5, -.5, .5, 1.5, 2, 2.5]); x = mean + z * sd
    return finish(rng, "m_z", f"In training, {name} has mean {mean} {unit} and standard deviation {sd}. What is the standard-scaled value of {g(x)}?", "", g(z), [g(-z), g(x - mean) if sd != 1 else "0", g(x / sd), g(z + 1), g(z + 3)], f"({g(x)} − {mean}) / {sd} = {g(z)}.")
@mcq_t("scale")
def m_mm(rng):
    lo = rng.choice([10, 20, 30, 40]); w = rng.choice([20, 40, 50]); f = rng.choice([1.2, 1.5, -.25, -.5, 1.25]); x = lo + f * w
    return finish(rng, "m_mm", f"A min-max scaler was fitted on training values from {lo} to {lo + w}. A new row has {g(x)}. What does the scaler return?", "", g(f), ["1" if f > 1 else "0", g(x / (lo + w)), "An error, because the value is outside the range", g(f + 1)], f"({g(x)} − {lo}) / {w} = {g(f)}. Values outside 0 to 1 show that the row lies outside the training range.")
@mcq_t("scale")
def m_tool(rng):
    L, R, N = "Take log1p of the column", "Use the robust scaler", "Leave the column as it is"
    case, a = rng.choice([("yearly costs from 0 to 900,000 with a long right tail, for a linear model", L), ("website visits with many small and a few huge values, for a linear model", L), ("sensor readings around 20 with a few wild values above and below, for a neighbour model", R),
                          ("a roughly even column with a few extreme values on both sides, for a support vector machine", R), ("incomes in euros, for a random forest", N), ("distances in metres, for a decision tree", N)])
    return finish(rng, "m_tool", f"Which step fits best: **{case}**?", "", a, [x for x in (L, R, N) if x != a] + ["Replace the values by their row numbers"], "A log is for long right tails, the robust scaler for extreme values, and trees need neither.")
@mcq_t("encode")
def m_enc(rng):
    O, H, T = "Ordinal encoding", "One-hot encoding", "Smoothed target encoding, out-of-fold"
    case, a = rng.choice([("pain level: none, mild, strong", O), ("risk class: low, medium, high", O), ("shirt size: S, M, L, XL", O), ("school level: primary, secondary, university", O), ("blood group, 4 values", H), ("payment method, 3 values", H), ("type of heating, 4 values", H),
                          ("postcode, 9,000 values", T), ("product code, 12,000 values", T), ("driver number, 4,000 values", T)])
    return finish(rng, "m_enc", f"A linear model needs this column: **{case}**. Which encoding is the best first choice?", "", a, [x for x in (O, H, T) if x != a] + ["Numbers in alphabetical order"], "A real order: ordinal. A few names: one-hot. Very many names: target encoding without the row's own answer.")
@mcq_t("encode")
def m_smooth(rng):
    n, m = rng.choice([(2, 8), (5, 5), (10, 10), (3, 9), (8, 2), (15, 5)]); M = rng.choice([10, 20, 30]); c = M + rng.choice([20, 40, 60]); r = (n * c + m * M) / (n + m)
    return finish(rng, "m_smooth", f"The overall mean is {M}. A category has {n} rows with mean {c}. With m = {m}, what is its smoothed target encoding?", "", g(r), [g(c), g(M), g((c + M) / 2) if abs((c + M) / 2 - r) > .01 else g(r + 5), g(c + M)], f"({n} × {c} + {m} × {M}) / ({n} + {m}) = {g(r)}.")
@mcq_t("encode")
def m_unseen(rng):
    col, k = pick(rng, 4); new = k.pop(rng.randrange(4)); how, a = rng.choice([("`OneHotEncoder(handle_unknown='ignore')`", "A row of zeros"), ("a target encoder", "The overall mean of the target"), ("a rule that groups rare and unseen values", "The group “other”")])
    return finish(rng, "m_unseen", f"The training data has the {col} values {', '.join(k)}. A new row has **{new}**. What does it get from {how}?", "", a, [x for x in ["A row of zeros", "The overall mean of the target", "The group “other”", "A new column of its own"] if x != a], "The rule for unseen categories is fixed in training. The columns never change.")
@mcq_t("encode")
def m_own(rng):
    n = rng.choice([1, 2, 4, 5, 10, 20, 50]); w = rng.choice(["driver", "shop", "farm", "doctor"])
    return finish(rng, "m_own", f"With naive target encoding (no smoothing), a {w} has {n} training row{'s' if n > 1 else ''}. What share of the encoded value comes from the row's **own** answer?", "", g(100 / n) + "%", ["0%", g(100 / (n + 1)) + "%", g(100 / (n + 3), 1) + "%"], f"The mean gives each of its {n} rows the weight 1/{n}.")
@mcq_t("create")
def m_leak(rng):
    t, bad, ok = rng.choice([("the sale price of a flat", "its price per square metre", ["its floor area per room", "its age in years", "the mean price of flats sold in this street last year"]),
        ("whether a patient is readmitted within 30 days", "the number of days until the next admission", ["the number of earlier admissions", "the length of this stay", "the age at admission"]),
        ("whether a loan is paid back", "the number of reminders sent after the loan began", ["the loan divided by the income", "the number of earlier loans paid back", "the age of the customer at the application"]),
        ("tomorrow's energy use of a building", "tomorrow's measured heating cost", ["today's energy use", "the weekday of tomorrow", "the energy use on the same day last week"]),
        ("a farm's yield this year", "the income from this year's harvest", ["last year's yield", "water used per hectare before harvest", "the soil type"])])
    return finish(rng, "m_leak", f"You predict **{t}**. Which feature is a leak?", "", bad, ok, "It is known only after, or because of, the outcome. The others are known at the moment of prediction.")
@mcq_t("create")
def m_cycle(rng):
    name, P, a, b, far = rng.choice([("hours (0 to 23)", 24, "23", "0", "11"), ("hours (0 to 23)", 24, "22", "1", "10"), ("weekdays (Monday 0 to Sunday 6)", 7, "6", "0", "3"), ("months (January 1 to December 12)", 12, "12", "1", "6"), ("months (January 1 to December 12)", 12, "11", "1", "7")])
    p = rng.choice([("a sine and a cosine column", f"{a} and {b} become close", [f"{a} and {b} are as far apart as possible", f"{b} and {far} become equal", "all values become 0 or 1"]), ("the plain number", f"{a} and {b} look far apart", [f"{a} and {b} look like neighbours", f"{b} and {far} look equal", "the model finds the cycle without any more columns"])])
    return finish(rng, "m_cycle", f"A distance-based model gets {name} as **{p[0]}**. What follows?", "", p[1], p[2], "On a circle, the last value lies beside the first. As a plain number, it lies at the other end.")
@mcq_t("create")
def m_ratio(rng):
    goal, a, w = rng.choice([("how heavy a loan is for a customer", "monthly payment ÷ monthly income", ["monthly payment + monthly income", "monthly payment × customer number", "monthly income − age"]),
        ("how well a home is insulated", "heating energy ÷ floor area", ["heating energy × floor area", "floor area + building year", "heating energy + number of rooms"]),
        ("how busy the nurses on a ward are", "patients ÷ nurses", ["patients + nurses", "patients × nurses", "nurses − beds"]),
        ("how efficiently a truck is used", "load ÷ maximum load", ["load + maximum load", "load × maximum load", "maximum load − driver number"]),
        ("how good value a pack of rice is", "price ÷ weight", ["price + weight", "price × weight", "weight − price"])])
    return finish(rng, "m_ratio", f"Which new column says most directly **{goal}**?", "", a, w, "A ratio puts the amount in relation to the size. A linear model cannot build it from sums.")
@mcq_t("create")
def m_bin(rng):
    e = sorted(rng.sample(range(5, 60, 5), 2)); x = rng.choice([e[0] - rng.randint(1, 4), (e[0] + e[1]) / 2, e[1] + rng.randint(1, 40)]); b = 0 if x < e[0] else 1 if x < e[1] else 2; n = ["low", "middle", "high"]
    return finish(rng, "m_bin", f"Three bins (low, middle, high) have the edges {e[0]} and {e[1]}, learned from training rows. A new row has {g(x)}. Which bin does it get?", "", n[b].capitalize(), [v.capitalize() for i, v in enumerate(n) if i != b] + ["None, until the edges are learned again"], "New rows use the training edges, also when they lie outside the training range.")
@mcq_t("pipeline")
def m_where(rng):
    learn = ["filling gaps with the column's mean", "standard scaling", "replacing towns by their average price", "choosing the 20 columns most correlated with the outcome", "grouping towns with fewer than 10 rows", "cutting income into 5 groups of equal size"]
    fixed = ["taking the weekday from the date", "dividing the payment by the income of the same row", "taking log1p of the cost", "counting the characters in a note", "converting metres to kilometres"]
    if rng.random() < .5: return finish(rng, "m_where", "Which step must be fitted **inside** the pipeline, not on the full table?", "", rng.choice(learn).capitalize(), [x.capitalize() for x in rng.sample(fixed, 3)], "It learns numbers from many rows. The others use only the row itself.")
    return finish(rng, "m_where", "Which step may safely be done **before** the data is split?", "", rng.choice(fixed).capitalize(), [x.capitalize() for x in rng.sample(learn, 3)], "It uses only the row itself. The others learn from many rows and would see the test data.")
@mcq_t("pipeline")
def m_folds(rng):
    k = rng.choice([3, 4, 5, 8, 10]); n = k * rng.choice([40, 60, 100]); s = rng.choice(["median imputer", "standard scaler", "target encoder"])
    return finish(rng, "m_folds", f"A pipeline with a {s} is cross-validated with {k} folds on {n} rows. How many rows does the {s} learn from in **each** fold?", "", str(n - n // k), [str(n), str(n // k), str(n // 2) if n // 2 not in (n - n // k, n // k) else str(n - 1)], f"In each fold it is fitted on the training part: {n} − {n // k} rows.")
@mcq_t("pipeline")
def m_width(rng):
    a, c, u = rng.randint(2, 6), rng.randint(3, 7), rng.randint(1, 3)
    return finish(rng, "m_width", f"A `ColumnTransformer` scales {a} numeric columns and one-hot encodes 1 column with {c} categories. The table has {u} more column{'s' if u > 1 else ''} that {'are' if u > 1 else 'is'} not named. How many columns come out with the default settings?", "", str(a + c), [str(a + c + u), str(a + 1), str(a + 1 + u), str(a + c + u + 1)], f"{a} + {c}. Columns that are not named are dropped.")
@mcq_t("pipeline")
def m_pickle(rng):
    who = rng.choice(["an unknown website", "an email by a stranger", "a public forum", "an unknown user of a file-sharing site"]); f = rng.choice(["`.joblib`", "`.pkl`"])
    return finish(rng, "m_pickle", f"A trained model comes to you as a {f} file from {who}. What is the main danger?", "", "Loading it can run hidden code",
                  ["It can be loaded only once", "Its predictions are always rounded to integers", "It contains the training data in plain text"], "Both formats use pickle, and loading a pickle can run any code.")

# ---------------- coding ----------------
@code_t("missing")
def k_median(rng):
    n = rng.randint(6, 9); a = gappy(rng, n, 18, 90, rng.randint(1, 2)); b = gappy(rng, 5, 18, 90, 2); setup = PD + f"train = {arr(a)}\nnew = {arr(b)}"
    return task("k_median", "Fill gaps and keep the clue", "Set `middle` to the median of the known values in `train`. Set `filled` to `new` with each gap replaced by `middle`, and `flag` to a list with 1 where `new` had a gap and 0 elsewhere.", setup, "middle = \nfilled = \nflag = ",
                [["float(middle)", ev(setup, "float(np.nanmedian(train))"), "middle is wrong: use train only."], ["[float(v) for v in filled]", ev(setup, "[float(v) for v in np.where(np.isnan(new), np.nanmedian(train), new)]"), "filled is wrong."], ["[int(v) for v in flag]", [int(v is None) for v in b], "flag is wrong."]],
                "np.nanmedian(train) and np.isnan(new)", "middle = np.nanmedian(train)\nfilled = np.where(np.isnan(new), middle, new)\nflag = np.isnan(new).astype(int).tolist()")
@code_t("missing")
def k_gaps(rng):
    n = 12; c = rng.sample(["age", "income", "visits", "weight", "rooms", "distance"], 3); k = rng.sample([1, 2, 3, 4, 5], 3); setup = PD + f"df = pd.DataFrame({{{', '.join(f'{x!r}: {arr(gappy(rng, n, 10, 99, j))}' for x, j in zip(c, k))}}})"
    return task("k_gaps", "What would dropping rows cost?", "Set `share` to a dictionary from each column to its percentage of missing values, rounded to 1. Set `left` to the number of rows without any gap.", setup, "share = \nleft = ",
                [["{k: float(v) for k, v in dict(share).items()}", ev(setup, "{k: float(v) for k, v in (df.isna().mean() * 100).round(1).items()}"), "share is wrong."], ["int(left)", ev(setup, "len(df.dropna())"), "left is wrong."]], "df.isna().mean()", "share = (df.isna().mean() * 100).round(1).to_dict()\nleft = len(df.dropna())")
@code_t("missing")
def k_knn(rng):
    k = rng.choice([2, 3]); a = rng.sample(range(35, 170), 7); u = [70 * x + rng.randint(-400, 400) for x in a]; q = rng.randint(50, 150)
    while len({abs(x - q) for x in a}) < 7: q = q + 0.5
    setup = PD + f"area = np.array({a})\nenergy = np.array({u})\nnew_area = {q}"
    return task("k_knn", "Fill from similar homes", f"A home with floor area `new_area` has no energy value. Set `near` to the positions of the {k} homes in `area` that are closest to it, sorted from small to large. Set `value` to the mean of their `energy`, rounded to 1.", setup, "near = \nvalue = ",
                [["[int(i) for i in near]", ev(setup, f"sorted(int(i) for i in np.argsort(np.abs(area - new_area))[:{k}])"), "near is wrong."], ["float(value)", ev(setup, f"float(round(energy[np.argsort(np.abs(area - new_area))[:{k}]].mean(), 1))"), "value is wrong."]], "np.argsort(np.abs(area - new_area))", f"i = np.argsort(np.abs(area - new_area))[:{k}]\nnear = sorted(i.tolist())\nvalue = round(energy[i].mean(), 1)")
@code_t("scale")
def k_std(rng):
    n = rng.randint(5, 8); setup = PD + f"train = np.array({[[rng.randint(18, 80), rng.randrange(900, 6000, 50)] for _ in range(n)]})\nnew = np.array({[[rng.randint(18, 90), rng.randrange(900, 9000, 50)] for _ in range(2)]})"
    return task("k_std", "Standard scaling without a leak", "Each row is a customer: age and income. Learn the mean and the standard deviation (NumPy's default) of each column from `train`. Set `new_scaled` to the scaled `new` rows, rounded to 3.", setup, "new_scaled = ",
                [["(np.array(new_scaled) + 0.0).tolist()", ev(setup, "(((new - train.mean(axis=0)) / train.std(axis=0)).round(3) + 0.0).tolist()"), "new_scaled is wrong: use axis=0 and only train for the mean and standard deviation."]], "train.mean(axis=0)", "new_scaled = ((new - train.mean(axis=0)) / train.std(axis=0)).round(3)")
@code_t("scale")
def k_robust(rng):
    v = rng.sample(range(2, 25), 7) + [rng.randint(150, 400)]; rng.shuffle(v); setup = PD + f"stay = np.array({v})"
    return task("k_robust", "One extreme value, two scalers", "Set `robust` to `stay` minus its median, divided by the IQR (75% point − 25% point, `np.percentile`). Set `minmax` to the min-max scaled column. Round both to 3.", setup, "robust = \nminmax = ",
                [["(np.array(robust) + 0.0).tolist()", ev(setup, "(((stay - np.median(stay)) / (np.percentile(stay, 75) - np.percentile(stay, 25))).round(3) + 0.0).tolist()"), "robust is wrong."], ["np.array(minmax).tolist()", ev(setup, "((stay - stay.min()) / (stay.max() - stay.min())).round(3).tolist()"), "minmax is wrong."]],
                "q1, q3 = np.percentile(stay, [25, 75])", "q1, med, q3 = np.percentile(stay, [25, 50, 75])\nrobust = ((stay - med) / (q3 - q1)).round(3)\nminmax = ((stay - stay.min()) / (stay.max() - stay.min())).round(3)")
@code_t("scale")
def k_log(rng):
    tr = [0] + [rng.randrange(50, 1500, 10) for _ in range(5)] + [rng.randrange(20000, 90000, 500)]; rng.shuffle(tr); ne = [rng.randrange(50, 3000, 10), rng.randrange(5000, 120000, 500)]; setup = PD + f"train = np.array({tr})\nnew = np.array({ne})"
    return task("k_log", "Shorten the tail, then scale", "Take `np.log1p` of both cost columns. Then scale `new` with the mean and the standard deviation of the **logged** `train`. Set `new_scaled` to the result, rounded to 3. Set `back` to `np.expm1` of the mean of the logged `train`, rounded to 1.", setup, "new_scaled = \nback = ",
                [["(np.array(new_scaled) + 0.0).tolist()", ev(setup, "(((np.log1p(new) - np.log1p(train).mean()) / np.log1p(train).std()).round(3) + 0.0).tolist()"), "new_scaled is wrong: take the log first."], ["float(back)", ev(setup, "float(round(np.expm1(np.log1p(train).mean()), 1))"), "back is wrong."]],
                "t = np.log1p(train)", "t = np.log1p(train)\nnew_scaled = ((np.log1p(new) - t.mean()) / t.std()).round(3)\nback = round(np.expm1(t.mean()), 1)")
@code_t("encode")
def k_onehot(rng):
    col, k = pick(rng, 5); un = k.pop(rng.randrange(5)); tr = k + [rng.choice(k) for _ in range(3)]; rng.shuffle(tr); ne = [rng.choice(k), un, rng.choice(k)]; rng.shuffle(ne); setup = f"train = {tr}\nnew = {ne}"; s = sorted(k)
    return task("k_onehot", "One-hot encoding that survives new values", f"The lists hold the {col} of each row. Set `cats` to the sorted categories of `train`. Set `rows` to a list with one list for each row of `new`: 1 in the position of its category, 0 elsewhere. A category that is not in `train` gets only zeros.", setup, "cats = \nrows = ",
                [["list(cats)", s, "cats is wrong."], ["[[int(v) for v in r] for r in rows]", [[int(x == c) for c in s] for x in ne], "rows is wrong."]], "[int(value == c) for c in cats]", "cats = sorted(set(train))\nrows = [[int(value == c) for c in cats] for value in new]")
@code_t("encode")
def k_smooth(rng):
    col, k = pick(rng, 4); un = k.pop(rng.randrange(4)); n = rng.randint(8, 11); c = k + [rng.choice(k) for _ in range(n - 3)]; rng.shuffle(c); m = rng.choice([1, 2, 3, 5]); ne = [k[0], un, k[2]]; rng.shuffle(ne)
    half = lambda v: any(abs((sum(b for a, b in zip(c, v) if a == q) + m * sum(v) / n) / (c.count(q) + m) * 1000 % 1 - .5) < 1e-4 for q in ne)   # no rounding ties
    y = [rng.randint(5, 60) for _ in c]
    while half(y): y = [rng.randint(5, 60) for _ in c]
    setup = PD + f"df = pd.DataFrame({{{col!r}: {c}, 'y': {y}}})\nnew = {ne}\nm = {m}"; e = f"(lambda s: ((s['sum'] + m * df.y.mean()) / (s['count'] + m)))(df.groupby({col!r}).y.agg(['sum', 'count']))"
    return task("k_smooth", "Smoothed target encoding", f"For each {col} in `df`, calculate (sum of y + m × mean of all y) / (rows + m). Set `codes` to the encoded values of the list `new`, in order, rounded to 3. A {col} that is not in `df` gets the mean of all y.", setup, "codes = ",
                [["[float(v) for v in codes]", ev(setup, f"[float(round({e}.get(k, df.y.mean()), 3)) for k in new]"), "codes is wrong."]], f"df.groupby('{col}')['y'].agg(['sum', 'count'])", f"s = df.groupby('{col}')['y'].agg(['sum', 'count'])\nprior = df['y'].mean()\nmeans = (s['sum'] + m * prior) / (s['count'] + m)\ncodes = [round(float(means.get(k, prior)), 3) for k in new]")
@code_t("encode")
def k_oof(rng):
    col, k = pick(rng, 3); n = rng.choice([8, 9, 10]); c = k + [rng.choice(k[:2]) for _ in range(n - 3)]; rng.shuffle(c); f = [i % 2 for i in range(n)]; rng.shuffle(f); setup = PD + f"df = pd.DataFrame({{{col!r}: {c}, 'y': {[rng.randint(5, 60) for _ in c]}, 'fold': {f}}})"
    e = f"[float(round((lambda o: o[o[{col!r}] == r[{col!r}]].y.mean() if (o[{col!r}] == r[{col!r}]).any() else o.y.mean())(df[df.fold != r.fold]), 3)) for _, r in df.iterrows()]"
    return task("k_oof", "No row sees its own answer", f"Encode `{col}` with the mean of `y`, without smoothing. For each row, use only the rows of the **other** fold. If the {col} does not appear there, use the mean of all `y` in the other fold. Set `codes` to the list of values in row order, rounded to 3.", setup, "codes = ",
                [["[float(v) for v in codes]", ev(setup, e), "codes is wrong."]], "other = df[df['fold'] != row fold]", f"codes = []\nfor c, f in zip(df['{col}'], df['fold']):\n    other = df[df['fold'] != f]\n    same = other[other['{col}'] == c]['y']\n    codes.append(round(float(same.mean() if len(same) else other['y'].mean()), 3))")
@code_t("create")
def k_dates(rng):
    import datetime as d
    b = [d.datetime(2026, rng.randint(1, 10), rng.randint(1, 28), rng.randint(8, 18)) for _ in range(5)]; v = [x + d.timedelta(hours=rng.randint(10, 900)) for x in b]; setup = PD + f"df = pd.DataFrame({{'booked': pd.to_datetime({[str(x) for x in b]}), 'visit': pd.to_datetime({[str(x) for x in v]})}})"
    return task("k_dates", "Facts inside two dates", "Set `wait` to the list of waiting times in days (visit − booked), as decimal numbers rounded to 2. Set `weekend` to a list with 1 if the **visit** is on a Saturday or a Sunday, otherwise 0.", setup, "wait = \nweekend = ",
                [["[float(x) for x in wait]", ev(setup, "[float(x) for x in ((df.visit - df.booked).dt.total_seconds() / 86400).round(2)]"), "wait is wrong: use the hours as well, not only whole days."], ["[int(x) for x in weekend]", [int(x.weekday() >= 5) for x in v], "weekend is wrong: Monday is 0."]],
                ".dt.total_seconds() / 86400 and .dt.dayofweek", "wait = ((df['visit'] - df['booked']).dt.total_seconds() / 86400).round(2).tolist()\nweekend = (df['visit'].dt.dayofweek >= 5).astype(int).tolist()")
@code_t("create")
def k_past(rng):
    p = rng.sample(["P1", "P2", "P3", "P4"], 3); n = rng.randint(9, 12); w = p + [rng.choice(p) for _ in range(n - 3)]; rng.shuffle(w); y = [rng.choice([0, 1]) for _ in w]; y[0] = 1; setup = PD + f"visits = pd.DataFrame({{'patient': {w}, 'missed': {y}}})      # in order of time"
    return task("k_past", "Only the past", "The rows are in order of time. Set `before` to a list: for each row, how many **earlier** visits this patient missed. Set `count` to a list: how many earlier visits this patient had.", setup, "before = \ncount = ",
                [["[int(x) for x in before]", [sum(y[j] for j in range(i) if w[j] == w[i]) for i in range(n)], "before is wrong: leave out the current visit."], ["[int(x) for x in count]", [w[:i].count(w[i]) for i in range(n)], "count is wrong."]], "groupby(...).cumsum() minus the current value; groupby(...).cumcount()",
                "g = visits.groupby('patient')['missed']\nbefore = (g.cumsum() - visits['missed']).tolist()\ncount = g.cumcount().tolist()")
@code_t("create")
def k_bins(rng):
    k = rng.choice([3, 4]); tr = rng.sample(range(-5, 40), rng.randint(8, 11)); ne = [rng.randint(-15, 0), rng.randint(1, 30), rng.randint(5, 35), rng.randint(36, 50)]; rng.shuffle(ne); qs = [i / k for i in range(1, k)]; setup = PD + f"train = np.array({tr})\nnew = np.array({ne})\nshares = {[round(q, 4) for q in qs]}"
    return task("k_bins", "Edges from training, bins for new days", f"Set `edges` to the quantiles of `train` at the points in `shares`, as a list rounded to 1. Set `bins` to the bin numbers (0 to {k - 1}) of `new`, from `np.digitize` with the rounded edges.", setup, "edges = \nbins = ",
                [["[float(x) for x in edges]", ev(setup, "[float(x) for x in np.quantile(train, shares).round(1)]"), "edges is wrong."], ["[int(x) for x in bins]", ev(setup, "[int(x) for x in np.digitize(new, np.quantile(train, shares).round(1))]"), "bins is wrong."]], "np.quantile(train, shares)", "edges = np.quantile(train, shares).round(1).tolist()\nbins = np.digitize(new, edges).tolist()")
@code_t("pipeline")
def k_pipe(rng):
    n = 12; x = [rng.randint(5, 60) for _ in range(n)]; y = [round(100 + 3 * v + rng.randint(-9, 9)) for v in x]; x2 = list(x)
    for i in rng.sample(range(n), 2): x2[i] = None
    s = rng.choice(["mean", "median"]); setup = PD + f"X = {arr(x2)}.reshape(-1, 1)\ny = np.array({y})\nnew = np.array([[{rng.randint(5, 60)}], [np.nan]])"; imp = "from sklearn.impute import SimpleImputer\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.linear_model import LinearRegression\nfrom sklearn.pipeline import make_pipeline\n"
    return task("k_pipe", "Three steps in one object", f"Set `model` to a fitted pipeline: `SimpleImputer` with the {s}, then `StandardScaler`, then `LinearRegression`, trained on `X` and `y`. Set `pred` to its predictions for `new`, rounded to 2.", setup, imp + "\nmodel = \npred = ",
                [["[type(v).__name__ for _, v in model.steps]", ["SimpleImputer", "StandardScaler", "LinearRegression"], "The steps are wrong."], ["[float(round(v, 2)) for v in pred]", ev(setup + "\n" + imp + f"m = make_pipeline(SimpleImputer(strategy={s!r}), StandardScaler(), LinearRegression()).fit(X, y)", "[float(round(v, 2)) for v in m.predict(new)]"), "pred is wrong."]],
                f"make_pipeline(SimpleImputer(strategy='{s}'), ...)", imp + f"model = make_pipeline(SimpleImputer(strategy='{s}'), StandardScaler(), LinearRegression()).fit(X, y)\npred = model.predict(new).round(2)")
@code_t("pipeline")
def k_ct(rng):
    col, k = pick(rng, 4); un = k.pop(rng.randrange(4)); num = rng.choice(["area", "age", "distance"]); c = k + [rng.choice(k) for _ in range(4)]; rng.shuffle(c); v = rng.sample(range(10, 90), 7); r = [un, rng.choice(k)]
    setup = PD + f"train = pd.DataFrame({{{num!r}: {v}, {col!r}: {c}}})\nnew = pd.DataFrame({{{num!r}: {[rng.randint(10, 99) for _ in r]}, {col!r}: {r}}})"; imp = "from sklearn.compose import ColumnTransformer\nfrom sklearn.preprocessing import OneHotEncoder, StandardScaler\n"
    b = f"ColumnTransformer([('num', StandardScaler(), [{num!r}]), ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), [{col!r}])])"
    return task("k_ct", "Different steps for different columns", f"Set `prep` to a `ColumnTransformer` that scales `{num}` with `StandardScaler` and then one-hot encodes `{col}`. Unknown categories must give zeros (use `sparse_output=False`). Fit it on `train`, and set `out` to the transformed `new`, rounded to 3.", setup, imp + "\nprep = \nout = ",
                [["(np.array(out) + 0.0).tolist()", ev(setup + "\n" + imp + f"p = {b}.fit(train)", "(p.transform(new).round(3) + 0.0).tolist()"), "out is wrong: scaled number first, then the sorted categories."]], "ColumnTransformer([('num', StandardScaler(), [...]), ('cat', OneHotEncoder(...), [...])])", imp + f"prep = {b}.fit(train)\nout = prep.transform(new).round(3)")
@code_t("pipeline")
def k_class(rng):
    a = [rng.randint(20, 60) for _ in range(9)] + [rng.randint(500, 900)]; rng.shuffle(a); q = rng.choice([75, 80, 90]); b = [rng.randint(10, 60), rng.randint(300, 999), rng.randint(20, 70)]; setup = PD + f"train = np.array({a})\nnew = np.array({b})"
    return task("k_class", "Your own transformer", f"Write the class `Cap`. `fit(X)` stores the {q}% point of X (`np.percentile`) in `self.top_` and returns `self`. `transform(X)` returns a new array in which every value above `self.top_` is replaced by it.", setup, "class Cap:\n    def fit(self, X, y=None):\n        pass\n\n    def transform(self, X):\n        pass",
                [["type(Cap().fit(train)).__name__", "Cap", "fit must return self."], ["[float(round(v, 3)) for v in Cap().fit(train).transform(new)]", ev(setup, f"[float(round(v, 3)) for v in np.minimum(new, np.percentile(train, {q}))]"), "transform is wrong: use the number learned from train."], ["[int(v) for v in new]", b, "transform must not change its input."]],
                "np.minimum(X, self.top_)", f"class Cap:\n    def fit(self, X, y=None):\n        self.top_ = np.percentile(X, {q})\n        return self\n\n    def transform(self, X):\n        return np.minimum(X, self.top_)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
