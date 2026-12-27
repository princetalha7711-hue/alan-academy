# Data Science lesson 13 (time series analysis and forecasting): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m

PD = "import numpy as np\nimport pandas as pd\n"
def ev(setup, expr): return eval(run(setup, expr))
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WHAT = ["visits to a clinic", "calls to a help desk", "orders in a web shop", "parcels in a depot", "guests in a restaurant"]
def series(rng, weeks=None, name="y"):
    """setup with a daily series (whole weeks, starting on a Monday) with trend, weekly season and noise."""
    w = weeks or rng.choice([6, 8, 10]); seed = rng.randint(1, 9999); base = rng.choice([60, 90, 140]); up = rng.choice([0.1, 0.2, -0.2]); s = [rng.randint(-18, 24) for _ in range(7)]
    return PD + f"rng = np.random.default_rng({seed})\nn = {7 * w}\ndays = pd.date_range('2026-{rng.choice(['02-02', '03-02', '06-01'])}', periods=n)\n{name} = pd.Series({base} + {up} * np.arange(n) + np.tile({s}, {w}) + rng.normal(0, 5, n), days).round()"
SEASON = "(lambda e: e - e.mean())((y - y.rolling(7, center=True).mean()).groupby(y.index.dayofweek).mean())"

# ---------------- multiple choice ----------------
@mcq_t("parts")
def m_window(rng):
    d, a = rng.choice([("daily sales with a weekly pattern", 7), ("monthly sales with a yearly pattern", 12), ("hourly visits with a daily pattern", 24), ("quarterly profit with a yearly pattern", 4)]); w = [x for x in [5, 7, 10, 12, 24, 4] if x != a and x % a]
    return finish(rng, "m_window", f"You have **{d}**. How long should the window of a rolling mean be to show the trend?", "", f"{a} values", [f"{x} values" for x in rng.sample(w, 3)], "A window as long as the season contains each part of it once, so the season cancels.")
@mcq_t("parts")
def m_adjust(rng):
    d = rng.choice(DAYS); s = rng.choice([-22, -16, -9, 12, 18, 25]); v = rng.randint(90, 160)
    return finish(rng, "m_adjust", f"The season of {d} is {s:+} visits. This {d} had {v} visits. What is the seasonally adjusted value?", "", f"{v - s}", [f"{v + s}", f"{v}", f"{s}"], f"Remove the season: {v} − ({s:+}) = {v - s}.")
@mcq_t("parts")
def m_multi(rng):
    m = rng.choice(["December", "July", "April"]); p = rng.choice([20, 30, 40, -20, -30]); t = rng.choice([200, 300, 500]); r = round(t * (100 + p) / 100)
    return finish(rng, "m_multi", f"In {m}, sales are usually {abs(p)}% {'above' if p > 0 else 'below'} the trend. The trend for next {m} is {t}. What do you expect?", "", f"{r}", [f"{t + p}", f"{round(t * (100 - p) / 100)}", f"{t}"], f"The season multiplies: {t} × {1 + p / 100:g} = {r}.")
@mcq_t("parts")
def m_last(rng):
    w, u = rng.choice([("a table of daily calls, made today at 11:00", "today"), ("a table of weekly orders, made on a Wednesday", "this week"), ("a table of monthly sales, made on the 9th", "this month")])
    return finish(rng, "m_last", f"In **{w}**, the last value is very low. What is the most likely reason?", "", f"The count for {u} is not finished", ["The trend has turned down", "The season has become longer than before", "A rolling mean was used with a window that is too short"], "Leave out a period that is not complete.")
@mcq_t("memory")
def m_lag(rng):
    s, k, a, w = rng.choice([("daily visits", 7, "the same weekday one week before", ["the same day seven months before", "the average of the last seven days"]), ("hourly calls", 24, "the same hour one day before", ["the same day 24 weeks before", "the average of the last 24 hours"]), ("monthly sales", 12, "the same month one year before", ["the same day 12 weeks before", "the average of the last 12 months"])])
    return finish(rng, "m_lag", f"The autocorrelation of **{s}** at lag {k} is high. With what is each value compared?", "", a.capitalize(), [x.capitalize() for x in w] + ["The value just before it"], "A lag counts steps of the series.")
@mcq_t("memory")
def m_limits(rng):
    n = rng.choice([100, 400, 225, 900]); L = 2 / n ** .5; out = rng.random() < .5; r = round(L * (rng.uniform(1.6, 3) if out else rng.uniform(.2, .7)), 2); y, no = "Outside: this lag deserves attention", "Inside: chance alone can explain it"
    return finish(rng, "m_limits", f"A series has {n} values, and its autocorrelation at lag 3 is {r}. How does it compare with the limits ±2/√n?", "", y if out else no, [no if out else y, "It cannot be compared, because lag 3 is odd", "The limits need the mean of the series"], f"2/√{n} = {L:.2f}.")
@mcq_t("memory")
def m_walk(rng):
    last, mean = rng.randint(70, 120), rng.randint(30, 60); walk = rng.random() < .5; k = "a random walk" if walk else "white noise around a fixed level"
    return finish(rng, "m_walk", f"A long series behaves like **{k}**. The last value is {last}, and the average is {mean}. What is the best forecast for tomorrow?", "", f"{last if walk else mean}", [f"{mean if walk else last}", f"{round((last + mean) / 2)}" if (last + mean) % 2 == 0 else f"{(last + mean) / 2:g}", f"{2 * last - mean}"], "Random walk: the last value. White noise: the average.")
@mcq_t("memory")
def m_root(rng):
    e = rng.choice([2, 3, 5]); h = rng.choice([4, 9, 16, 25]); r = int(h ** .5)
    return finish(rng, "m_root", f"For a random walk, the naive forecast misses by about {e} one day ahead. By how much does it miss {h} days ahead?", "", f"About {e * r}", [f"About {e * h}", f"About {e}", f"About {e + h}"], f"The miss grows with the square root of the horizon: {e} × √{h} = {e * r}.")
@mcq_t("memory")
def m_spur(rng):
    a, b = rng.choice([("the number of streaming users", "the number of electric cars"), ("coffee prices", "visits to a museum"), ("sales of phone cases", "the number of dentists")]); r = rng.choice([.88, .91, .94])
    return finish(rng, "m_spur", f"Over ten years, **{a}** and **{b}** both rose. They correlate at {r}. What do you do first?", "", "Correlate their yearly changes", ["Report that one of the two series drives the other", "Accept the link, because the correlation is so high", "Test the correlation with the usual p-value and report it"], "Two series with a trend nearly always correlate. The changes remove the shared trend.")
@mcq_t("forecast")
def m_which(rng):
    c, a = rng.choice([("a strong weekly pattern and a steady level", "The average of the last four values of the same weekday"), ("the behaviour of a random walk", "The last value"), ("only noise around a fixed level", "The average of all values")])
    o = ["The average of the last four values of the same weekday", "The last value", "The average of all values", "The highest value so far"]
    return finish(rng, "m_which", f"A daily series shows **{c}**. Which simple forecast fits best?", "", a, [x for x in o if x != a], "Match the rule to what the series repeats.")
@mcq_t("forecast")
def m_ses(rng):
    l, a = rng.choice([50, 80, 100, 200]), rng.choice([.1, .2, .3, .4]); d = rng.choice([-20, -10, 10, 20, 30]); v = l + d; r = l + a * d
    return finish(rng, "m_ses", f"Exponential smoothing: the old level is {l}, the new value is {v} and α = {a}. What is the new level?", "", f"{r:g}", [f"{v - a * d:g}", f"{l + d / 2:g}", f"{l + a * v:g}"], f"{a} × {v} + {1 - a:g} × {l} = {r:g}.")
@mcq_t("forecast")
def m_alpha(rng):
    big = rng.random() < .5; q = rng.choice(["0.9", "0.95"]) if big else rng.choice(["0.05", "0.1"]); A, B = "It follows new values quickly, noise included", "It changes slowly and averages away much noise"
    return finish(rng, "m_alpha", f"How does exponential smoothing with α = {q} behave?", "", A if big else B, [B if big else A, "It copies the value of the same weekday last week", "It gives every past value exactly the same weight"], "α is the weight of the newest value.")
@mcq_t("forecast")
def m_snaive(rng):
    v = rng.sample(range(40, 160), 7); i = rng.randrange(6); t = ", ".join(f"{d[:3]} {x}" for d, x in zip(DAYS, v))
    return finish(rng, "m_snaive", f"Last week's orders: {t}. Today is Sunday. What does **seasonal naive** forecast for {DAYS[i]}?", "", f"{v[i]}", [f"{v[6]}", f"{sum(v) / 7:.1f}", f"{v[i + 1] if i < 5 else v[0]}"], "It copies the last value of the same weekday.")
@mcq_t("forecast")
def m_bias(rng):
    up = rng.random() < .5; w = rng.choice([40, 50, 60])
    return finish(rng, "m_bias", f"A {w}-day average gives forecasts that are nearly always too {'low' if up else 'high'}. What is the likely reason?", "", f"The level is {'rising' if up else 'falling'}, and the average lags behind", [f"The level is {'falling' if up else 'rising'}, and the average lags behind", "The noise is large", "The window is too short to remove all of the noise"], "Noise makes errors in both directions. A lag behind a trend gives errors with one sign.")
@mcq_t("test")
def m_origins(rng):
    s = rng.choice([8, 10, 12]); k = rng.choice([4, 6, 8]); n = s + k
    return finish(rng, "m_origins", f"You have {n} weeks of data. The first origin uses {s} weeks and forecasts the next one. You move one week at a time. How many test weeks do you get?", "", f"{k}", [f"{k - 1}", f"{s}", f"{n}"], f"Weeks {s + 1} to {n} are each forecast once: {n} − {s} = {k}.")
@mcq_t("test")
def m_split(rng):
    w = rng.choice(WHAT); n = rng.choice([200, 300, 400]); k = rng.choice([30, 40, 60])
    return finish(rng, "m_split", f"You have {n} days of {w} and want {k} test days. Which split is fair?", "", f"Train on days 1 to {n - k}, test on the rest", [f"Test on {k} days drawn at random", f"Train on days {k + 1} to {n}, test on the first {k}", f"Test on every {n // k}th day, so that the test covers all seasons"], "The training data must come before the test data, as in real use.")
@mcq_t("test")
def m_mae(rng):
    r = [rng.randint(50, 90) for _ in range(4)]; e = rng.choice([[4, -2, 6, -4], [-6, 2, -4, 8], [10, -2, -3, 5], [-8, -4, 2, 6]]); f = [a - b for a, b in zip(r, e)]; mae = sum(map(abs, e)) / 4
    return finish(rng, "m_mae", f"Real values: {r}. Forecasts: {f}. What is the MAE?", "", f"{mae:g}", [f"{abs(sum(e)) / 4:g}", f"{sum(map(abs, e)):g}", f"{max(map(abs, e)):g}", f"{mae + 1.5:g}"], f"The absolute errors are {[abs(x) for x in e]}; their mean is {mae:g}.")
@mcq_t("test")
def m_mase(rng):
    s = rng.choice([5, 8, 10, 20]); x = rng.choice([.6, .7, .8, 1.2, 1.4]); m = round(s * x, 1); g, b = "it beats the simple rule", "the simple rule does better"
    return finish(rng, "m_mase", f"A forecast has an MAE of {m:g}. The scale (the MAE of seasonal naive on the training data) is {s}. What is the MASE, and what does it say?", "", f"{x:g}: {g if x < 1 else b}", [f"{x:g}: {b if x < 1 else g}", f"{s / m:.2f}: {g if x < 1 else b}", f"{abs(m - s):g}: it misses by this many units"], f"{m:g} / {s} = {x:g}. Below 1 is better than the simple rule.")
@mcq_t("test")
def m_mape(rng):
    c, a = rng.choice([("Some days have zero sales", "MAPE cannot be calculated for those days"), ("The real value was 1 and the forecast was 4", "This one miss counts as 300%"), ("A team keeps the forecast with the lowest MAPE", "It will tend to choose forecasts that are too low")])
    o = ["MAPE cannot be calculated for those days", "This one miss counts as 300%", "It will tend to choose forecasts that are too low", "MAPE handles this case better than any other measure"]
    return finish(rng, "m_mape", f"**{c}.** What is true about MAPE?", "", a, [x for x in o if x != a], "MAPE divides each miss by the real value, so zeros and small values cause trouble, and high forecasts are punished more.")
@mcq_t("test")
def m_leak(rng):
    bad = rng.choice(["the centred 7-day mean of that day", "the temperature measured on that day", "the average of the whole series, test weeks included"]); ok = ["the value of the same weekday one week before", "the mean of the seven days before", "the weekday of that day"]
    return finish(rng, "m_leak", "You forecast tomorrow's sales. Which input is **leakage**?", "", bad.capitalize(), [x.capitalize() for x in ok], "You will not have this number at the moment of the forecast.")
@mcq_t("intervals")
def m_range(rng):
    f = rng.randint(80, 200); lo, hi = -rng.randint(6, 12), rng.randint(13, 20)
    return finish(rng, "m_range", f"The forecast is {f}. The middle 80% of the backtest errors (real − forecast) goes from {lo} to +{hi}. What is the 80% interval?", "", f"{f + lo} to {f + hi}", [f"{f - hi} to {f - lo}", f"{f - hi} to {f + hi}", f"{f + lo} to {f}"], f"Add both limits to the forecast: {f} − {-lo} and {f} + {hi}.")
@mcq_t("intervals")
def m_cover(rng):
    p = rng.choice([80, 90]); c = rng.choice([48, 55, 61, 100]); a = "Too narrow: make them wider" if c < p else "Too wide: they can be narrower"
    return finish(rng, "m_cover", f"A team's {p}% intervals contained the real value on {c}% of 200 test days. What do you conclude?", "", a, ["Too wide: they can be narrower" if c < p else "Too narrow: make them wider", "They are right, since no interval is perfect", "The forecasts are biased, so the intervals must be moved up"], f"About {p}% of the real values should be inside.")
@mcq_t("intervals")
def m_cost(rng):
    k = rng.choice([2, 3, 4, 9]); w = rng.choice(["a missing meal costs a canteen", "an unanswered call costs a help desk", "a missing nurse hour costs a ward"]); q = round(k / (k + 1) * 100)
    return finish(rng, "m_cost", f"Being one unit too low ({w}) costs {k} times as much as being one unit too high. At which point of the forecast range should you plan?", "", f"The {q}% point", [f"The {100 - q}% point", "The 50% point" if q != 50 else "The 60% point", "The 100% point"], f"{k} / ({k} + 1) = {q}%.")
@mcq_t("intervals")
def m_special(rng):
    c, a = rng.choice([("A shop was closed for one day because of a holiday", "Leave the day out of the normal pattern"), ("A second clinic opened, and visits have been lower for ten weeks", "Use mainly the data after the change"), ("Three weeks have errors in both directions, all inside the range", "Keep the method as it is")])
    o = ["Leave the day out of the normal pattern", "Use mainly the data after the change", "Keep the method as it is", "Delete the whole history and start again"]
    return finish(rng, "m_special", f"**{c}.** What should the forecaster do?", "", a, [x for x in o if x != a], "A single special day, a lasting change and ordinary noise need different answers.")
@mcq_t("intervals")
def m_no(rng):
    c = rng.choice(["The MASE is 1.3 in twelve test weeks", "The product has been on sale for six days", "The range is so wide that every plan fits inside it"]); 
    return finish(rng, "m_no", "In which case is it **safest** to use a forecast for planning?", "", rng.choice(["The MASE is 0.7 in twelve test weeks", "It beat seasonal naive in ten of twelve test weeks"]), [c] + [x for x in ["A new law changed the market last week", "It was tested on one good week only", "It was never compared with a simple rule"]][:2], "A forecast needs history, a stable situation and a clear win over the simple rule in many tests.")

# ---------------- coding ----------------
@code_t("parts")
def k_daily(rng):
    d0 = rng.randint(2, 9); k = rng.randint(4, 6); empty = rng.randrange(1, k - 1); t = []
    for d in range(k): t += [f"2026-05-{d0 + d:02} {rng.randint(6, 22):02}:{rng.randrange(0, 60, 5):02}" for _ in range(0 if d == empty else rng.randint(1, 4))]
    rng.shuffle(t); setup = PD + f"arrivals = pd.to_datetime({t})"; e = "pd.Series(1, index=arrivals).sort_index().resample('D').sum().iloc[:-1]"
    return task("k_daily", "From arrivals to daily counts", "Count the arrivals per day, with 0 for a day without arrivals. The last day is not finished, so leave it out. Set `counts` to the list of counts in time order, and `average` to their mean, rounded to 2.", setup, "counts = \naverage = ",
                [["[int(v) for v in counts]", ev(setup, f"[int(v) for v in {e}]"), "counts is wrong."], ["float(average)", ev(setup, f"float(round({e}.mean(), 2))"), "average is wrong."]], "pd.Series(1, index=arrivals).resample('D').sum()", "s = pd.Series(1, index=arrivals).resample('D').sum()[:-1]\ncounts = s.tolist()\naverage = round(s.mean(), 2)")
@code_t("parts")
def k_season(rng):
    setup = series(rng)
    return task("k_season", "The weekly season", "`y` is a daily series. Subtract its centred 7-day rolling mean, average the result for each weekday (0 = Monday), and subtract the mean of these seven values. Set `season` to the list of the seven results, rounded to 1, and `busiest` to the number of the weekday with the largest one.", setup, "season = \nbusiest = ",
                [["[float(v) for v in season]", ev(setup, f"[float(v) for v in {SEASON}.round(1)]"), "season is wrong."], ["int(busiest)", ev(setup, f"int({SEASON}.idxmax())"), "busiest is wrong."]], "(y - trend).groupby(y.index.dayofweek).mean()", "trend = y.rolling(7, center=True).mean()\ns = (y - trend).groupby(y.index.dayofweek).mean()\ns = s - s.mean()\nseason = s.round(1).tolist()\nbusiest = s.idxmax()")
@code_t("parts")
def k_trend(rng):
    setup = series(rng); e = "y.rolling(7, center=True).mean().dropna()"
    return task("k_trend", "How far did the level move?", "Set `start` and `end` to the first and the last value of the centred 7-day rolling mean of `y` that is not missing, rounded to 1. Set `gaps` to the number of days for which this mean is missing.", setup, "start = \nend = \ngaps = ",
                [["[float(start), float(end)]", ev(setup, f"[float(round({e}.iloc[0], 1)), float(round({e}.iloc[-1], 1))]"), "start or end is wrong."], ["int(gaps)", 6, "gaps is wrong."]], "y.rolling(7, center=True).mean()", "m = y.rolling(7, center=True).mean()\nstart = round(m.dropna().iloc[0], 1)\nend = round(m.dropna().iloc[-1], 1)\ngaps = m.isna().sum()")
@code_t("memory")
def k_acf(rng):
    n = rng.randint(9, 14); y = [rng.randint(10, 60) for _ in range(n)]; setup = PD + f"y = np.array({y})"; ks = sorted(rng.sample([1, 2, 3, 4], 2)); e = "(lambda d, k: float(round((d[k:] * d[:-k]).sum() / (d ** 2).sum(), 3)))(y - y.mean(), %s)"
    return task("k_acf", "Autocorrelation by hand", "Write `acf(y, k)`: with d = y − mean of y, return the sum of d[t] × d[t − k] over all possible pairs, divided by the sum of all d². Round to 3.", setup, "def acf(y, k):\n    pass", [[f"[float(acf(y, k)) for k in {ks}]", [ev(setup, e % k) for k in ks], "acf is wrong: divide by the sum of ALL squares."]], "d[k:] * d[:-k]", "def acf(y, k):\n    d = y - y.mean()\n    return round((d[k:] * d[:-k]).sum() / (d ** 2).sum(), 3)")
@code_t("memory")
def k_diff(rng):
    setup = series(rng, weeks=rng.choice([4, 5, 6]))
    return task("k_diff", "Against yesterday and against last week", "Set `day` to the mean absolute change of `y` from one day to the next, and `week` to the mean absolute change from the same day one week before. Round both to 2. Set `closer` to `\"week\"` if the week change is smaller, otherwise to `\"day\"`.", setup, "day = \nweek = \ncloser = ",
                [["[float(day), float(week)]", ev(setup, "[float(round(y.diff(k).abs().mean(), 2)) for k in (1, 7)]"), "day or week is wrong."], ["closer", ev(setup, "'week' if y.diff(7).abs().mean() < y.diff(1).abs().mean() else 'day'"), "closer is wrong."]], "y.diff(7).abs().mean()", "day = round(y.diff(1).abs().mean(), 2)\nweek = round(y.diff(7).abs().mean(), 2)\ncloser = 'week' if y.diff(7).abs().mean() < y.diff(1).abs().mean() else 'day'")
@code_t("memory")
def k_changes(rng):
    s = rng.randint(1, 9999); a, b = rng.choice([.5, .8, 1.0]), rng.choice([.4, .7, 1.2]); setup = PD + f"rng = np.random.default_rng({s})\na = pd.Series({a} * np.arange(60) + rng.normal(0, 3, 60)).round(1)\nb = pd.Series({b} * np.arange(60) + rng.normal(0, 3, 60)).round(1)"
    return task("k_changes", "A real link or only a shared trend?", "Set `r_values` to the correlation of `a` and `b`, and `r_changes` to the correlation of their changes from one step to the next. Round both to 3.", setup, "r_values = \nr_changes = ", [["float(r_values)", ev(setup, "float(round(a.corr(b), 3))"), "r_values is wrong."], ["float(r_changes)", ev(setup, "float(round(a.diff().corr(b.diff()), 3))"), "r_changes is wrong."]], "a.diff().corr(b.diff())", "r_values = round(a.corr(b), 3)\nr_changes = round(a.diff().corr(b.diff()), 3)")
@code_t("forecast")
def k_base(rng):
    setup = series(rng, weeks=rng.choice([3, 4])); h = rng.choice([9, 10, 12])
    return task("k_base", "Two baselines", f"Forecast the {h} days after the end of `y`. Set `naive` to the list of naive forecasts and `seasonal` to the list of seasonal naive forecasts with a season of 7 days: after the first week, start again with the first value.", setup, "naive = \nseasonal = ",
                [["[float(v) for v in naive]", ev(setup, f"[float(y.iloc[-1])] * {h}"), "naive is wrong."], ["[float(v) for v in seasonal]", ev(setup, f"[float(v) for v in np.resize(y.iloc[-7:], {h})]"), "seasonal is wrong."]], "np.resize(y[-7:], h) repeats the last week", f"naive = [y.iloc[-1]] * {h}\nseasonal = [y.iloc[-7 + i % 7] for i in range({h})]")
@code_t("forecast")
def k_ses(rng):
    y = [rng.randint(20, 80) for _ in range(rng.randint(6, 10))]; q = [round(rng.uniform(.1, .5), 2), round(rng.uniform(.5, .9), 2)]
    def f(a):
        l = y[0]
        for v in y[1:]: l = a * v + (1 - a) * l
        return round(l, 2)
    return task("k_ses", "Exponential smoothing", "Write `smooth(y, alpha)`. Start with the first value as the level. For each later value, the new level is alpha × value + (1 − alpha) × old level. Return the last level, rounded to 2 only at the end.", f"y = {y}", "def smooth(y, alpha):\n    pass", [[f"[float(smooth(y, a)) for a in {q}]", [f(a) for a in q], "smooth is wrong."]], "level = alpha * value + (1 - alpha) * level", "def smooth(y, alpha):\n    level = y[0]\n    for value in y[1:]:\n        level = alpha * value + (1 - alpha) * level\n    return round(level, 2)")
@code_t("forecast")
def k_weeks(rng):
    setup = series(rng); k = rng.choice([2, 3, 4, 5]); e = f"y.iloc[-{7 * k}:].to_numpy().reshape({k}, 7).mean(axis=0)"
    return task("k_weeks", "The average of the same weekday", f"`y` ends on a Sunday. Set `plan` to the list of forecasts for the next Monday to Sunday: for each day, the mean of the last {k} values of the same weekday, rounded to 1. Set `total` to the sum of the unrounded forecasts, rounded to 1.", setup, "plan = \ntotal = ",
                [["[float(v) for v in plan]", ev(setup, f"[float(v) for v in {e}.round(1)]"), "plan is wrong."], ["abs(float(total) - " + repr(ev(setup, f"float({e}.sum())")) + ") < 0.06", True, "total is wrong."]], f"y[-{7 * k}:].to_numpy().reshape({k}, 7)", f"m = y[-{7 * k}:].to_numpy().reshape({k}, 7).mean(axis=0)\nplan = m.round(1).tolist()\ntotal = round(m.sum(), 1)")
@code_t("test")
def k_back(rng):
    setup = series(rng, weeks=10); s = rng.choice([35, 42, 49]); e = f"[float((y.iloc[o:o + 7].to_numpy() - y.iloc[o - 7:o].to_numpy()).__abs__().mean()) for o in range({s}, 70, 7)]"
    return task("k_back", "A rolling-origin backtest", f"`y` has 70 days. Test seasonal naive (copy the last 7 days). The first origin is day {s}: use `y[:{s}]` to forecast the next 7 days. Then move on by 7 days until the data ends. Set `weekly` to the list of the MAE of each test week, rounded to 2, and `worst` to the position of the largest one, starting at 0.", setup, "weekly = \nworst = ",
                [["[float(v) for v in weekly]", ev(setup, f"[round(v, 2) for v in {e}]"), "weekly is wrong."], [f"[float(v) for v in weekly][int(worst)] == max(float(v) for v in weekly)", True, "worst is wrong."]], f"for o in range({s}, 70, 7)", f"weekly = [round(np.abs(y[o:o + 7].values - y[o - 7:o].values).mean(), 2) for o in range({s}, 70, 7)]\nworst = weekly.index(max(weekly))")
@code_t("test")
def k_mase(rng):
    setup = series(rng, weeks=8) + "\ntrain, test = y[:49], y[49:]\nforecast = np.full(7, train[-7:].mean())"
    if rng.random() < .6: setup = setup.replace("np.full(7, train[-7:].mean())", "train[-28:].to_numpy().reshape(4, 7).mean(axis=0)")
    return task("k_mase", "Is the miss large or small?", "Set `mae` to the MAE of `forecast` on `test`. Set `scale` to the mean absolute difference between each day of `train` and the same day one week before. Set `mase` to MAE ÷ scale, from the unrounded numbers. Round all three to 2.", setup, "mae = \nscale = \nmase = ",
                [["[float(mae), float(scale)]", ev(setup, "[float(round((test - forecast).abs().mean(), 2)), float(round(train.diff(7).abs().mean(), 2))]"), "mae or scale is wrong."], ["float(mase)", ev(setup, "float(round((test - forecast).abs().mean() / train.diff(7).abs().mean(), 2))"), "mase is wrong."]], "train.diff(7).abs().mean()", "m = (test - forecast).abs().mean()\ns = train.diff(7).abs().mean()\nmae, scale, mase = round(m, 2), round(s, 2), round(m / s, 2)")
@code_t("test")
def k_measures(rng):
    n = rng.randint(6, 9); r = [rng.randint(5, 60) for _ in range(n)]; f = [max(1, v + rng.randint(-9, 9)) for v in r]; r[rng.randrange(n)] = 0; setup = PD + f"real = np.array({r})\nforecast = np.array({f})"
    return task("k_measures", "Three ways to measure a miss", "Set `mae` to the mean absolute error, `bias` to the mean of real − forecast, and `mape` to the mean of |real − forecast| ÷ real × 100, **only for the days where real is not zero**. Round all three to 2.", setup, "mae = \nbias = \nmape = ",
                [["float(mae)", ev(setup, "float(round(np.abs(real - forecast).mean(), 2))"), "mae is wrong."], ["float(bias)", ev(setup, "float(round((real - forecast).mean(), 2))"), "bias is wrong: check the sign."], ["float(mape)", ev(setup, "(lambda k: float(round((np.abs(real - forecast)[k] / real[k]).mean() * 100, 2)))(real > 0)"), "mape is wrong."]], "ok = real > 0", "mae = round(np.abs(real - forecast).mean(), 2)\nbias = round((real - forecast).mean(), 2)\nok = real > 0\nmape = round((np.abs(real - forecast)[ok] / real[ok]).mean() * 100, 2)")
@code_t("intervals")
def k_range(rng):
    n = rng.choice([40, 60, 80]); s = rng.randint(1, 9999); f = rng.randint(60, 200); p = rng.choice([80, 90, 50]); a = (100 - p) / 200; setup = PD + f"rng = np.random.default_rng({s})\nerrors = rng.normal({rng.choice([-2, 0, 3])}, 8, {n}).round(1)      # real - forecast, from a backtest\nforecast = {f}"
    return task("k_range", "A range from past errors", f"Set `low` and `high` to the {p}% forecast interval: the forecast plus the {a:g} and {1 - a:g} quantiles of `errors` (use `np.quantile`). Round both to 1.", setup, "low = \nhigh = ",
                [["[float(low), float(high)]", ev(setup, f"[float(round(forecast + np.quantile(errors, q), 1)) for q in ({a:g}, {1 - a:g})]"), "low or high is wrong."]], f"np.quantile(errors, [{a:g}, {1 - a:g}])", f"q = np.quantile(errors, [{a:g}, {1 - a:g}])\nlow, high = round(forecast + q[0], 1), round(forecast + q[1], 1)")
@code_t("intervals")
def k_cover(rng):
    n = rng.randint(10, 16); lo = [rng.randint(80, 110) for _ in range(n)]; hi = [v + rng.randint(15, 25) for v in lo]; r = [rng.choice([rng.randint(a, b), rng.randint(a, b), a, b, a - rng.randint(1, 9), b + rng.randint(1, 9)]) for a, b in zip(lo, hi)]; setup = PD + f"df = pd.DataFrame({{'real': {r}, 'low': {lo}, 'high': {hi}}})"
    return task("k_cover", "Do the intervals keep their promise?", "Set `coverage` to the share of days whose real value lies between `low` and `high` (both included), in percent, rounded to 1. Set `above` to the number of days on which the real value was higher than `high`.", setup, "coverage = \nabove = ",
                [["float(coverage)", ev(setup, "float(round(df.real.between(df.low, df.high).mean() * 100, 1))"), "coverage is wrong."], ["int(above)", ev(setup, "int((df.real > df.high).sum())"), "above is wrong."]], "df['real'].between(df['low'], df['high'])", "coverage = round(df['real'].between(df['low'], df['high']).mean() * 100, 1)\nabove = (df['real'] > df['high']).sum()")
@code_t("intervals")
def k_change(rng):
    n = rng.randint(9, 13); k = rng.randint(3, n - 3); a = rng.randint(20, 60); j = rng.choice([-12, 12, 15]); y = [a + rng.randint(-2, 2) + (j if i >= k else 0) for i in range(n)]; setup = PD + f"y = np.array({y})"
    e = f"min(range(1, {n}), key=lambda k: ((y[:k] - y[:k].mean()) ** 2).sum() + ((y[k:] - y[k:].mean()) ** 2).sum())"
    return task("k_change", "Find the change point", "Try each k from 1 to len(y) − 1: split into `y[:k]` and `y[k:]` and add up the squared distances of each part from its own mean. Set `k_best` to the k with the smallest total, and `new_level` to the mean of the part after it, rounded to 1.", setup, "k_best = \nnew_level = ",
                [["int(k_best)", ev(setup, e), "k_best is wrong."], ["float(new_level)", ev(setup, f"float(round(y[{e}:].mean(), 1))"), "new_level is wrong."]], "min(range(1, len(y)), key=total)", "def total(k):\n    a, b = y[:k], y[k:]\n    return ((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()\nk_best = min(range(1, len(y)), key=total)\nnew_level = round(y[k_best:].mean(), 1)")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
