# Machine Learning lesson 21 (forecasting): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass
import math as _m

NP = "import numpy as np\n"
PD = "import numpy as np\nimport pandas as pd\n"
def ev(setup, expr): return eval(run(setup, expr))
def after(setup, sol, expr): return ev(setup + "\n" + sol, expr)
def near(rng, right, wrong, fmt="{:g}"):
    """three wrong numbers, some below and some above the right one, so that its rank changes."""
    r = fmt.format(right); w = [x for x in dict.fromkeys(fmt.format(v) for v in wrong) if x != r]; num = lambda s: float(s.strip("%").replace(",", ""))
    lo, hi = [x for x in w if num(x) < num(r)], [x for x in w if num(x) > num(r)]; rng.shuffle(lo); rng.shuffle(hi); k = rng.randint(max(0, 3 - len(hi)), min(3, len(lo)))
    return r, lo[:k] + hi[:3 - k]
THINGS = [("a bakery", "loaves sold"), ("a clinic", "visits"), ("a bus line", "passengers"), ("a power company", "kWh used"), ("a warehouse", "parcels"), ("a blood bank", "units needed"), ("a dairy farm", "litres of milk"), ("a cinema", "tickets"), ("a hotel", "booked rooms"), ("a call centre", "calls")]
def names(rng, n): return rng.sample(["north", "south", "east", "west", "harbour", "station", "market", "park", "hill", "mill"], n)

# ---------------- multiple choice ----------------
@mcq_t("lags")
def m_value(rng):
    n, k = rng.randint(7, 9), rng.choice([1, 2, 3, 4]); y = rng.sample(range(20, 90), n); d = rng.randint(k + 2, n); r = y[d - k - 1]; w = [y[i] for i in {d - k - 2, d - k, d - 1, k - 1, d - k + 1 if d - k + 1 < n else 0} if 0 <= i < n and y[i] != r]
    r, w = near(rng, r, w + [r + 5, r - 4, r + 9])
    return finish(rng, "m_value", f"Sales of day 1 to day {n}: {', '.join(map(str, y))}. What is the value of lag {k} in the row for day {d}?", "", r, w, f"Lag {k} of day {d} is the value of day {d - k}.")
@mcq_t("lags")
def m_rows(rng):
    n = rng.choice([60, 90, 120, 200, 365, 400]); L = sorted(rng.sample([1, 2, 3, 7, 14, 21, 28], 3)); r, w = near(rng, n - L[-1], [n - sum(L), n, n - L[0], n - 3, n - L[-1] - 1, n - L[-1] - 7, n - L[1]], "{:.0f}")
    return finish(rng, "m_rows", f"A series has {n} days without gaps. Your table has the lags {L[0]}, {L[1]} and {L[2]}. How many rows have no missing value?", "", r, w, f"Only the longest lag counts: {n} − {L[-1]} = {n - L[-1]}.")
@mcq_t("lags")
def m_allowed(rng):
    h = rng.choice([2, 3, 5, 7, 10, 14]); wh, wt = rng.choice(THINGS); w_ = rng.choice([3, 7, 14]); ok = [f"`y.shift({h})`", f"`y.shift({h + rng.choice([1, 4, 7])})`", f"`y.shift({h}).rolling({w_}).mean()`", "The weekday of the target day"]; bad = [f"`y.shift({h - 1})`", f"`y.rolling({w_}).mean()`", f"`y.shift(1).rolling({w_}).mean()`" if h > 1 else "", f"`y.rolling({h}).mean()`", f"`y.shift(-{h})`"]
    r = rng.choice(ok); return finish(rng, "m_allowed", f"For {wh} you forecast the {wt} exactly {h} days ahead. y is the daily series. Which column may you use?", "", r, rng.sample(list(dict.fromkeys(bad)), 3), f"A column may only contain what was known {h} days before the target, or calendar facts. So shift by at least {h} before you roll.")
@mcq_t("lags")
def m_bug(rng):
    k, w = rng.choice([1, 7]), rng.choice([7, 14, 28]); wh, wt = rng.choice(THINGS)
    F_ = ["The rolling mean contains the target of its own row", "Lags are made on rows, although some days are missing", "The weekday is an evenly rising number for a linear model", "The rows are shuffled, so the test days lie between training days"]
    a = rng.randrange(4)
    c = [f"# all days are present; forecast {k} day(s) ahead\nd['lag'] = d.y.shift({k})\nd['mean'] = d.y.rolling({w}).mean()\nmodel = HistGradientBoostingRegressor().fit(d[['lag', 'mean']][:-60], d.y[:-60])",
         f"d = d[d.y > 0]                    # remove closed days\nd['lag 7'] = d.y.shift(7)\nd['mean'] = d.y.shift(7).rolling({w}).mean()\nmodel = LinearRegression().fit(d[['lag 7', 'mean']][{w + 7}:-60], d.y[{w + 7}:-60])",
         f"# all days are present\nd['weekday'] = d.index.dayofweek   # 0 to 6\nd['lag {w}'] = d.y.shift({w})\nmodel = LinearRegression().fit(d[['weekday', 'lag {w}']][{w}:-60], d.y[{w}:-60])",
         f"# all days are present; forecast {k} day(s) ahead\nd['lag'] = d.y.shift({k})\nd['mean'] = d.y.shift({k}).rolling({w}).mean()\nd = d.dropna()\nA, B, a, b = train_test_split(d[['lag', 'mean']], d.y, random_state=0)"][a]
    return finish(rng, "m_bug", f"The table d holds the daily {wt} of {wh}. What is the main problem in this program?", c, F_[a], [f for i, f in enumerate(F_) if i != a], ["Shift first, then roll.", "shift counts rows. Give every day a row with asfreq before you make lags.", "One slope forces an even rise from Monday to Sunday. Use one column for each weekday.", "Test on days that come after all training days."][a])
@mcq_t("lags")
def m_known(rng):
    wh, wt = rng.choice(THINGS); h = rng.choice([3, 7, 14]); good = ["whether the target day is a public holiday", "the month of the target day", "the weekday of the target day", "the school holidays from the published calendar", "a price offer that is already fixed for the target day"]; bad = ["the real temperature on the target day", f"the {wt} on the day before the target day", "the number of ill staff on the target day", f"the mean {wt} of the week around the target day", "the complaints received on the target day", "the real rainfall on the target day"]
    if rng.random() < .5: q, r, w, z = "**may** be used as it is", rng.choice(good), rng.sample(bad, 3), "It is fixed before the origin. The other values are measured only later."
    else: q, r, w, z = f"is a **leak**", rng.choice(bad), rng.sample(good, 3), "It is measured after the origin. The other columns are fixed in advance."
    return finish(rng, "m_known", f"For {wh} you forecast the {wt} {h} days ahead. Which column {q}?", "", r, w, z)
@mcq_t("lags")
def m_gaps(rng):
    miss = rng.randint(1, 3); k = rng.choice([7, 14]); o = f"{k + miss} days before the target"; w = [f"{k} days before the target", f"{k - miss} days before the target", f"{k + 2 * miss} days before the target", f"{miss} days before the target"]
    wh, wt = rng.choice(THINGS)
    return finish(rng, "m_gaps", f"A table of the daily {wt} of {wh} has no rows for {miss} of the last {k} days. All days before are complete. Which day does `shift({k})` give for the newest row?", "", o, rng.sample(w, 3), f"shift moves {k} rows. With {miss} missing days between, that is {k} + {miss} days. Give every day a row first.")

@mcq_t("models")
def m_ceiling(rng):
    lo, hi = rng.randint(50, 150), rng.randint(200, 400); g = rng.randint(30, 120); M = rng.choice(["a random forest", "a single regression tree", "a k-nearest-neighbours model"]); wh, wt = rng.choice(THINGS)
    o = [f"{hi}"] + rng.sample([f"{hi + g}", f"{hi + 2 * g}", f"{(lo + hi) // 2}", f"{hi - lo}", f"{hi + g // 2}"], 3)
    return finish(rng, "m_ceiling", f"You train {M} on the {wt} of {wh}. The training values lie between {lo} and {hi}. New values reach {hi + g}. What is the highest forecast that you can get?", "", o[0], o[1:], "The model averages training values. No average lies above the highest one.")
@mcq_t("models")
def m_addback(rng):
    b = rng.randint(100, 400); d = rng.choice([-1, 1]) * rng.randint(5, 60); r, w = near(rng, b + d, [b, d, b - d, abs(d), b + 2 * d, b - 2 * d, 2 * b + d]); wh, wt = rng.choice(THINGS)
    return finish(rng, "m_addback", f"For {wh}, a boosting model was trained on **target − base**, where the base is the mean of the last four weeks. Now the base is {b} and the model predicts {d}. What is the forecast of the {wt}?", "", r, w, f"Add the base back: {b} + ({d}) = {b + d}.")
@mcq_t("models")
def m_ratio(rng):
    b = rng.choice([80, 120, 150, 200, 250, 400, 500]); q = rng.choice([.7, .8, .9, 1.1, 1.2, 1.3, 1.4]); r, w = near(rng, b * q, [b + q, b / q, b, b * (2 - q), b * q * q, b * (1 + q), b * q / 2], "{:.0f}"); wh, wt = rng.choice(THINGS)
    return finish(rng, "m_ratio", f"The {wt} of {wh} grow by a percentage each year, so a model learned **target ÷ base**. Now the base is {b} and the model predicts {q}. What is the forecast?", "", r, w, f"Multiply by the base: {b} × {q} = {b * q:.0f}.")
@mcq_t("models")
def m_choose(rng):
    b = round(rng.uniform(15, 40), 1); s = rng.choice([0, 1, 2]); l = round(b * rng.uniform(.8, .86), 1); L, B, W = [(l, round(l * rng.uniform(.99, 1.0), 1), b), (l, round(l * rng.uniform(.7, .78), 1), b), (round(b * rng.uniform(1.03, 1.1), 1), round(b * rng.uniform(1.04, 1.15), 1), b)][s]
    o = ["Use the line: it is as good as boosting and simpler", "Use boosting: its gain over the line is clear", "Keep last week's value: no model beats it", "Average all three, because an average can never be worse"]
    return finish(rng, "m_choose", f"A backtest over {rng.choice([12, 16, 20, 26])} weeks gives these mean misses. What do you recommend?", f"last week's value   {W}\nline on lags        {L}\nboosting            {B}", o[s], [x for i, x in enumerate(o) if i != s], ["The difference between line and boosting is about 1%, so the simpler model wins.", "Boosting is more than 20% better than the line, which is itself better than the simple rule.", "Both models are worse than the simple rule."][s])
@mcq_t("models")
def m_when(rng):
    good = ["offers raise sales only at weekends", "rain lowers sales only at outdoor stands", "heat raises power use only in offices with cooling", "a holiday empties the city shops but fills the beach shops", "demand stays flat up to 25 degrees and then rises fast", "fog delays only the early buses"]; bad = ["each extra school day adds the same number of passengers", "sales next week are an average of the last four weeks plus growth", "every offer adds 40 sales on any day", "each degree less adds the same amount of heating", "demand rises by the same amount every month", "each Saturday brings 50 visitors more than the base"]
    a = rng.random() < .5; r, w = (rng.choice(good), rng.sample(bad, 3)) if a else (rng.choice(bad), rng.sample(good, 3)); r, w = [x[0].upper() + x[1:] for x in [r]][0], [x[0].upper() + x[1:] for x in w]
    n = rng.choice([2, 3, 4, 5]); return finish(rng, "m_when", f"You have {n} years of daily data. In which case can boosting " + ("clearly beat" if a else "**not** be expected to beat") + " a plain line that gets the same columns?", "", r, w, "Boosting wins when an effect depends on another column or bends. A line describes even effects just as well.")
@mcq_t("models")
def m_base(rng):
    wh, wt = rng.choice(THINGS); h = rng.choice([7, 14]); k = rng.choice([2, 3]); o = f"`y.shift({h}).rolling(28).mean()`"; w = [f"`y.shift({h})`, a single day", "`y.rolling(28).mean()`, up to the target day itself", "`y.mean()`, the mean of the whole series"]
    c = f"forecast {h} days ahead for {wh}\ngrowth: slow and steady | noise: {k} times as large as the growth of a month"
    return finish(rng, "m_base", f"You train boosting on differences to a base, for the {wt}. Which base is the best choice?", c, o, w, "It follows the level, averages the noise away and uses only values known at the origin.")

@mcq_t("many")
def m_scaled(rng):
    a, b = rng.choice([10, 20, 40, 50]), rng.choice([200, 400, 800, 1000]); q = rng.choice([.6, .7, .8, .9, 1.1, 1.2, 1.3, 1.5, 1.6]); r, w = near(rng, b * q, [a * q, b, b / q, b * q / 2, (a + b) / 2 * q, a + b * q, b + a * q, b * (q + .2)], "{:.0f}")
    return finish(rng, "m_scaled", f"A global model works on sales ÷ level. Shop A has level {a} and shop B has level {b}. For Friday the model says {q} for both. What is the forecast for shop B?", "", r, w, f"Multiply by the level of this shop: {q} × {b} = {b * q:.0f}.")
@mcq_t("many")
def m_newlevel(rng):
    while True:
        g, w_, n = rng.choice([100, 150, 200, 300]), rng.choice([1, 2, 3, 4]), rng.choice([1, 2, 3]); d = [rng.randrange(g // 2, g * 2, 10) for _ in range(n)]; L = (w_ * g + sum(d)) / (w_ + n)
        if L == int(L) and abs(L - g) > 5: break
    r, w = near(rng, L, [sum(d) / n, g, (g + sum(d) / n) / 2, (g + sum(d)) / (1 + n), L * 1.1, L * .9, sum(d) / (w_ + n)], "{:.0f}")
    return finish(rng, "m_newlevel", f"A new shop has a level guess of {g} that is worth {w_} day(s). Its first {n} day(s), already divided by the weekday profile, give {', '.join(map(str, d))}. What is the corrected level?", "", r, w, f"({w_} × {g} + {' + '.join(map(str, d))}) ÷ ({w_} + {n}) = {L:.0f}.")
@mcq_t("many")
def m_localglobal(rng):
    S = rng.choice([40, 80, 200, 500]); wh, wt = rng.choice([("bakeries", "bread"), ("electric meters", "power"), ("bus stops", "passengers"), ("pharmacies", "medicine"), ("cash machines", "cash")]); a = rng.random() < .55; s = f"{S} {wh} with {rng.choice([5, 6, 8, 10])} weeks of data each" if a else f"{rng.choice([2, 3])} {wh} with {rng.choice([6, 8, 10])} years of data each and very different habits"
    o = ["One global model on scaled values", "One local model for each series"]; w = ["No model, because series cannot share anything", "One global model on raw values, without the levels"]
    return finish(rng, "m_localglobal", f"You forecast {wt} for {s}. Which model is the most sensible first candidate beside last week's value?", "", o[0 if a else 1], [o[1 if a else 0]] + w, "Short histories need the rows of all series together." if a else "Each series has enough rows of its own, and there are too few series to learn a shared rule.")
@mcq_t("many")
def m_manybug(rng):
    a = rng.randrange(4); k = rng.choice([7, 14, 28]); s = rng.choice(["shop", "meter", "stop", "store", "ward"]); F_ = ["The lag of one series comes from another series", "The level uses days from after the origin", "Large series decide the fit, because nothing is scaled", "The forecast is not multiplied by the level again"]
    G = f"d = d.sort_values(['{s}', 'date'])\n"
    c = [G + f"d['lag'] = d['y'].shift({k})\nd['level'] = d.groupby('{s}')['y'].transform(lambda v: v.shift({k}).rolling(28).mean())",
         G + f"d['lag'] = d.groupby('{s}')['y'].shift({k})\nd['level'] = d.groupby('{s}')['y'].transform('mean')\nd['target'] = d['y'] / d['level']",
         G + f"d['lag'] = d.groupby('{s}')['y'].shift({k})\nX = d[['lag', 'monday', 'saturday']]      # levels from 5 to 50,000\nmodel = LinearRegression().fit(X[train], d['y'][train])\nforecast = model.predict(X[test])",
         G + f"d['level'] = d.groupby('{s}')['y'].transform(lambda v: v.shift({k}).rolling(28).mean())\nmodel.fit(X[train], (d['y'] / d['level'])[train])\nforecast = model.predict(X[test])\nmiss = abs(d['y'][test] - forecast).mean()"][a]
    return finish(rng, "m_manybug", f"The table d has one row for each {s} and day. What is the main problem?", c, F_[a], [f for i, f in enumerate(F_) if i != a], [f"The first {k} rows of each {s} get values of the one before it. Use groupby before shift.", "transform('mean') takes the whole history, also the future. Use only past days.", "Squared errors of the largest series are far larger. Divide by a past level.", "The model speaks in shares of the level, the real values are in units."][a])
@mcq_t("many")
def m_seriescol(rng):
    s = rng.choice(["shop", "clinic", "meter", "restaurant", "bus stop"]); good = [f"the kind of {s} (centre or village)", f"the share of weekend demand in the {s}'s first year", f"the size of the {s} in square metres" if s not in ("meter", "bus stop") else f"the size of the town around the {s}"]; bad = ["the weekday of the target day", "the value of the same day last week", "the public holiday on the target day, from the calendar", "the mean of the last 7 days before the origin", "the planned offer on the target day", "the month of the target day"]
    a = rng.random() < .6; r, w = (rng.choice(good), rng.sample(bad, 3)) if a else (rng.choice(bad), good[:3])
    return finish(rng, "m_seriescol", f"A global model forecasts many {s}s. Which column " + (f"is a feature **of the series**, the same on all days of one {s}?" if a else f"is **not** a feature of the series, because it changes from day to day?"), "", r, w, "A feature of the series describes who it is. The other columns describe the day or the recent past.")
@mcq_t("many")
def m_cold(rng):
    s = rng.choice(["shop", "clinic", "café", "parcel station", "bakery", "pharmacy"]); n = rng.choice([0, 1, 2, 3]); o = ["The weekday profile of similar ones, times a guessed level" if n == 0 else f"The weekday profile of similar ones, with a level corrected by the {n} known day(s)", rng.choice(["A local model for this place alone, trained now", "A local model for this place alone, trained now and again every evening with the new sales of the day"]), "The mean raw sales of the largest places in the chain", "Zero, until there are four weeks of data"]
    return finish(rng, "m_cold", f"A new {s} opened {f'{n} day(s) ago' if n else 'today'}. The chain has {rng.choice([20, 35, 50, 90])} older ones. What is the best basis for its first forecasts?", "", o[0], o[1:], "Similar places give the shape of the week. The level starts as a guess, and each real day corrects it.")

@mcq_t("steps")
def m_recur(rng):
    while True:
        a, b, y = rng.choice([10, 20, 30, 40, 50]), rng.choice([.4, .5, .6, .7, .8]), rng.choice([40, 60, 80, 100, 120, 150]); h = rng.choice([2, 2, 3]); v = [y]
        for _ in range(4): v.append(a + b * v[-1])
        if abs(v[h] - v[h - 1]) > 1: break
    r, w = near(rng, v[h], [v[h - 1], v[h + 1], y, a + h * b * y, v[h] + a, 2 * v[1] - y, a / (1 - b), v[h] * .8, v[h] * 1.2], "{:.1f}")
    return finish(rng, "m_recur", f"A one-step model says: next = {a} + {b} × last. The last known value is {y}. What is the **recursive** forecast for {h} days ahead?", "", r, w, "Use each forecast as the next input: " + " → ".join(f"{x:.1f}" for x in v[:h + 1]) + ".")
@mcq_t("steps")
def m_carry(rng):
    while True:
        b, e, h = rng.choice([.5, .6, .8, .9]), rng.choice([10, 20, 30, 50]), rng.choice([2, 3])
        v = e * b ** (h - 1)
        if abs(v - e * b ** h) > .5: break
    r, w = near(rng, v, [e, e * b ** h, e * h, e * b * h if abs(e * b * h - v) > .1 else e * 1.5, e / 2 + 1.1, e * (1 - b), 0], "{:.1f}")
    return finish(rng, "m_carry", f"A model for one step says: next = a + {b} × last. Its forecast for day 1 is {e} too low. How much too low is the recursive forecast for day {h} because of this one mistake?", "", r, w, f"Each step multiplies the old error by {b}: {e} × {b}^{h - 1} = {v:.1f}. New surprises come on top.")
@mcq_t("steps")
def m_dirrec(rng):
    H_ = rng.choice([7, 14, 24, 28, 48]); u = "hours" if H_ in (24, 48) else "days"; k = rng.randint(3, H_ - 2)
    S_ = [("the recursive way", f"One model; for step {k} it uses its own earlier forecasts"), ("the direct way", f"{H_} models; the one for step {k} uses only values known at the origin")]; a = rng.randrange(2)
    w = [S_[1 - a][1], f"One model; for step {k} it uses the real values of the steps before", f"{H_} models; each uses the forecast of the model before it"]
    return finish(rng, "m_dirrec", f"You need forecasts for 1 to {H_} {u} ahead, one for each step. Which sentence describes **{S_[a][0]}**?", "", S_[a][1], w, "Recursive: one one-step model fed with its own forecasts. Direct: a separate model for each horizon, fed only with known values.")
@mcq_t("steps")
def m_group(rng):
    wh, wt = rng.choice(THINGS); h = rng.choice([3, 5, 7, 10]); G = [("the weekday and the planned opening hours", 0), ("the price offers fixed for next month", 0), ("the public holidays", 0), ("the temperature on the target day", 1), ("the rainfall on the target day", 1), ("the wind on the target day", 1), (f"the {wt} of the last days", 2), ("the number of customer complaints", 2), ("the staff who called in sick", 2)]; x, a = rng.choice(G); o = ["As it is, for the target day itself", "As the forecast that existed at the origin", f"Only with a lag of {h} days or more", "Not at all, because it can never help a model"]
    return finish(rng, "m_group", f"For {wh} you forecast {h} days ahead. How may you use this information: **{x}**?", "", o[a], [v for i, v in enumerate(o) if i != a], ["It is fixed in advance.", "The real value is unknown at the origin, but a weather forecast exists. Store it.", "It is measured only afterwards, so only values up to the origin are known."][a])
@mcq_t("steps")
def m_weather(rng):
    a = round(rng.uniform(4, 9), 1); b = round(a * rng.uniform(1.8, 2.6), 1); c = round(b * rng.uniform(1.4, 1.9), 1); wh = rng.choice(["heating demand", "ice cream sales", "solar power", "visitors to a pool", "beer garden sales", "bicycle rentals"]); r, w = near(rng, b, [a, round((a + b) / 2, 1), round(a * .8, 1), c, round((b + c) / 2, 1), round(c * 1.2, 1)])
    return finish(rng, "m_weather", f"You forecast {wh} two days ahead. Which miss should you promise for daily use?", f"tested with                       misses by\nthe real weather of the day       {a}\nthe stored weather forecast       {b}\nno weather at all                 {c}", r, w, "On the day of the forecast you have only a weather forecast. The first line needs knowledge from the future.")
@mcq_t("steps")
def m_multibug(rng):
    a = rng.randrange(4); H_ = rng.choice([5, 7, 10, 14]); F_ = ["Later steps use real values that are not known at the origin", "Step 2 should use the forecast of step 1, but it gets an older value", "The model for every step is trained with a horizon of 1", "Nothing is wrong with this program"]
    c = [f"for h in range(1, {H_ + 1}):                    # recursive, start = first unknown day\n    f.append(model.predict([[y[start + h - 2]]])[0])",
         f"last = y[start - 1]                        # recursive, start = first unknown day\nfor h in range(1, {H_ + 1}):\n    f.append(model.predict([[last]])[0])",
         f"for h in range(1, {H_ + 1}):                    # direct, start = first unknown day\n    m = LinearRegression().fit(y[:start - 1].reshape(-1, 1), y[1:start])\n    f.append(m.predict([[y[start - 1]]])[0])",
         f"last = y[start - 1]                        # recursive, start = first unknown day\nfor h in range(1, {H_ + 1}):\n    last = model.predict([[last]])[0]\n    f.append(last)"][a]
    return finish(rng, "m_multibug", f"The model has one input, lag 1. The program should forecast {H_} days. What is the best comment?", c, F_[a], [f for i, f in enumerate(F_) if i != a], ["For h = 2 it reads y[start], the first unknown day.", "last never changes, so every step gets the same forecast. Put each forecast back into last.", "For horizon h, pair each value with the value h steps later: y[:start - h] and y[h:start].", "Each forecast becomes the input of the next step."][a])

@mcq_t("trust")
def m_mase(rng):
    while True:
        m = rng.choice([2, 3]); a = [rng.randrange(10, 50) for _ in range(m)]; b = [max(v + rng.choice([-6, -4, -3, 2, 4, 5, 7]), 1) for v in a]; s = sum(abs(p - q) for p, q in zip(a, b)) / m; r_ = [v + rng.randint(-3, 3) for v in b]; f = [v + rng.choice([-3, -2, -1, 1, 2, 4]) for v in r_]; e = sum(abs(p - q) for p, q in zip(r_, f)) / m; n = sum(abs(p - q) for p, q in zip(r_, b)) / m
        if abs(e / s - 1) > .05 and n and abs(e / n - e / s) > .03: break
    r, w = near(rng, e / s, [e, s / e, e / n, n / s, e / s * 1.3, e / s * .7, e / s * m, e / s / m], "{:.2f}")
    return finish(rng, "m_mase", f"The season has {m} days. What is the MASE of this forecast?", f"training   {a + b}\nreal       {r_}\nforecast   {f}", r, w, f"The scale is the mean seasonal change in training, {s:.2f}. The MAE is {e:.2f}. {e:.2f} ÷ {s:.2f} = {e / s:.2f}.")
@mcq_t("trust")
def m_masesay(rng):
    k = rng.randrange(3); q = round(rng.uniform(.72, .92), 2); x = round([q * rng.uniform(1.06, 1.08), q * rng.uniform(.75, .85), rng.uniform(1.1, 1.3)][k], 2); q = q if k < 2 else round(rng.uniform(1.4, 1.6), 2)
    o = ["The simple rule is better on these weeks, although the model is below 1", "The model is better than the simple rule, and both are below 1", "The model is better than the simple rule, although it is above 1", "Nothing can be said, because the two values have different scales"]
    return finish(rng, "m_masesay", f"On the same {rng.choice([8, 12, 16, 20])} test weeks a model has a MASE of {x:.2f}, and last week's value has {q:.2f}. Which statement is right?", "", o[k], [v for i, v in enumerate(o) if i != k], "Both have the same scale and the same days, so compare them with each other. The number 1 comes from the training days.")
@mcq_t("trust")
def m_margin(rng):
    n, p = rng.choice([(9, .8), (9, .7), (9, .9), (4, .8), (9, .6), (7, .75), (4, .6)]); v = sorted(rng.sample(range(1, 40), n)); k = _m.ceil(round((n + 1) * p, 9)); s = v[:]; rng.shuffle(s); r, w = near(rng, v[k - 1], v[max(0, k - 4):k - 1] + v[k:k + 2] + [sum(v) / n, v[-1] + 3, v[k - 1] * p])
    return finish(rng, "m_margin", f"These are the absolute misses of {n} forecasts at the same horizon: {', '.join(map(str, s))}. Which margin gives a conformal range of {p:.0%}?", "", r, w, f"Position ({n} + 1) × {p:g}, rounded up, is {k}. The {k}th smallest miss is {v[k - 1]}.")
@mcq_t("trust")
def m_adapt(rng):
    a, g, hit = rng.choice([.1, .15, .2, .25]), rng.choice([.02, .05, .1]), rng.random() < .5; t = rng.choice([.1, .2]); new = a + g * (t - (0 if hit else 1)); r, w = near(rng, new, [a, a + g * (t - (1 if hit else 0)), a - g * t if hit else a + g, a + g if hit else a - g, a + 2 * g * t, t + g, a * (1 - g) - .013], "{:.3f}")
    return finish(rng, "m_adapt", f"An adaptive range uses: asked = asked + g × (target − miss). The target miss rate is {t}, g is {g}, and asked is {a}. Today's value lies **{'inside' if hit else 'outside'}** its range. What is the new value of asked?", "", r, w, f"miss is {0 if hit else 1}: {a} + {g} × ({t} − {0 if hit else 1}) = {new:.3f}. So the next range is {'a little narrower' if hit else 'wider'}.")
@mcq_t("trust")
def m_signal(rng):
    n = rng.choice([10, 14, 20]); k = rng.randrange(3); wh, wt = rng.choice(THINGS)
    T = [f"In the last {n} days, {n - 1} forecasts of the {wt} were too low.", f"The model lost to last week's value in each of the last {rng.choice([4, 5, 6])} weeks. The misses have mixed signs.", f"The 80% range contained the real value on {round(n * .5)} of the last {n} days. The misses are as often too high as too low, and the model still beats the simple rule."][k]
    o = ["The level has moved: look for the reason, then train again on recent data", "The rule has changed: go back to the simple rule and search for the reason", "The noise has grown: widen the range", "This is normal: wait for the next monthly training"]
    return finish(rng, "m_signal", f"A model for {wh} is in daily use. {T} What is the best reading and reaction?", "", o[k], [v for i, v in enumerate(o) if i != k], ["Noise makes misses in both directions. One sign means a moved level.", "A model that loses to the simple rule has no value at the moment.", "The centre of the forecast is fine, but the promise is broken. The margin is too small."][k])
@mcq_t("trust")
def m_split(rng):
    S = rng.choice([20, 50, 80, 200]); s = rng.choice(["shops", "meters", "clinics", "bus stops"]); w_ = rng.choice([8, 10, 12, 16]); h = rng.choice([7, 14]); o = f"For each of the last {w_} weeks: train on all {s} with targets before it"; b = [f"Train on {S * 4 // 5} {s} and test on the others, for all dates" + rng.choice(["", ", so that no test row belongs to a known series", ", so that no test row belongs to a known series"]), "Mix all rows and use five random folds", f"Train once on all rows, then calculate the errors of the last {w_} weeks"]
    c = f"rows: {S} {s} x {rng.choice([300, 400, 500, 700])} days | horizon: {h} days"
    return finish(rng, "m_split", f"Which test shows best how a global model will do next month?", c, o, b, "Only a split by date hides the future for all series at once, as in real use.")

# ---------------- coding ----------------
def series(rng, n, lo=20, hi=90): return [rng.randint(lo, hi) for _ in range(n)]
@code_t("lags")
def k_table(rng):
    n = rng.randint(14, 20); h = rng.choice([1, 2, 3]); k = h + rng.randint(1, 4); setup = PD + f"y = pd.Series({series(rng, n)}, name='y')"
    sol = f"table = pd.DataFrame({{'near': y.shift({h}), 'far': y.shift({k}), 'target': y}}).dropna()\nrows = len(table)"
    return task("k_table", "Build a lag table", f"Set `table` to a DataFrame with the columns `near` (lag {h}), `far` (lag {k}) and `target` (y itself), without the rows that have a missing value. Set `rows` to its number of rows.", setup, "table = \nrows = ", [["int(rows)", after(setup, sol, "int(rows)"), "rows is wrong."], ["[[float(v) for v in r] for r in table[['near', 'far', 'target']].values]", after(setup, sol, "[[float(v) for v in r] for r in table.values]"), "The values of table are wrong."]], "pd.DataFrame({...}).dropna()", sol)
@code_t("lags")
def k_roll(rng):
    n = rng.randint(16, 24); h, w = rng.choice([2, 3, 7]), rng.choice([3, 4, 5]); setup = PD + f"y = pd.Series({series(rng, n)})"; f = rng.choice(["mean", "max", "min"])
    sol = f"feature = y.shift({h}).rolling({w}).{f}()\nmissing = int(feature.isna().sum())\nlast = round(float(feature.iloc[-1]), 3)"
    word = {"mean": "mean", "max": "largest value", "min": "smallest value"}[f]
    return task("k_roll", "A rolling feature without a leak", f"You forecast {h} days ahead. Set `feature` to a Series that holds, for each target day, the {word} of the newest {w} days that are known at the origin. Set `missing` to its number of missing values and `last` to its last value, rounded to 3.", setup, "feature = \nmissing = \nlast = ", [["int(missing)", after(setup, sol, "missing"), "missing is wrong: how many days pass before the first full window is known?"], ["float(last)", after(setup, sol, "last"), "last is wrong: the window must end at the origin."]], "First shift by the horizon, then roll.", sol)
@code_t("lags")
def k_fixgap(rng):
    n = rng.randint(20, 26); drop = sorted(rng.sample(range(8, n - 3), 3)); st = rng.choice(["2026-03-02", "2026-05-04", "2026-09-07"]); setup = PD + f"y = pd.Series({series(rng, n)}, index=pd.date_range('{st}', periods={n}), dtype=float)\ny = y.drop(y.index[{drop}])      # days without a row"
    good = "full = y.asfreq('D')\nlag = full.shift(7)\npairs = pd.DataFrame({'lag': lag, 'y': full}).dropna()\nmiss = round(float(abs(pairs['y'] - pairs['lag']).mean()), 3)\ndays = len(pairs)"; bad = "lag = y.shift(7)\npairs = pd.DataFrame({'lag': lag, 'y': y}).dropna()\nmiss = round(float(abs(pairs['y'] - pairs['lag']).mean()), 3)\ndays = len(pairs)"
    return task("k_fixgap", "Repair the weekly comparison", "The program should compare each day with the same weekday one week before and calculate the mean absolute difference `miss`, using only pairs in which both days were recorded. `days` is the number of these pairs. The result is wrong. Look at the data, find out why, and repair the program.", setup, bad, [["int(days)", after(setup, good, "days"), "days is wrong."], ["float(miss)", after(setup, good, "miss"), "miss is wrong: check which dates are compared."]], "Three dates have no row. What does shift count?", good)
@code_t("lags")
def k_calendar(rng):
    n = rng.randint(10, 14); st = rng.choice(["2026-03-02", "2026-04-28", "2026-08-27", "2026-12-20", "2027-01-28"]); setup = PD + f"days = pd.date_range('{st}', periods={n})\nholidays = [str(days[{rng.randint(0, 4)}].date()), str(days[{rng.randint(5, n - 1)}].date())]"
    sol = "table = pd.DataFrame({'weekday': days.dayofweek, 'month': days.month, 'holiday': days.isin(pd.to_datetime(holidays)).astype(int)}, index=days)\ntable['after'] = table['holiday'].shift(1, fill_value=0)"
    return task("k_calendar", "Calendar columns", "Set `table` to a DataFrame with one row for each date in `days` and these whole-number columns: `weekday` (Monday = 0), `month`, `holiday` (1 if the date is in `holidays`, else 0) and `after` (1 if the day before is a holiday in this table, else 0; 0 for the first row).", setup, "table = ", [[f"[int(v) for v in table['{c}']]", after(setup, sol, f"[int(v) for v in table['{c}']]"), f"The column {c} is wrong."] for c in ("weekday", "month", "holiday", "after")], "days.dayofweek, days.month, days.isin(pd.to_datetime(holidays))", sol)

@code_t("models")
def k_baselines(rng):
    w = [rng.randint(-20, 30) for _ in range(7)]; b = rng.randint(80, 150); y = [b + w[i % 7] + rng.randint(-9, 9) for i in range(42)]; setup = NP + f"y = np.array({y})      # 6 full weeks, daily"
    sol = "past, real = y[:-7], y[-7:]\nlast_week = round(float(np.abs(real - past[-7:]).mean()), 3)\nfour_weeks = round(float(np.abs(real - past[-28:].reshape(4, 7).mean(axis=0)).mean()), 3)\nbest = 'last week' if last_week <= four_weeks else 'four weeks'"
    return task("k_baselines", "Two simple rules", "Hide the last 7 days and forecast them from the days before. Set `last_week` to the mean absolute miss of last week's values, `four_weeks` to the one of the mean of the last four same weekdays (both rounded to 3), and `best` to `'last week'` or `'four weeks'`, whichever misses less (`'last week'` if equal).", setup, "last_week = \nfour_weeks = \nbest = ", [["float(last_week)", after(setup, sol, "last_week"), "last_week is wrong."], ["float(four_weeks)", after(setup, sol, "four_weeks"), "four_weeks is wrong: use only the 28 days before the hidden week."], ["best", after(setup, sol, "best"), "best is wrong."]], "past[-28:].reshape(4, 7).mean(axis=0)", sol)
@code_t("models")
def k_fixtrend(rng):
    g = rng.choice([2, 3, 4]); b = rng.randint(50, 100); s = rng.randint(1, 9999); setup = NP + f"from sklearn.tree import DecisionTreeRegressor\nrng = np.random.default_rng({s})\nt = np.arange(120)\ny = {b} + {g} * t + 20 * (t % 7 == 5) + rng.normal(0, 3, 120)      # sales grow\nX = (t % 7).reshape(-1, 1)      # weekday\ntrain, test = t[7:100], t[100:107]\nlast_week = np.r_[np.zeros(7), y[:-7]]      # value of 7 days before"
    good = "model = DecisionTreeRegressor(max_depth=3, random_state=0)\nmodel.fit(X[train], (y - last_week)[train])\nforecast = last_week[test] + model.predict(X[test])\nmiss = round(float(np.abs(y[test] - forecast).mean()), 3)"; bad = "model = DecisionTreeRegressor(max_depth=3, random_state=0)\nmodel.fit(X[train], y[train])\nforecast = model.predict(X[test])\nmiss = round(float(np.abs(y[test] - forecast).mean()), 3)"
    return task("k_fixtrend", "Help the tree to follow the growth", "The sales grow, and the forecasts of this tree are far too low. Keep the tree with its settings and the column X, and repair the program with the array `last_week`, so that the forecasts can go beyond the training values. `miss` is the mean absolute miss on the test days, rounded to 3.", setup, bad, [["float(miss)", after(setup, good, "miss"), "miss is wrong: what should the tree learn, and what must be added at the end?"]], "Train on the change since last week.", good)
@code_t("models")
def k_autoreg(rng):
    n = rng.randint(60, 90); setup = NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\ny = ({rng.randint(100, 200)} + {rng.choice([10, 15, 20])} * np.sin(np.arange({n}) * 2 * np.pi / 7) + rng.normal(0, 5, {n})).round()"; a, b = rng.choice([(7, 14), (7, 8), (14, 21)])
    sol = f"t = np.arange({b}, len(y))\nX = np.column_stack([np.ones(len(t)), y[t - {a}], y[t - {b}]])\nw = np.linalg.lstsq(X, y[t], rcond=None)[0]\nweights = [round(float(v), 3) for v in w]\nnext_value = round(float(w @ [1, y[len(y) - {a}], y[len(y) - {b}]]), 3)"
    return task("k_autoreg", "An autoregression by hand", f"Fit y on an intercept, lag {a} and lag {b} with least squares (`np.linalg.lstsq`), using every row that has both lags. Set `weights` to the list [intercept, weight of lag {a}, weight of lag {b}] and `next_value` to the forecast for the day after the last value of y (use the unrounded weights). Round to 3.", setup, "weights = \nnext_value = ", [["[float(v) for v in weights]", after(setup, sol, "weights"), "weights is wrong."], ["float(next_value)", after(setup, sol, "next_value"), "next_value is wrong: which two values are the lags of the next day?"]], "t = np.arange(longest lag, len(y)); y[t - lag]", sol)
@code_t("models")
def k_ratio(rng):
    b = [rng.randint(80, 400) for _ in range(6)]; y = [round(v * rng.uniform(.8, 1.4)) for v in b]; k = [rng.randint(0, 1) for _ in range(6)]; k[0], k[1] = 0, 1; nb = [rng.randint(500, 800) for _ in range(3)]; nk = [rng.randint(0, 1) for _ in range(3)]; setup = NP + f"base = np.array({b})       # level known at the origin\nsales = np.array({y})\noffer = np.array({k})       # 1: price offer on this day\nnew_base = np.array({nb})\nnew_offer = np.array({nk})"
    sol = "ratio = sales / base\nmeans = [float(ratio[offer == v].mean()) for v in (0, 1)]\nforecast = [round(float(b * means[o]), 2) for b, o in zip(new_base, new_offer)]\neffect = round(means[1] / means[0], 3)"
    return task("k_ratio", "Learn a ratio, not a level", "Growth is in percent, so work with sales ÷ base. A one-question tree on `offer` has two leaves, each with the mean of its ratios. Set `forecast` to the list of forecasts, in units of sales, for the new days (rounded to 2), and `effect` to the mean ratio with an offer divided by the mean ratio without (rounded to 3).", setup, "forecast = \neffect = ", [["[float(v) for v in forecast]", after(setup, sol, "forecast"), "forecast is wrong: return to units of sales at the end."], ["float(effect)", after(setup, sol, "effect"), "effect is wrong."]], "ratio[offer == 1].mean(), then times new_base", sol)

def panel(rng, n=None, T=35):
    N = names(rng, n or rng.randint(3, 4)); L = [rng.choice([8, 20, 60, 150, 500, 900]) for _ in N]; return N, [[max(1, round(l * rng.uniform(.7, 1.3))) for _ in range(T)] for l in L]
@code_t("many")
def k_level(rng):
    N, Y = panel(rng); s = rng.choice([28, 30, 32]); w = rng.choice([7, 14, 28]); setup = NP + f"Y = np.array({Y})      # one row for each shop, one column for each day\nstart = {s}      # the first day to forecast"
    sol = f"level = Y[:, start - {w}:start].mean(axis=1)\nscaled = Y[:, start - 7:start] / level[:, None]\nforecast = [round(float(v), 2) for v in 1.2 * level]"
    return task("k_level", "Scale every shop by its own level", f"The level of a shop is the mean of its {w} days before `start`. Set `scaled` to last week's values (the 7 days before `start`) divided by the level of the shop, as an array (shops, 7). A model says 1.2 for each shop on day `start`: set `forecast` to the list of the forecasts in units of sales, rounded to 2.", setup, "scaled = \nforecast = ", [["np.asarray(scaled).round(6).tolist()", after(setup, sol, "scaled.round(6).tolist()"), "scaled is wrong."], ["[float(v) for v in forecast]", after(setup, sol, "forecast"), "forecast is wrong."]], "Y[:, start - 28:start] and level[:, None]", sol)
@code_t("many")
def k_fixgroup(rng):
    N, Y = panel(rng, 3, 12); rows = [(n, d, Y[i][d]) for i, n in enumerate(N) for d in range(12)]; rng.shuffle(rows); k = rng.choice([1, 2, 3]); w = rng.choice([2, 3]); setup = PD + f"d = pd.DataFrame({rows}, columns=['shop', 'day', 'y'])"
    good = f"d = d.sort_values(['shop', 'day'])\nd['lag'] = d.groupby('shop')['y'].shift({k})\nd['level'] = d.groupby('shop')['y'].transform(lambda v: v.shift({k}).rolling({w}).mean())\nempty = int(d['level'].isna().sum())\ntotal = round(float((d['lag'] / d['level']).sum()), 3)"; bad = f"d = d.sort_values('day')\nd['lag'] = d['y'].shift({k})\nd['level'] = d['y'].rolling({w}).mean()\nempty = int(d['level'].isna().sum())\ntotal = round(float((d['lag'] / d['level']).sum()), 3)"
    return task("k_fixgroup", "Repair a table with many shops", f"The table has one row for each shop and day, in mixed order. The forecast is made {k} day(s) ahead. `lag` should hold the value of the same shop {k} day(s) before, and `level` the mean of the newest {w} days of this shop that are known at the origin. Repair the program. `empty` is the number of missing levels, `total` the sum of lag ÷ level.", setup, bad, [["int(empty)", after(setup, good, "empty"), "empty is wrong."], ["int(d['lag'].isna().sum())", after(setup, good, "int(d['lag'].isna().sum())"), "lag is wrong: the first rows of a shop have no earlier day of the same shop."], ["float(total)", after(setup, good, "total"), "total is wrong: look at a few rows of one shop."]], "Which row stands above the first row of a shop? And does the level contain the target?", good)
@code_t("many")
def k_new(rng):
    p = [rng.choice([.6, .7, .8, .9]) for _ in range(4)] + [rng.choice([1.1, 1.2, 1.3, 1.5]) for _ in range(3)]; rng.shuffle(p); g, w, n = rng.randint(80, 300), rng.choice([1, 2, 3, 5]), rng.randint(1, 5); s = [round(g * rng.uniform(.6, 1.6) * p[i]) for i in range(n)]
    setup = NP + f"profile = np.array({p})      # Monday to Sunday, 1 = usual level\nguess, worth = {g}, {w}      # the guess counts like {w} day(s)\nsales = np.array({s})      # the first {n} day(s), from Monday"
    sol = "days = len(sales)\nraw = (worth * guess + (sales / profile[:days]).sum()) / (worth + days)\nlevel = round(float(raw), 3)\nrest = [round(float(v), 3) for v in raw * profile[days:]]"
    return task("k_new", "The first week of a new shop", "Correct the guessed level with the known days, as in the lesson: the guess counts like `worth` days, and each real day is first freed from its weekday effect. Set `level` to the result (rounded to 3) and `rest` to the list of forecasts for the other days of this week (from the unrounded level, rounded to 3).", setup, "level = \nrest = ", [["float(level)", after(setup, sol, "level"), "level is wrong."], ["[float(v) for v in rest]", after(setup, sol, "rest"), "rest is wrong."]], "Divide sales by the profile, then take a weighted average with the guess.", sol)
@code_t("many")
def k_profile(rng):
    n = rng.randint(4, 5); K = ["station", "village", "station", "village", "station"][:n]; Y = [[max(1, round(rng.choice([40, 120, 600]) * (1 + (.4 if d > 4 else -.1) * (1 if k == "village" else -1)) * rng.uniform(.9, 1.1))) for d in range(7)] for k in K]; Y = [[rng.randint(5, 9) * v for v in r] if i % 2 else r for i, r in enumerate(Y)]
    setup = NP + f"Y = np.array({Y})      # one week, Monday to Sunday, one row for each shop\nkind = np.array({K})"; q = rng.choice(["station", "village"])
    sol = f"share = Y / Y.mean(axis=1, keepdims=True)\nprofile = [round(float(v), 4) for v in share[kind == '{q}'].mean(axis=0)]\nbusiest = int(np.argmax(share[kind == '{q}'].mean(axis=0)))"
    return task("k_profile", "The profile of one kind of shop", f"First divide each shop's week by its own mean, so that large shops do not count more. Set `profile` to the list of the 7 mean shares of the shops of kind `'{q}'`, rounded to 4, and `busiest` to the number of its highest day (Monday = 0).", setup, "profile = \nbusiest = ", [["[float(v) for v in profile]", after(setup, sol, "profile"), "profile is wrong: scale each shop first, then average."], ["int(busiest)", after(setup, sol, "busiest"), "busiest is wrong."]], "Y.mean(axis=1, keepdims=True)", sol)

@code_t("steps")
def k_recursive(rng):
    k = rng.choice([2, 3, 7]); y = series(rng, 10); a, b, c = rng.randint(5, 20), rng.choice([.3, .4, .5]), rng.choice([.2, .3, .4]); h = rng.randint(4, 9); setup = f"y = {y}\ndef model(lag_1, lag_{k}):      # a trained one-step model\n    return {a} + {b} * lag_1 + {c} * lag_{k}"
    sol = f"path = list(y)\nfor _ in range({h}):\n    path.append(model(path[-1], path[-{k}]))\nforecast = [round(float(v), 3) for v in path[len(y):]]"
    return task("k_recursive", "A recursive forecast", f"`model(lag_1, lag_{k})` forecasts one day. Use it to forecast the {h} days after the last value of `y`, in the recursive way. Set `forecast` to the list of the {h} forecasts, rounded to 3 at the end (do not round in between).", setup, "forecast = ", [["[float(v) for v in forecast]", after(setup, sol, "forecast"), "forecast is wrong."], ["len(y)", 10, "Do not change y: work on a copy."]], "Append each forecast to a copy of y and use the copy for the next lags.", sol)
@code_t("steps")
def k_direct(rng):
    h = rng.randint(2, 6); n = rng.randint(50, 80); setup = NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\ny = 100 + rng.normal(0, 5, {n}).cumsum().round(1)\nh = {h}"
    sol = "slope, intercept = np.polyfit(y[:-h], y[h:], 1)\npairs = len(y) - h\nforecast = round(float(intercept + slope * y[-1]), 3)"
    return task("k_direct", "One direct model", f"Build the direct model for `h` = {h}: a line that predicts a value from the value h days before it. Fit it with `np.polyfit(..., 1)` on all pairs in y. Set `pairs` to the number of pairs and `forecast` to the forecast for the day that lies h days after the last value, rounded to 3.", setup, "pairs = \nforecast = ", [["int(pairs)", after(setup, sol, "pairs"), "pairs is wrong."], ["float(forecast)", after(setup, sol, "forecast"), "forecast is wrong: check the order of input and target, and the input for the new day."]], "Which two slices of y have a distance of h?", sol)
@code_t("steps")
def k_fixrec(rng):
    a, b = rng.randint(10, 40), rng.choice([.5, .6, .7, .8]); y = series(rng, 12, 40, 160); s = rng.randint(5, 7); setup = f"y = {y}\nstart = {s}      # days from here on are unknown at the origin\ndef model(last):\n    return {a} + {b} * last"
    good = "forecast = []\nlast = y[start - 1]\nfor h in range(4):\n    last = model(last)\n    forecast.append(last)\nmisses = [round(abs(y[start + h] - forecast[h]), 3) for h in range(4)]"; bad = "forecast = []\nfor h in range(4):\n    last = y[start + h - 1]\n    forecast.append(model(last))\nmisses = [round(abs(y[start + h] - forecast[h]), 3) for h in range(4)]"
    return task("k_fixrec", "An error that looks too good", "This backtest should show how a one-step model does for 4 days ahead, when all forecasts are made at the same origin. A colleague says the misses are too good to be true. Find the reason and repair the program. `misses` is the list of the 4 absolute misses, rounded to 3.", setup, bad, [["[float(v) for v in misses]", after(setup, good, "misses"), "misses is wrong: which values does step 2 see?"]], "At the origin, y[start] is not known yet.", good)
@code_t("steps")
def k_horizon(rng):
    m = 7; n = rng.randint(60, 80); s0 = 28; setup = NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\ny = (200 + np.tile([10, 5, 0, 0, 20, 40, -30], 12)[:{n}] + rng.normal(0, 6, {n}).cumsum()).round()\nH = {rng.choice([10, 12, 14])}      # days ahead"
    sol = f"starts = range({s0}, len(y) - H + 1)\ntable = np.array([[abs(y[s + i] - y[s - 7 + i % 7]) for i in range(H)] for s in starts])\nby_horizon = [round(float(v), 3) for v in table.mean(axis=0)]\nfirst, second = round(float(table[:, :7].mean()), 3), round(float(table[:, 7:].mean()), 3)"
    return task("k_horizon", "The error at each horizon", f"Test the seasonal naive rule (season of 7 days). `start` is the first unknown day; let it run over every day from {s0} to the last one that leaves H real days. For each start, forecast H days with the last known value of the same weekday. Set `by_horizon` to the list of the mean absolute misses for 1, 2, ..., H days ahead. Set `first` to the mean miss over days 1 to 7 and `second` over the later days. Round to 3.", setup, "by_horizon = \nfirst = \nsecond = ", [["[float(v) for v in by_horizon]", after(setup, sol, "by_horizon"), "by_horizon is wrong: day 8 ahead cannot use the value of day 1 ahead."], ["[float(first), float(second)]", after(setup, sol, "[first, second]"), "first or second is wrong."]], "For step i = 0, 1, ...: y[start - 7 + i % 7]", sol)

@code_t("trust")
def k_mase(rng):
    while True:      # until the typical mistake gives another result
        m = rng.choice([4, 5, 7]); n = m * rng.randint(3, 5); setup = NP + f"train = np.array({series(rng, n)})\nreal = np.array({series(rng, m)})\nforecast = np.array({series(rng, m)})\nm = {m}      # length of the season"
        sol = "scale = np.abs(train[m:] - train[:-m]).mean()\nmase = round(float(np.abs(real - forecast).mean() / scale), 4)\nrule = round(float(np.abs(real - train[-m:]).mean() / scale), 4)\nwins = mase < rule"
        if after(setup, sol, "bool(wins != (mase < 1))"): break
    return task("k_mase", "MASE of a model and of the simple rule", "`real` holds the m days right after `train`. Set `mase` to the MASE of `forecast`, and `rule` to the MASE of the seasonal naive forecast on the same days, both rounded to 4. Set `wins` to True if the forecast is strictly better, else False.", setup, "mase = \nrule = \nwins = ", [["float(mase)", after(setup, sol, "mase"), "mase is wrong: the scale comes from the training data."], ["float(rule)", after(setup, sol, "rule"), "rule is wrong: same scale, other forecast."], ["bool(wins)", after(setup, sol, "bool(wins)"), "wins is wrong."]], "The scale compares each training day with the day m steps before.", sol)
@code_t("trust")
def k_adaptive(rng):
    g = rng.choice([.02, .05, .1]); miss = [round(rng.uniform(1, 25), 1) for _ in range(9)]; mar = [round(rng.uniform(8, 18), 1) for _ in range(9)]; setup = f"misses = {miss}      # how far each forecast was off\nmargins = {mar}      # the margin on the same day\nstep = {g}"
    sol = "asked, path, outside = 0.2, [], 0\nfor a, b in zip(misses, margins):\n    out = a > b\n    outside += out\n    asked += step * (0.2 - out)\n    path.append(round(asked, 4))\ncoverage = round(1 - outside / len(misses), 4)"
    return task("k_adaptive", "Follow the asked miss rate", "The ranges promise 80%. A day is outside if its miss is larger than its margin. Start with an asked miss rate of 0.2 and update it after each day with the rule of the lesson and the given `step`. Set `path` to the list of the asked rates after each day (rounded to 4), and `coverage` to the share of days inside, rounded to 4.", setup, "path = \ncoverage = ", [["[float(v) for v in path]", after(setup, sol, "path"), "path is wrong: a day outside must lower the rate."], ["float(coverage)", after(setup, sol, "coverage"), "coverage is wrong."]], "The change is step × (target − 1) after a miss and step × target after a hit.", sol)
@code_t("trust")
def k_fixback(rng):
    n = rng.choice([84, 91, 98]); setup = NP + f"rng = np.random.default_rng({rng.randint(1, 9999)})\ny = (150 + 0.8 * np.arange({n}) + np.tile([-10, -5, 0, 0, 15, 30, -30], 14)[:{n}] + rng.normal(0, 6, {n})).round()\nstarts = range(56, len(y), 7)      # first day of each test week"
    good = "errors = []\nfor start in starts:\n    t = np.arange(7, start)\n    slope, intercept = np.polyfit(y[t - 7], y[t], 1)\n    forecast = intercept + slope * y[start - 7:start]\n    errors.append(np.abs(y[start:start + 7] - forecast).mean())\nresult = round(float(np.mean(errors)), 4)"; bad = "errors = []\nt = np.arange(7, len(y))\nslope, intercept = np.polyfit(y[t - 7], y[t], 1)\nfor start in starts:\n    forecast = intercept + slope * y[start - 7:start]\n    errors.append(np.abs(y[start:start + 7] - forecast).mean())\nresult = round(float(np.mean(errors)), 4)"
    return task("k_fixback", "Repair the backtest", "The program tests a line that predicts each day from the same day one week before. `result` is the mean of the weekly errors, rounded to 4. The test is not honest. Repair it, so that each test week is treated as it would have been in real life, with all data known at that time.", setup, bad, [["float(result)", after(setup, good, "result"), "result is wrong: what did the line know when it forecast the first test week?"]], "Move the fit into the loop and stop its targets before start.", good)
@code_t("trust")
def k_report(rng):
    W = rng.choice([8, 10, 12]); b = [round(rng.uniform(.8, 1.2), 2) for _ in range(W)]; f = [round(v * rng.uniform(.8, 1.05), 2) for v in b]; g = rng.choice([.72, .85, .95, 1.05]); md = [round(v * g * rng.uniform(.9, 1.12), 3) for v in f]; setup = NP + f"last_week = np.array({b})      # MASE for each test week\nfour_weeks = np.array({f})\nmodel = np.array({md})"
    sol = "rules = {'last week': last_week, 'four weeks': four_weeks}\nrule = min(rules, key=lambda k: rules[k].mean())\ngain = round(float(1 - model.mean() / rules[rule].mean()), 4)\nwins = int((model < rules[rule]).sum())\nadvice = 'model' if gain >= 0.05 and wins >= 0.75 * len(model) else 'simple rule'"
    return task("k_report", "The honest comparison", "Set `rule` to `'last week'` or `'four weeks'`: the simple rule with the lower mean error. Set `gain` to the share by which the mean error of the model is lower than the one of this rule (negative if it is higher), rounded to 4. Set `wins` to the number of weeks in which the model is strictly better than this rule, and `advice` to `'model'` if the gain is at least 0.05 and the model wins at least three quarters of the weeks, else `'simple rule'`.", setup, "rule = \ngain = \nwins = \nadvice = ", [["rule", after(setup, sol, "rule"), "rule is wrong."], ["float(gain)", after(setup, sol, "gain"), "gain is wrong: compare with the better rule."], ["int(wins)", after(setup, sol, "wins"), "wins is wrong."], ["advice", after(setup, sol, "advice"), "advice is wrong."]], "gain = 1 - model.mean() / best rule's mean", sol)

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
