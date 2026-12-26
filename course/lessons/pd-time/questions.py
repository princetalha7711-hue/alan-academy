# pandas lesson 7 (time series): question templates. Answers are computed by running Python.
try:
    from qlib import *
except ImportError:
    pass

PD = "import pandas as pd\nimport numpy as np\n"
def series(rng, n, lo=10, hi=40): return [rng.randint(lo, hi) for _ in range(n)]

# ---------------- multiple choice ----------------
@mcq_t("index")
def m_slice(rng):
    a, b = rng.randint(1, 10), rng.randint(11, 25); e = rng.choice([f"len(s.loc['2026-03-{a:02d}':'2026-03-{b:02d}'])", "len(s.loc['2026-02'])", "len(s.loc['2026-03'])"])
    setup = PD + "s = pd.Series(1, index=pd.date_range('2026-01-01', '2026-12-31', freq='D'))"
    return finish(rng, "m_slice", f"`s` has one row per day of 2026, with dates as the index. What is `{e}`?", setup, run(setup, e), [repr(b - a), repr(b - a + 1), "28", "31", "30"], "Partial date strings select whole periods; date slices with loc include both ends.")
@mcq_t("index")
def m_fold(rng):
    q, a = rng.choice([("the average for each hour of the day, across all days", "s.groupby(s.index.hour).mean()"), ("one average per calendar day, in time order", "s.resample('D').mean()"), ("the total for each weekday name, across all weeks", "s.groupby(s.index.day_name()).sum()")])
    return finish(rng, "m_fold", f"`s` holds hourly counts for a month. Which gives {q}?", "", a, [x for x in ["s.groupby(s.index.hour).mean()", "s.resample('D').mean()", "s.groupby(s.index.day_name()).sum()", "s.rolling(24).mean()"] if x != a][:3], "groupby on a date part folds periods together; resample keeps time in order; rolling smooths.")
@mcq_t("index")
def m_part(rng):
    d = rng.choice(["2026-03-01 08:15", "2026-03-07 22:40", "2026-12-25 14:05"]); f = rng.choice(["hour", "month", "dayofweek", "day"]); setup = PD + f"i = pd.DatetimeIndex([{d!r}])"
    return finish(rng, "m_part", f"For the timestamp {d}, what is `index.{f}`?", setup, run(setup, f"int(i.{f}[0])"), ["8", "22", "14", "3", "12", "6", "25", "1", "7", "4"], "A DatetimeIndex gives date parts directly: hour, month, dayofweek (0 = Monday), day.")
@mcq_t("resample")
def m_rows(rng):
    days, rule = rng.choice([(30, "D"), (28, "W"), (90, "MS"), (14, "D")]); setup = PD + f"s = pd.Series(1, index=pd.date_range('2026-03-02', periods={days} * 24, freq='h'))"; e = f"len(s.resample({rule!r}).sum())"
    return finish(rng, "m_rows", f"`s` holds hourly readings for {days} days from Monday 2 March 2026. How many rows does `s.resample({rule!r}).sum()` have?", setup, run(setup, e), [repr(days * 24), repr(days), repr(days // 7), "3", "4", "5"], "resample makes one row per period: days, weeks or months covered by the data.")
@mcq_t("resample")
def m_gap(rng):
    f = rng.choice(["sum", "mean", "count"]); setup = PD + f"s = pd.Series([12, 15, 9], index=pd.to_datetime(['2026-03-01', '2026-03-02', '2026-03-04']))\nr = s.resample('D').{f}()"
    return finish(rng, "m_gap", f"Counts exist for 1, 2 and 4 March. What does `s.resample('D').{f}()` show for 3 March?", setup, run(setup, "float(r.loc['2026-03-03'])"), ["0.0", "nan", "9.0", "15.0"], "Every period appears: an empty day sums and counts to 0, and has a NaN mean.")
@mcq_t("resample")
def m_rule(rng):
    q, a = rng.choice([("monthly totals labelled by the first day of each month", "'MS'"), ("monthly totals labelled by the last day of each month", "'ME'"), ("weekly totals", "'W'"), ("daily totals", "'D'"), ("hourly totals", "'h'")])
    return finish(rng, "m_rule", f"Which rule in `resample(rule).sum()` gives {q}?", "", a, [x for x in ["'MS'", "'ME'", "'W'", "'D'", "'h'"] if x != a][:3], "Rules: h, D, W, ME (month end), MS (month start), QE, YE.")
@mcq_t("rolling")
def m_roll(rng):
    a = series(rng, 5, 1, 9); k = rng.choice([2, 3]); i = rng.randint(k - 1, 4); setup = PD + f"r = pd.Series({a}).rolling({k}).mean()"
    return finish(rng, "m_roll", f"`pd.Series({a}).rolling({k}).mean()`: what is the value at position {i}?", setup, run(setup, f"round(float(r[{i}]), 2)"), [repr(round(sum(a[:i + 1]) / (i + 1), 2)), repr(float(a[i])), "nan", repr(round(sum(a) / 5, 2))], "Each value is the mean of itself and the k − 1 values before it.")
@mcq_t("rolling")
def m_nan(rng):
    k = rng.randint(3, 8); mp = rng.choice([None, 1]); setup = PD + f"r = pd.Series(range(10)).rolling({k}{', min_periods=1' if mp else ''}).mean()"
    return finish(rng, "m_nan", f"How many NaN values does `pd.Series(range(10)).rolling({k}{', min_periods=1' if mp else ''}).mean()` have?", setup, run(setup, "int(r.isna().sum())"), [repr(k), repr(k - 1), "0", "1"], "Without min_periods the first k − 1 windows are not full and give NaN.")
@mcq_t("rolling")
def m_timewin(rng):
    return finish(rng, "m_timewin", "Readings arrive at irregular times. Which averages the readings from the last 24 hours?", "", "hr.rolling('24h').mean()", ["hr.rolling(24).mean()", "hr.resample('24h').mean()", "hr.expanding().mean()"], "A time window uses whatever readings fall in the period; rolling(24) counts 24 rows.")
@mcq_t("shift")
def m_shift(rng):
    a = series(rng, 5, 90, 130); f = rng.choice(["shift(1)", "diff()", "shift(-1)"]); i = rng.randint(1, 3); setup = PD + f"r = pd.Series({a}).{f}"
    return finish(rng, "m_shift", f"`pd.Series({a}).{f}`: what is the value at position {i}?", setup, run(setup, f"float(r[{i}])"), [repr(float(a[i - 1])), repr(float(a[i] - a[i - 1])), repr(float(a[i + 1])), repr(float(a[i]))], "shift(1) gives the previous value, shift(-1) the next, diff the change from the previous.")
@mcq_t("shift")
def m_pct(rng):
    a, b = rng.choice([(100, 110), (200, 150), (80, 100), (50, 75)]); setup = PD + f"r = pd.Series([{a}, {b}]).pct_change()"
    return finish(rng, "m_pct", f"What is `pd.Series([{a}, {b}]).pct_change()[1]`, rounded to 2?", setup, run(setup, "round(float(r[1]), 2)"), [repr(round((b - a) / b, 2)), repr(float(b - a)), repr(round(b / a, 2))], "pct_change is (new − old) / old.")
@mcq_t("shift")
def m_leak(rng):
    return finish(rng, "m_leak", "Which feature for a daily forecast uses only days before the one being predicted?", "", "s.shift(1).rolling(7).mean()", ["s.rolling(7).mean()", "s.shift(-1)", "s.rolling(7, center=True).mean()"], "Shift first so the window ends yesterday; the others include today or the future.")
@mcq_t("shift")
def m_season(rng):
    f, n = rng.choice([("monthly", 12), ("quarterly", 4), ("weekly", 52)])
    return finish(rng, "m_season", f"For {f} data, which shift puts the same period of last year next to each row?", "", f"shift({n})", [f"shift({1})", f"shift({n * 2})", f"shift(-{n})"], "Shift by the number of periods in a year to compare like with like.")

# ---------------- coding tasks ----------------
@code_t("index")
def k_index(rng):
    ts = ["2026-03-%02d %02d:00" % (rng.randint(1, 9), rng.randint(0, 23)) for _ in range(5)]; ts = sorted(set(ts))
    if len(ts) < 3: ts = ["2026-03-02 09:00", "2026-03-01 08:00", "2026-03-03 14:00"]
    vals = series(rng, len(ts), 60, 100); order = sorted(range(len(ts)), key=lambda i: ts[i])
    return task("k_index", "Make a time index", "Set `s` to `hr` with `when` converted to datetimes as the index, sorted by time. Set `first` to the earliest reading's value.",
                PD + f"df = pd.DataFrame({{'when': {ts!r}, 'hr': {vals}}})", "", [["str(type(s.index).__name__)", "DatetimeIndex", "s should have a DatetimeIndex."], ["bool(s.index.is_monotonic_increasing)", True, "s should be sorted by time."], ["int(first)", vals[order[0]], "first is wrong."]],
                "s = df.assign(when=pd.to_datetime(df['when'])).set_index('when')['hr'].sort_index()", "s = df.assign(when=pd.to_datetime(df['when'])).set_index('when')['hr'].sort_index()\nfirst = s.iloc[0]")
@code_t("index")
def k_month(rng):
    seed = rng.randint(0, 99); idx_src = "pd.date_range('2026-01-01', '2026-04-30', freq='D')"; m = rng.choice(["2026-02", "2026-03"])
    import pandas as _pd, numpy as _np
    s = _pd.Series(_np.random.default_rng(seed).poisson(20, 120), index=_pd.date_range("2026-01-01", "2026-04-30", freq="D"))
    return task("k_month", "One month, one week", f"Set `in_month` to the total admissions in {m} and `week` to the admissions from 2026-03-02 to 2026-03-08 (both included) as a list.",
                PD + f"s = pd.Series(np.random.default_rng({seed}).poisson(20, 120), index={idx_src})", "", [["int(in_month)", int(s.loc[m].sum()), "in_month is wrong."], ["week", s.loc["2026-03-02":"2026-03-08"].tolist(), "week is wrong."]],
                f"s.loc['{m}'].sum(); s.loc['2026-03-02':'2026-03-08'].tolist()", f"in_month = s.loc['{m}'].sum()\nweek = s.loc['2026-03-02':'2026-03-08'].tolist()")
@code_t("index")
def k_hour(rng):
    seed = rng.randint(0, 99)
    import pandas as _pd, numpy as _np
    idx = _pd.date_range("2026-03-01", periods=24 * 14, freq="h"); s = _pd.Series(_np.random.default_rng(seed).poisson(2 + 3 * _np.exp(-((idx.hour - 11) ** 2) / 18)), index=idx)
    g = s.groupby(s.index.hour).mean()
    return task("k_hour", "The busiest hour", "Set `by_hour` to the mean count for each hour of the day across all days (group by `s.index.hour`), and `peak` to the busiest hour.",
                PD + f"idx = pd.date_range('2026-03-01', periods=24 * 14, freq='h')\ns = pd.Series(np.random.default_rng({seed}).poisson(2 + 3 * np.exp(-((idx.hour - 11) ** 2) / 18)), index=idx)", "", [["len(by_hour)", 24, "by_hour should have 24 values."], ["int(peak)", int(g.idxmax()), "peak is wrong."]],
                "s.groupby(s.index.hour).mean(); by_hour.idxmax()", "by_hour = s.groupby(s.index.hour).mean()\npeak = by_hour.idxmax()")
@code_t("resample")
def k_daily(rng):
    days = sorted(rng.sample(range(1, 11), 6)); vals = series(rng, 6)
    exp = [vals[days.index(d)] if d in days else 0 for d in range(days[0], days[-1] + 1)]
    return task("k_daily", "Every day, including empty ones", "Set `daily` to `s` resampled to days with `sum`, and `quiet` to the number of days with no admissions.",
                PD + f"s = pd.Series({vals}, index=pd.to_datetime({['2026-03-%02d' % d for d in days]!r}))", "", [["daily.tolist()", exp, "daily is wrong."], ["int(quiet)", exp.count(0), "quiet is wrong."]],
                "s.resample('D').sum(); (daily == 0).sum()", "daily = s.resample('D').sum()\nquiet = (daily == 0).sum()")
@code_t("resample")
def k_monthly(rng):
    seed = rng.randint(0, 99)
    import pandas as _pd, numpy as _np
    s = _pd.Series(_np.random.default_rng(seed).poisson(20, 90), index=_pd.date_range("2026-01-01", periods=90, freq="D"))
    return task("k_monthly", "Monthly totals and peaks", "Set `monthly` to the total per month labelled by the month's start ('MS'), and `peak` to the highest single day in each month, both as lists.",
                PD + f"s = pd.Series(np.random.default_rng({seed}).poisson(20, 90), index=pd.date_range('2026-01-01', periods=90, freq='D'))", "", [["monthly", s.resample("MS").sum().tolist(), "monthly is wrong."], ["peak", s.resample("MS").max().tolist(), "peak is wrong."]],
                "s.resample('MS').sum().tolist(); s.resample('MS').max().tolist()", "monthly = s.resample('MS').sum().tolist()\npeak = s.resample('MS').max().tolist()")
@code_t("resample")
def k_grouper(rng):
    d = {"when": ["2026-01-05", "2026-01-20", "2026-02-03", "2026-02-11", "2026-02-25"], "ward": [rng.choice(["A1", "B2"]) for _ in range(5)], "cost": series(rng, 5, 10, 99)}
    exp = {}
    for w, c, m in zip(d["ward"], d["cost"], ["Jan", "Jan", "Feb", "Feb", "Feb"]): exp[(w, m)] = exp.get((w, m), 0) + c
    tot = sum(v for (w, m), v in exp.items() if m == "Feb")
    return task("k_grouper", "By ward and by month", "Convert `when` to datetimes, then set `g` to total cost by ward and month with `df.groupby(['ward', pd.Grouper(key='when', freq='MS')])['cost'].sum()`. Set `feb` to February's total over all wards.",
                PD + f"df = pd.DataFrame({d!r})", "df['when'] = pd.to_datetime(df['when'])\n", [["int(feb)", tot, "feb is wrong."]],
                "g = df.groupby(['ward', pd.Grouper(key='when', freq='MS')])['cost'].sum(); g.xs('2026-02-01', level=1).sum()", "df['when'] = pd.to_datetime(df['when'])\ng = df.groupby(['ward', pd.Grouper(key='when', freq='MS')])['cost'].sum()\nfeb = g[g.index.get_level_values(1) == '2026-02-01'].sum()")
@code_t("rolling")
def k_roll(rng):
    a = series(rng, 8); k = rng.choice([3, 4])
    import pandas as _pd
    r = _pd.Series(a).rolling(k).mean().round(2)
    return task("k_roll", "A moving average", f"Set `avg` to the {k}-day rolling mean of `s`, rounded to 2, and `n_nan` to how many of its values are NaN.",
                PD + f"s = pd.Series({a})", "", [["avg.dropna().tolist()", r.dropna().tolist(), "avg is wrong."], ["int(n_nan)", k - 1, "n_nan is wrong."]],
                f"s.rolling({k}).mean().round(2); avg.isna().sum()", f"avg = s.rolling({k}).mean().round(2)\nn_nan = avg.isna().sum()")
@code_t("rolling")
def k_timewin(rng):
    idx = ["2026-03-01 08:00", "2026-03-01 09:00", "2026-03-01 20:00", "2026-03-02 21:00"]; v = series(rng, 4, 60, 100)
    import pandas as _pd
    r = _pd.Series(v, index=_pd.to_datetime(idx)).rolling("24h").mean().round(1)
    return task("k_timewin", "A time window", "`hr` has readings at irregular times. Set `day_avg` to the mean of the readings in the last 24 hours at each reading (`rolling('24h')`), rounded to 1, as a list.",
                PD + f"hr = pd.Series({v}, index=pd.to_datetime({idx!r}))", "day_avg = ", [["day_avg", r.tolist(), "day_avg is wrong."]],
                "hr.rolling('24h').mean().round(1).tolist()", "day_avg = hr.rolling('24h').mean().round(1).tolist()")
@code_t("shift")
def k_change(rng):
    a = series(rng, 6, 90, 130)
    import pandas as _pd
    s = _pd.Series(a)
    return task("k_change", "Month on month", "Set `prev` to last month's cost (`shift(1)`), `change` to the difference from last month, and `pct` to the percentage change, rounded to 1. Use lists and drop the first (NaN) value of each.",
                PD + f"cost = pd.Series({a})", "", [["prev", [float(x) for x in a[:-1]], "prev is wrong."], ["change", [float(a[i + 1] - a[i]) for i in range(5)], "change is wrong."], ["pct", (s.pct_change() * 100).round(1).dropna().tolist(), "pct is wrong."]],
                "cost.shift(1).dropna().tolist(); cost.diff().dropna().tolist(); (cost.pct_change() * 100).round(1).dropna().tolist()", "prev = cost.shift(1).dropna().tolist()\nchange = cost.diff().dropna().tolist()\npct = (cost.pct_change() * 100).round(1).dropna().tolist()")
@code_t("shift")
def k_lags(rng):
    a = series(rng, 10)
    import pandas as _pd
    s = _pd.Series(a); X = _pd.DataFrame({"today": s, "lag1": s.shift(1), "avg3_before": s.shift(1).rolling(3).mean().round(2)}).dropna()
    return task("k_lags", "Lag features without leakage", "Build `X` with columns `today` (the counts), `lag1` (yesterday) and `avg3_before` (the mean of the 3 days up to yesterday, rounded to 2), then drop rows with NaN.",
                PD + f"s = pd.Series({a})", "", [["X.columns.tolist()", ["today", "lag1", "avg3_before"], "X should have today, lag1, avg3_before."], ["X['avg3_before'].tolist()", X["avg3_before"].tolist(), "avg3_before is wrong: shift before rolling."], ["len(X)", len(X), "X has the wrong number of rows."]],
                "pd.DataFrame({'today': s, 'lag1': s.shift(1), 'avg3_before': s.shift(1).rolling(3).mean().round(2)}).dropna()", "X = pd.DataFrame({'today': s, 'lag1': s.shift(1), 'avg3_before': s.shift(1).rolling(3).mean().round(2)}).dropna()")

if __name__ == "__main__":
    import json; m = json.load(open("meta.json")); selfcheck(m["subs"], m["subs"])
