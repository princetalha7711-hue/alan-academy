=== why | Data in time order
A lot of data is a sequence of measurements in time: admissions per hour, a patient's heart rate every minute, daily sales, monthly costs, stock prices. With time order come questions of their own. How many admissions per **week**? What is the 7-day average, so one busy day does not mislead? How does this month compare with the same month last year? Is the trend going up?

pandas is especially strong here (it was first built for financial time series). The key idea is to make the dates the **index**. Then a whole set of tools works:

| Question | Tool |
|---|---|
| select a period: "March", "the first week" | `df.loc["2026-03"]`, date slices |
| change the frequency: hourly → daily, daily → monthly | `resample` |
| smooth noise: 7-day average | `rolling` |
| compare with the past: yesterday, last year | `shift`, `diff`, `pct_change` |

```python
import pandas as pd
import numpy as np
rng = np.random.default_rng(0)
days = pd.date_range("2026-01-01", "2026-03-31", freq="D")
adm = pd.Series(rng.poisson(20, len(days)), index=days, name="admissions")
print(adm.head())
print(adm.loc["2026-02"].sum(), "admissions in February")
print(adm.resample("ME").sum())             # per month
print(adm.rolling(7).mean().tail(3).round(1))   # 7-day average
```

?check | What makes the time-series tools in pandas work? | Sorting the table by any numeric column | Using the dates as the index | Converting the dates to text first | Having exactly one row per day | 1 | With a DatetimeIndex you can select by date strings, resample, roll and shift. Gaps and uneven times are allowed.

=== index | Dates as the index
Turn a date column into the index with `set_index` after converting it with `pd.to_datetime`, or let `read_csv` do both with `parse_dates` and `index_col`. Always **sort** by time: many tools assume it.

```python
import pandas as pd
import io
text = """when,ward,hr
2026-03-02 09:00,A1,88
2026-03-01 08:00,A1,72
2026-03-01 20:00,B2,95
2026-03-03 14:00,A1,79
"""
df = pd.read_csv(io.StringIO(text), parse_dates=["when"], index_col="when").sort_index()
print(df)
print(type(df.index).__name__)
print(df.index.min(), df.index.max(), df.index.max() - df.index.min())
```

With a DatetimeIndex, `loc` accepts **partial date strings**: a year, a month, a day, or a slice between two dates. A slice **includes both ends**, and a day like "2026-03-02" means the whole day:

```python
import pandas as pd
idx = pd.date_range("2026-01-30", "2026-03-03", freq="D")
s = pd.Series(range(len(idx)), index=idx)
print(s.loc["2026-02"].head(3))                   # every day of February
print(len(s.loc["2026-02"]), "days in February 2026")
print(s.loc["2026-02-26":"2026-03-02"])           # both ends included
print(s.loc["2026"].shape)                        # the whole year
```

```anim Selecting by date with a DatetimeIndex
idx = pd.date_range("2026-02-26", "2026-03-04", freq="D"); s = pd.Series([18, 22, 19, 25, 30, 21, 17], index=idx.strftime("%b %d"), name="adm")
F("Daily admissions with dates as the index.", T("s"), P("s", s.to_frame().T))
F("`s.loc['2026-03']` keeps every row in March, without listing the days.", T("s.loc['2026-03']"), P("s", s.to_frame().T, hl=[(0, i) for i in range(3, 7)]))
F("`s.loc['2026-02-27':'2026-03-01']` is a date slice. Both ends are included: three days.", T("s.loc['2026-02-27':'2026-03-01']"), P("s", s.to_frame().T, hl=[(0, 1), (0, 2), (0, 3)]))
F("The index also gives dates' parts directly, for example the day name of each row.", T("s.index.day_name()"), P("weekday", pd.Series(idx.day_name().str[:3], index=s.index).to_frame("day").T, mark=np.ones((1, 7), bool)))
```

!def DatetimeIndex | An index of timestamps. It lets `loc` select with partial date strings ("2026", "2026-03", "2026-03-02") and inclusive date slices, and it enables `resample`, `rolling` with time windows, and `shift`. Make one with `pd.to_datetime` plus `set_index`, or `read_csv(..., parse_dates=[...], index_col=...)`, then `sort_index()`.

?check | With a DatetimeIndex of daily data, how many rows does `df.loc["2026-03-01":"2026-03-07"]` give? | 6, because the end is excluded | 7 | 1, only the first day | 0: you must use full timestamps | 1 | Date slices with loc include both ends, so 1 to 7 March is 7 days.

---
The index works like the `.dt` accessor without the `.dt`: `df.index.month`, `df.index.day_name()`, `df.index.hour`. Grouping by them answers "which hour of the day is busiest?" or "which weekday?", across all weeks:

```python
import pandas as pd
import numpy as np
rng = np.random.default_rng(1)
idx = pd.date_range("2026-03-01", periods=24 * 28, freq="h")
base = 2 + 3 * np.exp(-((idx.hour - 11) ** 2) / 18)            # busiest near 11:00
arrivals = pd.Series(rng.poisson(base), index=idx)
by_hour = arrivals.groupby(arrivals.index.hour).mean().round(2)
print(by_hour.idxmax(), "is the busiest hour")
by_day = arrivals.groupby(arrivals.index.day_name()).sum()
print(by_day.sort_values(ascending=False).head(3))
```

This is different from `resample` (next section): grouping by hour **folds** all days together into 24 groups, while resampling keeps time in order.

?check | Which gives the average admissions for each hour of the day across all days? | `s.resample("h").mean()`, hour by hour | `s.groupby(s.index.hour).mean()` | `s.rolling(24).mean()`, over 24 hours | `s.loc["00":"23"].mean()`, by hour range | 1 | Grouping by index.hour folds all days into 24 groups (0 to 23). resample("h") keeps every hour of every day in order.

---
drill | index

=== resample | Changing the frequency
`resample(rule)` regroups time-ordered data into regular periods: hourly readings into days, days into weeks or months. It is a `groupby` over time: you follow it with a summary such as `sum`, `mean`, `max` or `count`.

| Rule | Period |
|---|---|
| `"h"` | hour |
| `"D"` | day |
| `"W"` | week (ending Sunday; `"W-MON"` ends Monday) |
| `"ME"` | month, labelled by the month's end |
| `"MS"` | month, labelled by the month's start |
| `"QE"` | quarter |
| `"YE"` | year |

(Older pandas versions, before 2.2, wrote `"M"`, `"Q"` and `"Y"`; you will see them in older tutorials.)

```python
import pandas as pd
import numpy as np
rng = np.random.default_rng(2)
idx = pd.date_range("2026-01-01", "2026-03-31 23:00", freq="h")
hr = pd.Series(75 + rng.normal(0, 6, len(idx)).round(), index=idx)
print(hr.resample("D").mean().head(3).round(1))        # daily average
print(hr.resample("D").agg(["min", "max"]).head(3))    # daily range
print(hr.resample("W").max().head(3))                  # weekly maximum
print(hr.resample("MS").count())                       # readings per month
```

```anim resample groups time into regular periods
idx = pd.date_range("2026-03-01", periods=6, freq="12h"); s = pd.Series([4, 7, 5, 9, 6, 3], index=idx)
lab = s.copy(); lab.index = idx.strftime("%d %H:00")
F("Admissions counted every 12 hours: two counts per day.", T("s"), P("s", lab.to_frame("adm").T))
F("`resample('D')` gathers the counts into days: 1 March holds 4 and 7.", T("s.resample('D')"), P("s", lab.to_frame("adm").T, hl=[(0, 0), (0, 1)]))
d = s.resample("D").sum(); d.index = d.index.strftime("%d %b")
F("`.sum()` adds each day's counts: 11, then 14, then 9. Six counts became three days.", T("s.resample('D').sum()"), P("daily", d.to_frame("adm").T, mark=np.ones((1, 3), bool)))
F("`.mean()` would give each day's average instead: 5.5, 7 and 4.5. The summary decides what each period shows.", T("s.resample('D').mean()"), P("daily mean", s.resample("D").mean().set_axis(d.index).to_frame("adm").T, mark=np.ones((1, 3), bool)))
```

!def resample | `s.resample(rule).func()` groups time-indexed data into regular periods (`"h"`, `"D"`, `"W"`, `"ME"`, `"MS"`, `"QE"`, `"YE"`) and summarises each one. Periods with no data still appear: sums show 0 and means show NaN, so gaps in the record are visible.

?check | Hourly readings for 30 days are resampled with `.resample("D").mean()`. How many rows does the result have? | 720, one per hour | 30 | 24, one per hour of the day | 1, the overall mean | 1 | resample("D") makes one group per calendar day, so 30 days give 30 rows.

---
Resampling makes **every** period appear, including ones with no data, which is how you find gaps:

```python
import pandas as pd
idx = pd.to_datetime(["2026-03-01", "2026-03-02", "2026-03-05", "2026-03-06"])
s = pd.Series([12, 15, 9, 14], index=idx)
daily = s.resample("D").sum()
print(daily)                                  # 3 and 4 March appear with 0
print(daily[daily == 0].index.strftime("%d %b").tolist(), "had no admissions")
print(s.resample("D").mean())                 # means show NaN instead
print(s.asfreq("D").ffill())                  # one row per day, gaps carried forward
```

Be careful with `sum` here: a missing day becomes 0, which is right for counts (no admissions) but wrong for a measurement such as weight. For measurements, use `mean` (gaps become NaN) and decide how to fill them.

For data grouped by something as well as by time, `groupby` with `pd.Grouper` does both at once:

```python
import pandas as pd
df = pd.DataFrame({"when": pd.to_datetime(["2026-01-05", "2026-01-20", "2026-02-03", "2026-02-11", "2026-02-25"]),
                   "ward": ["A1", "B2", "A1", "A1", "B2"], "cost": [45, 120, 98, 18, 60]})
print(df.groupby(["ward", pd.Grouper(key="when", freq="MS")])["cost"].sum().unstack(fill_value=0))
```

?check | Daily admission counts are resampled to days and a day with no admissions appears. What does `.sum()` show for it? | NaN, because there was no data | 0 | It is left out of the result | The previous day's count | 1 | resample creates every period. The sum of nothing is 0, which is correct for counts; mean would show NaN.

---
drill | resample

=== rolling | Moving averages and smoothing
Daily numbers are noisy: a busy Monday, a quiet Sunday. A **rolling** (moving) average replaces each value with the average of a window of recent values, which shows the trend underneath. `rolling(7).mean()` is the 7-day average used in every public health dashboard.

```python
import pandas as pd
import numpy as np
rng = np.random.default_rng(3)
days = pd.date_range("2026-03-01", periods=21, freq="D")
trend = np.linspace(20, 35, 21)
adm = pd.Series((trend + rng.normal(0, 5, 21)).round(), index=days)
out = pd.DataFrame({"daily": adm, "avg7": adm.rolling(7).mean().round(1)})
print(out.head(9))
```

The first six rows of `avg7` are NaN, because a 7-day window is not full until the 7th day. `min_periods` relaxes this; `center=True` centres the window on each day instead of ending it there.

```anim A rolling window slides along the data
s = pd.Series([10, 14, 9, 13, 20, 12, 15]); r = s.rolling(3).mean().round(2)
F("Seven daily counts. We want a 3-day moving average.", T("s.rolling(3).mean()"), P("daily", s.to_frame("n").T))
F("The first two days have no full window of 3 days, so the result is NaN there.", T("window not full yet"), P("daily", s.to_frame("n").T, hl=[(0, 0), (0, 1)]), O("→"), P("avg3", r.to_frame("avg3").T, hl=[(0, 0), (0, 1)]))
F("Day 3: the window holds days 1 to 3, (10 + 14 + 9) / 3 = 11.", T("(10 + 14 + 9) / 3"), P("daily", s.to_frame("n").T, hl=[(0, 0), (0, 1), (0, 2)]), O("→"), P("avg3", r.to_frame("avg3").T, mark=[(0, 2)]))
F("Day 4: the window slides one step: (14 + 9 + 13) / 3 = 12.", T("(14 + 9 + 13) / 3"), P("daily", s.to_frame("n").T, hl=[(0, 1), (0, 2), (0, 3)]), O("→"), P("avg3", r.to_frame("avg3").T, mark=[(0, 3)]))
F("And so on to the end. The average moves more smoothly than the daily counts.", T("s.rolling(3).mean()"), P("daily", s.to_frame("n").T), O("→"), P("avg3", r.to_frame("avg3").T, mark=[(0, i) for i in range(2, 7)]))
```

```python
import pandas as pd
s = pd.Series([10, 14, 9, 13, 20, 12, 15])
print(s.rolling(3).mean().round(2).tolist())
print(s.rolling(3, min_periods=1).mean().round(2).tolist())   # partial windows at the start
print(s.rolling(3, center=True).mean().round(2).tolist())     # window centred on each day
print(s.rolling(3).max().tolist(), s.rolling(3).sum().tolist())
print(s.expanding().mean().round(2).tolist())                 # average of everything so far
print(s.cumsum().tolist())                                    # running total
```

!def Rolling window | `s.rolling(n).func()` computes `func` (mean, sum, max, std...) over each window of the last `n` values, sliding one step at a time. The first `n − 1` results are NaN unless you set `min_periods`. With a DatetimeIndex, `rolling("7D")` uses a time window instead of a count of rows.

?check | What is `pd.Series([2, 4, 6, 8]).rolling(2).mean().tolist()`? | [3.0, 5.0, 7.0, NaN] | [NaN, 3.0, 5.0, 7.0] | [2.0, 3.0, 5.0, 7.0] | [5.0, 5.0, 5.0, 5.0] | 1 | Each value averages itself and the one before. The first has no full window, so it is NaN.

---
When rows are not evenly spaced (readings at irregular times), count-based windows mislead: "the last 3 readings" may cover 3 minutes or 3 days. A **time-based window** such as `rolling("24h")` uses all readings in the last 24 hours, however many there are:

```python
import pandas as pd
idx = pd.to_datetime(["2026-03-01 08:00", "2026-03-01 09:00", "2026-03-01 20:00", "2026-03-02 21:00"])
hr = pd.Series([72, 80, 95, 76], index=idx)
print(hr.rolling(3).mean().round(1).tolist())        # last 3 readings
print(hr.rolling("24h").mean().round(1).tolist())    # readings in the last 24 hours
```

The **exponentially weighted** mean, `ewm(span=n).mean()`, is another smoother: it uses every past value but gives recent ones more weight, so it reacts faster to change than a plain rolling average.

```python
import pandas as pd
s = pd.Series([10, 10, 10, 10, 30, 30, 30])
print(s.rolling(3).mean().round(1).tolist())
print(s.ewm(span=3).mean().round(1).tolist())
```

?check | Readings arrive at irregular times. Which gives the average of the readings in the past 24 hours? | `hr.rolling(24).mean()`, 24 readings | `hr.rolling("24h").mean()` | `hr.resample("24h").mean()` | `hr.ewm(span=24).mean()` | 1 | A time window ("24h") uses whatever readings fall in the last 24 hours. rolling(24) counts 24 rows, however far back they go.

---
drill | rolling

=== shift | Comparing with the past
`shift(n)` moves the values down by `n` rows, so each row can be compared with an earlier one. `diff()` is the change from the previous value, and `pct_change()` the change as a share of it:

```python
import pandas as pd
idx = pd.date_range("2026-01-01", periods=6, freq="MS")
cost = pd.Series([100, 104, 99, 110, 121, 115], index=idx)
out = pd.DataFrame({"cost": cost, "last_month": cost.shift(1), "change": cost.diff(),
                    "pct": (cost.pct_change() * 100).round(1)})
print(out)
```

```anim shift moves values down to line up with later rows
s = pd.Series([100, 104, 99, 110, 121], index=["Jan", "Feb", "Mar", "Apr", "May"])
F("Monthly costs.", T("cost"), P("cost", s.to_frame("cost").T))
F("`shift(1)` moves every value down one row. Each month now has last month's cost next to it; January has none.", T("cost.shift(1)"), P("cost", s.to_frame("cost").T), P("shift(1)", s.shift(1).to_frame("prev").T, hl=[(0, 0)]))
F("`cost - cost.shift(1)` is the change from last month. That is exactly what `diff()` computes.", T("cost.diff()"), P("diff", s.diff().to_frame("diff").T, mark=s.diff().fillna(0).to_numpy().reshape(1, -1) > 0))
F("Divide by last month's cost for the percentage change, `pct_change()`: April rose by 11.1%.", T("cost.pct_change() * 100"), P("pct", (s.pct_change() * 100).round(1).to_frame("pct").T, hl=[(0, 3)]))
```

Shifting by the length of a season compares like with like: `shift(12)` on monthly data puts the same month of **last year** next to each month, which removes the seasonal pattern (winter flu peaks, summer heat):

```python
import pandas as pd
import numpy as np
idx = pd.date_range("2024-01-01", periods=36, freq="MS")
season = 100 + 30 * np.cos(2 * np.pi * (idx.month - 1) / 12)       # high in winter
growth = np.linspace(1.0, 1.2, 36)
adm = pd.Series((season * growth).round(), index=idx)
yoy = ((adm / adm.shift(12) - 1) * 100).round(1)
print(pd.DataFrame({"adm": adm, "same_month_last_year": adm.shift(12), "yoy_%": yoy}).loc["2026-01":"2026-04"])
```

---
**Lag features** for forecasting models are shifts: "yesterday's admissions", "the average of the last 7 days up to yesterday". Shift **before** rolling, so a row never uses its own value or the future, which would be leakage (ML Engineering lesson 1):

```python
import pandas as pd
s = pd.Series([18, 22, 19, 25, 30, 21, 17, 24, 28], index=pd.date_range("2026-03-01", periods=9, freq="D"))
X = pd.DataFrame({"today": s,
                  "lag1": s.shift(1),
                  "lag7": s.shift(7),
                  "avg7_before": s.shift(1).rolling(7).mean().round(1)})
print(X)
print(X.dropna())       # rows where every feature is known
```

!def shift, diff and pct_change | `s.shift(n)` moves values down `n` rows (up if negative), lining each row up with an earlier one. `s.diff(n)` is `s - s.shift(n)`; `s.pct_change(n)` is the change as a share of the earlier value. Seasonal comparisons use the season length, such as `shift(12)` for monthly data.

?check | For a forecasting model, which feature uses only information known before each day? | `s.rolling(7).mean()` | `s.shift(1).rolling(7).mean()` | `s.shift(-1)`, tomorrow's value | `s.rolling(7, center=True).mean()` | 1 | Shifting first means each window ends yesterday. The plain rolling mean includes today, shift(-1) is the future and a centred window uses later days.

---
drill | shift

=== mistakes | Mistakes to watch for
- **Dates as text.** Convert with `pd.to_datetime` and set them as the index.
- **Unsorted time.** Call `sort_index()`; slices and rolling assume time order.
- **Folding vs resampling.** `groupby(index.hour)` folds days together; `resample("h")` keeps time in order.
- **Summing measurements.** Resampled sums turn missing periods into 0; use mean for measurements.
- **Old frequency names.** `"M"` is now `"ME"` (month end) or `"MS"` (month start).
- **Leading NaNs** from rolling and shift; use `min_periods` or `dropna` when you need complete rows.
- **Row windows on irregular times.** Use a time window such as `rolling("24h")`.
- **Leakage in features.** Shift before rolling; never use `shift(-1)` or centred windows as features.

=== summary | Summary
| Idea | Remember |
|---|---|
| index | `pd.to_datetime` + `set_index` (or `parse_dates`, `index_col`), then `sort_index()` |
| select | `loc["2026"]`, `loc["2026-03"]`, inclusive slices; `index.month`, `index.day_name()` |
| resample | `resample("D"/"W"/"ME"/"MS").sum()/.mean()`; every period appears |
| gaps | sums show 0, means NaN; `asfreq` + `ffill` |
| rolling | `rolling(n).mean()`, `min_periods`, `center`; `rolling("24h")`; `expanding`, `ewm` |
| past | `shift(n)`, `diff()`, `pct_change()`; `shift(12)` for last year |
| features | lags with `shift`; shift before rolling to avoid leakage |

**Interview questions.** *What is the difference between resample and groupby?* resample groups by regular time periods in order; groupby groups by any key, and grouping by hour folds days together. *How do you compute a 7-day moving average?* `s.rolling(7).mean()` on daily data (or `rolling("7D")` with a DatetimeIndex). *How would you build features for a daily forecast without leakage?* Use shifted values and windows that end the day before: `s.shift(1)`, `s.shift(7)`, `s.shift(1).rolling(7).mean()`.

=== exam | Time series exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: the admissions dashboard numbers
`events` is a table with a column `when` (timestamps as text) and one row per admission. Write these functions:

1. `daily(events)`: a Series of admissions per day, with a DatetimeIndex, including days with no admissions as 0.
2. `weekly(events)`: admissions per week (weeks ending Sunday).
3. `smooth(d, n)`: the `n`-day rolling mean of a daily Series, rounded to 1 decimal.
4. `busiest_hour(events)`: the hour of the day (0 to 23) with the most admissions over the whole period.
5. `features(d)`: a DataFrame with the daily counts in `today`, plus `lag1` (yesterday) and `avg7_before` (the mean of the 7 days up to yesterday), keeping only rows where both features are known.

project | dashboard
