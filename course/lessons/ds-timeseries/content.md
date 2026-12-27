=== why | How many nurses on Monday?
An emergency department plans its nurses for next week. The manager takes the average number of visits over the last 28 days and plans the same team for every day. But on Mondays the waiting room is full, and on Saturdays it is quiet. A nurse suggests a simpler rule: "Look at the same day last week."

```python
import numpy as np
import pandas as pd
rng = np.random.default_rng(13)
week = [25, 8, 0, -4, -3, -14, -12]              # Monday to Sunday
days = pd.date_range("2026-01-05", periods=140)  # starts on a Monday
visits = 110 + 0.1 * np.arange(140) + np.tile(week, 20) + rng.normal(0, 7, 140)
y = pd.Series(visits.round(), days)

manager = y.shift(1).rolling(28).mean()          # the 28 days before each day
nurse = y.shift(7)                               # the same day one week before
print("manager's rule misses by", (y - manager)[28:].abs().mean().round(1), "visits a day")
print("nurse's rule misses by  ", (y - nurse)[28:].abs().mean().round(1), "visits a day")
```

The nurse uses **one** old number, and the manager uses 28. Still, the nurse is closer. The order of the days carries information.

The data in this lesson is invented, so we know what is inside it: a slow rise, a weekly pattern and random noise.

!def Time series | Values of the same measure, recorded in time order, usually at equal steps such as one per day. The order is part of the data.

?check | Why is the nurse's rule better, although it uses only one old number? | One number has less noise than an average of 28 | It keeps the weekly pattern, which the average removes | It uses newer data than the manager's rule | An average can never be used for data from different days of the year | 1 | The average mixes busy Mondays with quiet Saturdays. The same day last week is the right kind of day.

=== parts | Trend, season and noise
A department records single arrivals, each with a time. The first step is to count them in equal steps with `resample`. There are two traps:

- **A day with no rows** is a zero, or it is missing data. The table cannot tell you which. Ask.
- **The last day is often not finished.** A count until 09:00 is not a full day.

```python
import pandas as pd
arrivals = pd.to_datetime([
    "2026-03-02 08:10", "2026-03-02 11:45", "2026-03-02 21:30",
    "2026-03-03 07:20", "2026-03-03 16:05",
    "2026-03-05 10:00", "2026-03-05 13:15", "2026-03-05 19:40", "2026-03-05 23:50",
    "2026-03-06 01:15"])                          # the file was made on 6 March at 09:00
daily = pd.Series(1, index=arrivals).resample("D").sum()
print(daily)
full = daily[:-1]                                 # leave out the unfinished day
print("mean per full day:", full.mean())
```

`resample` adds the empty day, 4 March, with a count of 0. A `groupby` on the date would leave it out, and the mean would be too high. Nurses are planned per day, so we count per day.

---
A series can be read as a sum of three parts:

value = **trend** + **season** + **noise**

- **Trend**: the slow movement of the level over months.
- **Season**: a pattern that repeats with a fixed length: 7 days or 12 months.
- **Noise**: what is left.

To find the trend, average over a window as long as the season. Every window then contains each part of the season exactly once, so the season cancels.

```anim A window as long as the season removes it
y = np.array([20, 30, 10, 26, 36, 16])
F("Visits in two days with three shifts each: morning, afternoon, night. The season has length 3.", T("visits"), P("visits", y))
F("Average the first three shifts. One of each kind is in the window: (20 + 30 + 10) / 3 = 20.", T("(20 + 30 + 10) / 3"), P("visits", y, hl=np.array([1, 1, 1, 0, 0, 0], bool)), O("→"), P("average", 20, mark=True))
F("Move one step. The morning of day 1 leaves and the morning of day 2 comes in. Only the level can change.", T("(30 + 10 + 26) / 3"), P("visits", y, hl=np.array([0, 1, 1, 1, 0, 0], bool)), O("→"), P("average", 22, mark=True))
F("Go on to the end. The strong ups and downs are gone, and a steady rise is left.", T("visits.rolling(3, center=True).mean()"), P("visits", y), O("→"), P("trend", [20, 22, 24, 26], mark=np.ones(4, bool)))
F("A window of 2 fails: it mixes different shifts each time, so part of the season stays.", T("visits.rolling(2).mean()"), P("averages of two", [25, 20, 18, 31, 26], hl=np.ones(5, bool)))
```

A **centred** window puts each average at the middle of its days. It needs days from both sides, so it describes the past but cannot be used for forecasting.

!def Rolling mean | The average of a window that moves along the series one step at a time. Also called a moving average.

?check | Daily visits have a weekly pattern. Which window shows the trend best? | 5 days | 10 days | 30 days, because longer is always better | 7 days | 3 | Seven days contain each weekday once, so the weekly pattern cancels.

---
Now find the season. Take the trend away, then average what is left **for each weekday**. This is **decomposition**.

```python
import numpy as np
import pandas as pd
rng = np.random.default_rng(13)
week = [25, 8, 0, -4, -3, -14, -12]
days = pd.date_range("2026-01-05", periods=140)
visits = 110 + 0.1 * np.arange(140) + np.tile(week, 20) + rng.normal(0, 7, 140)
y = pd.Series(visits.round(), days)

trend = y.rolling(7, center=True).mean()
season = (y - trend).groupby(y.index.dayofweek).mean()   # 0 = Monday
season = season - season.mean()                          # make the seven values add up to 0
noise = y - trend - season.loc[y.index.dayofweek].values
print("season:", season.round(1).tolist())
print("true:  ", week)
print("trend: ", trend.iloc[3].round(1), "at the start,", trend.iloc[-4].round(1), "at the end")
print("typical size of the noise:", noise.std().round(1))
```

A Monday brings about 24 visits more than the trend, and a Saturday about 16 fewer. Each value is within 3 visits of the truth.

```figure One series, three parts: a slow rise, a strong week, and noise
rng = np.random.default_rng(13); days = pd.date_range("2026-01-05", periods=140); y = pd.Series(110 + .1 * np.arange(140) + np.tile([25, 8, 0, -4, -3, -14, -12], 20) + rng.normal(0, 7, 140), days).round()
t = y.rolling(7, center=True).mean(); s = (y - t).groupby(y.index.dayofweek).mean(); s -= s.mean(); S = pd.Series(s.loc[y.index.dayofweek].values, days)
fig, ax = plt.subplots(4, 1, figsize=(6.4, 5.4), sharex=True)
for a, v, n, c in zip(ax, [y, t, S, y - t - S], ["visits", "trend", "season", "noise"], ["#16171B", "#2F5BD3", "#2F5BD3", "#8A92A6"]): a.plot(v, color=c, lw=1.4); a.set_title(n, fontsize=10, loc="left", pad=3)
ax[0].set_ylim(80, 165); ax[1].set_ylim(80, 165); ax[2].set_ylim(-42, 42); ax[3].set_ylim(-42, 42); ax[3].axhline(0, color="#B9BDC7", lw=.8)
import matplotlib.dates as md; ax[3].xaxis.set_major_formatter(md.DateFormatter("%b")); ax[3].xaxis.set_major_locator(md.MonthLocator()); fig.tight_layout()
```

?check | After removing the trend, Mondays average +24. What does this number mean? | The department has 24 visits on Mondays | Visits grow by 24 from one Monday to the next | A Monday has about 24 visits more than the current level | Mondays have 24% more visits than all other days of the week put together | 2 | The season is measured against the trend.

---
**The parts help you to compare fairly.** The last Monday had 149 visits and the last Sunday 102. Which day was more unusual? Subtract the season: 149 − 24 = 125 and 102 + 9 = 111. The trend is near 122, so the Sunday is unusual. These are **seasonally adjusted** values.

In many businesses the season **grows with the level**. Then the parts **multiply**: value = trend × season × noise. Here is an invented shop:

| December | sales | trend | sales − trend | sales ÷ trend |
|---|---|---|---|---|
| year 1 | 346 | 249 | 97 | 1.39 |
| year 2 | 425 | 314 | 111 | 1.35 |
| year 3 | 551 | 401 | 150 | 1.37 |

The gap grows, but the ratio stays between 1.35 and 1.39. So say "December is about 37% above the level". A log (lesson 11) turns multiplying into adding.

?check | Each December a shop sells 40% more than its usual level, and the shop grows every year. Which model fits? | An adding model, with a fixed number for December | A multiplying model, with a factor for December | No model, because growth and season cannot be separated | An adding model in which each December gets its own number, chosen by hand | 1 | A constant percentage means that the season grows with the level. Use a factor of 1.4, or take logs.

---
drill | parts

=== memory | What does today know about tomorrow?
A forecast is possible only if the past says something about the future. To measure this, shift the series and compare it with itself.

The **autocorrelation** at lag k is

r(k) = Σ (yₜ − ȳ)(yₜ₋ₖ − ȳ) / Σ (yₜ − ȳ)²

It lies between −1 and 1. Here it is by hand, with lag 2:

```anim Autocorrelation at lag 2, by hand
y = np.array([8, 2, 7, 3, 9, 1]); d = y - y.mean()
F("Six values with mean 5. High and low take turns.", T("y"), P("y", y))
F("Subtract the mean. Positive means above average.", T("d = y - y.mean()"), P("d", d))
F("Lag 2: put each value next to the one two steps before it. The first two have no partner.", T("d[2:]  and  d[:-2]"), P("now", d[2:]), P("two steps before", d[:-2]))
F("Multiply the pairs. All products are positive: both are high or both are low. The sum is 28.", T("(d[2:] * d[:-2]).sum()"), P("products", d[2:] * d[:-2], hl=np.ones(4, bool)), O("→"), P("sum", (d[2:] * d[:-2]).sum(), hl=True))
F("Divide by the sum of all squares, 58. The autocorrelation at lag 2 is 0.48.", T("28 / 58"), P("squares", d ** 2), O("→"), P("sum", (d ** 2).sum()), P("r(2)", round((d[2:] * d[:-2]).sum() / (d ** 2).sum(), 2), mark=True))
```

At lag 1 the value is **negative**: a high number is followed by a low one.

!def Lag | The number of steps between two values of the same series. For daily data, lag 7 is the same day last week.

!def Autocorrelation | The correlation of a series with its own past at a given lag. Near 0, that lag tells you little.

?check | Hourly sales have an autocorrelation of 0.8 at lag 24. What does this say? | Sales rise by 80% every day | 24 hours of data are enough for a forecast | Sales at an hour are similar to sales at the same hour yesterday | Sales in one hour cause 80% of all the sales on the following day | 2 | Lag 24 of hourly data is the same hour one day before.

---
A **correlogram** has a bar for each lag. Without memory, about 95% of the bars stay inside ±2/√n.

```python
import numpy as np
import pandas as pd
def acf(y, k):
    d = np.asarray(y) - np.mean(y)
    return (d[k:] * d[:-k]).sum() / (d ** 2).sum()

rng = np.random.default_rng(13)
week = [25, 8, 0, -4, -3, -14, -12]
days = pd.date_range("2026-01-05", periods=140)
visits = 110 + 0.1 * np.arange(140) + np.tile(week, 20) + rng.normal(0, 7, 140)
y = pd.Series(visits.round(), days)
for k in [1, 2, 3, 7, 10, 14]:
    print(f"lag {k:2}: {acf(y, k):+.2f}")
print("limits: ±", round(2 / len(y) ** 0.5, 2))
```

```figure The bars at 7, 14 and 21 reveal the week; a random walk forgets slowly
def acf(y, k): d = y - y.mean(); return (d[k:] * d[:-k]).sum() / (d ** 2).sum()
rng = np.random.default_rng(13); y = (110 + .1 * np.arange(140) + np.tile([25, 8, 0, -4, -3, -14, -12], 20) + rng.normal(0, 7, 140)).round(); w = np.random.default_rng(3).normal(0, 1, 140).cumsum()
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True); k = np.arange(1, 23)
for a, v, t in zip(ax, [y, w], ["Visits: a weekly pattern", "Random walk: slow decline"]):
    r = [acf(v, i) for i in k]; a.axhspan(-.17, .17, color="#EAF0FF"); a.bar(k, r, width=.6, color=["#2F5BD3" if i % 7 == 0 and a is ax[0] else "#8A92A6" for i in k]); a.axhline(0, color="#16171B", lw=.8); a.set_title(t, fontsize=10, loc="left"); a.set_xlabel("lag"); a.set_xticks([7, 14, 21])
ax[0].set_ylabel("autocorrelation"); fig.tight_layout()
```

Tall bars at 7, 14 and 21 mean a season of length 7. Bars that decline very slowly mean a trend or a random walk.

?check | A correlogram of monthly data has tall bars at lags 12 and 24 only. What do you see? | A pattern that repeats each year | A series without memory | A mistake, because lags must be below 10 | A strong trend, because every trend makes tall bars at twelve and twenty-four | 0 | Lag 12 of monthly data is the same month last year.

---
Two simple series help you to judge all others:

- **White noise**: each value is drawn anew, around a fixed level. Forecast the average.
- **Random walk**: each value is **yesterday's value plus a random step**. Forecast the last value.

```python
import numpy as np
rng = np.random.default_rng(6)
steps = rng.normal(0, 1, (2000, 201))       # 2,000 series with 201 days each
walk = steps.cumsum(axis=1)
for name, s in [("white noise", steps), ("random walk", walk)]:
    past, last = s[:, :101], s[:, 100]
    for h in [1, 25, 100]:
        real = s[:, 100 + h]
        a, b = np.abs(real - past.mean(axis=1)).mean(), np.abs(real - last).mean()
        print(f"{name}, {h:3} days ahead: average misses by {a:4.1f}, last value by {b:4.1f}")
```

For white noise the average is better, however far ahead you look. For a random walk the last value is better, but its miss grows with the **square root** of the distance: about 5 times as large for 25 days, and about 10 times for 100 days.

```figure White noise returns to its level; a random walk does not
e = np.random.default_rng(3).normal(0, 1, 140); fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
for a, v, t, c in zip(ax, [e, e.cumsum()], ["White noise: a fixed level", "Its running sum: a random walk"], ["#8A92A6", "#2F5BD3"]): a.plot(v, color=c, lw=1.3); a.axhline(0, color="#16171B", lw=.8); a.set_title(t, fontsize=10, loc="left"); a.set_xlabel("day")
fig.tight_layout()
```

The walk seems to have trends, but every step was random. Share prices often look like this, so they are very hard to forecast.

!def Random walk | A series in which each value is the previous value plus a random step.

?check | A series behaves like a random walk. Today it is 80, and its average so far is 60. What is the best forecast for tomorrow? | 60 | 70 | 80 | More than 80, because a series that has gone up for some time usually keeps going up | 2 | A random walk has no level to return to and no direction. The last value is the best forecast.

---
Many methods need a series whose level does not wander. **Differencing** helps: study the changes instead of the values.

- `y.diff(1)` is today minus yesterday. It removes a trend, and it turns a random walk into white noise.
- `y.diff(7)` is today minus the same day last week. It removes a weekly season as well.

A random walk seems to have a long memory, but its changes have none: the next step cannot be guessed.

!def Stationary | A series whose level, spread and memory stay the same over time. White noise is stationary. A series with a trend or a season is not.

?check | Which step removes both a steady trend and a weekly season from daily data? | `y.diff(1)` | `y.diff(7)` | `y - y.mean()` | `y.rolling(7).mean()`, followed by a second rolling mean | 1 | The same day last week has the same season, so it cancels. A steady trend leaves only a constant: seven days of growth.

---
Now a common trap. Take two series that have **nothing** to do with each other. If both wander or both rise, their correlation is often large.

```python
import numpy as np
rng = np.random.default_rng(1)
a = rng.normal(0, 1, (2000, 100)).cumsum(axis=1)      # 2,000 random walks
b = rng.normal(0, 1, (2000, 100)).cumsum(axis=1)      # 2,000 others, not related to a
def share(u, v):
    r = np.array([np.corrcoef(p, q)[0, 1] for p, q in zip(u, v)])
    return (np.abs(r) > 0.5).mean()
print(f"values:  {share(a, b):.0%} of unrelated pairs correlate above 0.5")
print(f"changes: {share(np.diff(a), np.diff(b)):.0%} of unrelated pairs correlate above 0.5")
```

Why? A correlation asks: "When one is above its average, is the other as well?" If both rise, the late values of both are above average. The usual p-value does not help, because it assumes independent rows.

So compare the **changes**: "In weeks when A went up more than usual, did B as well?" Lesson 17 deals with causes.

!def Spurious correlation | A strong correlation between two series that have nothing to do with each other.

?check | Sales and the number of website bugs both rose for two years. Their correlation is 0.9. What is the best next step? | Report that bugs raise sales | Compare their weekly changes | Collect more weeks until the correlation is 1 | Trust it, because a correlation of 0.9 is far too strong to be the result of chance | 1 | Two rising series nearly always correlate. The changes show whether there is more than a shared trend.

---
drill | memory

=== forecast | Simple forecasts first
Start with rules that need no model. They are called **baselines**. A complex method is worth its cost only if it is clearly better.

| Method | Forecast for a future day | Good when |
|---|---|---|
| mean | average of all past values | the level is fixed |
| naive | the last value | the series is like a random walk |
| seasonal naive | the last value of the same weekday | there is a strong season |
| moving average | average of the last few values | the level moves slowly |

```python
import numpy as np
import pandas as pd
rng = np.random.default_rng(13)
week = [25, 8, 0, -4, -3, -14, -12]
days = pd.date_range("2026-01-05", periods=140)
visits = 110 + 0.1 * np.arange(140) + np.tile(week, 20) + rng.normal(0, 7, 140)
y = pd.Series(visits.round(), days)
past, real = y[:-7], y[-7:]                     # hide the last week

f = pd.DataFrame({"real": real})
f["mean"] = past.mean()
f["naive"] = past.iloc[-1]
f["seasonal"] = past[-7:].values                # last week, day by day
f["4 weeks"] = past[-28:].values.reshape(4, 7).mean(axis=0)
f.index = f.index.strftime("%a %d %b")
print(f.round(0).astype(int))
print(f.drop(columns="real").sub(f["real"], axis=0).abs().mean().round(1).to_string())
```

The column `4 weeks` averages the last four Mondays, the last four Tuesdays and so on. It keeps the weekly pattern **and** averages away noise.

!def Horizon | How far ahead a forecast looks. A forecast made on Sunday for Wednesday has a horizon of 3 days.

?check | A shop sells most on Saturdays, and its level hardly changes. Today is Friday. Which rule is the best for tomorrow? | The average of the last four Saturdays | Today's value | The average of the last seven days | The largest value that the shop has ever seen | 0 | It has the right kind of day, and four values have less noise than one.

---
How long should the window of a moving average be? A **long** window removes more noise. A **short** window follows changes sooner. A forecast from the last w days describes the level (w + 1) / 2 days ago. Suppose that visits rise by 0.8 a day. A window of 3 days describes the level of 2 days ago and is 1.6 visits too low. A window of 40 days describes the level of 20.5 days ago and is 16.4 visits too low.

These errors all go in the same direction. This is **bias**, and it does not disappear when you average over many days.

!def Bias of a forecast | The average error with its sign, real value minus forecast. Above zero, the forecast is usually too low.

?check | A forecast from a 60-day average is too low almost every day. What is the likely reason? | The window is too short | The season has the wrong length | The noise is very large, so nearly all of the errors point the same way | The level is rising, and the average lags behind | 3 | Noise makes errors in both directions. Here nearly all have the same sign.

---
In **exponential smoothing** new values count most, and old ones fade slowly. It keeps one number, the **level**, and corrects it after each new value:

new level = α × new value + (1 − α) × old level

The forecast for every future day is the last level. **α** (alpha) lies between 0 and 1.

```anim Exponential smoothing with α = 0.5
F("Five days of visits. Start with the first value as the level.", T("level = 10"), P("visits", [10, 12, 11, 20, 12], hl=np.array([1, 0, 0, 0, 0], bool)), O("→"), P("level", 10.0))
F("Day 2: go halfway from the old level to the new value.", T("0.5 * 12 + 0.5 * 10"), P("visits", [10, 12, 11, 20, 12], hl=np.array([0, 1, 0, 0, 0], bool)), O("→"), P("level", 11.0, hl=True))
F("Day 3: the value equals the level, so nothing changes.", T("0.5 * 11 + 0.5 * 11"), P("visits", [10, 12, 11, 20, 12], hl=np.array([0, 0, 1, 0, 0], bool)), O("→"), P("level", 11.0, hl=True))
F("Day 4: a surprise. The level follows, but only halfway.", T("0.5 * 20 + 0.5 * 11"), P("visits", [10, 12, 11, 20, 12], hl=np.array([0, 0, 0, 1, 0], bool)), O("→"), P("level", 15.5, hl=True))
F("Day 5: back towards the old level. The forecast for tomorrow, and for every later day, is 13.75.", T("0.5 * 12 + 0.5 * 15.5"), P("visits", [10, 12, 11, 20, 12], hl=np.array([0, 0, 0, 0, 1], bool)), O("→"), P("forecast", 13.75, mark=True))
```

With α = 0.5, the last value has weight 0.5, the one before 0.25, then 0.125. With α near 1 you get the naive forecast. To choose α, test several values on the past, as the next topic shows. In pandas: `y.ewm(alpha=0.5, adjust=False).mean()`.

!def Exponential smoothing | A forecast from a weighted average of all past values, in which the weights shrink by the same factor for each step back.

?check | The old level is 100, the new value is 120 and α = 0.2. What is the new level? | 104 | 116 | 110 | 124, because a fifth of the new value is added to the old level | 0 | 0.2 × 120 + 0.8 × 100 = 104.

---
What if there is a season? **Remove the season, forecast the level, put the season back.**

```python
import numpy as np
import pandas as pd
rng = np.random.default_rng(13)
week = [25, 8, 0, -4, -3, -14, -12]
days = pd.date_range("2026-01-05", periods=140)
visits = 110 + 0.1 * np.arange(140) + np.tile(week, 20) + rng.normal(0, 7, 140)
y = pd.Series(visits.round(), days)
past, real = y[:-7], y[-7:]

trend = past.rolling(7, center=True).mean()
season = (past - trend).groupby(past.index.dayofweek).mean()
season -= season.mean()
adjusted = past - season.loc[past.index.dayofweek].values
level = adjusted.ewm(alpha=0.2, adjust=False).mean().iloc[-1]
forecast = level + season.loc[real.index.dayofweek].values
print("level:", round(level, 1))
print("forecast:", forecast.round().astype(int).tolist())
print("real:    ", real.astype(int).tolist())
print("misses by", np.abs(real.values - forecast).mean().round(1))
```

```figure The mean plans every day alike; the season makes the forecast useful
rng = np.random.default_rng(13); days = pd.date_range("2026-01-05", periods=140); y = pd.Series(110 + .1 * np.arange(140) + np.tile([25, 8, 0, -4, -3, -14, -12], 20) + rng.normal(0, 7, 140), days).round(); p = y[:-7]
t = p.rolling(7, center=True).mean(); s = (p - t).groupby(p.index.dayofweek).mean(); s -= s.mean(); l = (p - s.loc[p.index.dayofweek].values).ewm(alpha=.2, adjust=False).mean().iloc[-1]
fig, ax = plt.subplots(figsize=(6.6, 3.2)); x = np.arange(-14, 7); ax.axvspan(-.5, 6.5, color="#EAF0FF"); ax.plot(x, y[-21:], color="#16171B", lw=1.8, marker="o", ms=3.5, label="real visits")
f = np.arange(7); ax.plot(f, [p.mean()] * 7, color="#B42318", lw=1.8, ls="--", label="mean of all past days"); ax.plot(f, l + s.values, color="#2F5BD3", lw=2.4, label="level + season"); ax.set_xticks([-14, -7, 0, 6], ["Mon", "Mon", "Mon", "Sun"]); ax.set_ylim(88, 178); ax.set_ylabel("visits a day"); ax.legend(fontsize=8.5, frameon=False, loc="upper left", ncol=1); ax.text(3, 90.5, "forecast week", ha="center", fontsize=9, color="#2F5BD3"); fig.tight_layout()
```

For a clear trend, **Holt's method** also smooths the slope: the usual step from one level to the next. The forecast h steps ahead is level + h × slope. Real growth does not go on for ever, so many teams **damp** the trend: it slowly becomes flat.

Two other names: **Holt-Winters** smooths level, slope and season together, and **ARIMA** uses past values, past errors and differencing. Both are in the `statsmodels` library. Simple rules sometimes beat them.

?check | The level is 124 and the season of Saturday is −16. What is the forecast for Saturday? | 124 | 140 | 108 | About 104, because a Saturday has 16% fewer visits than the level of the series | 2 | Add the season to the level: 124 + (−16) = 108.

---
drill | forecast

=== test | Was the forecast any good?
With a time series, a test on random rows misleads you. If Tuesday is hidden but Monday and Wednesday are known, "forecasting" Tuesday only means filling a gap. In real life Wednesday is unknown.

This example tests **the same method** twice. It joins known days with straight lines, and after the last known day it keeps the last value.

```python
import numpy as np
rng = np.random.default_rng(5)
y = 200 + rng.normal(0, 3, 300).cumsum()
t = np.arange(300)

test = np.sort(rng.choice(np.arange(1, 299), 60, replace=False))   # 60 random days
train = np.setdiff1d(t, test)
filled = np.interp(test, train, y[train])
print("random split:  misses by", np.abs(y[test] - filled).mean().round(1))

test, train = t[240:], t[:240]                                    # the last 60 days
future = np.interp(test, train, y[train])
print("split by time: misses by", np.abs(y[test] - future).mean().round(1))
```

The random split makes the method look more than three times better than it is. **Always train on the past and test on what came later.**

?check | A team splits daily sales at random into training and test days and gets a tiny error. What is wrong? | The test set is too small | Nothing, because a random split is always the fairest way to test | The error should be a percentage | The model saw the days next to each test day | 3 | Neighbouring days are similar, so hidden days are easy to fill in.

---
One test week may be a lucky one. Repeat the test at several points in the past. At each **origin**, use only the data before it, forecast the next week and note the errors. This is a **rolling-origin backtest**.

```anim A rolling-origin backtest
c = ["w1", "w2", "w3", "w4", "w5", "w6"]
def G(k): return pd.DataFrame([["train" if i < k else "test" if i == k else "·" for i in range(6)]], columns=c, index=["week"])
def H(k): return np.array([[i == k for i in range(6)]])
def Q(k): return np.array([[i > k for i in range(6)]])
F("Six weeks of data. Stand at the end of week 3 and pretend that the rest has not happened yet.", T("origin = end of week 3"), P("", G(3), hl=H(3), ghost=Q(3)))
F("Forecast week 4, compare it with the real values and note the miss.", T("fit on w1..w3, test on w4"), P("", G(3), hl=H(3), ghost=Q(3)), O("→"), P("misses by", 6, hl=True))
F("Move forward one week. Week 4 is now part of the past.", T("fit on w1..w4, test on w5"), P("", G(4), hl=H(4), ghost=Q(4)), O("→"), P("misses by", 9, hl=True))
F("Once more.", T("fit on w1..w5, test on w6"), P("", G(5), hl=H(5), ghost=Q(5)), O("→"), P("misses by", 6, hl=True))
F("Average the three. No test ever used data from its own future.", T("(6 + 9 + 6) / 3"), P("misses", [6, 9, 6]), O("→"), P("average", 7, mark=True))
```

```python
import numpy as np
import pandas as pd
rng = np.random.default_rng(13)
week = [25, 8, 0, -4, -3, -14, -12]
y = 110 + 0.1 * np.arange(140) + np.tile(week, 20) + rng.normal(0, 7, 140)
y = y.round()

methods = {
    "mean":           lambda p: np.full(7, p.mean()),
    "naive":          lambda p: np.full(7, p[-1]),
    "seasonal naive": lambda p: p[-7:],
    "4 weeks":        lambda p: p[-28:].reshape(4, 7).mean(axis=0)}
origins = range(84, 140, 7)                     # 8 test weeks
table = pd.DataFrame({name: [np.abs(y[o:o + 7] - f(y[:o])).mean() for o in origins]
                      for name, f in methods.items()},
                     index=[f"week {o // 7 + 1}" for o in origins])
print(table.round(1).to_string())
print("average:", table.mean().round(1).to_dict())
```

In week 18 the plain mean beats seasonal naive. Over eight weeks the order is clear.

!def Backtest | Testing a forecast method on the past, as if you did not know what came next.

---
How do you turn many errors into one number?

- **MAE**, the mean absolute error: the average miss, in real units. "We miss by 6.5 visits a day." Start with this one.
- **RMSE**, the root mean squared error: like MAE, but large misses count more.
- **MAPE**, the mean absolute percentage error: each miss divided by the real value.

A percentage is easy to say, but MAPE has serious problems.

```python
import numpy as np
def mape(real, f): return np.mean(np.abs(real - f) / real) * 100

print("real 100, forecast 150:", round(mape(np.array([100]), 150)), "%")
print("real 150, forecast 100:", round(mape(np.array([150]), 100)), "%")
print("real   1, forecast   3:", round(mape(np.array([1]), 3)), "%")

rng = np.random.default_rng(7)
nights = rng.poisson(4, 500) + 1                  # visits per night in a small clinic
guess = np.arange(1, 11)
mae = [np.abs(nights - g).mean() for g in guess]
print("true average:", nights.mean())
print("best guess by MAE: ", guess[np.argmin(mae)])
print("best guess by MAPE:", guess[np.argmin([mape(nights, g) for g in guess])])
```

1. It cannot be calculated when a real value is zero.
2. With small values, a miss of 2 visits can count as 200%.
3. The same miss of 50 costs 50% in one direction and 33% in the other. So MAPE **rewards forecasts that are too low**. For the clinic it chooses 4, although the average is about 5.

!def MAPE | Mean absolute percentage error: the average of each miss divided by the real value.

?check | A shop chooses its forecast for each product by the smallest MAPE. What is the likely result? | Orders that are usually too high | Perfect orders for products that sell rarely | Orders that are usually too low | No difference, because every error measure leads to the same choice | 2 | A forecast that is too high can be punished with several hundred percent, one that is too low with 100% at most.

---
Is a miss of 6.5 visits good? **MASE** compares your error with the error of a simple baseline:

MASE = MAE of your forecast ÷ MAE of seasonal naive on the **training** data

Above 1, a very simple rule would probably do as well.

```python
import numpy as np
rng = np.random.default_rng(13)
week = [25, 8, 0, -4, -3, -14, -12]
y = (110 + 0.1 * np.arange(140) + np.tile(week, 20) + rng.normal(0, 7, 140)).round()

train = y[:84]
scale = np.abs(train[7:] - train[:-7]).mean()          # each day against the week before
errors = [y[o:o + 7] - y[o - 28:o].reshape(4, 7).mean(axis=0) for o in range(84, 140, 7)]
mae = np.abs(errors).mean()
print("scale:", round(scale, 2), " MAE:", round(mae, 2), " MASE:", round(mae / scale, 2))
print("bias:", round(np.mean(errors), 1))
```

A MASE of 0.86 means that our misses are 14% smaller than the scale. The units cancel, so you can compare a busy hospital with a small one, and zeros do no harm. The bias is above zero: the level rises, and an average of four weeks lags behind it.

!def MASE | Mean absolute scaled error: the MAE divided by the MAE of a naive or seasonal naive forecast on the training data.

?check | Hospital A has an MAE of 12 and a MASE of 0.7. Hospital B has an MAE of 4 and a MASE of 1.3. Which forecast does its job better? | B, because 4 is smaller than 12 | They are equal | A, because it beats its own baseline | Neither can be judged, since the two hospitals do not have the same number of beds | 2 | A's misses are 30% smaller than those of the simple rule. B's are 30% larger.

---
**Leakage** means that the test used information that you will not have on the day of the forecast. It often enters by accident:

- **A centred window** contains tomorrow. Use `y.shift(1).rolling(7).mean()` for a feature.
- **Values that are known only later**: the real weather, a diagnosis made after the stay.
- **Calculations on the whole series**: a season that includes the test weeks. Calculate it again at every origin.
- **Choosing on the test weeks.** If you keep the best of 50 settings, its error is too good. Save the last weeks for one final check.

A centred mean of 7 days seems to help even with white noise, which nobody can forecast: one of its seven values is the answer itself. **If a result is surprisingly good, look for leakage first.** Ask about each input: "Would I have this exact number at the moment of the forecast?"

!def Leakage | Information from the test period, or from after the forecast was made, that finds its way into the forecast.

?check | A model forecasts tomorrow's umbrella sales with tomorrow's measured rainfall. Why is this leakage? | Rain has no effect on umbrella sales | The rainfall is known only after the day | Rainfall should be measured in inches | The model should use the rainfall of every city in the country | 1 | Today you only have a weather forecast. Test with the weather forecasts that were available at the time.

---
drill | test

=== intervals | How sure is the forecast?
"Monday: 147 visits" sounds exact. It is not. A plan needs a **range**. The backtest gives you the misses that this method really made. Take the middle 80% of them, from the 10% quantile to the 90% quantile, and add them to the new forecast.

```python
import numpy as np
rng = np.random.default_rng(13)
week = [25, 8, 0, -4, -3, -14, -12]
y = (110 + 0.1 * np.arange(140) + np.tile(week, 20) + rng.normal(0, 7, 140)).round()

def forecast(p): return p[-28:].reshape(4, 7).mean(axis=0)
errors = np.array([y[o:o + 7] - forecast(y[:o]) for o in range(28, 140, 7)]).ravel()
low, high = np.quantile(errors, [0.1, 0.9])
print(len(errors), "errors; the middle 80%:", low.round(1), "to", high.round(1))
for day, f in zip(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], forecast(y)):
    print(f"{day}: {f:5.1f}   range {f + low:5.1f} to {f + high:5.1f}")
```

The range reaches further up, because this forecast is usually a little too low. The method assumes that the future will be as surprising as the past.

!def Forecast interval | A range that should contain the future value with a stated chance, for example 80%.

?check | An 80% interval for Monday is 140 to 158. What does it mean? | Monday will certainly be inside it | The average of all Mondays lies inside it with a chance of 80% or more | Of many such intervals, about 80% should contain the real value | Visits will be 80% of the forecast | 2 | One day in five should fall outside.

---
You can check an interval. Count how often the real values were inside: this is the **coverage**. Check it on days that were not used to make the interval.

Intervals usually become **wider with the horizon**. So use separate errors for each one: all misses 1 day ahead, all misses 7 days ahead, and so on.

```python
import numpy as np
rng = np.random.default_rng(47)
y = 500 + rng.normal(0, 5, 700).cumsum()            # an invented fuel price: a random walk
def errs(a, b, h): return np.array([y[o + h] - y[o] for o in range(a, b - h)])
for h in [1, 7, 28]:
    low, high = np.quantile(errs(0, 400, h), [0.1, 0.9])
    new = errs(400, 700, h)                         # later days: a fair check
    inside = ((new >= low) & (new <= high)).mean()
    print(f"{h:2} days ahead: {low:+6.1f} to {high:+6.1f}   coverage later: {inside:.0%}")
```

The coverage on later days is close to 80% at each horizon.

```figure The longer the horizon, the wider the honest range
rng = np.random.default_rng(47); y = 500 + rng.normal(0, 5, 700).cumsum(); fig, ax = plt.subplots(figsize=(6.6, 3)); h = np.arange(1, 29); q = np.array([np.quantile(y[k:640] - y[:640 - k], [.1, .9]) for k in h]); o = 640
ax.plot(np.arange(-40, 1), y[o - 40:o + 1], color="#16171B", lw=1.6); ax.fill_between(h, y[o] + q[:, 0], y[o] + q[:, 1], color="#EAF0FF"); ax.plot(h, y[o] + q[:, 0], color="#2F5BD3", lw=.8); ax.plot(h, y[o] + q[:, 1], color="#2F5BD3", lw=.8); ax.plot([0, 28], [y[o]] * 2, color="#2F5BD3", lw=2); ax.plot(np.arange(0, 29), y[o:o + 29], color="#16171B", lw=1.1, ls=":")
ax.text(27.5, y[o] - 16, "80% range", ha="right", fontsize=9, color="#2F5BD3"); ax.text(17.3, y[o:o + 29].max() - 5, "real prices", fontsize=9); ax.text(-39, y[o - 40:o + 1].max() + 4, "known prices", fontsize=9); ax.axvline(0, color="#8A92A6", lw=.8); ax.set_xlabel("days from today"); ax.set_ylabel("fuel price"); fig.tight_layout()
```

!def Coverage | The share of real values that fall inside their intervals.

?check | A team's 80% intervals contained the real value on 52% of the test days. What should they do? | Make the intervals wider | Make the intervals narrower | Nothing, more than half is good | Change the name to 52% intervals and keep all of the plans | 0 | The method is less sure than it says.

---
**A range must lead to a decision.** If you plan for the middle, you have too few nurses on about half of the days. If you plan for the highest value ever seen, many are idle.

Compare the two costs. Suppose that each visit without enough staff costs 3 times as much as each planned visit that does not come. Then plan **above** the middle. A well-known rule gives the point: 3 / (3 + 1) = 75%. Plan for a level that is enough on 75% of the days.

```python
import numpy as np
rng = np.random.default_rng(13)
week = [25, 8, 0, -4, -3, -14, -12]
y = (110 + 0.1 * np.arange(140) + np.tile(week, 20) + rng.normal(0, 7, 140)).round()
def forecast(p): return p[-28:].reshape(4, 7).mean(axis=0)
errors = np.array([y[o:o + 7] - forecast(y[:o]) for o in range(28, 140, 7)]).ravel()

for q in [0.25, 0.50, 0.75, 0.95]:
    extra = np.quantile(errors, q)                 # visits added to each forecast
    short = np.maximum(errors - extra, 0).mean()   # visits without enough staff
    idle = np.maximum(extra - errors, 0).mean()    # planned, but nobody came
    print(f"plan at {q:.0%}: add {extra:+5.1f} visits, cost {3 * short + 1 * idle:5.1f} a day")
```

The cost is smallest at the 75% point. The "3" is invented: those who know the work must set it, and rules may demand a minimum. Lesson 21 returns to such decisions.

?check | An empty shelf costs a shop as much as four unsold items. Where should it plan its stock? | At the middle of the forecast range | At the 20% point | At the highest sales it has ever had | At the 80% point | 3 | 4 / (4 + 1) = 80%.

---
Some days do not follow the pattern, and you know them in advance, such as **holidays**. In England, 6 April and 4 May 2026 are bank holidays, and so is 25 May, the day after our data ends. Suppose that family doctors are closed, so more people come to the emergency department.

```python
import numpy as np
import pandas as pd
rng = np.random.default_rng(13)
week = [25, 8, 0, -4, -3, -14, -12]
days = pd.date_range("2026-01-05", periods=140)
visits = 110 + 0.1 * np.arange(140) + np.tile(week, 20) + rng.normal(0, 7, 140)
y = pd.Series(visits.round(), days)
past_holidays = pd.to_datetime(["2026-04-06", "2026-05-04"])
y[past_holidays] += 30                                  # the invented effect

clean = y.copy()
clean[past_holidays] = np.nan                           # keep them out of the normal pattern
mondays = clean[clean.index.dayofweek == 0]
normal = mondays.rolling(4, min_periods=3).mean().shift(1)[past_holidays]
effect = (y[past_holidays] - normal).mean()
usual = mondays[-4:].mean()                             # skips the empty holiday
print("extra visits on a holiday:", effect.round(1))
print("25 May as a normal Monday:", round(usual, 1))
print("25 May as a holiday:      ", round(usual + effect, 1))
```

Take the special days **out** of the normal pattern, then add their usual effect when the next one comes. Two holidays are little evidence, so give such a day a wider range.

---
Sometimes the level itself jumps and **stays** there: a clinic nearby closes, a price changes. This is a **change point**. A simple search tries each possible place, calculates the mean before and after, and keeps the place with the smallest squared errors.

```anim Searching for a change point
y = np.array([10, 11, 9, 10, 15, 16, 14])
def sse(k): return float(((y[:k] - y[:k].mean()) ** 2).sum() + ((y[k:] - y[k:].mean()) ** 2).sum())
F("Seven weeks. Did the level change, and when?", T("y"), P("y", y))
F("Without a change: one mean for all. The squared errors add up to 46.9.", T("((y - y.mean()) ** 2).sum()"), P("mean", round(y.mean(), 2)), P("errors²", round(float(((y - y.mean()) ** 2).sum()), 1), hl=True))
F("Try a change after week 2: two means, 10.5 and 12.8. The errors fall to 39.3.", T("y[:2]  and  y[2:]"), P("y", y, hl=np.array([1, 1, 0, 0, 0, 0, 0], bool)), O("→"), P("errors²", round(sse(2), 1), hl=True))
F("Try after week 4: the means are 10 and 15. Only 4 is left.", T("y[:4]  and  y[4:]"), P("y", y, hl=np.array([1, 1, 1, 1, 0, 0, 0], bool)), O("→"), P("errors²", sse(4), hl=True))
F("No other place is better. The level moved from 10 to 15 after week 4, so forecast from the new level.", T("smallest: k = 4"), P("before", 10), O("→"), P("after", 15, mark=True))
```

Remove the season first. Do not trust the result alone: the search **always** returns a place, even in pure noise. Look for a known event at that date. After a real change, use only the data after it, or a larger α, and give wider ranges.

!def Change point | A moment when the level, the trend or the pattern of a series changes and does not return.

?check | A search finds a change point in week 30. What should you do next? | Delete all the data before week 30 at once | Find out what happened around week 30 | Ignore it, because change points are always noise | Move the change point to the middle, so that both parts have the same length | 1 | The search always finds a best place. A known event makes a real change much more likely.

---
**When should you not forecast?** Check five things:

1. **Is there enough history?** A yearly season needs at least two full years.
2. **Does it beat the baseline?** If the MASE is 1 or more, use the simple rule.
3. **Is the range narrow enough to help?** "Between 20 and 300 visits" changes no plan.
4. **Is the world still the same?** After a change point, the past says little.
5. **Will the forecast change the result?** If you forecast a crisis and people act, it may not come. A useful forecast can then look wrong.

Compare the forecast with what happened each week. If nearly all recent errors have the same sign, the level has probably moved. Write the forecast so that people can use it:

> "On Tuesday we expect about 127 visits, and most likely between 120 and 138 (80% range). In the last 16 weeks this method missed by about 6 visits a day. It does not know about the clinic that closes on Friday, so please watch the first days after that."

---
drill | intervals

=== mistakes | Mistakes to watch for
- **Shuffling the rows.** The order is part of the data.
- **Treating an unfinished day as a quiet one.** Leave it out.
- **A window that does not fit the season.** Use 7 for days, 12 for months.
- **Adding a fixed number when the season grows with the level.** Use a factor or a log.
- **Correlating two rising series.** Compare the changes.
- **Testing on random days.** Test on what came later.
- **Choosing by MAPE.** It rewards low forecasts and fails with zeros.
- **Giving one number without a range.** Take the range from backtest errors.
- **Leaving holidays in the normal pattern.** Handle them on their own.

=== summary | Summary
| Idea | Remember |
|---|---|
| time series | equal steps, order matters, no unfinished periods |
| parts | trend + season + noise, or multiplied |
| find the trend | centred average, as long as the season |
| find the season | average of value − trend for each weekday |
| autocorrelation | the series against its own past; limits ±2/√n |
| white noise | forecast the average |
| random walk | forecast the last value; the miss grows with √horizon |
| differencing | `diff(1)` for a trend, `diff(7)` for a week; use it before comparing two series |
| baselines | naive, seasonal naive, average of the last four weekdays |
| exponential smoothing | α × new value + (1 − α) × old level |
| backtest | many origins, only the past at each one |
| MAE, MASE | average miss; the same divided by the baseline's miss |
| interval | forecast + quantiles of the backtest errors |
| change point | find the event, then use the data after it |

**Interview questions.** *How do you start a forecasting task?* I ask which decision it supports, plot the series, and test seasonal naive. *Why not use a random train and test split?* It lets the model see days after the test days, so the error is far too small. *What is wrong with MAPE?* It fails with zeros and favours low forecasts; I report MAE and MASE. *Two series correlate at 0.9. What do you check?* Whether both have a trend, by correlating their changes.

=== exam | Time series exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a staffing forecast for an emergency department
The department wants a plan for next week: visits for each day, a range, and the number of nurses. The data is invented. From function 2 on, `y` is a pandas Series of daily visits without gaps, with the dates as its index.

1. `daily(times)`: `times` is a list of arrival times as text, in any order. Return a Series of visits per day, with the dates as its index. It runs from the day of the first arrival to the day **before** the last arrival's day, because the last day is not finished. Days without arrivals have 0.
2. `forecast(y, h=7)`: a Series for the `h` days after the end of `y`, with their dates as its index. Each value is the mean of the last 4 values of the same weekday in `y`, rounded to 1. `h` may be larger than 7: later weeks repeat the first one. `y` always has 28 days or more.
3. `backtest(y, start)`: a Series of errors, real value minus forecast, with the dates as its index. The first origin uses the first `start` days (28 or more) and forecasts the next 7 with `forecast`. Then move 7 days forward, as long as 7 real days remain to compare. Leave out an incomplete last week. Round each error to 1.
4. `mase(y, start)`: the mean absolute value of the errors from `backtest`, divided by the scale. The scale is the mean absolute difference between each day and the day 7 days before it, inside the first `start` days only. Round only the final result, to 2.
5. `plan(y, start, level=0.8, per_nurse=10)`: a DataFrame for the next 7 days with the dates as its index and the columns `forecast`, `low`, `high` and `nurses`, in that order. `low` and `high` are the forecast plus the (1 − level) / 2 and (1 + level) / 2 quantiles of the errors from `backtest` (use `np.quantile`), rounded to 1. `low` is never below 0. `nurses` is `high` (after rounding) divided by `per_nurse`, rounded **up** to a whole number.
6. `advice(y, start)`: one of three texts. Return `"level changed"` if the last 7 errors from `backtest` all have the same sign (all above 0 or all below 0). Otherwise return `"use the simple rule"` if `mase` is 1 or more. Otherwise return `"use the forecast"`. Check the level first.

project | edstaffing
