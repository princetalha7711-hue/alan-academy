=== why | The strong model that lost to last week
A bakery chain orders flour one week ahead. For years its rule was simple: next Friday will be like last Friday. A data scientist replaces this rule by gradient boosting (lesson 12), one of the strongest methods for tables. She trains it on the sales of the last four same weekdays and tests it on the 12 weeks that follow.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
rng = np.random.default_rng(21)
week = np.array([-20, -25, -15, 0, 25, 45, -10])                # Monday to Sunday
day = np.arange(420)
sales = pd.Series(200 + 0.5 * day + week[day % 7] + rng.normal(0, 12, 420)).round()

table = pd.DataFrame({f"lag {k}": sales.shift(k) for k in (7, 14, 21, 28)})
table["weekday"] = day % 7
past, new = slice(35, 336), slice(336, 420)                     # the last 12 weeks are new
model = HistGradientBoostingRegressor(random_state=0).fit(table[past], sales[past])
print("boosting misses by  ", abs(sales[new] - model.predict(table[new])).mean().round(1))
print("last week's value by", abs(sales[new] - table["lag 7"][new]).mean().round(1))
print("highest forecast:", model.predict(table[new]).max().round(),
      "| highest real value:", sales[new].max())
```

The strong model misses by 20.2 loaves a day, and the simple rule by 13.6. Look at the last line: sales reached 465, but the model never went above 391.

There is no error in the code. The model has one weakness that matters here, and one small change removes it. You will find both in the second topic.

Data Science lesson 13 taught the parts of a series, simple forecasts and backtests. This lesson turns a series into a **table**, so that you can use the models of this course. It also teaches you when the simple rule should stay. All data is invented, so we know what is inside it.

?check | What does the result prove? | Boosting cannot be used for time series | The program has a leak | Last week's value is always the best forecast | A strong method can lose to a simple rule, so the rule must be in the comparison | 3 | One result does not condemn a method. But without the simple rule, nobody would have seen that 20.2 is poor.

=== lags | From a series to a table
The models of this course want rows with columns and one target. A series is only one long column. The trick: make one row for each day, and let the **past values** of the series be the columns.

```anim Six days become three training rows
y = np.array([20, 24, 19, 23, 27, 22]); c = ["lag 1", "lag 3", "target"]
D = lambda r: pd.DataFrame(r, columns=c, index=[f"day {i}" for i in range(4, 4 + len(r))])
F("Six days of sales. We want to forecast one day ahead.", T("y"), P("days 1 to 6", y))
F("Day 4 is a target: 23. Yesterday, lag 1, was 19. Three days before, lag 3, was 20.", T("one row for day 4"), P("days 1 to 6", y, hl=np.array([1, 0, 1, 0, 0, 0], bool), mark=np.array([0, 0, 0, 1, 0, 0], bool)), O("→"), P("table", D([[19, 20, 23]]), mark=[(0, 2)]))
F("Day 5: move everything one step.", T("one row for day 5"), P("days 1 to 6", y, hl=np.array([0, 1, 0, 1, 0, 0], bool), mark=np.array([0, 0, 0, 0, 1, 0], bool)), O("→"), P("table", D([[19, 20, 23], [23, 24, 27]]), mark=[(1, 2)]))
F("Day 6 gives the last row. Days 1 to 3 give no row, because their lag 3 is unknown.", T("y.shift(1), y.shift(3)"), P("days 1 to 6", y, ghost=np.array([1, 1, 1, 0, 0, 0], bool)), O("→"), P("table", D([[19, 20, 23], [23, 24, 27], [27, 19, 22]])))
F("Tomorrow, day 7, gets the same columns. Its target is the forecast.", T("model.predict"), P("days 4 to 6", y[3:], hl=np.array([1, 0, 1], bool)), O("→"), P("day 7", pd.DataFrame([[22, 23, "?"]], columns=c), mark=[(0, 2)]))
```

!def Lag feature | A column that holds, for each row at time t, the value of the series k steps earlier. In pandas it is `y.shift(k)`.

Any model can now learn "how do these past values lead to the next one?" A linear regression on lag features is called an **autoregression**: the series predicts itself.

Which lags should you take? Start with the last known values and with the same weekday of the last few weeks. For monthly data, take the same month of last year.

?check | You build lag 7 and lag 28 for 100 days of data. How many complete training rows do you get? | 72 | 100 | 93 | 65 | 0 | The first 28 days have no lag 28. The longest lag decides: 100 − 28 = 72.

---
Now the most important rule of this lesson. The bakery orders on Sunday for the whole next week. For Friday's row, Thursday's sales are in the table, but on Sunday nobody knows them.

!def Forecast origin | The last moment whose data may be used for a forecast. The horizon h is the number of steps from the origin to the day that is forecast.

!formula Which lags are allowed | Use lag k for horizon h only if `k ≥ h`. The value k steps before the target lies at or before the origin only in this case. For a rolling mean, shift first by h: `y.shift(h).rolling(w).mean()`, where w is the length of the window.

For orders 7 days ahead, lag 7 is allowed and lag 1 is not. A table with lag 1 answers another question: "What shall I do tomorrow morning?"

!warn A rolling mean contains today | `y.rolling(3).mean()` includes the value of the same row, which is the target. Always shift before you roll.

How much can this small mistake promise? Here are visits to a clinic that are pure noise around 80. Nobody can forecast them better than the mean does. We change only the shift.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(4)
visits = pd.Series(80 + rng.normal(0, 10, 500))                 # no pattern at all
train, test = slice(3, 300), slice(300, 500)
for name, feature in [("without shift", visits.rolling(3).mean()),
                      ("with shift   ", visits.shift(1).rolling(3).mean())]:
    X = feature.to_frame("mean of 3 days")
    model = LinearRegression().fit(X[train], visits[train])
    print(name, "| misses by", abs(visits[test] - model.predict(X[test])).mean().round(1))
print("mean of the past | misses by", abs(visits[test] - visits[train].mean()).mean().round(1))
```

Without the shift the model seems 20% better than the mean, on data that cannot be forecast. The gain is one third of the answer, hidden in the feature. In real use this feature does not exist, because today's value is missing.

?check | You forecast 3 days ahead. Which feature is allowed? | The mean of yesterday and today, both seen from the target day | Lag 1 | The maximum of the 7 days that end 3 days before the target | The mean of a centred window around the target day | 2 | Everything that ends 3 or more days before the target was known at the origin.

---
`shift` counts **rows**, not days. If a day is missing from the table, all lags behind it are wrong, and no error message appears. A kiosk is closed on Sundays, and its table has no rows for them.

```python
import pandas as pd
days = pd.date_range("2026-03-02", periods=16)                  # starts on a Monday
kiosk = pd.Series(range(101, 117), index=days, name="sales").to_frame()
kiosk = kiosk[kiosk.index.dayofweek != 6]                       # Sundays have no row
kiosk["shift(7) on rows"] = kiosk["sales"].shift(7)
full = kiosk["sales"].asfreq("D")                               # every day gets a row again
kiosk["same day last week"] = full.shift(7)
kiosk.index = kiosk.index.strftime("%a %d %b")
print(kiosk.tail(4).to_string())
```

The sales go up by exactly 1 a day here, so you can check: last week's value must be 7 lower. On the incomplete table, `shift(7)` goes back too far: it compares Friday with a Thursday, and Monday with a Saturday nine days before. `asfreq("D")` first gives every day a row.

After that, decide what the empty rows mean: **closed** (a real zero, or no row for the model) or **not recorded** (missing). A zero for a broken till teaches the model that nobody wanted bread.

?check | A table of hourly passengers has no rows for hours without data. What do you do before you create lag 24? | Delete the first 24 rows | Sort the table by the number of passengers | Give every hour a row, then shift | Fill the lag column with its mean | 2 | shift moves by rows. Only a table with one row for each hour has yesterday's same hour 24 rows above.

---
**Calendar features** say what kind of day the target is: weekday, month, holiday, school holiday, payday. They are known years ahead, so they never look into the future.

A weekday is a category, not an amount. Coded as 0 to 6, it means something different to each model.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(5)
weekday = np.arange(420) % 7                                    # 0 = Monday
bus = np.array([300, 310, 305, 320, 380, 150, 90])[weekday] + rng.normal(0, 15, 420)
number, columns = weekday.reshape(-1, 1), np.eye(7)[weekday]    # one column, or seven
for name, X, model in [
        ("line, one number     ", number, LinearRegression()),
        ("line, seven columns  ", columns, LinearRegression()),
        ("boosting, one number ", number, HistGradientBoostingRegressor(random_state=0))]:
    model.fit(X[:336], bus[:336])
    print(name, "misses by", np.abs(bus[336:] - model.predict(X[336:])).mean().round(1))
```

With one number, a line can only say "each day later in the week adds the same amount". Its miss is 59.5 passengers, against 11.3 with one-hot columns (lesson 5). A tree can cut the numbers where it likes, so the plain number is enough.

!real Hospitals | An emergency department can add columns for public holidays, the day after a holiday, and school holidays. The hospital knows all of them when it makes the staff plan.

?check | A linear model of daily power use gets the month as one number from 1 to 12. What goes wrong? | Nothing, because a month is a number | The line must rise or fall evenly from January to December | The month is unknown at the origin | The model needs the month in days | 1 | Power use may be high in January and in December. One slope cannot say this; one column for each month can.

!key One row for each day, and only what was known | Give every step a row, shift by at least the horizon, roll only after the shift, and ask for each column: would I have this number at the origin?

---
drill | lags

=== models | Trends, trees and honest baselines
In lesson 10 you learned that a leaf predicts the **mean of its training rows**. So no tree, forest or boosted model for squared error goes much beyond the values that it has seen. This is what stopped the model of the bakery at 391.

```anim Why a tree stops at the edge of the past
y = np.array([10, 20, 30, 40, 50, 60]); d = np.diff(y)
F("Six weeks of sales. They grow by 10 a week.", T("weeks 1 to 6"), P("sales", y))
F("A tree with one question: week 4 or later? Each leaf keeps a mean: 20 and 50.", T("leaf values"), P("sales", y, hl=np.array([0, 0, 0, 1, 1, 1], bool)), O("→"), P("leaves", [20, 50]))
F("Forecast week 7. It falls into the second leaf: 50. The real value will be about 70.", T("tree(week 7)"), P("forecast", 50, hl=True), P("expected", 70))
F("More questions help little: the last leaf can hold only week 6, so the limit is 60.", T("a deeper tree"), P("forecast", 60, hl=True), P("expected", 70))
F("Now learn the changes instead. Every change is 10, so every leaf says 10.", T("y[t] - y[t-1]"), P("changes", d, hl=np.ones(5, bool)))
F("Last value plus predicted change: 60 + 10 = 70. The limit is gone.", T("60 + tree(week 7)"), P("last value", 60), O("+"), P("change", 10, hl=True), O("="), P("forecast", 70, mark=True))
```

!def Extrapolation | A prediction outside the range of the training data. A line continues its slope there; a tree repeats the value of its outermost leaf.

A line can extrapolate, but this is not always good: it also continues a growth that has ended.

?check | A forest learns daily demand between 100 and 180 units. Demand then grows to 250. What do its forecasts do? | They stay at 180 or below | They follow the growth, with a delay of one day | They rise to 250 after a few trees | They become negative | 0 | Each tree gives a mean of training values, and the forest averages the trees. No mean lies above the highest value.

---
The repair is old and simple: **predict the difference to a base** that already contains the level.

!formula Forecast from differences | `forecast = base + model(features − base)`. The base is a value known at the origin, such as the mean of the last four weeks. The model learns `target − base`, and at the end the base is added back.

Why this form? Sales at level 200 and at level 400 look different, but "25 above the usual level on a Friday" looks the same in both. So the model meets nothing new when the level moves. If the growth is a percentage, divide by the base instead of subtracting it.

Now we compare fairly. Every method forecasts 7 days ahead for the same 84 days.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(21)
week = np.array([-20, -25, -15, 0, 25, 45, -10])
day = np.arange(420)
sales = pd.Series(200 + 0.5 * day + week[day % 7] + rng.normal(0, 12, 420)).round()
lags = pd.DataFrame({f"lag {k}": sales.shift(k) for k in (7, 14, 21, 28)})
past, new = slice(35, 336), slice(336, 420)
def miss(f): return abs(sales[new] - f).mean().round(1)

print("last week's value        ", miss(lags["lag 7"][new]))
print("mean of 4 same weekdays  ", miss(lags.mean(axis=1)[new]))
line = LinearRegression().fit(lags[past], sales[past])
print("line on the 4 lags       ", miss(line.predict(lags[new])),
      "| weights", line.coef_.round(2), "+", line.intercept_.round(1))
usual = sales.shift(7).rolling(28).mean()                       # known 7 days before
for name, base in [("nothing", 0 * usual), ("last week", lags["lag 7"]), ("4 weeks", usual)]:
    X = lags.sub(base, axis=0).assign(weekday=day % 7)
    model = HistGradientBoostingRegressor(random_state=0)
    model.fit(X[past], (sales - base)[past])
    print(f"boosting minus {name:9} ", miss(base[new] + model.predict(X[new])))
```

- Subtracting the mean of four weeks halves the error of boosting: from 20.2 to 10.2.
- **The base matters.** Last week's value is one single, noisy number, and its noise goes into every difference. An average over 28 days is calmer, and the error is 10.2 instead of 12.5.
- The **line** reaches 10.3 without any trick. Its weights add up to about 1, plus a fixed 7.8 for the growth: an average of four weeks, moved up.

```figure Boosting stops at the old maximum; on differences it follows the growth
from sklearn.ensemble import HistGradientBoostingRegressor as H
rng = np.random.default_rng(21); w = np.array([-20, -25, -15, 0, 25, 45, -10]); d = np.arange(420); s = pd.Series(200 + .5 * d + w[d % 7] + rng.normal(0, 12, 420)).round(); L = pd.DataFrame({f"lag {k}": s.shift(k) for k in (7, 14, 21, 28)}); a, b = slice(35, 336), slice(336, 420); u = s.shift(7).rolling(28).mean(); fig, ax = plt.subplots(2, 1, figsize=(6.4, 4.8), sharex=True, sharey=True)
for x, base, t, c in zip(ax, [0 * u, u], ["Trained on sales", "Trained on sales minus the 4-week mean"], ["#B42318", "#2F5BD3"]):
    X = L.sub(base, axis=0).assign(weekday=d % 7); f = base[b] + H(random_state=0).fit(X[a], (s - base)[a]).predict(X[b]); x.plot(d[294:], s[294:], color="#8A92A6", lw=1.3, label="real sales"); x.plot(d[b], f, color=c, lw=2, label="forecast"); x.axhline(s[a].max(), color="#16171B", lw=.9, ls=":"); x.set_title(t, fontsize=11, loc="left"); x.set_ylabel("loaves", fontsize=10); x.legend(fontsize=9, frameon=False, loc="upper left", ncol=2); x.set_ylim(285, 505)
ax[0].text(295, 418, "highest value in training", fontsize=9); ax[1].set_xlabel("day (the test starts at day 336)", fontsize=10); fig.tight_layout()
```

?check | In this table, which model would you put to work? | Boosting on sales, because it is the most powerful method | The line: it is as good as the best boosting model, and simpler to explain | Last week's value, because it needs no training | Boosting minus last week, because its base is the newest | 1 | 10.3 against 10.2 is no real difference on 84 days. The line has five numbers that you can write on paper.

---
When does boosting earn its place? When an effect **depends on another column**, or bends. Take a shop with price offers. In shop A an offer adds 40 sales on any day. In shop B it adds 90, but only from Friday to Sunday. The offers are planned, so their dates are known in advance.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
def compare(only_weekend, n=560):
    rng = np.random.default_rng(3)
    weekday = np.arange(n) % 7
    level = 200 + rng.normal(0, 2, n).cumsum()
    offer = (rng.random(n) < 0.25).astype(int)
    lift = offer * np.where(weekday >= 4, 90, 0) if only_weekend else offer * 40
    week = np.array([-20, -25, -15, 0, 25, 45, -10])[weekday]
    y = pd.Series(level + week + lift + rng.normal(0, 10, n)).round()
    base = y.shift(7).rolling(28).mean()
    X = pd.DataFrame({"lag 7": y.shift(7) - base, "lag 14": y.shift(14) - base,
                      "offer": offer, "offer 7": pd.Series(offer).shift(7),
                      "offer 14": pd.Series(offer).shift(14)})
    for d in range(7): X[f"day {d}"] = (weekday == d).astype(int)
    a, b = slice(35, 448), slice(448, n)
    line = LinearRegression().fit(X[a], (y - base)[a])
    boost = HistGradientBoostingRegressor(learning_rate=0.05, max_leaf_nodes=8,
                                          random_state=0).fit(X[a], (y - base)[a])
    return [abs(y - y.shift(7))[b].mean()] + [
        abs((y - base)[b] - f.predict(X[b])).mean() for f in (line, boost)]
print("                    last week   line   boosting")
print("A: offer adds 40     ", *[f"{v:8.1f}" for v in compare(False)])
print("B: only at weekends  ", *[f"{v:8.1f}" for v in compare(True)])
```

Both models see the same columns. In shop A the line is as good. In shop B the line can only spread the offer over all days, and boosting is clearly better: 13.2 against 18.3. You could also give the line a new column, "offer at the weekend" (lesson 5). Then it needs your idea; boosting finds it alone.

In the M5 competition of 2020, 5,507 teams forecast 42,840 sales series of Walmart. The winner averaged several LightGBM models and was 22.4% better than the best simple benchmark, a form of exponential smoothing. But only 7.5% of the teams beat this benchmark with their final entry. **Boosting can win, and most attempts did not.**

?check | A line and boosting are equal on your backtest. A colleague knows that rain hurts sales only at the outdoor stands. What do you try first? | More trees | A longer test period, until boosting wins | A column "rain at an outdoor stand" for the line | A higher learning rate | 2 | The effect depends on another column. A line needs this as its own column. Then compare again.

!key The simple rule stays in the race | Compare with last week's value and with a line. Give trees differences or ratios, not raw levels. Take the complex model only if it is clearly better.

---
drill | models

=== many | One model for many series
A chain has 60 shops, and a power company has a million meters. Must you train a million models?

!def Local model | A model that is trained on one series only and forecasts only this series.

!def Global model | One model that is trained on the rows of many series together and forecasts all of them. Another name is cross-learning.

A global model assumes that the **rule** is shared ("Saturday is 35% above the usual level"), not the values. It has many more rows, so it can learn with a short history. A local model can learn what is special about its shop, but it needs a long history.

Here both are lines with the same five columns: four lags and the mean of the last week. We change only the length of the history. Errors are MASE values (Data Science lesson 13): below 1 is good.

```python
import numpy as np
from sklearn.linear_model import LinearRegression
def table(Y, start):                      # start: first day of the forecast week
    level = np.maximum(Y[:, start - 28:start].mean(axis=1, keepdims=True), 1)
    days = np.arange(start, start + 7)
    columns = [Y[:, days - k] for k in (7, 14, 21, 28)]
    columns.append(np.repeat(Y[:, start - 7:start].mean(axis=1, keepdims=True), 7, axis=1))
    return np.stack(columns, axis=2) / level[:, :, None], Y[:, days], level
print("weeks known   last week   local   global")
for weeks in (8, 12, 104):
    rng = np.random.default_rng(1)
    S, T = 60, weeks * 7 + 28                                   # 60 shops, 4 test weeks
    size = np.exp(rng.normal(4.5, 1, S))[:, None]
    week = np.array([.85, .8, .9, 1, 1.15, 1.35, .95])[np.arange(T) % 7]
    level = size * np.exp(rng.normal(0, 0.02, (S, T)).cumsum(axis=1))
    Y = (level * week * np.exp(rng.normal(0, 0.1, (S, T)))).round()
    known = weeks * 7
    parts = [table(Y, s) for s in range(28, known, 7)]
    X = np.concatenate([p[0] for p in parts], axis=1)
    z = np.concatenate([p[1] / p[2] for p in parts], axis=1)
    one = LinearRegression().fit(X.reshape(-1, 5), z.ravel())
    each = [LinearRegression().fit(X[s], z[s]) for s in range(S)]
    scale = np.abs(Y[:, 7:known] - Y[:, :known - 7]).mean(axis=1, keepdims=True)
    e = []
    for start in range(known, T, 7):
        x, real, lev = table(Y, start)
        local = np.array([each[s].predict(x[s]) for s in range(S)]) * lev
        f = one.predict(x.reshape(-1, 5)).reshape(S, 7) * lev
        e.append([(np.abs(p - real) / scale).mean()
                  for p in (Y[:, start - 7:start], local, f)])
    print(f"{weeks:11}", *[f"{v:9.2f}" for v in np.mean(e, axis=0)])
```

With 8 weeks of history the local models are worse than last week's value, and the global model is clearly better. With two years, both are nearly equal. This is the trade of bias and variance (lesson 6) again: many small models have high variance.

?check | A company has 300 meters with 6 weeks of data each. Which start is the most sensible? | One model for each meter | A separate model for each weekday of each meter | No model until each meter has two years of data | One global model on scaled data, compared with last week's value | 3 | Six weeks are too few to train anything for one meter. Together there are 300 times as many rows.

---
One thing was silent in that code: every value was divided by the `level` of its shop. Without it, a model mixes shops that sell 10 loaves with shops that sell 1,000.

!formula Scaling per series | `scaled = value ÷ level`, where the level is the mean of the last known weeks of **this** series. Train on scaled values, and multiply each forecast by the level of its series.

Why divide? Because habits are mostly shares: a Saturday is 35% busier, in a small shop and in a large one.

```anim Two shops, one rule
c = ["Thu", "Fri", "Sat"]; D = lambda v: pd.DataFrame(v, columns=c, index=["small", "large"])
F("Three days of two shops. The large one sells 100 times as much.", T("sales"), P("sales", D([[9, 11, 16], [900, 1100, 1600]])))
F("The level of each shop is its mean in the last weeks: 10 and 1,000.", T("level"), P("level", pd.DataFrame({"level": [10, 1000]}, index=["small", "large"]), hl=[(0, 0), (1, 0)]))
F("Divide each row by its own level. Now both shops say the same.", T("sales / level"), P("scaled", D([[0.9, 1.1, 1.6], [0.9, 1.1, 1.6]]), hl=[(0, 2), (1, 2)]))
F("One model learns one rule from both: a Saturday is 1.6 times the level.", T("model"), P("Saturday", 1.6, hl=True))
F("Multiply by the level of the shop to get its forecast.", T("1.6 * level"), P("small", 16, mark=True), P("large", 1600, mark=True))
```

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(8)
S, T = 40, 140
size = np.exp(rng.normal(4.5, 1.1, S))[:, None]                 # small and large shops
week = np.array([.85, .8, .9, 1, 1.15, 1.35, .95])[np.arange(T) % 7]
Y = (size * week * np.exp(rng.normal(0, 0.1, (S, T)))).round()
t = pd.concat([pd.DataFrame({"start": s, "weekday": d, "sales": Y[:, s + d],
                             "level": Y[:, s - 28:s].mean(axis=1)})   # only days before s
               for s in range(28, T, 7) for d in range(7)], ignore_index=True)
D = pd.get_dummies(t["weekday"], prefix="day").astype(float)    # one column for each weekday
old, new = t["start"] < 112, t["start"] >= 112
plain = LinearRegression().fit(D.assign(level=t["level"])[old], t["sales"][old])
share = LinearRegression(fit_intercept=False).fit(D[old], (t["sales"] / t["level"])[old])
out = t[new].copy()
out["plain"] = abs(out["sales"] - plain.predict(D.assign(level=t["level"])[new]))
out["scaled"] = abs(out["sales"] - share.predict(D[new]) * out["level"])
out["shops"] = pd.qcut(out["level"], 4, labels=["smallest", "small", "large", "largest"])
print(out.groupby("shops", observed=True)[["level", "plain", "scaled"]].mean().round(1))
```

The plain model learned one Saturday effect in loaves, and the large shops decided its size. For the smallest shops it misses by 19.8 loaves at a level of 15.7: useless. The scaled model misses by 1.4.

!warn The level must be known at the origin | Calculate each level only from days before the forecast week. A mean over the whole series contains the future. And if a shop had no sales in these weeks, its level is 0: use at least 1, so that you never divide by zero.

?check | A global model is trained on meters of flats and of factories, in kWh, without scaling. What is the most likely result? | It fits the factories, and the flats get large errors compared with their use | It fits the flats, because there are more of them | Both are fitted equally well | The training stops with an error | 0 | Squared errors of factories are thousands of times larger, so the fit cares only about them.

---
A global model can also use **features of the series**: columns that are the same on all days of a shop. Examples: its kind (station, village), its size, its weekend share in the past. So one model can learn "station shops are quiet on Sundays". An identity number of the shop can be used as a category, but then the model partly becomes local again, and it knows nothing about a new number.

**A new shop** has no lags. This is the cold start of lesson 20. Use what similar shops know: their **profile** (the share of each weekday), and a guess of the level. Then correct the level with each day that arrives:

!formula Level of a new series | `level = (worth × guess + sum of (sales ÷ profile)) ÷ (worth + days)`. Here "days" is the number of days known so far, and "worth" says how many days the guess is worth. Each day's sales are divided by its profile value first.

It is an average in which the guess counts like a few extra days. Without real days only the guess counts; with each new day it matters less.

```python
import numpy as np
rng = np.random.default_rng(2)
profiles = {"station": np.array([1.2, 1.2, 1.2, 1.2, 1.2, .6, .4]),
            "village": np.array([.8, .8, .9, 1.0, 1.1, 1.5, .9])}
def shops(kind, n):                                # two weeks of n shops of one kind
    size = np.exp(rng.normal(np.log(150), 0.4, (n, 1)))
    return size * np.tile(profiles[kind], 2) * np.exp(rng.normal(0, 0.12, (n, 14)))
def profile(Y): return (Y / Y.mean(axis=1, keepdims=True)).reshape(-1, 7).mean(axis=0)
old = {k: shops(k, 20) for k in profiles}
new = {k: shops(k, 500) for k in profiles}         # new shops: test on their second week
both = np.vstack(list(old.values()))
print("days known   profile of all shops   profile of the same kind")
for n in (0, 3, 7):
    row = []
    for same in (False, True):
        e = []
        for k in profiles:
            source = old[k] if same else both
            p, guess, worth = profile(source), source.mean(), 2
            level = (worth * guess + (new[k][:, :n] / p[:n]).sum(axis=1)) / (worth + n)
            e.append(np.abs(new[k][:, 7:] - level[:, None] * p).mean())
        row.append(np.mean(e))
    print(f"{n:10} {row[0]:15.0f} {row[1]:26.0f}")
```

Two things help, and each does its own part: the right kind of shop gives the shape, and a few real days give the level.

!real Energy | A supplier gets a new customer without history. It can start with the standard profile of similar homes and the yearly use on the last bill, and correct the level with the first readings.

?check | A new shop has a level guess of 200 that is worth 2 days. After 2 days, sales ÷ profile are 120 and 160. What is the level? | 140 | 200 | 170 | 160 | 2 | (2 × 200 + 120 + 160) ÷ (2 + 2) = 680 ÷ 4 = 170.

---
You can also use models that were **already trained** on very many other series, for example Chronos-2 (October 2025). You give them your history, and they answer without training. Such a **pretrained** model is a global model taken to the extreme.

Are they better? A preprint of December 2026 by two authors from a company compared 17 methods on 1,000 weekly retail series, mostly fresh fruit and vegetables. Four weeks ahead, Chronos-2, one other pretrained model, one neural network and the classical ARIMA could not be told apart. Chronos-2 needed seconds for the 1,000 series and ARIMA almost an hour, without counting the original training. The last known value beat 6 of the 16 other methods. This is one field and one study, and the results may look different next year.

What stays true: put the new tool into **your own backtest**, next to last week's value.

!key Share the rule, keep the level | A global model learns from all series together. Divide each series by its own past level, multiply back, and add columns that say what kind of series it is.

---
drill | many

=== steps | Several steps ahead
A model with lag 1 can forecast tomorrow. How do you reach the day after tomorrow? Its lag 1 is tomorrow, which is unknown.

**The recursive way:** forecast tomorrow, put this forecast into the table as if it were real, and forecast again.

```anim A recursive forecast by hand
F("A model has learned: next value = 20 + 0.6 × last value. Today is 40.", T("f(v) = 20 + 0.6 * v"), P("today", 40))
F("Tomorrow: 20 + 0.6 × 40 = 44.", T("f(40)"), P("today", 40), O("→"), P("day 1", 44.0, hl=True))
F("Day 2: the last value would be day 1. We have only its forecast, so we use that: 46.4.", T("f(44)"), P("known", 40), P("day 1", 44.0), O("→"), P("day 2", 46.4, hl=True))
F("Day 3 is built on a forecast of a forecast: 47.8.", T("f(46.4)"), P("known", 40), P("forecasts", [44.0, 46.4]), O("→"), P("day 3", 47.8, mark=True))
F("In truth, day 1 becomes 54: a miss of 10. Our day 2 did not know it and is 0.6 × 10 = 6 too low.", T("f(54) = 52.4"), P("our day 2", 46.4), O("against"), P("with the real day 1", 52.4, hl=True))
F("So day 2 has its own surprise plus a part of the old one. The errors pile up.", T("error = new noise + 0.6 * old error"), P("carried over", 6.0, hl=True))
```

!def Recursive forecast | A forecast for several steps that applies a one-step model again and again and uses its own forecasts as inputs for later steps.

**The direct way:** train one model for each horizon. The model for h = 3 has seen only pairs "known today, real value 3 days later". It never uses a forecast as an input.

!def Direct forecast | A forecast for several steps with a separate model for each horizon h, trained to predict the value h steps after the origin from data known at the origin.

| | recursive | direct |
|---|---|---|
| models to train | 1 | one for each horizon |
| input for later steps | its own forecasts | only real, known values |
| a small fault in the one-step model | is repeated at each step | stays in one horizon |
| neighbouring days | fit together | can jump, since models differ |

You have met a shortcut already: with lags of 7 days and more, **one** direct model serves all days of the next week.

?check | You need forecasts for 1 to 28 days ahead from a one-step model with lag 1. What does the recursive way use as lag 1 for day 10? | The last real value | The real value of day 9 | The mean of the training data | Its own forecast for day 9 | 3 | Day 9 is not known at the origin, so the model uses its own forecast.

---
Which one is better? Take an energy meter whose level moves slowly and whose week has a pattern. Both methods are lines, and both get four columns of the same kind: the last two values and the same weekday of the last two weeks.

```python
import numpy as np
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(1)
n, cut = 1100, 800
slow = np.zeros(n)
for i in range(1, n): slow[i] = 0.9 * slow[i - 1] + rng.normal(0, 10)
week = np.array([20, 25, 20, 15, 0, -40, -40])[np.arange(n) % 7]
y = (300 + week + slow + rng.normal(0, 8, n)).round()             # kWh a day

starts = np.arange(cut, n - 14)                    # each start: forecast 14 days
one = LinearRegression().fit(np.column_stack([y[14 - k:cut - k] for k in (1, 2, 7, 14)]),
                             y[14:cut])
path = np.stack([y[s - 14:s] for s in starts])     # the 14 known days before each start
for h in range(14):                                # recursive: add its own forecasts
    path = np.column_stack([path, one.predict(path[:, [-1, -2, -7, -14]])])

def columns(t, h):                                 # direct: only days up to the origin
    same = 7 * int(np.ceil(h / 7))                 # the last known same weekday
    return np.column_stack([y[t - k] for k in (h, h + 1, same, same + 7)])
print("days ahead   last week   recursive   direct")
for h in (1, 2, 3, 7, 8, 11, 14):
    train, t = np.arange(40, cut), starts + h - 1
    model = LinearRegression().fit(columns(train, h), y[train])
    naive = y[t - 7 * int(np.ceil(h / 7))]
    e = [np.abs(y[t] - f).mean()
         for f in (naive, path[:, 13 + h], model.predict(columns(t, h)))]
    print(f"{h:10} {e[0]:11.1f} {e[1]:11.1f} {e[2]:8.1f}")
```

- One day ahead the two are the same model.
- All errors **grow with the horizon**. A forecast for day 14 can use only older news.
- Two weeks ahead, the direct models miss by 21.3 kWh and the recursive one by 24.7, no better than the simple rule (24.9). The one-step model is a little wrong, and 14 steps repeat this.

```figure The recursive error climbs faster
rng = np.random.default_rng(1); n, cut = 1100, 800; u = np.zeros(n)
for i in range(1, n): u[i] = .9 * u[i - 1] + rng.normal(0, 10)
y = (300 + np.array([20, 25, 20, 15, 0, -40, -40])[np.arange(n) % 7] + u + rng.normal(0, 8, n)).round(); S = np.arange(cut, n - 14); fit = lambda X, z: np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), z, rcond=None)[0]; use = lambda c, X: c[0] + X @ c[1:]
c = fit(np.column_stack([y[14 - k:cut - k] for k in (1, 2, 7, 14)]), y[14:cut]); P = np.stack([y[s - 14:s] for s in S]); R = []
for h in range(14): P = np.column_stack([P, use(c, P[:, [-1, -2, -7, -14]])])
for h in range(1, 15):
    q = 7 * int(np.ceil(h / 7)); C = lambda t: np.column_stack([y[t - k] for k in (h, h + 1, q, q + 7)]); a, t = np.arange(40, cut), S + h - 1; R.append([np.abs(y[t] - f).mean() for f in (y[t - q], P[:, 13 + h], use(fit(C(a), y[a]), C(t)))])
R = np.array(R); fig, ax = plt.subplots(figsize=(6.2, 3.5)); H = np.arange(1, 15)
for j, (nm, col, yy) in enumerate([("last week's value", "#8A92A6", 25.7), ("recursive", "#B42318", 23.0), ("direct", "#2F5BD3", 19.9)]): ax.plot(H, R[:, j], color=col, lw=2.2, marker="o", ms=4); ax.text(14.1, yy, nm, color=col, fontsize=10, ha="right")
ax.set_xlabel("days ahead", fontsize=10.5); ax.set_ylabel("mean miss (kWh)", fontsize=10.5); ax.set_ylim(15.5, 26.8); ax.set_xticks([1, 3, 5, 7, 9, 11, 14]); fig.tight_layout()
```

This is not a law. With little data, 14 separate models have more variance than one. A comparison on 111 series of daily cash withdrawals (the NN5 competition) found that methods which predict all steps in one go did best. Test both ways on your data.

?check | Why do forecast errors usually grow with the horizon? | More can happen between the origin and the day that is forecast | Models always lose training rows with time | Later days have larger values | The computer rounds each step | 0 | Every day between the origin and the target brings its own surprises.

---
**What will you know in advance?** Sort every column into three groups:

| Group | Examples | How to use it |
|---|---|---|
| known for the future | weekday, holiday, planned offers, booked rooms | the value of the target day |
| forecast by others | temperature, rain | the forecast that you had at the origin |
| known only afterwards | sales, visitors, the real weather | only with a lag of h or more |

The middle group causes a quiet leak. History tables usually hold the **real** weather. On the day of your forecast you have only a weather forecast. A heating network predicts demand three days ahead:

```python
import numpy as np
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(6)
n = 700
temp = 8 - 10 * np.cos(2 * np.pi * np.arange(n) / 365)
extra = np.zeros(n)
for i in range(1, n): extra[i] = 0.75 * extra[i - 1] + rng.normal(0, 2.2)
temp = temp + extra                                             # real temperature
heat = 500 - 18 * temp + rng.normal(0, 15, n)                   # real demand, MWh
said = temp + rng.normal(0, 2, n)                               # weather forecast, 3 days old
def table(weather, t): return np.column_stack([heat[t - 3], temp[t - 3], weather[t]])
a, b = np.arange(3, 500), np.arange(500, n)
for name, train, test in [("real weather, tested on real weather    ", temp, temp),
                          ("real weather, used with the forecast    ", temp, said),
                          ("trained and used with weather forecasts ", said, said)]:
    model = LinearRegression().fit(table(train, a), heat[a])
    print(name, "| misses by", np.abs(heat[b] - model.predict(table(test, b))).mean().round(1))
none = LinearRegression().fit(table(temp, a)[:, :2], heat[a])
print("no weather for the target day             | misses by",
      np.abs(heat[b] - none.predict(table(temp, b)[:, :2])).mean().round(1))
```

The first line, 12.2, is a dream: it needs a perfect weather forecast. In use the same model misses by 29.8. Trained on old weather **forecasts**, it learns to trust them a little less and misses by 26.7. Weather still helps: without it the miss is 50.3.

!warn Store the forecasts, not only the truth | To train and test honestly, you need the weather forecast as it was at the origin. Start saving these today. Without them, report that your error is too good.

?check | A shop plans its price offers four weeks ahead and stores the plan. How may the column "offer on the target day" be used for a 2-week forecast? | Only with a lag of 14 days | Not at all, since it lies in the future | As it is, if it holds the plan and not later changes | Only after the offer has ended | 2 | The plan is known at the origin. If offers were changed later, the history must hold the plan as it was then.

!key Build each row as it was at the origin | Recursive or direct, no input may be newer than the origin, except what is truly known in advance. Judge each horizon on its own.

---
drill | steps

=== trust | A forecast you can plan with
Data Science lesson 13 introduced the rolling backtest: stand at a day in the past, forecast, move on. With a learning model, three points are new.

- **Train again at each step**, only with targets that were known at that time. For a horizon of 7 days, the last training row has its target at the origin, not after it.
- **Split by date, not by row.** In a table with many shops, all rows of the same dates go to the same side. Otherwise shop A's Friday teaches the model about shop B's Friday.
- **Tuning belongs to the past too.** Choose settings on earlier test weeks, and keep the last weeks for one final check (lesson 13).

scikit-learn's `TimeSeriesSplit(n_splits, test_size, gap)` makes such splits for a table that is sorted by time with **one row for each step**. `gap` leaves rows out between training and test.

Now the measure. MASE divides the MAE by the average change between seasons in the training data.

```anim MASE by hand, with a season of three days
a, b = np.array([10, 20, 30]), np.array([14, 22, 36]); r, f = np.array([16, 25, 33]), np.array([15, 24, 35])
F("Two seasons of three days are the training data.", T("training data"), P("season 1", a), P("season 2", b))
F("How much does a day differ from the same day one season before? 4, 2 and 6. The mean, 4, is the scale.", T("abs(season 2 - season 1).mean()"), P("changes", b - a, hl=np.ones(3, bool)), O("→"), P("scale", 4, hl=True))
F("The forecast for season 3 misses by 1, 1 and 2. The MAE is 1.33.", T("abs(real - forecast).mean()"), P("real", r), P("forecast", f), O("→"), P("misses", abs(r - f)))
F("MASE = 1.33 ÷ 4 = 0.33.", T("MAE / scale"), P("MASE", 0.33, mark=True))
F("Check the simple rule on the same days: 14, 22, 36. It misses by 2, 3 and 3: MAE 2.67, MASE 0.67.", T("abs(real - season 2).mean() / 4"), P("misses", abs(r - b)), O("→"), P("MASE of the rule", 0.67, hl=True))
F("So a MASE of 0.8 would lose here, although it is below 1. Compare with the rule on the same days.", T("same days, same scale"), P("model", 0.33, mark=True), P("rule", 0.67))
```

!formula MASE | `MASE = MAE on the test days ÷ scale`, where the scale is the mean of |yₜ − yₜ₋ₘ| over the training days, and m is the length of the season (7 for daily data with a weekly pattern).

Why this form? The unit cancels, so a large and a small shop count equally. The training data gives a scale that does not depend on the luck of the test days.

!warn Below 1 is not yet a win | The scale comes from the training days. If the test weeks are calm, even last week's value gets a MASE below 1. Put the simple rule into the same table.

?check | On the same test weeks, a model has a MASE of 0.85 and last week's value has 0.80. What do you say? | The model wins, because 0.85 is below 1 | The simple rule wins on these weeks | They cannot be compared | Both are worse than the training data | 1 | Both numbers have the same scale and the same days. The lower one is better.

---
Here is a complete backtest: 30 shops, 12 test weeks, and a line that is trained again before each week. Two simple rules run beside it.

```python
import numpy as np
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(12)
S, T = 30, 364
size = np.exp(rng.normal(4.5, 1, S))[:, None]
week = np.array([.85, .8, .9, 1, 1.15, 1.35, .95])[np.arange(T) % 7]
drift = np.exp(rng.normal(0, 0.025, (S, T)).cumsum(axis=1))
Y = (size * drift * week * np.exp(rng.normal(0, 0.1, (S, T)))).round()
def table(start):                                               # as in the topic before
    level = np.maximum(Y[:, start - 28:start].mean(axis=1, keepdims=True), 1)
    four = np.mean([Y[:, start - k:start - k + 7] for k in (7, 14, 21, 28)], axis=0)
    last = np.repeat(Y[:, start - 7:start].mean(axis=1, keepdims=True), 7, axis=1)
    X = np.stack([Y[:, start - 7:start], four, last], axis=2) / level[:, :, None]
    return X.reshape(-1, 3), (Y[:, start:start + 7] / level).ravel(), level, four
scale = np.abs(Y[:, 7:280] - Y[:, :273]).mean(axis=1, keepdims=True)
rows = []
for start in range(280, T, 7):
    old = [table(s) for s in range(28, start - 6, 7)]           # targets end before start
    model = LinearRegression().fit(np.vstack([o[0] for o in old]),
                                   np.concatenate([o[1] for o in old]))
    X, _, level, four = table(start)
    line = model.predict(X).reshape(S, 7) * level
    rows.append([(np.abs(Y[:, start:start + 7] - f) / scale).mean()
                 for f in (Y[:, start - 7:start], four, line)])
rows = np.array(rows)
print("MASE         last week   mean of 4   line")
for i in (0, 1, 2): print(f"week {i + 1:2}     ", *[f"{v:9.2f}" for v in rows[i]])
print("all 12 weeks ", *[f"{v:8.2f} " for v in rows.mean(axis=0)])
wins = int((rows[:, 2] < rows[:, :2].min(axis=1)).sum())
print("weeks in which the line beats both rules:", wins)
print(f"gain over the best rule: {1 - rows[:, 2].mean() / rows[:, :2].mean(axis=0).min():.1%}")
```

Report three things: the average, the number of weeks won, and the gain **over the best simple rule**, not over the worst. Here: a MASE of 0.88, better than both rules in 11 of 12 weeks, and GAIN below the mean of four weeks. Against last week's value alone the gain looks twice as large.

?check | In a backtest with 30 shops, a team keeps 20 shops for training and 10 shops for the test, on the same dates. What is the risk? | The model needs all 30 shops to start | Shared events of these dates, such as a hot week, are already known from the other shops | The test has too few days | There is none, because no shop is in both parts | 1 | In real use the dates of the test lie in the future for every shop. Split by date.

!real Bakeries and blood banks | What is thrown away and what is missing cost money or harm. A blood bank can take the backtest misses, count the days with too little stock under each rule, and show this number instead of a MASE.

---
A plan needs a range. The conformal rule of lesson 15 works with backtest misses: sort n misses, take the one at position (n + 1) × 0.8, rounded up, and go this far up and down. Use **separate misses for each horizon**.

For 9 misses of day 1, sorted 2, 3, 3, 5, 6, 8, 9, 11, 20, the position is 10 × 0.8 = 8, so the margin is 11.

The rule promised 80% under one condition: past and future misses are exchangeable. In a time series they often are not. Here the noise doubles on day 300, for example because a competitor opened next door. One range keeps its old margin. The other uses only the last 100 misses **and** adapts:

!formula Adaptive range | `asked = asked + g × (0.2 − miss)`, day by day. "asked" is the miss rate put into the conformal rule, 0.2 is the target miss rate, miss is 1 if the last value fell outside its range and 0 if not, and g is a small step such as 0.05.

Why this form? After a miss, "asked" falls by 0.04, and the next range is wider. After a hit it rises by 0.01. The two balance when one day in five is a miss. The idea comes from Isaac Gibbs and Emmanuel Candès (2021).

```python
import numpy as np
def margin(misses, rate):                          # conformal rule, lesson 15
    position = int(np.ceil(round((len(misses) + 1) * (1 - rate), 9)))
    return np.sort(misses)[position - 1] if position <= len(misses) else np.inf
rng = np.random.default_rng(1)
spread = np.where(np.arange(500) < 300, 10, 20)    # the noise doubles on day 300
miss = np.abs(rng.normal(0, spread))               # how far each forecast was off
fixed, asked, inside = margin(miss[:100], 0.2), 0.2, []
for t in range(100, 500):
    recent = miss[t - 100:t]
    hit = [miss[t] <= fixed, miss[t] <= margin(recent, 0.2),
           miss[t] <= margin(recent, min(max(asked, 0.01), 1))]
    inside.append(hit)
    asked = asked + 0.05 * (0.2 - (not hit[2]))
inside = np.array(inside)
print("coverage, promised 0.80      fixed   last 100   adaptive")
for name, a, b in [("before the change", 0, 200), ("first 50 days after", 200, 250),
                   ("later", 250, 400)]:
    print(f"{name:24}", *[f"{v:9.2f}" for v in inside[a:b].mean(axis=0)])
```

```figure After a break, the fixed range fails for good; the adaptive one recovers
def mg(m, r): p = int(np.ceil(round((len(m) + 1) * (1 - r), 9))); return np.sort(m)[p - 1] if p <= len(m) else np.inf
rng = np.random.default_rng(1); ms = np.abs(rng.normal(0, np.where(np.arange(500) < 300, 10, 20))); fx, al, A = mg(ms[:100], .2), .2, []
for t in range(100, 500): q = mg(ms[t - 100:t], min(max(al, .01), 1)); A.append([ms[t] <= fx, ms[t] <= q]); al += .05 * (.2 - (not A[-1][1]))
R = pd.DataFrame(np.array(A, float)).rolling(50).mean(); x = np.arange(100, 500); fig, ax = plt.subplots(figsize=(6.2, 3.5)); ax.axhline(.8, color="#16171B", lw=1, ls=":"); ax.axvline(300, color="#8A92A6", lw=1); ax.plot(x, R[0], color="#B42318", lw=2.2); ax.plot(x, R[1], color="#2F5BD3", lw=2.2); ax.set_ylim(.25, 1.0); ax.set_xlim(145, 502)
ax.text(152, .815, "promise", fontsize=9.5); ax.text(294, .3, "the noise doubles", fontsize=9.5, ha="right"); ax.text(498, .52, "fixed margin", color="#B42318", fontsize=10, ha="right"); ax.text(498, .91, "adaptive margin", color="#2F5BD3", fontsize=10, ha="right"); ax.set_xlabel("day", fontsize=10.5); ax.set_ylabel("coverage, last 50 days", fontsize=10.5); fig.tight_layout()
```

After the change, the fixed range contains fewer than half of the values. The adaptive range is slower than you would like in the first days, but it finds its way back. **No method knows about a break before it happens.** The promise is also only an average over many days, not a promise for Christmas.

?check | An 80% range has missed the real value on 6 of the last 10 days. What is the best reaction? | Nothing, because two misses in ten are normal | Report a coverage of 80%, since that is what the method promises | Widen the range now and look for a change in the data | Make the range narrower, so that it is more exact | 2 | Six misses instead of two are a warning. The margin comes from calmer days.

---
**Holidays.** A model that has seen Easter twice knows little about Easter. Give it a holiday column, let all shops learn the effect together (a global model has 60 shops × 2 Easters), and compare those days with last year's holiday, not with last week. Remember the week **after** a holiday: last week's value is then the wrong guide.

**Breaks.** A strike, a new road or a pandemic changes the level. Mark the strange weeks, so that they are not used as normal lags, and shorten the history if the old world does not return.

**When do you train again?** Retraining costs little for a line and much for a large model with checks. Two rules together work well:

| Signal, checked each week | What it may mean | Action |
|---|---|---|
| no signal, but the fixed date has come (for example monthly) | slow drift | retrain, backtest, then replace |
| nearly all misses have the same sign for two weeks | the level has moved | check the data first, then retrain |
| the model loses to last week's value four weeks in a row | the rule has changed | go back to the simple rule and search |
| coverage far below the promise | more noise than before | widen the range |

A new model must beat the running one on the same recent weeks before it replaces it. Keep the simple rule running beside the model: it is the cheapest alarm that you can have.

!real Transport | A bus company can compare each morning's forecast with the counted passengers. If the misses all point in one direction after a new timetable, it plans with last week's value until enough new weeks are known.

A sentence that a manager can use:

> "In the last 12 weeks the new forecast missed by GAIN less than our best simple rule, and it was better in 11 of 12 weeks. Plan with the range: it should hold on about four days in five. If the forecast loses to the simple rule four weeks in a row, we go back to the rule."

?check | For two weeks, 13 of 14 forecasts were too low. What do you check first? | The random seed of the model | Whether the learning rate is too small | The longest lag | Whether something changed in the data or in the shop | 3 | Misses with one sign mean a moved level. The reason may be a new product, or a till that reports differently.

!key Beat the rule, promise a range, watch both | Retrain at each step of the backtest, compare with the best simple rule on the same days, take ranges from misses at the same horizon, and go back to the simple rule when the model fails.

---
drill | trust

=== mistakes | Mistakes to watch for
- **Rolling without shifting.** The feature contains the target. Shift by the horizon first.
- **Shifting rows when days are missing.** Give each day a row before you create lags.
- **Lag 1 in a model for next week.** Lag k is allowed only if k is at least the horizon.
- **Raw levels in a tree model.** It cannot go beyond the past. Use differences or ratios.
- **One model for all shops without scaling.** The largest shops decide everything.
- **A level or scale from the whole series.** It contains the future.
- **Testing with the real weather.** Use the weather forecast that you had.
- **Comparing only with a weak rule.** Take the best simple rule, on the same days.
- **Trusting an 80% range after a break.** Measure the coverage every week.

=== summary | Summary
| Idea | Remember |
|---|---|
| lag feature | `y.shift(k)`, allowed if k ≥ horizon |
| rolling feature | `y.shift(h).rolling(w)`: shift first |
| trees and trend | predict the difference to a base, add it back |
| global model | one rule from many series, each divided by its level |
| new series | profile of similar series, level corrected day by day |
| recursive | one model, its own forecasts as input |
| direct | one model for each horizon, only known inputs |
| MASE | MAE ÷ mean seasonal change in training; compare with the rule |
| ranges | conformal margin for each horizon, adapted after misses |

**Interview questions.** *How do you use boosting for a time series?* I build one row for each day with lags, rolling means and calendar columns that were known at the origin, and I predict a difference or ratio to the recent level. *Why can a forest not follow a trend?* Its leaves hold means of training values. *What is a global model, and when does it help?* One model for many series; it helps most when each history is short. *Recursive or direct?* Recursive needs one model and passes its errors on; direct needs one for each horizon and uses only real values. I test both. *Your MASE is 0.9. Is the model good?* Only if the seasonal naive forecast is clearly worse on the same days. *Why can conformal ranges fail here?* They need exchangeable misses, and drift or a break destroys this. *When do you retrain?* On a fixed date, and earlier if the misses have one sign or the model loses to the simple rule.

---
**Exam practice.** Write first, then open the model answer.

?write | You forecast 3 days ahead. State which lags are allowed and write the pandas code for a mean of the last 7 known days. (short) | Lag k is allowed if k is at least 3, because only these values lie at or before the origin. The mean is y.shift(3).rolling(7).mean(): shift by the horizon first, then roll.

?write | Training data for a season of 2 days: 10, 30, 14, 36. Test: real 15, 33 and forecast 13, 34. Calculate the scale, the MAE and the MASE, and compare with seasonal naive. (short) | The seasonal changes are 4 and 6, so the scale is 5. The misses are 2 and 1, so the MAE is 1.5 and the MASE is 0.30. Seasonal naive forecasts 14 and 36 and misses by 1 and 3: MAE 2, MASE 0.40. The forecast is better on these two days, which is very little evidence.

?write | Explain why a random forest fails on growing sales and how you repair it. (short) | Each leaf predicts the mean of its training values, and the forest averages the leaves. So no forecast lies above the highest training value. Repair: train on the difference to a base known at the origin, such as the mean of the last four weeks, and add the base back. If the growth is a percentage, use the ratio.

?write | A new shop has a level guess of 300 that is worth 3 days. Its first two days, divided by the profile, give 240 and 210. Calculate the level and the forecast for a Saturday with profile 1.4. (short) | (3 × 300 + 240 + 210) ÷ (3 + 2) = 1,350 ÷ 5 = 270. The forecast for Saturday is 1.4 × 270 = 378.

?write | A chain with 80 shops wants daily forecasts for the next 7 days. Describe the table, the model and the backtest. (long) | Table: one row for each shop and day, with no missing dates. Columns: the same weekday of the last four weeks, the mean of the last known week, weekday, holidays, planned offers and the kind of shop. All lags are at least 7 days. Each shop's values are divided by the mean of its last 28 known days. Model: one global line first, then boosting on the scaled values. Backtest: at each of at least 12 past weeks, train only with targets before this week and forecast 7 days. Compare with last week's value and with the mean of four same weekdays, using MASE for each shop on the same days. Choose settings on earlier weeks and keep the last weeks for one final check. Recommend the model only if it is clearly better than the best simple rule, and give ranges from the misses.

?write | Explain how to build an 80% range for a forecast 5 days ahead, which assumption it needs, and what to do when the world changes. (long) | Run a rolling backtest and collect the absolute misses of the forecasts made 5 days ahead. Sort the n misses and take the one at position (n + 1) × 0.8, rounded up. The range is the forecast plus and minus this margin. It holds its promise if past and future misses are exchangeable: the order must carry no information. With drift, a new season or a break this is false. Then measure the coverage each week, use only recent misses, and adapt the asked miss rate: lower it after a miss and raise it slightly after a hit. No method reacts before the first misses, so known events such as holidays or a closing road must be handled by people. The coverage is an average over days and not a promise for one special day.

---
**Sources and further reading.** The data and examples are our own.

- Rob J Hyndman and George Athanasopoulos, *Forecasting: Principles and Practice*, 3rd edition, OTexts, section on forecast accuracy: [otexts.com](https://otexts.com/fpp3/accuracy.html). Scaled errors and MASE, with and without a season.
- scikit-learn developers, *Lagged features for time series forecasting*, example: [scikit-learn.org](https://scikit-learn.org/1.6/auto_examples/applications/plot_time_series_lagged_features.html). Lags, shift before rolling, `TimeSeriesSplit` with a gap, quantile models.
- Spyros Makridakis, Evangelos Spiliotis and Vassilios Assimakopoulos, *The M5 Accuracy competition: Results, findings and conclusions*, preprint of October 2020: [columbia.edu](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf). The numbers about the winner and the benchmarks.
- Souhaib Ben Taieb, Gianluca Bontempi, Amir Atiya and Antti Sorjamaa, *A review and comparison of strategies for multi-step ahead time series forecasting based on the NN5 forecasting competition*, arXiv, 2011: [arxiv.org](https://arxiv.org/abs/1108.3259). Strategies for several steps.
- Isaac Gibbs and Emmanuel Candès, *Adaptive Conformal Inference Under Distribution Shift*, arXiv, 2021: [arxiv.org](https://arxiv.org/abs/2106.00170). The adaptive range.
- Abdul Fatir Ansari and others, *Chronos-2: From Univariate to Universal Forecasting*, arXiv, October 2025: [arxiv.org](https://arxiv.org/abs/2510.15821). A pretrained model for forecasting.
- Iman Kohyarnejadfard and Vance Reavie, *Cost-Aware Benchmarking of Local, Global, and Foundation Models for Time Series Forecasting*, preprint, December 2026: [arxiv.org](https://arxiv.org/pdf/2612.08361). The comparison of 17 methods.

**A paper to read now.** Pablo Montero-Manso and Rob J Hyndman, *Principles and Algorithms for Forecasting Groups of Time Series: Locality and Globality*, arXiv, 2020, revised 2021: [arxiv.org](https://arxiv.org/abs/2008.00444). A preprint, free to read.

- **Why it matters:** it explains with theory and experiments why one model for many series can work, even if the series are not similar.
- **Three words to know first:** *local* and *global* mean what they mean in this lesson. *Generalisation bound* is a limit for how much worse a model can be on new data than on its training data; lesson 24 explains it.
- **How to read it:** read the abstract and the introduction, and write down what a global model does **not** need. Jump over the proofs at first. Then look at the experiments and ask: which simple global model did well, and how many parameters did it save?

=== exam | Forecasting exam
You have studied every part of this lesson. To finish the topic, pass both exams with **80% or more**.

- **Exam 1** uses the kind of questions you choose: multiple choice, coding or both, and how many.
- **Exam 2** is a coding exam: five real-world tasks that you solve by writing code.

You have three tries at each exam. If you do not pass in three tries, the exam locks for three hours: use that time to go back over the topics where you lost marks. Every exam is new: the questions are built fresh each time, with new data and new situations.

exam | topic

=== project | Mini project: a forecaster that must beat last week
A chain of shops orders on Sunday evening for the next seven days. Its present rule is last week's value. Build a forecaster that learns from all shops together, and let it prove that it deserves the place of the rule. Use NumPy only.

**The data.** `raw` is a 2-D array with one row for each shop and one column for each day, in date order. The values are sales of 0 or more, and `np.nan` means "not recorded". The starter contains a finished function `clean(raw)`, which fills a missing day with the value of 7 days before. `Y` always means a cleaned array. A second finished function, `active(Y, start)`, tells for each shop whether it sold something in each of the four weeks before `start`. New and closed shops did not, and their ratios would ruin the line. `start` is the column number of the first day to forecast; the forecast covers the columns `start` to `start + 6`. Do not round anything except in rule 6.

1. `table(Y, start)`: a tuple `(X, level)`. `level` has one value for each shop: the mean of the 28 days before `start`, but at least 1. `X` has the shape (shops, 7, 4). For each shop and each forecast day, the four columns are: the number 1; the value of the same weekday last week; the mean of the last four same weekdays; the mean of the last 7 days before `start`. The last three are divided by the level of the shop.
2. `fit(Y, starts)`: the four weights of a least-squares line, as an array. Use the tables of all weeks in `starts`, and as targets the real sales of these weeks divided by `level`. In each week, use only the active shops. The column of ones is the intercept, so add no other. Raise a `ValueError` if `starts` is empty, if a start is below 28, if a week goes past the last column of `Y`, or if there is no active shop in any week.
3. `forecast(Y, weights, start)`: an array (shops, 7) of forecasts in units of sales. Values below 0 become 0.
4. `backtest(raw, starts)`: a dictionary with the keys `"last week"`, `"four weeks"` (the mean of the last four same weekdays) and `"model"`, in this order. Each value is a list with one error for each test week in `starts`. Clean the data first. For a test week at `start`, train on the weeks `start - 7`, `start - 14` and so on, down to 28. The error of a shop is its mean absolute miss on the days of the test week that were **recorded** in `raw`, divided by its scale. The scale is the mean absolute change to 7 days before, over all cleaned days before `start`. The error of the week is the mean over the shops. Leave out shops with scale 0, shops that are not active, and shops without a recorded day in this week. If no shop is left, raise a `ValueError`; `fit` already raises one if there is no training week.
5. `margin(misses, promise=0.8)`: the margin of a conformal range, as a float. Ignore the signs and any `np.nan`. If there are too few misses for the promise, return `float("inf")`.
6. `verdict(errors, min_gain=0.05)`: one sentence about the dictionary from rule 4. First choose the simple rule with the lower mean error (`"last week"` if they are equal). If its mean is 0, return `"Keep the simple rule: it makes no errors."` Otherwise calculate change = mean error of the model ÷ mean error of the rule − 1, and count the weeks in which the model is strictly better than this rule. The sentence starts with:
   `"Use the model"` if the change is −`min_gain` or lower **and** the model is better in at least three quarters of the weeks;
   `"Do not use the model"` if the change is above 0;
   `"Keep the simple rule"` in all other cases.
   Then it goes on like this, with the change in percent, its sign and one decimal: `"Use the model: the error of the model differs by -8.8% from the rule 'four weeks', and it is better in 3 of 4 weeks."`

**Your decision.** How large must `min_gain` be, and how many test weeks do you want, before a real chain should change its rule? Choose both and give your reason in two sentences: think of the work to run a model and of the cost of a wrong order. No test checks this.

Then use your functions on a table of your own and write three sentences: what you found, what you recommend, what could go wrong.

project | forecaster
