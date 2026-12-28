# Topic 4: Time series forecasting

## What you will learn

By the end of this topic you can:

- turn one long series into input windows and targets, for any horizon
- split a series over time so that no future value reaches the model
- build naive, seasonal naive and drift forecasts, and judge a network against them with MASE
- train a GRU that predicts several steps at once, and compare it with a linear model
- run a rolling test with several forecast origins
- explain why a network with low error in the notebook may fail next month

**What you need first:** GRU layers from Topic 3, training with validation data from Module 3, and overfitting from Module 4.

## The idea in plain words

A **time series** is a list of values in time order: sales per day, patients per hour, carbon dioxide per month. Forecasting means saying what the next values will be, using only the values you have today.

**An everyday comparison.** You want to know how full the bus will be next Tuesday at 8. The laziest answer is "as full as it is now". A better lazy answer is "as full as last Tuesday at 8". It costs nothing, and it is often hard to beat. A network must earn its place by doing better than that.

**Where the comparison stops being true.** You would notice roadworks or a holiday and change your guess. A model that sees only past values cannot. It assumes that the patterns of the past continue.

Two things make forecasting different from the tasks so far. The examples are **not independent**, because today is similar to yesterday. And the model is always used on a **later** period than the one it learned from, so the data may have moved on.

## Formal definition

:::definition Time series
A **time series** is a sequence of values y₁, y₂, …, y_T recorded in time order, usually at equal intervals.
:::

:::definition Forecast origin and horizon
The **forecast origin** is the last moment whose value is known when the forecast is made. The **horizon** *H* is the number of steps that must be predicted after it. The forecast for step *h*, made with data up to time *t*, is written ŷₜ₊ₕ|ₜ.
:::

:::definition Input window
The **input window** (or lookback window) of length *L* is the block of the last *L* known values, yₜ₋ₗ₊₁ to yₜ, that the model receives.
:::

:::formula The four simple forecasts [S651]
- **Mean:** ŷₜ₊ₕ|ₜ = (y₁ + … + yₜ) / t
- **Naive:** ŷₜ₊ₕ|ₜ = yₜ
- **Seasonal naive:** ŷₜ₊ₕ|ₜ = the last known value from the same season
- **Drift:** ŷₜ₊ₕ|ₜ = yₜ + h · (yₜ − y₁) / (t − 1)

*t* is the forecast origin, *h* the step ahead, and *m* the **seasonal period**: how many steps one full cycle takes. For daily data with a weekly pattern, m = 7.
:::

:::formula MAE and seasonal MASE [S652]
**MAE = mean of |y − ŷ|** over all forecasts

**MASE = MAE / Q**, with **Q = mean of |yₜ − yₜ₋ₘ|** over the training data

- y, ŷ: true value and forecast
- Q: the average error of the one-season-back forecast inside the training data
- *m*: the seasonal period
:::

A MASE below 1 means that the forecasts are better than the average seasonal naive forecast on the **training** data. Above 1 they are worse [S652]. MASE has no unit, so you can compare series of different sizes.

## How it works

### Windows and horizons

A network needs many examples, but you have only one series. The solution is to cut it into overlapping pieces. Each piece has an input window of *L* values and a target of *H* values.

![Four rows of eleven squares, one row for each window. In row one, squares 1 to 5 are the input and squares 6 and 7 the target. In each lower row both blocks move one square to the right. A dashed line marks the forecast origin between input and target.](images/topic-4-windows.svg)

*What to notice: each new window moves one step to the right, so neighbouring windows share almost all their values.*

:::formula Number of windows
**n = T − L − H + 1**

- *T*: length of the series, *L*: input length, *H*: horizon
- One window starts at each step, and the last target must still fit
:::

A series of 1,100 days with L = 28 and H = 7 gives 1,100 − 28 − 7 + 1 = **1,066** windows. They are far from 1,066 independent examples. Two neighbours share 27 of 28 inputs and 6 of 7 targets.

**Choosing L.** The window should cover at least one full season, or the model cannot see the pattern. Longer windows bring more information, but also more parameters or longer training through time.

**Choosing H.** The horizon comes from the decision, not from the data. If a nurse rota is made two weeks ahead, a forecast for tomorrow is of little use.

**Predicting several steps.** There are two basic ways:

| Strategy | How it works | Strength | Weakness |
|---|---|---|---|
| Recursive | Predict one step, put it into the window, repeat | One small model for any horizon | From step 2 on, it reads its own forecasts as if they were facts |
| Multiple output (direct) | One output for each of the *H* steps | Never reads its own forecasts | The horizon is fixed before training |

In a comparison on the series of the NN5 competition, strategies with multiple outputs did best [S654]. That is one benchmark, not a law. You will compare both ways in the code.

### Honest testing over time

In Module 3 you shuffled the data before splitting it. For a time series this is a serious mistake. A shuffled test window from Wednesday sits between training windows from Tuesday and Thursday. Its answers are already in their targets.

![Three bands with time on the horizontal axis. In the first, blue training blocks and orange test blocks are mixed at random. In the second, training comes first, then a small grey gap, then the test part. In the third, four rows show a training part that grows from row to row, each followed by a test block that lies later.](images/topic-4-splits.svg)

*What to notice: in the lower two schemes, every test block lies to the right of its training data. In the first, they are mixed.*

The rules of an honest test:

1. **Order.** Train on the oldest part, choose settings on a later part, test on the newest part.
2. **Gap.** A training target may not reach into the test period. With one window per step, H − 1 windows at each border must go.
3. **Every calculation counts.** Means, scales and filled-in values must come from the training period only.
4. **Known at the origin.** An input may be used only if you would really have it at that moment. Tomorrow's measured temperature is not available today. Tomorrow's weekday is.

How much does shuffling flatter a model? The next graph shows ten made-up series of bike hires. For each, a random forest was judged twice: with a random split and with a split over time. Each estimate was then compared with the error of the same model on a later period.

![Dot plot for ten made-up series. The horizontal axis is the estimated error and the vertical axis the real error later. The orange dots of the random split all promise an error of 12 to 15, but the real errors range from 13 to 129, and eight of ten lie above the diagonal. The blue squares of the time split promise 13 to 82, and five of ten lie above the diagonal.](images/topic-4-leak.svg)

*What to notice: a point above the line means that reality was worse than the promise. The random split promises 12 to 15 every time, whatever happens later. The time split gives a warning for some of the hard series, though not for all.*

The time split is honest, but it is not a crystal ball. In some of the series, the level later moved to values never seen before. A forest cannot predict beyond the values it was trained on [S674], and one test period may not reveal this.

**One test period is one opinion.** A model may be lucky in a quiet month. A **rolling origin** repeats the test: train up to one date, forecast, move the date forward, and repeat. Every training set contains only values from before its test values, and the errors are averaged [S653]. In practice this is called a **backtest**.

:::definition Rolling-origin evaluation
**Rolling-origin evaluation** (time series cross-validation) tests a method on several test sets in time order. For each one, the model is trained only on data that comes before it, and the errors are averaged over all of them.
:::

### Strong simple baselines

A textbook on forecasting is strict on this point: a new method that does not beat the simple ones is not worth considering [S651]. History shows why the rule is needed.

- In the M4 competition, six pure machine learning methods took part. None beat the benchmark that combined simple statistical methods, and only one beat the seasonally adjusted naive forecast. The winner was a **hybrid** of statistics and machine learning [S655].
- In 2022, a study compared very simple one-layer linear models with a family of large modern networks on nine real datasets. The linear models won in every case [S656].

So test in this order: naive, seasonal naive, a linear model on the window, and only then a recurrent network. Every level must pay for its extra work.

**When can a network win?** Mostly when many related series share one model, when many extra inputs matter, or when the pattern is clearly not linear. DeepAR, a recurrent network from Amazon, was trained on large groups of related series at once, up to about 500,000, instead of one at a time [S657].

**Work with changes, not levels.** A network trained on values from 300 to 350 has never seen 370. Its output for such inputs can be far off. A simple cure is to subtract the last value of each window from its input and target, and to add it back to the forecast. A linear model with this step did clearly better on data whose level had moved [S656]. The model then learns "how much more or less than now".

**The right error measure.** MAE keeps the unit of the data. RMSE punishes large misses more. The percentage error MAPE looks friendly, but it breaks when true values are zero or near zero, and it makes no sense for units without a true zero, such as degrees Celsius [S652].

## Examples

:::example 1. Simple: counting windows
A shop has 52 weekly values. With L = 8 and H = 4 there are 52 − 8 − 4 + 1 = **41** windows. With L = 26 and H = 26 there is only 1. A yearly pattern cannot be learned from one year of data.
:::

:::example 2. By hand: which baseline wins?
Quarterly sales for two years (made up): 10, 14, 8, 20, 12, 16, 10, 22. The next four quarters turn out to be 15, 17, 12, 25.

- **Naive** says 22 four times. Errors: 7, 5, 10, 3. MAE = 25 / 4 = **6.25**.
- **Seasonal naive** repeats 12, 16, 10, 22. Errors: 3, 1, 2, 3. MAE = 9 / 4 = **2.25**.
- **Drift** adds (22 − 10) / 7 = 1.71 at every step: 23.7, 25.4, 27.1, 28.9. Errors: 8.7, 8.4, 15.1, 3.9. MAE ≈ **9.0**.
- **Seasonal naive plus yearly growth.** Every quarter grew by 2, so it says 14, 18, 12, 24. Errors: 1, 1, 0, 1. MAE = 3 / 4 = **0.75**.

The scale Q is the mean of |12 − 10|, |16 − 14|, |10 − 8|, |22 − 20|, which is 2. So the MASE is 3.13 for naive, 1.13 for seasonal naive and 0.38 for the last one. Drift does worst, because it takes the step from a weak quarter to a strong one for growth.
:::

:::example 3. Realistic: the leaking scaler
A team predicts power use. Before splitting, it scales the whole series with the mean and maximum of all the data. The maximum happened in the test period. The scaled training data now carry a hint about how high the values will climb. In real use this hint does not exist. The fix is one line: compute the scale on the training part.
:::

:::example 4. Realistic: when is a value really known?
A clinic wants to forecast visits for tomorrow, every day at noon. The table says that yesterday's total is final. In truth, late entries arrive for three days. In the notebook the model uses the corrected totals. In the clinic it would receive incomplete ones. An honest test must use the values as they stood at each origin.
:::

## Real-world use

:::realworld Medicine: patients in the emergency department
Researchers forecast daily arrivals at two London hospitals 1, 3 and 7 days ahead, with data from 2011 to 2018. They tested with a rolling origin over the last 730 days. Linear models often did as well as the machine learning methods or better. For one day ahead, a typical error was about 14 patients, or 7%, at the larger department [S658].
:::

:::realworld Business: stock in a warehouse
A large seller must have the right number of each product in the right place. DeepAR was made for this case. It gives a range of possible demands instead of one number, because running out and overstocking have different costs [S657].
:::

:::realworld Finance: the naive forecast is hard to beat
For many economic and financial series the naive forecast works remarkably well. If prices move as a random walk, it is even the best possible forecast [S651]. Be suspicious when a network seems to predict prices: a graph that hugs the true curve one step late is just the naive forecast.
:::

:::realworld Research: carbon dioxide in the air
Air samples from Mauna Loa in Hawaii show carbon dioxide since 1958 [S659]. The series has a steady rise and a yearly wave. In the small project you will forecast it.
:::

## Code

The code ran with PyTorch 2.16, scikit-learn 1.9 and statsmodels 0.15 on a normal processor. The bike hires are **made up**: a level that wanders at random, a weekly pattern and noise.

### A made-up series and its windows

```python
import numpy as np

def bike_hires(days=1100, seed=2):
    rng = np.random.default_rng(seed)
    weekday = 1.5 * np.array([0, 5, 8, 6, 12, -14, -24])
    level = 400 + np.cumsum(rng.normal(0, 6, days))
    return level + weekday[np.arange(days) % 7] + rng.normal(0, 6, days)

y = bike_hires()
print("days:", len(y), " lowest:", y.min().round(), " highest:", y.max().round())
print("first week:", y[:7].round())
```

Output:

```text
days: 1100  lowest: 121.0  highest: 451.0
first week: [407. 414. 405. 393. 407. 369. 358.]
```

```python
def make_windows(y, L, H):
    origins = np.arange(L, len(y) - H + 1)
    X = np.stack([y[o - L:o] for o in origins])
    Y = np.stack([y[o:o + H] for o in origins])
    return X, Y, origins

X, Y, origins = make_windows(np.arange(8), L=3, H=2)
print(X.shape, Y.shape)
for a, b, o in zip(X, Y, origins):
    print("start of target:", o, " input", a, " target", b)
```

Output:

```text
(4, 3) (4, 2)
start of target: 3  input [0 1 2]  target [3 4]
start of target: 4  input [1 2 3]  target [4 5]
start of target: 5  input [2 3 4]  target [5 6]
start of target: 6  input [3 4 5]  target [6 7]
```

- `origins` holds the position of the first target value. The input ends just before it.
- `y[o - L:o]` leaves out position `o`, so input and target never overlap.

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `L` | Input length | must be given | More history for each forecast, but fewer windows |
| `H` | Horizon | must be given | More steps predicted, and later steps are harder |

### Splitting over time

```python
H, m = 7, 7
first_val, first_test = 750, 900
X, Y, origins = make_windows(y, L=28, H=H)
train = origins + H <= first_val
val = (origins >= first_val) & (origins + H <= first_test)
test = origins >= first_test
print("windows:", train.sum(), val.sum(), test.sum(),
      " dropped:", len(X) - (train | val | test).sum())
```

Output:

```text
windows: 716 144 194  dropped: 12
```

Two borders with H − 1 = 6 windows each make 12 dropped windows. Their targets lie partly on both sides. The **inputs** of the first test windows may reach back into earlier days. That is allowed, because those days are known at the origin.

### The baselines

```python
def naive(X, H):
    return np.repeat(X[:, -1:], H, axis=1)

def seasonal_naive(X, H, m):
    return X[:, -m:][:, np.arange(H) % m]

def drift(X, H):
    slope = (X[:, -1:] - X[:, :1]) / (X.shape[1] - 1)
    return X[:, -1:] + slope * np.arange(1, H + 1)

def mae(Y, P):
    return np.abs(Y - P).mean()

scale = np.abs(y[m:first_val] - y[:first_val - m]).mean()
print(f"scale for MASE: {scale:.2f}")
base = {"mean of window": np.repeat(X.mean(1, keepdims=True), H, axis=1), "naive": naive(X, H),
        "drift": drift(X, H), "seasonal naive": seasonal_naive(X, H, m)}
for name, P in base.items():
    e = mae(Y[val], P[val])
    rmse = np.sqrt(((Y[val] - P[val]) ** 2).mean())
    print(f"{name:15s} MAE {e:5.1f}  RMSE {rmse:5.1f}  MASE {e / scale:.2f}")
```

Output:

```text
scale for MASE: 13.72
mean of window  MAE  20.7  RMSE  25.5  MASE 1.51
naive           MAE  23.2  RMSE  28.8  MASE 1.69
drift           MAE  24.7  RMSE  30.5  MASE 1.80
seasonal naive  MAE  13.6  RMSE  17.0  MASE 0.99
```

- `X[:, -1:]` keeps two axes. `X[:, -1]` would have shape (n,) and could broadcast in the wrong way.
- `np.arange(H) % m` starts the week again if the horizon is longer than one season.
- Here the mean and the drift are computed inside the 28-day window, not from the whole past.

The weekly pattern matters most: seasonal naive cuts the error of the plain naive forecast from 23.2 to **13.6** hires. This is the number to beat.

### What a random split hides

```python
from sklearn.ensemble import RandomForestRegressor

dev = origins + H <= first_test
Xd, Yd = X[dev], Y[dev]
n = len(Xd)
cut = int(0.8 * n)
order = np.random.default_rng(1).permutation(n)
splits = {"random split": (order[:cut], order[cut:]),
          "split by time": (np.arange(cut - (H - 1)), np.arange(cut, n))}
for name, (a, b) in splits.items():
    forest = RandomForestRegressor(60, max_features=0.4, random_state=0).fit(Xd[a], Yd[a])
    print(f"{name:14s} estimated MAE {mae(Yd[b], forest.predict(Xd[b])):5.1f}"
          f"   real MAE later {mae(Y[test], forest.predict(X[test])):5.1f}")
print(f"seasonal naive later: {mae(Y[test], base['seasonal naive'][test]):.1f}")
```

Output:

```text
random split   estimated MAE  12.4   real MAE later  15.4
split by time  estimated MAE  15.7   real MAE later  14.8
seasonal naive later: 14.1
```

The random split promises 12.4, which would beat the seasonal naive forecast. Later, the same model makes an error of 15.4 and loses to it. The split by time warned us with 15.7. We looked at the test period here only to show the effect. From now on it stays closed until the end.

### A GRU that predicts seven days

```python
import torch
from torch import nn
torch.set_num_threads(1)

class Forecaster(nn.Module):
    def __init__(self, hidden, H):
        super().__init__()
        self.rnn = nn.GRU(input_size=1, hidden_size=hidden, batch_first=True)
        self.out = nn.Linear(hidden, H)

    def forward(self, x):                      # x: (batch, L)
        _, last = self.rnn(x.unsqueeze(-1))    # last: (1, batch, hidden)
        return self.out(last[-1])              # (batch, H)

def fit(Xa, Ya, Xv, Yv, hidden=32, epochs=25, lr=0.01, relative=True, seed=0):
    torch.manual_seed(seed)
    ref = (lambda X: X[:, -1:]) if relative else (lambda X: Xa.mean())
    s = (Xa - ref(Xa)).std()
    ten = lambda A: torch.tensor(A / s, dtype=torch.float32)
    model = Forecaster(hidden, Ya.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    xa, ya, xv, yv = ten(Xa - ref(Xa)), ten(Ya - ref(Xa)), ten(Xv - ref(Xv)), ten(Yv - ref(Xv))
    best = float("inf")
    for epoch in range(epochs):
        for i in torch.randperm(len(xa)).split(64):
            loss = nn.functional.mse_loss(model(xa[i]), ya[i])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            v = nn.functional.l1_loss(model(xv), yv).item()
        if v < best:
            best, keep = v, {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(keep)

    def predict(X):
        with torch.no_grad():
            return model(ten(X - ref(X))).numpy() * s + ref(X)
    return predict

gru = fit(X[train], Y[train], X[val], Y[val])
print(f"GRU, validation: {mae(Y[val], gru(X[val])):.1f}")
```

Output:

```text
GRU, validation: 10.6
```

- `unsqueeze(-1)` adds the feature axis. A GRU expects (batch, steps, features) when `batch_first=True` [S627].
- The linear layer has *H* outputs, so all seven days come out at once.
- `ref` is subtracted before the network and added back after it. The scale `s` comes from the training windows only.
- Shuffling the **training** windows inside an epoch is fine. The split over time already happened.
- The state with the best validation error is kept, as in Module 4.

| Setting | Meaning | Default here | What changes |
|---|---|---|---|
| `hidden` | Size of the GRU state | 32 | More capacity, slower, more overfitting |
| `epochs` | Passes over the training windows | 25 | The best one is kept, so too many mostly cost time |
| `lr` | Learning rate | 0.01 | Too high is unstable, too low is slow |
| `relative` | Subtract the last value of each window | True | False uses the raw level; the project shows the danger |

### A linear model as a rival, and the effect of L

```python
from sklearn.linear_model import Ridge

def fit_ridge(Xa, Ya, alpha=1.0):
    r = Ridge(alpha=alpha).fit(Xa - Xa[:, -1:], Ya - Xa[:, -1:])
    return lambda X: r.predict(X - X[:, -1:]).reshape(len(X), -1) + X[:, -1:]

for L in (3, 7, 14, 28, 56):
    x, t, o = make_windows(y, L, H)
    a, b = (o >= 56) & (o + H <= first_val), (o >= first_val) & (o + H <= first_test)
    e_ridge = mae(t[b], fit_ridge(x[a], t[a])(x[b]))
    e_gru = mae(t[b], fit(x[a], t[a], x[b], t[b])(x[b]))
    print(f"L = {L:2d}   ridge {e_ridge:5.1f}   GRU {e_gru:5.1f}")
```

Output:

```text
L =  3   ridge  18.1   GRU  14.5
L =  7   ridge  13.2   GRU  11.1
L = 14   ridge  12.2   GRU  10.8
L = 28   ridge  11.5   GRU  10.8
L = 56   ridge  11.4   GRU  10.8
```

**Ridge** is linear regression with an L2 penalty of strength `alpha`. The condition `o >= 56` gives all window lengths the same training targets, so the comparison is fair.

With L = 3 the models cannot see a full week, and both do worse than seasonal naive. From L = 7 on they beat it. After L = 14 the GRU gains nothing more, while ridge still improves a little.

### Recursive or direct?

```python
one_step = fit_ridge(X[train], Y[train][:, :1])
direct = fit_ridge(X[train], Y[train])

def recursive(X, H):
    w = X.copy()
    for _ in range(H):
        w = np.hstack([w, one_step(w[:, -28:])])
    return w[:, -H:]

for name, P in (("recursive", recursive(X[val], H)), ("direct", direct(X[val]))):
    print(f"{name:10s} MAE {mae(Y[val], P):.2f}   by day:", np.abs(Y[val] - P).mean(0).round(1))
```

Output:

```text
recursive  MAE 11.48   by day: [ 8.9 10.4 11.  11.8 12.3 12.9 13. ]
direct     MAE 11.33   by day: [ 8.9 10.3 10.8 11.6 12.  12.7 13. ]
```

On day 1 both are the same model. Later the direct one is slightly better here. The gap is small, so do not expect it on every series. Both show the usual picture: the error grows with the distance.

### A rolling test with `TimeSeriesSplit`

```python
from sklearn.model_selection import TimeSeriesSplit

for s in (TimeSeriesSplit(n_splits=3), TimeSeriesSplit(n_splits=3, gap=2),
          TimeSeriesSplit(n_splits=3, max_train_size=4, test_size=2)):
    print(s)
    for a, b in s.split(np.arange(16)):
        print("   train", a[0], "to", a[-1], "  test", b[0], "to", b[-1])
```

Output:

```text
TimeSeriesSplit(gap=0, max_train_size=None, n_splits=3, test_size=None)
   train 0 to 3   test 4 to 7
   train 0 to 7   test 8 to 11
   train 0 to 11   test 12 to 15
TimeSeriesSplit(gap=2, max_train_size=None, n_splits=3, test_size=None)
   train 0 to 1   test 4 to 7
   train 0 to 5   test 8 to 11
   train 0 to 9   test 12 to 15
TimeSeriesSplit(gap=0, max_train_size=4, n_splits=3, test_size=2)
   train 6 to 9   test 10 to 11
   train 8 to 11   test 12 to 13
   train 10 to 13   test 14 to 15
```

| Setting | Meaning | Default | What changes |
|---|---|---|---|
| `n_splits` | Number of test blocks | 5 | More origins, more training runs |
| `gap` | Samples left out before each test block | 0 | For overlapping windows use H − 1 |
| `test_size` | Samples in each test block | n // (n_splits + 1) | Shorter or longer test blocks |
| `max_train_size` | Largest training set | None: no limit | With a number, old data drop out, as for a series that changes its behaviour |

These meanings come from the documentation of the class [S661]. Now a backtest on our windows, without the test period:

```python
cv = TimeSeriesSplit(n_splits=5, gap=H - 1, test_size=100)
for a, b in cv.split(Xd):
    r = mae(Yd[b], fit_ridge(Xd[a], Yd[a])(Xd[b]))
    s = mae(Yd[b], seasonal_naive(Xd[b], H, m))
    print(f"train on {len(a)} windows   ridge {r:.1f}   seasonal naive {s:.1f}")
```

Output:

```text
train on 360 windows   ridge 12.7   seasonal naive 15.5
train on 460 windows   ridge 10.9   seasonal naive 13.6
train on 560 windows   ridge 11.6   seasonal naive 13.1
train on 660 windows   ridge 11.8   seasonal naive 15.1
train on 760 windows   ridge 11.3   seasonal naive 13.6
```

Ridge wins in all five periods. That is much stronger evidence than one win. Notice also how much the numbers move from period to period, although the method is the same.

### The final test, opened once

```python
for name, P in (("naive", base["naive"]), ("seasonal naive", base["seasonal naive"]),
                ("ridge", direct(X)), ("GRU", gru(X))):
    e = np.abs(Y[test] - P[test])
    print(f"{name:15s} MAE {e.mean():.1f}  MASE {e.mean() / scale:.2f}  by day:", e.mean(0).round(1))
```

Output:

```text
naive           MAE 24.1  MASE 1.75  by day: [18.6 27.5 29.4 29.2 28.  21.8 14. ]
seasonal naive  MAE 14.1  MASE 1.03  by day: [14.2 14.2 14.1 14.  14.  13.9 14. ]
ridge           MAE 11.6  MASE 0.84  by day: [ 8.8 10.1 10.9 11.6 12.4 13.4 13.9]
GRU             MAE 11.4  MASE 0.83  by day: [ 8.4  9.6 11.1 11.7 12.1 13.4 13.7]
```

![Line graph of the mean absolute error for each of the seven days ahead. The naive forecast rises to about 29 and falls back to 14 on day 7. Seasonal naive stays flat at about 14. Ridge and GRU lie close together, rise from under 9 on day 1 to almost 14 on day 7, and stay below seasonal naive.](images/topic-4-horizon.svg)

*What to notice: the learned models help most for tomorrow. Seven days ahead, almost nothing of their lead is left.*

On day 7 the naive forecast is suddenly good, because seven days ago was the same weekday. GRU and ridge differ by 0.2 hires. With one test period of a noisy series, that is no reason to prefer the GRU. Ridge trains in a fraction of a second and is easier to check.

### Common errors and how to fix them

```python
rnn = nn.GRU(input_size=1, hidden_size=4, batch_first=True)
rnn(torch.randn(16, 28))  # error
```

Output:

```text
RuntimeError: input.size(-1) must be equal to input_size. Expected 1, got 28
```

A tensor with two axes is read as **one** sequence with 28 features. Add the feature axis:

```python
out, last = rnn(torch.randn(16, 28).unsqueeze(-1))
print(out.shape, last.shape)
```

Output:

```text
torch.Size([16, 28, 4]) torch.Size([1, 16, 4])
```

```python
TimeSeriesSplit(n_splits=5, test_size=4).split(np.arange(20)).__next__()  # error
```

Output:

```text
ValueError: Too many splits=5 for number of samples=20 with test_size=4 and gap=0.
```

Five test blocks of 4 need all 20 samples, and nothing is left for training. Use fewer splits or smaller blocks.

The third error gives **no message**: a wrong shape that broadcasts.

```python
truth = np.array([10.0, 20.0, 30.0])            # shape (3,)
model_output = np.array([[10.0], [20.0], [30.0]])  # shape (3, 1)
print("wrong:", np.abs(truth - model_output).mean().round(2), " shape:", (truth - model_output).shape)
print("right:", np.abs(truth - model_output[:, 0]).mean())
```

Output:

```text
wrong: 8.89  shape: (3, 3)
right: 0.0
```

The forecast is perfect, but the first line reports an error of 8.89. Check that both shapes are equal before you compute an error.

### Practice examples

**Practice 1.** How many windows has a series of 365 days with L = 30 and H = 14? Check the formula with code.

```python
x, t, o = make_windows(np.zeros(365), 30, 14)
print(len(x), 365 - 30 - 14 + 1)
```

Output:

```text
322 322
```

**Practice 2.** Redo Example 2 in code.

```python
q = np.array([[10, 14, 8, 20, 12, 16, 10, 22.0]])
truth = np.array([[15, 17, 12, 25.0]])
grown = seasonal_naive(q, 4, 4) + (q[:, -4:].mean() - q[:, :4].mean())
for name, P in (("naive", naive(q, 4)), ("seasonal", seasonal_naive(q, 4, 4)),
                ("drift", drift(q, 4)), ("seasonal + growth", grown)):
    print(f"{name:18s} {mae(truth, P):.2f}")
```

Output:

```text
naive              6.25
seasonal           2.25
drift              9.04
seasonal + growth  0.75
```

**Practice 3.** Which baseline wins on a random walk?

```python
walk = np.cumsum(np.random.default_rng(5).normal(size=5000))
wx, wt, _ = make_windows(walk, 28, 7)
for name, P in (("naive", naive(wx, 7)), ("seasonal", seasonal_naive(wx, 7, 7)), ("drift", drift(wx, 7))):
    print(f"{name:9s} {mae(wt, P):.2f}")
```

Output:

```text
naive     1.58
seasonal  2.17
drift     1.71
```

A random walk has no pattern to find. The last value is the best forecast.

**Practice 4.** Show that MAPE misleads when values come close to zero.

```python
truth = np.array([100.0, 100.0, 0.5])
guess = np.array([90.0, 110.0, 5.0])
print("MAE :", np.abs(truth - guess).mean().round(2))
print("MAPE:", (np.abs(truth - guess) / truth * 100).round(0), "mean", (np.abs(truth - guess) / truth * 100).mean().round(0))
```

Output:

```text
MAE : 8.17
MAPE: [ 10.  10. 900.] mean 307.0
```

The smallest miss, 4.5 units, gives an error of 900% and rules the mean.

**Practice 5.** Give a range instead of one number. Take the errors on the validation period and use their 10% and 90% points.

```python
err = Y[val] - direct(X[val])
low, high = np.quantile(err, [0.1, 0.9], axis=0)
P = direct(X[test])
inside = ((Y[test] >= P + low) & (Y[test] <= P + high)).mean(0)
print("width by day:", (high - low).round(0))
print("share inside:", inside.round(2), " mean", inside.mean().round(2))
```

Output:

```text
width by day: [30. 30. 36. 36. 37. 38. 40.]
share inside: [0.85 0.75 0.82 0.78 0.76 0.73 0.73]  mean 0.78
```

The range should hold about 80% of the values. It gets wider with the distance. Module 9 treats such ranges properly.

### Small project: a forecast that must beat a naive baseline

**The task.** Forecast the monthly carbon dioxide at Mauna Loa for the next 12 months. The data are **real** and in the public domain, and they come with the package `statsmodels` [S659]. Your model must beat the seasonal naive forecast on the last ten years, which you may use only once.

```python
import statsmodels.datasets.co2 as co2_data

series = co2_data.load_pandas().data["co2"].resample("MS").mean()
print("months:", len(series), " from", series.index[0].date(), "to", series.index[-1].date())
print("missing:", [d.strftime("%Y-%m") for d in series.index[series.isna()]])
z = series.interpolate().to_numpy()
```

Output:

```text
months: 526  from 1958-03-01 to 2001-12-01
missing: ['1958-06', '1958-10', '1964-02', '1964-03', '1964-04']
```

`resample("MS").mean()` turns weekly values into monthly means. `interpolate()` fills a gap with a straight line between its neighbours. That uses a later value, but all five gaps lie before 1965, deep in the training part.

**Steps**

1. Keep the last 120 months for the test and the 60 months before them for validation.
2. Make windows with L = 36 and H = 12, and drop those that cross a border.
3. Compute three baselines: naive, seasonal naive, and seasonal naive plus last year's growth.
4. Train a linear model and a GRU. Choose with the validation error only.
5. Open the test once, and report MAE and MASE for everything, including what lost.

**Hints**

- Growth: the mean of the last 12 months minus the mean of the 12 months before.
- The series rises all the time, so the test values lie above everything seen in training. Which setting of `fit` takes care of that? Try it both ways.
- Train the GRU with three seeds. One lucky run proves nothing.

**Solution**

```python
H, m = 12, 12
first_val, first_test = len(z) - 180, len(z) - 120
X, Y, o = make_windows(z, 36, H)
train, val, test = o + H <= first_val, (o >= first_val) & (o + H <= first_test), o >= first_test
scale = np.abs(z[m:first_val] - z[:first_val - m]).mean()
growth = (X[:, -m:].mean(1) - X[:, -2 * m:-m].mean(1))[:, None]

data = X[train], Y[train], X[val], Y[val]
forecasts = {"naive": naive(X, H), "seasonal naive": seasonal_naive(X, H, m),
             "seasonal + growth": seasonal_naive(X, H, m) + growth,
             "ridge": fit_ridge(*data[:2])(X)}
for seed in range(3):
    forecasts[f"GRU, seed {seed}"] = fit(*data, epochs=60, seed=seed)(X)
forecasts["GRU on raw levels"] = fit(*data, epochs=60, relative=False)(X)

print("windows:", train.sum(), val.sum(), test.sum())
print(f"{'':18s} validation   test   MASE")
for name, P in forecasts.items():
    v, t = mae(Y[val], P[val]), mae(Y[test], P[test])
    print(f"{name:18s} {v:9.2f} {t:7.2f} {t / scale:6.2f}")
```

Output:

```text
windows: 299 49 109
                   validation   test   MASE
naive                   2.56    2.64   2.31
seasonal naive          1.74    1.57   1.37
seasonal + growth       0.63    0.77   0.68
ridge                   0.46    0.48   0.42
GRU, seed 0             0.46    0.50   0.44
GRU, seed 1             0.46    0.50   0.44
GRU, seed 2             0.45    0.50   0.44
GRU on raw levels       2.24    9.64   8.42
```

**Check.** These lines stop with an error if the task is not met, or if a test value has leaked into training.

```python
best_simple = mae(Y[test], forecasts["seasonal naive"][test])
for name in ("ridge", "GRU, seed 0", "GRU, seed 1", "GRU, seed 2"):
    assert mae(Y[test], forecasts[name][test]) < best_simple
assert (o[train] + H - 1).max() < first_val and (o[val] + H - 1).max() < first_test
print("task met, no target crosses a border")
```

Output:

```text
task met, no target crosses a border
```

![Two panels about carbon dioxide at Mauna Loa. On the left, monthly values from the last test year with a rise and a yearly wave. The ridge and GRU forecasts follow the wave closely, while seasonal naive runs parallel below it. On the right, bars for the mean absolute error on the test: naive 2.64, seasonal naive 1.57, seasonal plus growth 0.77, ridge 0.48 and GRU 0.50.](images/topic-4-co2.svg)

*What to notice: one line of arithmetic, adding last year's growth, already halves the error of seasonal naive. The learned models cut the rest by more than a third.*

**What the project shows.**

- The task is met: the GRU has an error of about **0.50** ppm (parts per million) against 1.57 for seasonal naive.
- That baseline was weak, however, because it ignores the rise. The fair rival is "seasonal + growth" with 0.77. Always ask whether a better simple method exists.
- On validation, GRU and ridge were level. On the test, ridge is slightly ahead. An honest report recommends **ridge**: same quality, far simpler.
- The GRU on raw levels fails with an error of 9.64, worse than any baseline. The test values were higher than all training values, and the network could not go beyond what it had seen.

## Common mistakes

:::warning Shuffling before splitting
Overlapping windows put the test answers into the training set. Split over time first, then shuffle only inside the training part.
:::

:::warning Forgetting the gap
If the target covers H steps, the last H − 1 training windows before the border already contain values of the test period.
:::

:::warning Comparing with the wrong baseline
Beating the plain naive forecast on a seasonal series is easy. Compare with the seasonal one, and add growth if the series has a trend.
:::

:::warning Being fooled by a nice graph
A curve one step behind the truth looks excellent. Compute the MASE, for each step of the horizon.
:::

:::warning Using inputs from the future
Measured weather, corrected totals and centred moving averages contain later information. Ask for every column: did I have this value at the origin?
:::

## Key points

:::key Windows
T values give T − L − H + 1 windows of input L and target H. They overlap, so they are not independent examples.
:::

:::key Honest testing
Train on the past, test on the future, leave out H − 1 windows at each border, and compute scales on training data only.
:::

:::key Rolling origin
Repeat the test from several origins. One good period can be luck.
:::

:::key Baselines first
Naive, seasonal naive (with growth if needed), linear model, then a network. MASE below 1 means better than the seasonal naive error on the training data.
:::

:::key Changes, not levels
Subtract the last value of each window. Otherwise the network fails as soon as the series leaves the known range.
:::

## Exam practice

**Short questions**

1. *A series has 200 values, L = 24 and H = 6. How many windows are there, and how many must be dropped at the border between training and test?* (3 marks)

   **Model answer:** 200 − 24 − 6 + 1 = 171 windows. At the border, H − 1 = 5 windows have targets on both sides and must be dropped.

2. *Define the seasonal naive forecast, and give it for tomorrow, a Monday, with daily data and a weekly season.* (2 marks)

   **Model answer:** It repeats the last known value of the same season. For tomorrow it says the value of last Monday.

3. *A model has a MAE of 4.2. The mean absolute seasonal difference in the training data is 6. Find the MASE and interpret it.* (3 marks)

   **Model answer:** 4.2 / 6 = 0.7. On average, the errors are 30% smaller than those of the one-season-back forecast on the training data. This does not yet prove that it beats seasonal naive on the test period, so that must be computed as well.

4. *Why is MAPE a poor choice for temperatures in degrees Celsius?* (2 marks)

   **Model answer:** Zero degrees Celsius is not "no temperature", so a percentage of the value has no meaning. In addition, values near zero make the percentage error huge, or impossible to compute.

**Long questions**

5. *A colleague shuffles windows of daily sales (L = 28, H = 14), trains a network and reports an error 40% below seasonal naive. In use, it is worse than seasonal naive. Explain what probably happened and describe a correct evaluation.* (10 marks)

   **Model answer:** Neighbouring windows share most of their values: with a shift of one day, 27 of 28 inputs and 13 of 14 targets. After shuffling, nearly every test window has close neighbours in the training set, and their targets contain the test answers. A flexible model can remember them, so the reported error is far too low. The random test also asks for values between known days, while real use asks for values after them, perhaps at a new level. A correct evaluation: split over time into training, validation and test. Drop H − 1 = 13 windows at each border. Compute scales on the training part. Choose settings on validation. Better, repeat with several origins, for example with `TimeSeriesSplit` and `gap=13`. Report MAE and MASE for each step, together with seasonal naive and a linear model on the same windows, and use the test period only once.

6. *Compare the recursive and the multiple-output strategy for a horizon of 24 hours. Discuss training, errors and flexibility, and say how you would decide.* (8 marks)

   **Model answer:** The recursive strategy trains a model for one step and feeds its forecasts back 24 times. It is flexible, because any horizon is possible, and it needs one output. But it was trained on true values, and in use it reads its own forecasts, so errors can build up. The multiple-output strategy trains one model with 24 outputs. It never reads its own forecasts, and training directly minimises the error for all 24 steps. Its horizon is fixed, and the output layer is larger. In one published comparison, multiple-output strategies did best, but this may differ for other data. Decide with a rolling-origin test on your own series: both strategies on the same origins, with the error shown for each step, next to seasonal naive.

## Sources

- [S651] Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, section 5.2, simple methods
- [S652] The same book, section 5.8, forecast accuracy
- [S653] The same book, section 5.10, time series cross-validation
- [S654] Ben Taieb and others, strategies for multi-step forecasting, 2011
- [S655] Makridakis, Spiliotis and Assimakopoulos, the M4 competition, 2018
- [S656] Zeng, Chen, Zhang and Xu, simple linear models for long forecasts, 2022
- [S657] Salinas, Flunkert and Gasthaus, DeepAR, 2017
- [S658] Vollmer and others, demand at emergency departments, 2020
- [S659] Keeling and Whorf, carbon dioxide at Mauna Loa, data set supplied with statsmodels
- [S627] PyTorch 2.16, documentation text of `torch.nn.GRU`
- [S661] scikit-learn 1.9, documentation text of `TimeSeriesSplit`
- [S674] scikit-learn, user guide, decision trees

Links and notes are in `sources.md`. The graphs are made by `images/topic-4-graphs.py`.
