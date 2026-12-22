export default {
  id: 'proj-demand-forecasting', course: 'ml', title: 'Store-level demand forecasting and weekly orders',
  domain: 'retail', level: 'Intermediate', minutes: 150,
  roles: ['Data scientist', 'Demand planning analyst', 'ML engineer'],
  skills: ['Lag, rolling and calendar features without leakage', 'Seasonal-naive baselines', 'WAPE, MAPE and forecast bias', 'Gradient boosting with a Poisson loss', 'Rolling-origin backtesting', 'Safety stock and order-up-to quantities'],
  trend: `Retailers and consumer-goods companies forecast demand for every product in every store, every week, to decide what to order and where to send stock. Global gradient-boosted models trained on lag and calendar features across many series became a common approach after forecasting competitions such as the M5, and the business value comes from turning the forecast into an order with a safety buffer, not from the forecast alone.`,
  brief: `You are a data scientist at a grocery chain. Elena, the replenishment manager, places orders every Sunday for the week ahead. Today the order for each product in each store is "what we sold last week, plus a bit". Stores run out on busy weekends and are left with too much stock after promotions end.

Elena wants a forecasting model she can trust, and a rule that turns it into order quantities. Her conditions:

1. The forecast must be produced on Sunday for the next seven days, using only data available on Sunday.
2. It must beat "same day last week" on held-out weeks, measured in a way the finance team understands.
3. It must not be systematically low or high, because a biased forecast either empties shelves or fills the back room.
4. Orders should keep each product in stock in about 95% of store-weeks.

You will build this in six graded steps on four stores and three products. Each step can call the functions from earlier steps. *The data are synthetic and every figure is illustrative.*`,
  data: `make_sales(n_stores=4, n_items=3, days=546, seed=21) simulates daily unit sales from 2024-01-01 to 2025-06-29 for 12 store-item series (6,552 rows). Each series has a level (item size times store size), a slow upward trend, a weekly pattern (Saturday is the busiest day, Tuesday the quietest), a yearly cycle of about ±15%, and planned promotions on about 8% of days that lift expected sales by 60%. Sales are Poisson draws around that expected value, so even a perfect model cannot predict them exactly. The setup defines **WEEKLY**, the seven day-of-week multipliers starting on Monday.`,
  steps: [
    { h: 'Step 1: Generate the sales history', md: `Write **make_sales(n_stores=4, n_items=3, days=546, seed=21)** with rng = np.random.default_rng(seed):

1. dates = pd.date_range('2024-01-01', periods=days, freq='D'); t = 0, 1, ..., days − 1
2. store_level = rng.uniform(0.7, 1.4, size=n_stores); item_level = rng.uniform(10, 40, size=n_items)
3. weekly = WEEKLY[day of week]; yearly = 1 + 0.15 sin(2π(day of year − 80) / 365.25)
4. For each store s, then each item i (nested in that order): promo = (rng.random(days) < 0.08) as integers; mu = item_level[i] × store_level[s] × (1 + 0.0006 t) × weekly × yearly × (1 + 0.6 promo); sales = rng.poisson(mu).

Return one long DataFrame with columns date, store ('S1' to 'S4'), item ('I1' to 'I3'), promo, sales, stacked in the same order.

The long format (one row per series per day) is how retail data usually arrive from the point-of-sale system, and it is what lets one model learn from all series at once.

Promotions are known in advance: the marketing calendar is fixed weeks ahead. That is why promo can be used as a feature for future days, while sales cannot. Checking which inputs are truly known at forecast time is the first thing a reviewer asks about.`,
      setup: `from statistics import NormalDist
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
WEEKLY = np.array([0.85, 0.80, 0.85, 0.95, 1.15, 1.35, 1.05])
X_COLS = ['promo', 'lag_7', 'lag_14', 'lag_28', 'roll_mean_7', 'roll_mean_28', 'dow', 'month', 'store_code', 'item_code']
`,
      starter: `def make_sales(n_stores=4, n_items=3, days=546, seed=21):
    rng = np.random.default_rng(seed)
    # draw the levels, then loop over stores and items
    pass
`,
      tests: `df = make_sales()
assert df.shape == (6552, 5) and list(df.columns) == ['date', 'store', 'item', 'promo', 'sales']
assert int(df['sales'].sum()) == 265786, df['sales'].sum()
assert df['date'].min() == pd.Timestamp('2024-01-01') and df['date'].max() == pd.Timestamp('2025-06-29')
by_dow = df.groupby(df['date'].dt.dayofweek)['sales'].mean()
assert by_dow.idxmax() == 5 and by_dow.idxmin() == 1
p = df.groupby('promo')['sales'].mean()
assert 1.4 < p[1] / p[0] < 1.8
assert make_sales().equals(df)
print('All tests passed!')
`,
    },
    { h: 'Step 2: Features that respect the forecast date', md: `On Sunday evening you forecast Monday to the following Sunday. The last of those days is seven days after the latest sales you have, so to keep one rule for all seven days, use only sales from **at least seven days before** the day being forecast. Any feature built from more recent sales leaks the future into training and would be impossible to compute in production.

Write **make_features(df)** that sorts by store, item and date, resets the index, and adds per series (group by store and item, never across series):

- lag_7, lag_14, lag_28: sales 7, 14 and 28 days earlier
- roll_mean_7, roll_mean_28: the mean of the 7 or 28 days ending seven days earlier, that is s.shift(7).rolling(7).mean() within each group
- dow (0 is Monday) and month from the date
- store_code and item_code: the number after the letter, as integers

The test changes the sales of one future week and checks that the features of earlier days do not move. That is the leakage test a senior engineer writes for every feature pipeline. Rows at the start of each series have missing lags; the model will drop them.

A common bug is rolling over the whole table without grouping, which lets the end of store S1's history leak into the start of S2's. Another is rolling *before* shifting, which includes the current day. Both make backtests look better than reality.`,
      starter: `def make_features(df):
    d = df.sort_values(['store', 'item', 'date']).reset_index(drop=True)
    # add lags, shifted rolling means and calendar fields per series
    return d
`,
      tests: `import numpy as np
df = make_sales()
F = make_features(df)
assert set(X_COLS) <= set(F.columns)
s1 = F[(F.store == 'S1') & (F.item == 'I1')].reset_index(drop=True)
assert s1.loc[10, 'lag_7'] == s1.loc[3, 'sales'] and np.isnan(s1.loc[6, 'lag_7'])
assert abs(s1.loc[40, 'roll_mean_28'] - s1.loc[6:33, 'sales'].mean()) < 1e-9
s2 = F[(F.store == 'S2') & (F.item == 'I1')].reset_index(drop=True)
assert np.isnan(s2.loc[0, 'lag_7']), 'lags must not cross series'
cut = pd.Timestamp('2025-03-01')
df2 = df.copy(); df2.loc[df2.date >= cut, 'sales'] += 1000
F2 = make_features(df2)
past = F['date'] < cut + pd.Timedelta(days=7)
assert np.allclose(F.loc[past, X_COLS].fillna(-1), F2.loc[past, X_COLS].fillna(-1))
assert int(F['dow'].max()) == 6 and set(F['store_code']) == {1, 2, 3, 4}
print('All tests passed!')
`,
    },
    { h: 'Step 3: Metrics and the seasonal-naive baseline', md: `Choose metrics before models. Three are standard in retail:

- **WAPE** (weighted absolute percentage error) = Σ|actual − forecast| ÷ Σ actual. It is the total error as a share of total volume, so big sellers count more, which matches how money is lost. Worked example: actuals 10, 20, 30 and forecasts 12, 18, 33 give (2 + 2 + 3) / 60 = 0.117.
- **MAPE** = mean of |actual − forecast| ÷ actual over days with actual > 0. Easy to explain, but small-volume days dominate it and it is undefined at zero, so do not use it alone.
- **Bias** = Σ(forecast − actual) ÷ Σ actual. Negative means under-forecasting. Accuracy and bias are different questions: a forecast can have low WAPE and still be 5% low every week, which empties shelves.

The baseline every forecaster must beat is the **seasonal naive**: forecast each day with the sales of the same weekday one week earlier, which is lag_7. It captures the weekly pattern for free. If your model cannot beat it, the model is not ready.

Write **wape(y, f)**, **mape(y, f)**, **bias(y, f)** (all returning floats) and **seasonal_naive(feats)**, returning lag_7 as a float array.`,
      starter: `def wape(y, f):
    pass

def mape(y, f):
    pass

def bias(y, f):
    pass

def seasonal_naive(feats):
    pass
`,
      tests: `import numpy as np
y = np.array([10, 20, 30]); f = np.array([12, 18, 33])
assert abs(wape(y, f) - 7 / 60) < 1e-12 and abs(bias(y, f) - 3 / 60) < 1e-12
assert abs(mape(y, f) - np.mean([0.2, 0.1, 0.1])) < 1e-12
assert abs(mape(np.array([0, 10]), np.array([5, 12])) - 0.2) < 1e-12
F = make_features(make_sales())
te = F[F.date >= pd.Timestamp('2025-06-23')]
n = seasonal_naive(te)
assert n.dtype == float and len(n) == 84
assert 0.15 < wape(te['sales'], n) < 0.3
print('All tests passed!')
`,
    },
    { h: 'Step 4: A global gradient-boosted forecaster', md: `Train one model on all 12 series at once. A global model shares what it learns, for example the promotion lift and the Saturday peak, across stores and items, which is why it usually beats one model per series when each series is short.

Write:

- **fit_forecaster(train)**: drop rows with missing X_COLS, then fit HistGradientBoostingRegressor(loss='poisson', max_iter=50, learning_rate=0.2, max_leaf_nodes=15, categorical_features=[positions of 'dow', 'store_code', 'item_code' in X_COLS], random_state=0) on train[X_COLS] and train['sales'].
- **forecast(model, feats)**: predictions for feats[X_COLS].

Why a Poisson loss? Unit sales are non-negative counts whose variance grows with the level. Squared error treats an error of 5 units the same on a product selling 10 a day and one selling 200; the Poisson loss scales errors to the level and never predicts negative sales.

Treating dow, store and item as categorical lets the trees split "Saturday" from the rest directly instead of using an ordering that has no meaning.

On the final week (2025-06-23 onwards), trained on everything before it, expect WAPE about 0.12 against 0.24 for the seasonal naive. One week is a single draw, though, so do not choose a model on it. That is the job of step 5.`,
      starter: `def fit_forecaster(train):
    pass

def forecast(model, feats):
    pass
`,
      tests: `import numpy as np
F = make_features(make_sales())
hold = pd.Timestamp('2025-06-23')
tr, te = F[F.date < hold], F[F.date >= hold]
m = fit_forecaster(tr)
f = forecast(m, te)
assert f.shape == (84,) and (f > 0).all()
assert wape(te['sales'], f) < 0.8 * wape(te['sales'], seasonal_naive(te)), (wape(te['sales'], f), wape(te['sales'], seasonal_naive(te)))
assert abs(bias(te['sales'], f)) < 0.06
promo_lift = f[te['promo'].to_numpy() == 1].mean() / f[te['promo'].to_numpy() == 0].mean()
assert promo_lift > 1.2, promo_lift
print('All tests passed!')
`,
    },
    { h: 'Step 5: Rolling-origin backtesting', md: `A single train/test split gives one number from one week. A **rolling-origin backtest** repeats what will happen in production: at each origin (a Sunday cut-off), train on everything before it, forecast the next seven days, score, then move the origin forward a week.

Write **backtest(feats, origins, horizon=7)** that, for each origin o, trains with fit_forecaster on rows with date < o, forecasts rows with o ≤ date < o + horizon days, and returns two DataFrames:

1. one row per origin with columns origin, wape_model, wape_naive, bias_model, mape_model
2. the stacked predictions with columns date, store, item, sales, origin, forecast

Run it on the training period (dates before 2025-06-23) with origins pd.date_range('2025-05-26', periods=4, freq='7D').

You should see the model beat the naive baseline in every fold, with WAPE about 0.13 against 0.22. Look at bias too: the model is a few percent low in most folds. Trees predict within the range of the targets they have seen, so on a series that is trending upwards they lag behind. In review, a senior forecaster would ask for the bias by fold and by series, not only the average WAPE, and would suggest fixes such as modelling sales relative to the recent rolling mean. Also check that every fold retrains from scratch; reusing a model fitted on later data is a classic backtest leak.`,
      starter: `def backtest(feats, origins, horizon=7):
    pass
`,
      tests: `F = make_features(make_sales())
tr = F[F.date < pd.Timestamp('2025-06-23')]
res, preds = backtest(tr, pd.date_range('2025-05-26', periods=4, freq='7D'))
assert list(res.columns) == ['origin', 'wape_model', 'wape_naive', 'bias_model', 'mape_model'] and len(res) == 4
assert list(preds.columns) == ['date', 'store', 'item', 'sales', 'origin', 'forecast'] and len(preds) == 4 * 84
assert (res['wape_model'] < res['wape_naive']).all(), res
assert res['wape_model'].mean() < 0.17 and res['bias_model'].mean() < 0
first = preds[preds.origin == pd.Timestamp('2025-05-26')]
assert first['date'].min() == pd.Timestamp('2025-05-26') and first['date'].max() == pd.Timestamp('2025-06-01')
print('All tests passed!')
`,
    },
    { h: 'Step 6: From forecast to order quantity', md: `Elena does not order a forecast; she orders units. A standard **order-up-to** rule says: order enough that stock on hand plus the order covers expected demand plus a safety buffer.

The buffer comes from how wrong your forecast has been. From the backtest predictions, sum sales and forecasts per origin, store and item to weekly totals, and compute the relative error (actual − forecast) ÷ forecast for each store-week. Its standard deviation, rel_sd, says how uncertain a weekly forecast is. For a 95% service level, z = NormalDist().inv_cdf(0.95) ≈ 1.645, and

order = max(0, ceil(forecast × (1 + z × rel_sd) − on_hand))

Write **weekly_error_sd(preds)** (standard deviation with ddof=1) and **order_quantities(week_forecast, on_hand, rel_sd, service=0.95)** returning integer orders.

Then forecast the final week with a model trained on everything before 2025-06-23, assume 40 units on hand per store-item, and compare stock with actual sales. You should find rel_sd near 0.06 and every store-item covered in the final week. Be careful with the promise, though: across the backtest weeks this rule covers demand in only about 92% of store-weeks, not 95%, because the forecast is biased slightly low and the rule assumes it is unbiased. Adding the backtest's mean relative error to the forecast before applying the safety factor closes most of that gap; say so in your note.

Three things a reviewer would raise. First, the normal approximation and 48 store-weeks are a thin basis for a safety factor; more origins or quantile models give a better estimate. Second, recorded sales are not demand: on days a shelf was empty, sales understate what customers wanted, so real systems correct for stock-outs before training. Third, the rule ignores shelf life and pack sizes, which in fresh food matter as much as the forecast.

End with a note to Elena: backtest WAPE and bias against the current rule, the service level the orders aim for, and the limits above.`,
      starter: `def weekly_error_sd(preds):
    pass

def order_quantities(week_forecast, on_hand, rel_sd, service=0.95):
    pass
`,
      tests: `import numpy as np
q = order_quantities(np.array([100.0, 50.0, 10.0]), np.array([20, 0, 30]), 0.1)
assert list(q) == [97, 59, 0] and q.dtype.kind == 'i'
assert list(order_quantities(np.array([100.0]), np.array([0]), 0.1, service=0.5)) == [100]
F = make_features(make_sales())
hold = pd.Timestamp('2025-06-23')
tr, te = F[F.date < hold], F[F.date >= hold]
res, preds = backtest(tr, pd.date_range('2025-05-26', periods=4, freq='7D'))
sd = weekly_error_sd(preds)
assert 0.02 < sd < 0.15, sd
wk = te.assign(f=forecast(fit_forecaster(tr), te)).groupby(['store', 'item'])[['f', 'sales']].sum()
on_hand = np.full(len(wk), 40)
orders = order_quantities(wk['f'], on_hand, sd)
assert len(orders) == 12 and (orders >= 0).all()
assert ((orders + on_hand) >= wk['sales'].to_numpy()).mean() >= 0.9
assert (orders + on_hand >= wk['f'].to_numpy()).all()
print('All tests passed!')
`,
    },
  ],
  rubric: [
    'States the forecast date, the horizon and which inputs are known at forecast time, and shows the leakage test.',
    'Reports WAPE, MAPE and bias against the seasonal-naive baseline for every backtest fold, not only the average.',
    'Explains the choice of a global model with a Poisson loss and categorical calendar and series features.',
    'Diagnoses the negative bias (trees do not extrapolate trend) and proposes a fix.',
    'Turns forecasts into order quantities with a stated service level and safety factor, and checks coverage on the final week.',
    'Names the limits: synthetic data, few backtest origins, sales censored by stock-outs, shelf life and pack sizes ignored.',
  ],
  stretch: [
    'Predict sales divided by roll_mean_28 instead of raw sales, multiply back, and check whether backtest bias moves towards zero.',
    'Replace the normal safety factor with quantile forecasts: fit HistGradientBoostingRegressor(loss="quantile", quantile=0.95) on weekly totals and compare coverage.',
    'Add a classical comparison such as exponential smoothing per series (statsmodels) and report which series each method wins.',
    'Production version: schedule the weekly run in Airflow, read sales from the warehouse with SQL, log each backtest to MLflow, and publish orders to the replenishment system with a human approval step for large changes.',
  ],
  tools: ['scikit-learn', 'LightGBM', 'statsmodels', 'Nixtla StatsForecast', 'Prophet', 'Apache Airflow', 'MLflow'],
};
