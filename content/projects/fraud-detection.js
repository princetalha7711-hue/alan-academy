export default {
  id: 'proj-fraud-detection', course: 'ml', title: 'Card-fraud detection with a review-team budget',
  domain: 'finance', level: 'Intermediate', minutes: 150,
  roles: ['Data scientist', 'Fraud analytics analyst', 'ML engineer'],
  skills: ['Time-based train/validation/test splits', 'Precision-recall curves and average precision', 'Unsupervised anomaly baselines with IsolationForest', 'Gradient boosting with HistGradientBoostingClassifier', 'Cost-based thresholds under a capacity constraint', 'Daily alert-rate and input monitoring with control bands'],
  trend: `Card issuers and payment processors score every transaction in real time and send the riskiest ones to human reviewers or step-up authentication. Gradient-boosted trees on engineered behavioural features remain a standard choice for this tabular problem, and the hard parts in practice are evaluation under extreme imbalance, a fixed review capacity, and fraud patterns that change as attackers adapt.`,
  brief: `You join the fraud analytics team of a card issuer. Marcus runs the transaction-review team: 25 analyst slots a day for one product line, and every alert costs analyst time. Today the bank uses hand-written rules, and Marcus says they produce too many false alarms and miss new attacks.

He asks for three things:

1. A model that ranks transactions by fraud risk and beats the current anomaly-detection baseline on the metric that matters for rare events.
2. An alert threshold that minimises expected loss without ever sending his team more than 25 alerts in a day.
3. A daily monitor that tells him when something has changed, before the chargeback reports arrive weeks later.

You will build this in six graded steps. Each step can call the functions from earlier steps. In production the model would score each card swipe within tens of milliseconds and the features would come from a streaming feature store; here everything is a pandas table so the logic stays visible.

*The data are synthetic and all money figures are illustrative.* The fraud rate is set higher than in real card portfolios so that a browser-sized sample contains enough fraud cases to learn from.`,
  data: `make_transactions(n=30000, days=60, seed=11) simulates 60 days of transactions, sorted by day, from one seeded generator. Features: amount, hour (0 to 23), is_online, is_foreign, merchant_risk (0 low, 1 medium, 2 high), card_age_days, txn_last_24h (transactions on the same card in the previous 24 hours, a velocity feature), km_from_home. Fraud is more likely for large, online, foreign, high-risk-merchant and new-card transactions, with two interactions a linear model handles poorly: night-time online purchases over 100, and foreign transactions with high velocity. From day 53 a **card-testing attack** begins: fraudsters run many tiny online payments (1 to 5) on stolen cards to check which ones work, so those transactions are small but have very high velocity. With seed 11 there are 490 frauds in total (1.6%).`,
  steps: [
    { h: 'Step 1: Generate the transactions', md: `The setup gives you the imports and **FEATURES**. Write **make_transactions(n=30000, days=60, seed=11)** with rng = np.random.default_rng(seed), drawing in this order:

1. day = np.sort(rng.integers(0, days, size=n)); hour = rng.integers(0, 24, size=n)
2. amount = np.round(rng.lognormal(3.4, 1.0, size=n), 2)
3. online = rng.random(n) < 0.45; foreign = rng.random(n) < 0.06 (both as 0/1 integers)
4. mrisk = rng.choice([0, 1, 2], size=n, p=[0.6, 0.3, 0.1]); card_age = rng.integers(1, 2000, size=n)
5. velocity = rng.poisson(1.5, size=n); km = np.round(rng.exponential(15, size=n), 1)
6. With night = hour < 6: logit = −5.6 + 0.7(ln amount − 3.4) + 0.9·online + 1.4·foreign + 0.8·mrisk − 1.0·[card_age > 90] + 0.35(velocity − 1.5) + 0.02·km + 2.5·night·online·[amount > 100] + 2.0·foreign·[velocity ≥ 4]
7. fraud = rng.random(n) < sigmoid(logit)
8. attack = (day ≥ 53) & online & (rng.random(n) < 0.04); set fraud to 1 there, amount to np.round(rng.uniform(1, 5, size=n), 2) and velocity to velocity + rng.integers(5, 15, size=n) (each drawn for all n rows, applied with np.where).

Return columns txn_id (T000000, ...), day, hour, amount, is_online, is_foreign, merchant_risk, card_age_days, txn_last_24h, km_from_home, is_fraud.

Real labels are messier than this: a transaction is confirmed as fraud only when the cardholder disputes it, often weeks later, and some fraud is never reported. Keep that label delay in mind for step 6.`,
      setup: `import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
FEATURES = ['amount', 'hour', 'is_online', 'is_foreign', 'merchant_risk', 'card_age_days', 'txn_last_24h', 'km_from_home']
`,
      starter: `def make_transactions(n=30000, days=60, seed=11):
    rng = np.random.default_rng(seed)
    # follow the eight draws in order
    pass
`,
      tests: `df = make_transactions()
assert df.shape == (30000, 11) and list(df.columns) == ['txn_id', 'day', 'hour', 'amount', 'is_online', 'is_foreign', 'merchant_risk', 'card_age_days', 'txn_last_24h', 'km_from_home', 'is_fraud']
assert df['day'].is_monotonic_increasing and df['day'].between(0, 59).all()
assert int(df['is_fraud'].sum()) == 490, df['is_fraud'].sum()
early, late = df[df.day < 53], df[df.day >= 53]
assert late['is_fraud'].mean() > 1.8 * early['is_fraud'].mean()
assert (late.loc[late.is_fraud == 1, 'amount'] <= 5).mean() > 0.5
assert early.loc[early.is_fraud == 1, 'amount'].median() > early.loc[early.is_fraud == 0, 'amount'].median()
assert make_transactions().equals(df)
print('All tests passed!')
`,
    },
    { h: 'Step 2: Split by time and choose the right metric', md: `Never split fraud data at random. Fraud arrives in campaigns: the same stolen cards, the same compromised merchant, the same device, all within a few days. A random split puts part of each campaign in training and part in testing, and the model looks far better than it will on next month's traffic. A time split asks the real question: trained on the past, how well does it do on the future?

Write **time_split(df, val_start=35, test_start=45)** returning (train, val, test): days 0 to 34, 35 to 44, and 45 to 59. Validation is for choosing the model and threshold; test is touched once.

Then the metric. With 1.7% fraud, ROC AUC can look comfortable while the alert queue is mostly false alarms, because the false-positive rate is divided by a huge number of legitimate transactions. Precision and recall speak Marcus's language: of the alerts, how many are fraud; of the fraud, how much do we catch. **Average precision (AP)** summarises the precision-recall curve in one number. A random ranking has AP equal to the prevalence, so always report the **lift**, AP ÷ prevalence.

Write **pr_summary(y, score)** returning a dict with 'prevalence', 'ap' (average_precision_score), 'roc_auc' and 'lift'.

A reviewer will also check that no feature is computed with information from after the transaction. Here txn_last_24h counts only *earlier* transactions; in a real pipeline the feature store must compute it as of the authorisation timestamp.`,
      starter: `def time_split(df, val_start=35, test_start=45):
    pass

def pr_summary(y, score):
    pass
`,
      tests: `import numpy as np
tr, va, te = time_split(make_transactions())
assert (len(tr), len(va), len(te)) == (17339, 5122, 7539)
assert tr['day'].max() < va['day'].min() and va['day'].max() < te['day'].min()
y = np.array([0, 0, 1, 0, 1, 0, 0, 0, 0, 0])
s = np.array([0.1, 0.2, 0.9, 0.3, 0.4, 0.5, 0.0, 0.05, 0.15, 0.25])
r = pr_summary(y, s)
assert abs(r['prevalence'] - 0.2) < 1e-12 and abs(r['ap'] - (1 + 2 / 3) / 2) < 1e-12
assert abs(r['lift'] - r['ap'] / 0.2) < 1e-12 and 0.5 < r['roc_auc'] < 1
rnd = pr_summary(va['is_fraud'], np.random.default_rng(0).random(len(va)))
assert abs(rnd['ap'] - rnd['prevalence']) < 0.01
print('All tests passed!')
`,
    },
    { h: 'Step 3: An unsupervised baseline', md: `Before training on labels, set a baseline that needs none. **IsolationForest** builds random trees that split features at random values; unusual points are isolated in fewer splits, so a short average path means "anomalous". Many fraud teams started here, because labels were scarce and delayed.

Write **iforest_scores(X_train, X_score, seed=0)**: fit IsolationForest(n_estimators=100, random_state=seed) on X_train and return −score_samples(X_score), so that higher means more anomalous.

On validation you should see AP around 0.10, a lift of about 6 over random. Useful, but notice why it is limited: anomalous is not the same as fraudulent. A legitimate customer buying a large item abroad on a new card looks very unusual and is perfectly honest, while card-testing payments of 2 look ordinary in amount. Unsupervised scores stay valuable as an *extra feature* or a monitor for new patterns, but once you have labels, a supervised model should beat them. If it does not, suspect your labels or your split before your model.`,
      starter: `def iforest_scores(X_train, X_score, seed=0):
    pass
`,
      tests: `tr, va, te = time_split(make_transactions())
s = iforest_scores(tr[FEATURES], va[FEATURES])
assert s.shape == (len(va),)
r = pr_summary(va['is_fraud'], s)
assert r['lift'] > 3 and r['roc_auc'] > 0.65, r
assert s[va['is_fraud'].to_numpy() == 1].mean() > s[va['is_fraud'].to_numpy() == 0].mean()
print('All tests passed!')
`,
    },
    { h: 'Step 4: A gradient-boosted fraud model', md: `Now use the labels. **HistGradientBoostingClassifier** bins each feature into at most 255 buckets and grows trees on the histograms, which makes it fast on large tables. Trees capture interactions such as "online, at night and over 100" without you writing them by hand.

Write **fit_gbm(X, y)** returning HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=0) fitted on X, y. With about 240 frauds in training, min_samples_leaf and l2_regularization stop the trees memorising individual cases.

Also write **precision_at_recall(y, score, target=0.5)**: the best precision achievable while catching at least target of the fraud, from precision_recall_curve. This is the kind of number Marcus can plan with: "to catch half the fraud, about one alert in seven is real."

Expect validation AP near 0.27, more than double the IsolationForest. You might be tempted to oversample fraud (SMOTE) or set class weights. They change the probabilities but rarely the ranking of a boosted model, and they make the scores harder to read as probabilities; a reviewer would ask you to show that any resampling improves validation AP before accepting it. Also check that the score improves on a model with only a few features: a big jump from one feature can mean leakage, such as a field filled in by the investigation team.`,
      starter: `def fit_gbm(X, y):
    pass

def precision_at_recall(y, score, target=0.5):
    pass
`,
      tests: `import numpy as np
y = np.array([1, 0, 1, 0, 0, 1]); s = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
assert abs(precision_at_recall(y, s, 0.6) - 2 / 3) < 1e-12 and precision_at_recall(y, s, 0.3) == 1.0
tr, va, te = time_split(make_transactions())
m = fit_gbm(tr[FEATURES], tr['is_fraud'])
sg = m.predict_proba(va[FEATURES])[:, 1]
si = iforest_scores(tr[FEATURES], va[FEATURES])
rg, ri = pr_summary(va['is_fraud'], sg), pr_summary(va['is_fraud'], si)
assert rg['ap'] > 0.2 and rg['ap'] > 1.8 * ri['ap'], (rg, ri)
assert precision_at_recall(va['is_fraud'], sg) > 2 * precision_at_recall(va['is_fraud'], si)
print('All tests passed!')
`,
    },
    { h: 'Step 5: A threshold that respects money and capacity', md: `An alert threshold trades two costs. A missed fraud loses the transaction amount. An alert costs analyst time, set by finance at 5 per review. Assume a reviewed fraud is always stopped. So for threshold t:

cost(t) = sum of amounts of frauds scored below t + 5 × number of alerts

There is also a hard limit: Marcus's team can review **25 alerts per day**, and any excess sits unreviewed. So the cheapest threshold is only acceptable if no day in validation exceeds 25 alerts.

Write, with **REVIEW_COST = 5.0** and **CAPACITY = 25**:

- **alert_cost(y, score, amount, t, review_cost=REVIEW_COST)**: the cost above, flagging score ≥ t, as a float.
- **pick_threshold(y, score, amount, day, capacity=CAPACITY, review_cost=REVIEW_COST)**: try t in np.quantile(score, np.linspace(0.90, 0.999, 111)), skip any t whose largest daily alert count exceeds capacity, and return (t, cost, max_daily_alerts) for the cheapest remaining one (first one wins on ties).

Choose t on validation only. Expect a cost around 4,100 against about 10,150 with no model and 25,600 for reviewing everything, with the busiest day at about 22 alerts. Notice that the cost depends on amount: a missed 900 purchase matters 300 times more than a missed 3 card test. That is correct for direct losses, but a senior reviewer would point out that the card-testing payments are the *warning* that large fraud on those cards is coming, so their true cost is higher than their amount. Write that down as an assumption to revisit.`,
      starter: `REVIEW_COST, CAPACITY = 5.0, 25

def alert_cost(y, score, amount, t, review_cost=REVIEW_COST):
    pass

def pick_threshold(y, score, amount, day, capacity=CAPACITY, review_cost=REVIEW_COST):
    pass
`,
      tests: `import numpy as np
y = np.array([1, 0, 1, 0]); s = np.array([0.9, 0.6, 0.2, 0.1]); a = np.array([100., 20, 50, 10])
assert alert_cost(y, s, a, 0.5) == 50 + 5 * 2 and alert_cost(y, s, a, 0.95) == 150
assert alert_cost(y, s, a, 0.15, review_cost=1) == 3
tr, va, te = time_split(make_transactions())
m = fit_gbm(tr[FEATURES], tr['is_fraud'])
sv = m.predict_proba(va[FEATURES])[:, 1]
t, c, mx = pick_threshold(va['is_fraud'], sv, va['amount'], va['day'])
assert mx <= 25 and abs(c - alert_cost(va['is_fraud'], sv, va['amount'], t)) < 1e-9
none = va.loc[va.is_fraud == 1, 'amount'].sum()
assert c < 0.6 * none and c < 5 * len(va)
t2, c2, mx2 = pick_threshold(va['is_fraud'], sv, va['amount'], va['day'], capacity=10)
assert mx2 <= 10 and t2 > t and c2 >= c
print('All tests passed!')
`,
    },
    { h: 'Step 6: Monitor alerts and inputs every day', md: `Fraud labels arrive late, so you cannot wait for them to know the model is in trouble. Monitor what you can see the same day: the **alert rate** and the **inputs**.

A simple, defensible monitor is a control band. If on validation a share p0 of transactions were flagged, then on a day with n transactions the flagged share should, by chance alone, stay within p0 ± z·√(p0(1 − p0)/n). A rate outside the band (z = 3) is unlikely to be noise.

Write **daily_monitor(day, indicator, p0, z=3.0)** returning a DataFrame with one row per day and columns day, n, count, rate, lower (floored at 0), upper, breach.

Then run it twice on the test period: once with indicator = (test score ≥ t), the alert flag, and p0 from validation; and once with indicator = (txn_last_24h ≥ 6), a high-velocity flag, with p0 its validation share.

You will find something uncomfortable. The alert rate stays inside its band every day, yet from day 53 the high-velocity share breaches on every day. The card-testing attack is happening and the model is mostly *not* alerting on it, because tiny amounts look safe to a model trained before the attack existed. A dashboard showing only alert volume would have said all was well.

This is what a senior engineer looks for: monitors on inputs and on score distributions as well as outputs, an owner who is paged on a breach, and a playbook (a temporary velocity rule, then retraining once labels arrive). Close the project with a short note to Marcus covering the validation AP and lift, the chosen threshold and its daily alert load, the cost against the two simple alternatives, and the attack you detected.`,
      starter: `def daily_monitor(day, indicator, p0, z=3.0):
    pass
`,
      tests: `import numpy as np
m = daily_monitor([1, 1, 1, 1, 2, 2, 2, 2], [1, 0, 0, 0, 1, 1, 1, 1], 0.25, z=1.0)
assert list(m.columns) == ['day', 'n', 'count', 'rate', 'lower', 'upper', 'breach']
assert list(m['count']) == [1, 4] and list(m['breach']) == [False, True]
assert abs(m['upper'].iloc[0] - (0.25 + np.sqrt(0.25 * 0.75 / 4))) < 1e-12
tr, va, te = time_split(make_transactions())
mdl = fit_gbm(tr[FEATURES], tr['is_fraud'])
sv = mdl.predict_proba(va[FEATURES])[:, 1]
t, _, _ = pick_threshold(va['is_fraud'], sv, va['amount'], va['day'])
alerts = daily_monitor(te['day'], mdl.predict_proba(te[FEATURES])[:, 1] >= t, (sv >= t).mean())
vel = daily_monitor(te['day'], te['txn_last_24h'] >= 6, (va['txn_last_24h'] >= 6).mean())
assert len(alerts) == 15 and alerts['n'].sum() == len(te)
assert alerts['breach'].sum() <= 1
assert vel.loc[vel.day >= 53, 'breach'].all() and not vel.loc[vel.day < 53, 'breach'].any()
print('All tests passed!')
`,
    },
  ],
  rubric: [
    'Justifies the time-based split with how fraud campaigns cluster, and touches the test period once.',
    'Reports average precision with lift over prevalence and precision at a fixed recall, not only ROC AUC.',
    'Compares the supervised model against the IsolationForest baseline and explains why anomalous does not mean fraudulent.',
    'Chooses the threshold from stated costs and the 25-alert capacity on validation, and compares cost with no model and with reviewing everything.',
    'Shows the daily monitors, explains why alert volume alone missed the card-testing attack, and proposes an owner and a response.',
    'States assumptions and limits: synthetic data, inflated fraud rate, reviewed fraud always stopped, amount as the only loss.',
  ],
  stretch: [
    'Add the IsolationForest score as a feature of the gradient-boosted model and test whether validation AP improves, especially after day 53.',
    'Engineer card-level features (amount relative to the card\'s median, count of distinct merchants in an hour) from a card_id column, computed strictly from earlier transactions.',
    'Add a population stability index on the score distribution to the daily monitor and compare how quickly it reacts with the velocity flag.',
    'Production version: compute velocity features in a streaming feature store from Kafka events, serve the model behind a low-latency endpoint, track versions in MLflow, and route alerts to a case-management queue.',
  ],
  tools: ['scikit-learn', 'XGBoost', 'LightGBM', 'Apache Kafka', 'Apache Flink', 'Feast', 'MLflow'],
};
