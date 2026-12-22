// ML engineering project: a mini feature store with point-in-time joins. See content/PROJECT_SPEC.md.

export default {
  id: 'proj-feature-store',
  course: 'mle',
  title: 'Build a mini feature store: point-in-time training data and online serving',
  domain: 'retail',
  level: 'Advanced',
  minutes: 140,
  roles: ['ML engineer', 'ML platform engineer', 'Data scientist'],
  skills: [
    'Declaring entities and features as versioned definitions',
    'Computing time-windowed aggregates efficiently over a calendar',
    'Point-in-time correct joins with merge_asof (no future leakage)',
    'Materialising an online store with freshness and TTL',
    'Detecting training/serving skew by comparing two code paths',
    'Recognising leakage by its symptoms: offline scores that are too good',
  ],
  trend: `Once a company has more than a handful of models, the same features (a customer's spend last month, a driver's trips today) get rebuilt by each team, slightly differently, in training and in serving. Feature stores such as Feast, Tecton, Databricks Feature Store and Vertex AI Feature Store exist to define each feature once, build leak-free training sets from history, and serve the same values online at low latency.`,
  brief: `You are on the ML platform team of an online retailer. Two problems keep recurring. A churn model looked excellent offline and disappointing in production, and a post-mortem found that its training set had been joined to features computed after the moment each prediction would have been made. Separately, the recommendation API computes "spend in the last 30 days" in its own code, and nobody is sure it matches the training pipeline.

Your stakeholder, Laura Mendes, the ML platform lead, asks for a minimal feature store that the churn team can adopt:

1. **Definitions as data**: each feature has an entity, a source column, an aggregation and a window, and a version derived from its definition.
2. **Offline store**: daily snapshots of every feature for every customer.
3. **Training sets** built with a **point-in-time join**: each label row gets the feature values that were available at its event time, never later.
4. **Online store**: the latest values per customer for low-latency lookups, with a **TTL** so stale values are not served silently.
5. A **skew check** that compares what the online path serves with what the offline definitions say, and names the features that disagree.

Everything is pandas and numpy in memory; a real deployment uses a warehouse or Parquet files offline and a key-value store such as Redis or DynamoDB online. The data is synthetic.`,
  data: `**make_data(21)** in the setup generates 300 customers (**CUSTOMER_IDS**, U000 to U299) and about 8,500 transactions (**TX**: customer_id, ts, amount) from 1 January to 30 April 2026. Each customer has their own purchase rate, and many stop buying at a random date, so churn is real. **LABELS** has 600 rows (two per customer) with an **event_time** between 1 February and 30 March and **churned** = 1 if the customer made no purchase in the 30 days after event_time (about 29 percent). The setup also defines **ENTITIES**, **FEATURE_DEFS** (tx_count_7d, spend_sum_30d, spend_mean_30d, tx_count_90d) and **START** and **END** (1 January and 1 May). All timestamps are datetime64[ns].`,
  steps: [
    { h: 'Step 1: entities and versioned feature definitions',
      md: `A feature store starts with definitions, not data. Look at **FEATURE_DEFS**: each entry names an entity, a source column, an aggregation and a window in days.

Write **feature_version(d)**: the first 8 hex characters of the SHA-256 of json.dumps(d, sort_keys=True).encode(). Then write **register_features(defs, entities=ENTITIES)** returning a dict name -> definition plus a **version** key. Raise ValueError for a duplicate name, an entity not in entities, an aggregation other than 'count', 'sum' or 'mean', or a window_days that is not a positive int.

Create **REGISTRY = register_features(FEATURE_DEFS)** and **FEATURES = list(REGISTRY)**.

In Feast, the open-source feature store, the same declarations look like this:

~~~python
from datetime import timedelta
from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, Int64

customer = Entity(name="customer", join_keys=["customer_id"])
daily = FileSource(path="data/customer_daily.parquet", timestamp_field="feature_ts")
customer_activity = FeatureView(
    name="customer_activity", entities=[customer], ttl=timedelta(days=2),
    schema=[Field(name="tx_count_7d", dtype=Int64), Field(name="spend_sum_30d", dtype=Float32)],
    source=daily)
~~~

**What a senior engineer checks:** that the version changes whenever the meaning changes. If someone edits spend_sum_30d to a 28-day window, models trained on the old definition must not quietly be served the new one. A version derived from the definition makes that mismatch detectable.`,
      setup: `import hashlib
import json
import numpy as np
import pandas as pd

ENTITIES = {'customer': {'join_key': 'customer_id'}}
FEATURE_DEFS = [
    {'name': 'tx_count_7d',    'entity': 'customer', 'column': 'amount', 'agg': 'count', 'window_days': 7},
    {'name': 'spend_sum_30d',  'entity': 'customer', 'column': 'amount', 'agg': 'sum',   'window_days': 30},
    {'name': 'spend_mean_30d', 'entity': 'customer', 'column': 'amount', 'agg': 'mean',  'window_days': 30},
    {'name': 'tx_count_90d',   'entity': 'customer', 'column': 'amount', 'agg': 'count', 'window_days': 90},
]
START, END = pd.Timestamp('2026-01-01'), pd.Timestamp('2026-05-01')

def make_data(seed=21):
    rng = np.random.default_rng(seed)
    ids = np.array(['U%03d' % i for i in range(300)])
    rate = rng.gamma(1.5, 0.2, len(ids))                  # purchases per day
    stop = START + pd.to_timedelta(rng.uniform(30, 160, len(ids)), unit='D')   # some customers lapse
    cols = {'customer_id': [], 'ts': [], 'amount': []}
    for cid, lam, s in zip(ids, rate, stop):
        n = rng.poisson(lam * 120)
        ts = START + pd.to_timedelta(np.sort(rng.uniform(0, 120 * 86400, n)), unit='s')
        ts = ts[ts < s]
        cols['customer_id'] += [cid] * len(ts)
        cols['ts'] += list(ts)
        cols['amount'] += list(rng.lognormal(3.5, 0.7, len(ts)).round(2))
    tx = pd.DataFrame(cols).sort_values('ts').reset_index(drop=True)
    tx['ts'] = tx['ts'].astype('datetime64[ns]')
    ev = START + pd.Timedelta(days=31) + pd.to_timedelta(rng.uniform(0, 58 * 86400, 2 * len(ids)), unit='s')
    labels = pd.DataFrame({'customer_id': np.tile(ids, 2), 'event_time': ev.floor('s')})
    labels['event_time'] = labels['event_time'].astype('datetime64[ns]')
    by = {c: g['ts'].to_numpy() for c, g in tx.groupby('customer_id')}
    churned = []
    for c, t in zip(labels['customer_id'], labels['event_time'].to_numpy()):
        arr = by.get(c, np.array([], dtype=t.dtype))
        i = np.searchsorted(arr, t, side='right')
        churned.append(int(not (i < len(arr) and arr[i] <= t + np.timedelta64(30, 'D'))))
    labels['churned'] = churned
    return ids, tx, labels.sort_values('event_time').reset_index(drop=True)

CUSTOMER_IDS, TX, LABELS = make_data(21)
`,
      starter: `def feature_version(d):
    return ''

def register_features(defs, entities=ENTITIES):
    return {d['name']: d for d in defs}

REGISTRY = register_features(FEATURE_DEFS)
FEATURES = list(REGISTRY)
`,
      tests: `import copy
assert FEATURES == ['tx_count_7d', 'spend_sum_30d', 'spend_mean_30d', 'tx_count_90d']
v = REGISTRY['spend_sum_30d']['version']
assert v == hashlib.sha256(json.dumps(FEATURE_DEFS[1], sort_keys=True).encode()).hexdigest()[:8]
assert len({r['version'] for r in REGISTRY.values()}) == 4
assert 'version' not in FEATURE_DEFS[0], 'do not modify the input definitions'
d2 = copy.deepcopy(FEATURE_DEFS)
d2[1]['window_days'] = 28
assert register_features(d2)['spend_sum_30d']['version'] != v, 'a changed window must change the version'
assert register_features(copy.deepcopy(FEATURE_DEFS))['spend_sum_30d']['version'] == v
for bad in [FEATURE_DEFS + [FEATURE_DEFS[0]],
            [dict(FEATURE_DEFS[0], entity='store')],
            [dict(FEATURE_DEFS[0], agg='median')],
            [dict(FEATURE_DEFS[0], window_days=0)],
            [dict(FEATURE_DEFS[0], window_days=7.5)]]:
    try:
        register_features(bad)
        raise AssertionError('should raise ValueError: ' + str(bad[-1]))
    except ValueError:
        pass
print('All tests passed!')
`,
    },
    { h: 'Step 2: the offline store as daily snapshots',
      md: `Write **daily_snapshots(tx, registry, customer_ids, start=START, end=END)** returning one row per customer per day with columns **customer_id, feature_ts**, then one column per feature in registry order.

- feature_ts runs over every midnight from start + 1 day to end inclusive (2 January to 1 May: 120 snapshots).
- The snapshot at time T for a window of w days aggregates the transactions with T - w days <= ts < T. So the 2 March snapshot covers whole days up to and including 1 March, and nothing from 2 March itself.
- count and sum are 0 when there are no transactions in the window; mean is NaN, because a mean of nothing is unknown, not zero.
- Every customer in customer_ids gets every day, even with no transactions.

Create **SNAPSHOTS = daily_snapshots(TX, REGISTRY, CUSTOMER_IDS)** (36,000 rows).

You can loop over days, but you will be faster with arrays: count and sum transactions per customer per day into two (customers x days) matrices, take cumulative sums along the day axis with a leading zero column, and get any window as a difference of two cumulative sums. This is the same idea a warehouse uses when it computes rolling features from a daily aggregate table instead of from raw events.

**What a senior engineer checks:** the boundary convention, written down and tested. Is a transaction at exactly midnight in yesterday's window or today's? Training and serving must agree on the answer, and step 5 shows what happens when they do not.`,
      starter: `def daily_snapshots(tx, registry, customer_ids, start=START, end=END):
    return pd.DataFrame(columns=['customer_id', 'feature_ts'] + list(registry))

SNAPSHOTS = daily_snapshots(TX, REGISTRY, CUSTOMER_IDS)
`,
      tests: `assert SNAPSHOTS.shape == (300 * 120, 6), SNAPSHOTS.shape
assert list(SNAPSHOTS.columns) == ['customer_id', 'feature_ts'] + FEATURES
assert SNAPSHOTS['feature_ts'].min() == pd.Timestamp('2026-01-02') and SNAPSHOTS['feature_ts'].max() == END
assert not SNAPSHOTS.duplicated(['customer_id', 'feature_ts']).any()
snap = SNAPSHOTS.set_index(['customer_id', 'feature_ts'])
for cid, day in [('U000', '2026-02-10'), ('U017', '2026-03-31'), ('U123', '2026-04-15'), ('U250', '2026-01-20'), ('U299', '2026-05-01')]:
    T = pd.Timestamp(day)
    t = TX[TX['customer_id'] == cid]
    for name, d in REGISTRY.items():
        w = t[(t['ts'] >= T - pd.Timedelta(days=d['window_days'])) & (t['ts'] < T)]['amount']
        exp = {'count': len(w), 'sum': w.sum(), 'mean': w.mean() if len(w) else np.nan}[d['agg']]
        got = snap.loc[(cid, T), name]
        assert (np.isnan(exp) and np.isnan(got)) or abs(got - exp) < 1e-6, (cid, day, name, got, exp)
none = SNAPSHOTS['spend_sum_30d'] == 0
assert none.any() and SNAPSHOTS.loc[none, 'spend_mean_30d'].isna().all() and SNAPSHOTS.loc[~none, 'spend_mean_30d'].notna().all()
print('All tests passed!')
`,
    },
    { h: 'Step 3: point-in-time correct training sets',
      md: `For each label row you must use the features **as they were at event_time**: the latest snapshot with feature_ts <= event_time for that customer. Joining "the current features" instead lets the model see the future, here the very purchases that decide whether the customer churned.

Write **training_set(labels, snapshots, registry, ttl=pd.Timedelta(days=2))** using **pd.merge_asof** with left_on='event_time', right_on='feature_ts', by='customer_id', direction='backward' and tolerance=ttl. merge_asof needs both sides sorted by their time column, so remember each label's original position and restore that order afterwards. If the newest snapshot is older than ttl (a pipeline outage), the features must be missing, not silently stale. Return the label columns, then feature_ts, then the features, with the index reset. Then create **TRAIN_SET = training_set(LABELS, SNAPSHOTS, REGISTRY)**.

Feast does the same in one call:

~~~python
training_df = store.get_historical_features(
    entity_df=labels,     # customer_id, event_timestamp, churned
    features=["customer_activity:tx_count_7d", "customer_activity:spend_sum_30d"],
).to_df()
~~~

The tests also train a small model twice, once on your point-in-time set and once on a naive join to the latest snapshot. The naive model scores clearly higher offline. That gap is not skill; it is leakage, and in production it disappears.

**What a senior engineer checks:** feature_ts <= event_time on every row, and a spot check that recomputes a few rows from raw events. When an offline metric jumps after a data change, the first question is "what could this model see that it should not?"`,
      starter: `def training_set(labels, snapshots, registry, ttl=pd.Timedelta(days=2)):
    latest = snapshots[snapshots['feature_ts'] == snapshots['feature_ts'].max()]
    return labels.merge(latest, on='customer_id', how='left')

TRAIN_SET = training_set(LABELS, SNAPSHOTS, REGISTRY)
`,
      tests: `from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
assert list(TRAIN_SET.columns) == ['customer_id', 'event_time', 'churned', 'feature_ts'] + FEATURES
assert len(TRAIN_SET) == len(LABELS) and (TRAIN_SET['customer_id'] == LABELS['customer_id']).all()
assert (TRAIN_SET['event_time'] == LABELS['event_time']).all(), 'keep the label order'
assert (TRAIN_SET['feature_ts'] <= TRAIN_SET['event_time']).all(), 'no feature from the future'
assert (TRAIN_SET['event_time'] - TRAIN_SET['feature_ts'] < pd.Timedelta(days=1)).all()
for i in [0, 137, 422, 599]:
    r = TRAIN_SET.iloc[i]
    T = r['event_time'].floor('D')
    t = TX[(TX['customer_id'] == r['customer_id']) & (TX['ts'] >= T - pd.Timedelta(days=7)) & (TX['ts'] < T)]
    assert r['tx_count_7d'] == len(t), i
gap = SNAPSHOTS[~SNAPSHOTS['feature_ts'].between(pd.Timestamp('2026-02-10'), pd.Timestamp('2026-02-14'))]
g = training_set(LABELS, gap, REGISTRY)
mid = g['event_time'].between(pd.Timestamp('2026-02-12'), pd.Timestamp('2026-02-14 23:59'))
assert mid.any() and g.loc[mid, FEATURES].isna().all().all(), 'snapshots older than ttl must not be used'
early = g['event_time'].between(pd.Timestamp('2026-02-09'), pd.Timestamp('2026-02-10 23:59'))
assert g.loc[early, 'tx_count_7d'].notna().all()
def holdout_auc(df):
    X = df[FEATURES].fillna(0).to_numpy()
    y = df['churned'].to_numpy()
    h = len(df) // 2
    m = LogisticRegression(max_iter=1000).fit(X[:h], y[:h])
    return roc_auc_score(y[h:], m.predict_proba(X[h:])[:, 1])
naive = LABELS.merge(SNAPSHOTS[SNAPSHOTS['feature_ts'] == END], on='customer_id')
pit_auc, naive_auc = holdout_auc(TRAIN_SET), holdout_auc(naive)
print('point-in-time AUC %.3f, naive (leaky) AUC %.3f' % (pit_auc, naive_auc))
assert naive_auc > pit_auc + 0.05
print('All tests passed!')
`,
    },
    { h: 'Step 4: the online store with a TTL',
      md: `At prediction time the API cannot scan history. It needs one lookup by key returning the latest values. Write a class **OnlineStore(features, ttl=pd.Timedelta(hours=36))** with:

- **rows**: dict customer_id -> (feature_ts, {feature: value}),
- **materialize(snapshots, as_of)**: for each customer, take their latest snapshot with feature_ts <= as_of and write it only if it is newer than what the store holds (a late or repeated job must never overwrite fresh values with old ones). Return the number of customers written.
- **get(customer_id, now)**: the stored values as a new dict; if the customer is unknown or now - feature_ts > ttl, a dict with every feature set to None.

Then create **NOW = pd.Timestamp('2026-05-01')**, **store = OnlineStore(FEATURES)** and materialise SNAPSHOTS as of NOW.

The TTL encodes a promise: daily snapshots should never be more than a day and a half old. When the batch job breaks, the store returns None rather than week-old numbers, and the model's fallback (a default score, or a rule) takes over visibly instead of the model quietly degrading.

~~~python
store.materialize_incremental(end_date=datetime.utcnow())
features = store.get_online_features(
    features=["customer_activity:tx_count_7d"],
    entity_rows=[{"customer_id": "U042"}]).to_dict()
~~~

**What a senior engineer checks:** that "missing" and "zero" stay different all the way to the model, and that the store's freshness (now minus feature_ts) is itself monitored with an alert well before the TTL is reached.`,
      starter: `class OnlineStore:
    def __init__(self, features, ttl=pd.Timedelta(hours=36)):
        self.features, self.ttl = list(features), ttl
        self.rows = {}

    def materialize(self, snapshots, as_of):
        return 0

    def get(self, customer_id, now):
        return {f: 0 for f in self.features}

NOW = pd.Timestamp('2026-05-01')
store = OnlineStore(FEATURES)
store.materialize(SNAPSHOTS, NOW)
`,
      tests: `def same(a, b):
    return all((pd.isna(a[f]) and pd.isna(b[f])) or a[f] == b[f] for f in FEATURES)
snap = SNAPSHOTS.set_index(['customer_id', 'feature_ts'])
assert len(store.rows) == 300
assert same(store.get('U042', NOW), snap.loc[('U042', NOW), FEATURES].to_dict())
s = OnlineStore(FEATURES)
t = pd.Timestamp('2026-04-10 12:00')
assert s.materialize(SNAPSHOTS, t) == 300
v = s.get('U001', t + pd.Timedelta(hours=1))
assert same(v, snap.loc[('U001', pd.Timestamp('2026-04-10')), FEATURES].to_dict())
v['tx_count_7d'] = -1
assert s.get('U001', t)['tx_count_7d'] != -1, 'get must return a copy'
assert s.get('U001', pd.Timestamp('2026-04-11 12:00'))['tx_count_90d'] is not None
assert all(x is None for x in s.get('U001', pd.Timestamp('2026-04-11 12:01')).values()), 'expired after 36 hours'
assert s.materialize(SNAPSHOTS, pd.Timestamp('2026-04-05')) == 0, 'older snapshots must not overwrite'
assert s.rows['U001'][0] == pd.Timestamp('2026-04-10')
assert all(x is None for x in s.get('NOPE', t).values())
print('All tests passed!')
`,
    },
    { h: 'Step 5: detect training/serving skew',
      md: `The setup adds **serving_features(cust_tx, now)**, written by the checkout team for the live recommendation API. It recomputes the four features on request from one customer's transactions. Read it, but do not fix it yet: your job is to build the check that would have caught it.

Write **skew_report(expected, served, features, key='customer_id', rtol=1e-6)**. Join the two frames on key; for each feature return {'mismatch_rate', 'mean_abs_diff'}. Two values match if np.isclose(a, b, rtol=rtol, atol=1e-9) or both are missing; a value missing on one side only is a mismatch. mean_abs_diff averages |a - b| over rows where both are present (0.0 if none).

Then build **expected** (one row per customer from store.get(c, NOW)) and **served** (one row per customer from serving_features, passing each customer's transactions, or TX.iloc[0:0] if they have none), and create **skew = skew_report(expected, served, FEATURES)** and **skewed** = the sorted names with mismatch_rate above 0.01.

Two features should fail, for two different classic reasons. Find both in serving_features and describe them in your write-up: one is a window boundary written differently, the other is a disagreement about what "no transactions" means. Neither shows up as an error; both quietly change what the model sees in production.

**What a senior engineer checks:** that skew is measured continuously, by logging the features actually served and comparing a sample with the offline values for the same entity and time. The durable fix is architectural: one definition, computed by one code path, feeding both stores.`,
      setup: `def serving_features(cust_tx, now):
    # Written by the checkout team for the live recommendation API.
    ts, amt = cust_tx['ts'], cust_tx['amount']
    last7 = (ts >= now - pd.Timedelta(days=6)) & (ts < now)
    last30 = (ts >= now - pd.Timedelta(days=30)) & (ts < now)
    last90 = (ts >= now - pd.Timedelta(days=90)) & (ts < now)
    spend30 = float(amt[last30].sum())
    n30 = int(last30.sum())
    return {'tx_count_7d': int(last7.sum()),
            'spend_sum_30d': spend30,
            'spend_mean_30d': spend30 / n30 if n30 else 0.0,
            'tx_count_90d': int(last90.sum())}
`,
      starter: `def skew_report(expected, served, features, key='customer_id', rtol=1e-6):
    return {f: {'mismatch_rate': 0.0, 'mean_abs_diff': 0.0} for f in features}

expected = pd.DataFrame([dict(customer_id=c, **store.get(c, NOW)) for c in CUSTOMER_IDS])
served = expected.copy()
skew = skew_report(expected, served, FEATURES)
skewed = []
`,
      tests: `e = pd.DataFrame({'customer_id': ['a', 'b', 'c', 'd'], 'x': [1.0, np.nan, 3.0, np.nan]})
s = pd.DataFrame({'customer_id': ['d', 'c', 'b', 'a'], 'x': [0.0, 4.0, np.nan, 1.0]})
r = skew_report(e, s, ['x'])['x']
assert abs(r['mismatch_rate'] - 0.5) < 1e-12 and abs(r['mean_abs_diff'] - 0.5) < 1e-12, r
assert skew_report(e, e, ['x'])['x']['mismatch_rate'] == 0.0
assert len(expected) == len(served) == 300
assert skewed == ['spend_mean_30d', 'tx_count_7d'], skewed
assert skew['spend_sum_30d']['mismatch_rate'] == 0.0 and skew['tx_count_90d']['mismatch_rate'] == 0.0
m = expected.merge(served, on='customer_id', suffixes=('_exp', '_srv'))
bad_mean = ~np.isclose(m['spend_mean_30d_exp'].astype(float), m['spend_mean_30d_srv'].astype(float)) & ~(m['spend_mean_30d_exp'].isna() & m['spend_mean_30d_srv'].isna())
assert m.loc[bad_mean, 'spend_mean_30d_exp'].isna().all(), 'the mean skew comes from missing values'
assert (m['tx_count_7d_srv'] <= m['tx_count_7d_exp']).all(), 'the 7-day skew comes from a narrower window'
for f, v in skew.items():
    print(f, v)
print('All tests passed!')
`,
    },
  ],
  rubric: [
    'Shows the feature definitions with their versions and explains how a change to a definition is detected downstream.',
    'States the snapshot boundary convention precisely and proves it with a recomputation from raw events.',
    'Demonstrates leakage with the naive join, reports both AUCs, and explains why the higher number is the wrong one.',
    'Explains the TTL, the never-overwrite-with-older rule, and how missing values are handled from the online store to the model.',
    'Names both skew causes in serving_features with evidence from the skew report, and proposes the architectural fix rather than only patching the two lines.',
  ],
  stretch: [
    'Add a feature availability delay: snapshots for day T only become usable at T + 3 hours, as when the batch job finishes after midnight, and show how the point-in-time join must change.',
    'Add a second entity (product) and a feature joined on both customer and product, and extend training_set to handle two keys.',
    'Store the online rows in a sqlite3 table keyed by customer_id with a feature_ts column and enforce the TTL in the query.',
    'At production scale: define the features in Feast, write snapshots to Parquet or a warehouse table, build training sets with get_historical_features, materialise to Redis, and log served features to compare with the offline store daily.',
  ],
  tools: ['Feast', 'Tecton', 'Databricks Feature Store', 'Vertex AI Feature Store', 'Redis', 'Amazon DynamoDB', 'Apache Airflow'],
};
