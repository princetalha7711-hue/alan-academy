// ML engineering project: data contracts and validation for an ingestion pipeline. See content/PROJECT_SPEC.md.

export default {
  id: 'proj-data-quality-pipeline',
  course: 'mle',
  title: 'Data contracts and a self-checking ingestion pipeline',
  domain: 'retail',
  level: 'Intermediate',
  minutes: 130,
  roles: ['Data engineer', 'ML engineer', 'Analytics engineer'],
  skills: [
    'Writing a schema contract as data, not as scattered if-statements',
    'Row-level validation with quarantine and machine-readable reasons',
    'Dataset-level checks: uniqueness, volume, freshness, distribution shift (PSI)',
    'Idempotent incremental loads with a watermark and an upsert',
    'Reconciling every input row to exactly one outcome',
    'Designing run reports that an on-call engineer can act on',
  ],
  trend: `Most production model failures trace back to the data feeding them, not to the model. Teams now treat the interface between a producing service and its consumers as a contract with an owner, checked on every load, using tools such as dbt tests, Great Expectations, pandera and Soda. The pattern you build here sits in front of every feature table and dashboard in a modern data platform.`,
  brief: `You join the data platform team of an online retailer. Orders arrive from the checkout service once a day as a batch. Last quarter the recommendation model's training data silently doubled some orders, and a currency code change from "USD" to "usd" made a week of revenue vanish from a dashboard. Nobody noticed for days.

Your stakeholder, Priya Raman, the analytics engineering lead, wants an ingestion job that:

1. checks each batch against a **written contract** (columns, types, nullability, ranges, allowed values),
2. moves bad rows to a **quarantine** with a reason instead of dropping them,
3. runs **dataset-level checks**: duplicate keys, volume, freshness and distribution shift,
4. loads good rows **incrementally and idempotently**, so a retried job never double-counts,
5. writes a **run report** in which every input row is accounted for.

You will run four daily batches through the job. One contains late status updates and redelivered rows, one has a shifted amount distribution, and one arrives with a renamed column. The job should load the first three with the right warnings and refuse the fourth.

Everything runs in pandas in memory. The structure carries over directly to an Airflow or Dagster task writing to a Delta Lake or Iceberg table.`,
  data: `The setup defines **CONTRACT** (a dict of column rules), **CUSTOMERS** (200 known customer ids, the reference table for referential integrity), **BATCHES** (a list of four DataFrames generated with np.random.default_rng(7)), **BATCH_NOW** (the time each batch is processed) and **REFERENCE** (5,000 historical order amounts used as the baseline for drift checks).

Each batch has about 600 orders with lognormal amounts. About 1 percent each have a missing customer_id, an unknown customer (C9999), a negative amount, or the currency "usd". Batch 2 also contains 60 status updates (to "shipped") for orders first seen in batch 1, and 15 rows delivered twice. Batch 3's amounts are 1.8 times larger. Batch 4 renames amount to amount_usd and adds a channel column.`,
  steps: [
    { h: 'Step 1: check the schema against the contract',
      md: `A contract is only useful if it lives in one place as data that both the producer and the consumer can read. Look at **CONTRACT** in the setup: each column has a type ('str', 'float', 'int', 'datetime'), a nullable flag, and optional min, max, allowed and unique rules.

Write **check_schema(df, contract)** that returns a sorted list of problem strings:

- "missing column: <name>" for each contract column absent from df,
- "unexpected column: <name>" for each df column not in the contract,
- "type mismatch: <name> expected <type>" for each present column whose dtype does not match. Treat int columns as acceptable for 'float'. Use pandas.api.types (is_string_dtype, is_float_dtype, is_integer_dtype, is_datetime64_any_dtype) and also accept object dtype for 'str', so the code works on pandas 2 and 3.

An empty list means the batch is structurally loadable.

**What a senior engineer checks:** that schema checks run before any row logic, because a renamed column makes every row look invalid and floods the quarantine with noise. Whether unexpected columns should fail the load is a policy decision; here they do, so the producing team has to announce changes rather than ship them silently.`,
      setup: `import numpy as np
import pandas as pd

CONTRACT = {
    'order_id':    {'type': 'str', 'nullable': False, 'unique': True},
    'customer_id': {'type': 'str', 'nullable': False},
    'amount':      {'type': 'float', 'nullable': False, 'min': 0.0, 'max': 5000.0},
    'currency':    {'type': 'str', 'nullable': False, 'allowed': ['USD', 'EUR', 'GBP']},
    'status':      {'type': 'str', 'nullable': False, 'allowed': ['placed', 'paid', 'shipped', 'cancelled']},
    'updated_at':  {'type': 'datetime', 'nullable': False},
}
CUSTOMERS = pd.Series(['C%04d' % i for i in range(200)])

def _orders(rng, start, first_id, n, amount_scale=1.0):
    ts = pd.Timestamp(start) + pd.to_timedelta(np.sort(rng.integers(0, 22 * 3600, n)), unit='s')
    df = pd.DataFrame({
        'order_id': ['O%06d' % i for i in range(first_id, first_id + n)],
        'customer_id': rng.choice(CUSTOMERS.to_numpy(), n),
        'amount': (rng.lognormal(3.8, 0.6, n) * amount_scale).round(2),
        'currency': rng.choice(['USD', 'EUR', 'GBP'], n, p=[0.6, 0.25, 0.15]),
        'status': rng.choice(['placed', 'paid'], n, p=[0.3, 0.7]),
        'updated_at': ts})
    r = rng.random(n)
    df.loc[r < 0.01, 'customer_id'] = None
    df.loc[(r >= 0.01) & (r < 0.02), 'customer_id'] = 'C9999'
    df.loc[(r >= 0.02) & (r < 0.03), 'amount'] = -df.loc[(r >= 0.02) & (r < 0.03), 'amount']
    df.loc[(r >= 0.03) & (r < 0.04), 'currency'] = 'usd'
    return df

def make_batches(seed=7):
    rng = np.random.default_rng(seed)
    b1 = _orders(rng, '2026-03-01', 0, 600)
    b2 = _orders(rng, '2026-03-02', 600, 600)
    upd = b1[b1['customer_id'].isin(CUSTOMERS) & (b1['amount'] > 0) & (b1['currency'] != 'usd')].sample(60, random_state=1).copy()
    upd['status'] = 'shipped'
    upd['updated_at'] = pd.Timestamp('2026-03-02 12:00') + pd.to_timedelta(np.arange(60), unit='min')
    dup = b2.sample(15, random_state=2)
    b2 = pd.concat([b2, upd, dup]).sort_values('updated_at').reset_index(drop=True)
    b3 = _orders(rng, '2026-03-03', 1200, 600, amount_scale=1.8)
    b4 = _orders(rng, '2026-03-04', 1800, 600).rename(columns={'amount': 'amount_usd'})
    b4['channel'] = 'app'
    return [b1, b2, b3, b4]

BATCHES = make_batches(7)
BATCH_NOW = [pd.Timestamp('2026-03-0%d 23:00' % d) for d in (1, 2, 3, 4)]
REFERENCE = {'amount': np.random.default_rng(11).lognormal(3.8, 0.6, 5000).round(2)}
`,
      starter: `def check_schema(df, contract):
    problems = []
    # missing columns, unexpected columns, type mismatches
    return sorted(problems)
`,
      tests: `assert check_schema(BATCHES[0], CONTRACT) == [], check_schema(BATCHES[0], CONTRACT)
assert check_schema(BATCHES[3], CONTRACT) == ['missing column: amount', 'unexpected column: amount_usd', 'unexpected column: channel'], check_schema(BATCHES[3], CONTRACT)
b = BATCHES[0].copy()
b['amount'] = b['amount'].astype(str)
b['updated_at'] = b['updated_at'].astype(str)
assert check_schema(b, CONTRACT) == ['type mismatch: amount expected float', 'type mismatch: updated_at expected datetime'], check_schema(b, CONTRACT)
b = BATCHES[0].copy()
b['amount'] = 10
assert check_schema(b, CONTRACT) == [], 'int is acceptable for float'
print('All tests passed!')
`,
    },
    { h: 'Step 2: row-level validation and quarantine',
      md: `Write **validate_rows(df, contract, customers)** returning **(good, quarantine)**. Walk the contract in order and, for each column, record these reasons:

- "null:<col>" if the value is missing and the column is not nullable (no further checks on that value),
- "range:<col>" if the value is below min or above max,
- "allowed:<col>" if an allowed list exists and the value is not in it.

Then add "fk:customer_id" if customer_id is present but not in **customers** (referential integrity). Join a row's reasons with ";" in that order, for example "null:customer_id;range:amount". **good** holds rows with no reason; **quarantine** holds the rest plus a **reason** column. Reset both indexes and do not modify the input.

Quarantine instead of dropping because a bad row is evidence. When the checkout team asks why 7 orders are missing from revenue, you can show them the rows and the rule each one broke. Every reason string must be stable and machine-readable so the reasons can be counted, trended and alerted on.

**What a senior engineer checks:** that a row with several problems reports all of them (fixing one would otherwise reveal the next a day later), that a null is not also reported as out of range, and that case-sensitive allowed values such as "usd" are rejected rather than silently normalised. Normalising is a separate, explicit transformation with its own test.`,
      starter: `def validate_rows(df, contract, customers):
    # build a reason string per row, then split
    return df, df.iloc[0:0]
`,
      tests: `before = BATCHES[0].copy()
good, quar = validate_rows(BATCHES[0], CONTRACT, CUSTOMERS)
assert BATCHES[0].equals(before), 'do not modify the input'
assert len(good) + len(quar) == len(BATCHES[0]) and 'reason' in quar.columns and 'reason' not in good.columns
assert good['customer_id'].isin(set(CUSTOMERS)).all() and (good['amount'] >= 0).all()
assert good['currency'].isin(['USD', 'EUR', 'GBP']).all()
assert (quar['reason'] == 'null:customer_id').sum() == BATCHES[0]['customer_id'].isna().sum()
assert (quar['reason'] == 'fk:customer_id').sum() == (BATCHES[0]['customer_id'] == 'C9999').sum()
assert list(good.index) == list(range(len(good))) and list(quar.index) == list(range(len(quar)))
t = BATCHES[0].iloc[:4].copy().reset_index(drop=True)
t.loc[0, 'customer_id'] = None
t.loc[0, 'amount'] = -5.0
t.loc[1, 'amount'] = 6000.0
t.loc[2, 'currency'] = None
t.loc[3, 'status'] = 'lost'
t.loc[3, 'customer_id'] = 'C9999'
g, q = validate_rows(t, CONTRACT, CUSTOMERS)
assert len(g) == 0
assert q['reason'].tolist() == ['null:customer_id;range:amount', 'range:amount', 'null:currency', 'allowed:status;fk:customer_id'], q['reason'].tolist()
print('All tests passed!')
`,
    },
    { h: 'Step 3: dataset-level checks and the population stability index',
      md: `Some problems are invisible row by row: a key repeated twice, a batch a tenth of its usual size, a feed that stopped updating, or amounts that are each plausible but together have shifted.

First write **psi(expected, actual, bins=10)**, the population stability index. Take the inner bin edges from the quantiles of expected: np.quantile(expected, np.linspace(0, 1, bins + 1))[1:-1]. Assign values to bins with np.searchsorted(inner, x, side='right') and count with np.bincount(..., minlength=bins). Convert counts to proportions e_i and a_i, clip both at 1e-6 so empty bins do not produce log(0), and return

PSI = sum over bins of (a_i - e_i) ln(a_i / e_i)

Each term is positive whenever a_i differs from e_i, so PSI is 0 only when the distributions match bin for bin. A common rule of thumb reads under 0.1 as stable, 0.1 to 0.25 as worth a look, and above 0.25 as a real shift.

Then write **dataset_checks(df, contract, reference, now, max_age=pd.Timedelta(hours=6), min_rows=100, psi_limit=0.25)** returning a dict of name -> {'passed': bool, 'value': number}:

- "unique:<col>" for each contract column with unique True; value is the number of duplicated keys (df[col].duplicated().sum()),
- "volume": value len(df), passed if at least min_rows,
- "freshness": value is the hours between now and the newest updated_at, passed if at most max_age,
- "psi:<col>" for each column in reference; passed if below psi_limit.

**What a senior engineer checks:** that thresholds are arguments with defaults, not constants buried in code, and that every check reports its measured value, not just pass or fail. On the day an alert fires, "PSI 0.87" tells the on-call engineer far more than "drift: failed".`,
      starter: `def psi(expected, actual, bins=10):
    return 0.0

def dataset_checks(df, contract, reference, now, max_age=pd.Timedelta(hours=6), min_rows=100, psi_limit=0.25):
    return {}
`,
      tests: `ref = REFERENCE['amount']
assert psi(ref, ref) < 1e-9
assert abs(psi(np.arange(100), np.arange(50), bins=4) - 6.561157) < 1e-4, psi(np.arange(100), np.arange(50), bins=4)
same = np.random.default_rng(5).lognormal(3.8, 0.6, 2000)
assert psi(ref, same) < 0.1 and psi(ref, same * 1.8) > 0.25
g1, _ = validate_rows(BATCHES[0], CONTRACT, CUSTOMERS)
c1 = dataset_checks(g1, CONTRACT, REFERENCE, BATCH_NOW[0])
assert set(c1) == {'unique:order_id', 'volume', 'freshness', 'psi:amount'}, set(c1)
assert all(v['passed'] for v in c1.values()), c1
assert c1['volume']['value'] == len(g1) and 0 < c1['freshness']['value'] < 6
g2, _ = validate_rows(BATCHES[1], CONTRACT, CUSTOMERS)
c2 = dataset_checks(g2, CONTRACT, REFERENCE, BATCH_NOW[1])
assert not c2['unique:order_id']['passed'] and c2['unique:order_id']['value'] == 15
stale = dataset_checks(g1, CONTRACT, REFERENCE, BATCH_NOW[0] + pd.Timedelta(hours=12))
assert not stale['freshness']['passed'] and abs(stale['freshness']['value'] - c1['freshness']['value'] - 12) < 1e-9
g3, _ = validate_rows(BATCHES[2], CONTRACT, CUSTOMERS)
assert not dataset_checks(g3, CONTRACT, REFERENCE, BATCH_NOW[2])['psi:amount']['passed']
print('All tests passed!')
`,
    },
    { h: 'Step 4: an idempotent incremental load',
      md: `Jobs fail and get retried. Sources redeliver rows. A load that appends blindly will double-count both times. The fix is two ideas used together.

- A **watermark**: the largest updated_at loaded so far, stored as state between runs. Rows at or below it have already been seen.
- An **upsert** (merge) on the business key: a new order_id is inserted; a known order_id is updated only if the incoming updated_at is newer. Within one batch, keep the latest version of each order_id.

Write **load_batch(target, state, batch)** returning **(new_target, new_state, stats)**. state is a dict {'watermark': Timestamp or None}. new_target has one row per order_id, sorted by order_id with the index reset. stats has **inserted**, **updated** and **skipped** (len(batch) - inserted - updated). The new watermark is the larger of the old one and the batch's newest updated_at. Do not modify target or state.

The production version is a MERGE statement on a table format that supports it, such as Delta Lake:

~~~sql
MERGE INTO orders AS t
USING staged_batch AS s
ON t.order_id = s.order_id
WHEN MATCHED AND s.updated_at > t.updated_at THEN UPDATE SET *
WHEN NOT MATCHED THEN INSERT *
~~~

**What a senior engineer checks:** run the same batch twice and assert nothing changes; that is the definition of idempotent. Also ask what happens to a late row whose updated_at is below the watermark. Here it is skipped, which is safe but can lose a genuine late update. Because the upsert is itself idempotent, a common fix is to filter on watermark minus a lookback (say one day) and let the merge discard what it has already seen.`,
      starter: `def load_batch(target, state, batch):
    stats = {'inserted': 0, 'updated': 0, 'skipped': len(batch)}
    return target, state, stats
`,
      tests: `g1, _ = validate_rows(BATCHES[0], CONTRACT, CUSTOMERS)
g2, _ = validate_rows(BATCHES[1], CONTRACT, CUSTOMERS)
empty = BATCHES[0].iloc[0:0]
s0 = {'watermark': None}
t1, s1, st1 = load_batch(empty, s0, g1)
assert s0 == {'watermark': None}, 'do not modify state'
assert st1 == {'inserted': len(g1), 'updated': 0, 'skipped': 0}, st1
assert s1['watermark'] == g1['updated_at'].max() and t1['order_id'].is_unique
t2, s2, st2 = load_batch(t1, s1, g2)
assert st2['updated'] == 60 and (t2['status'] == 'shipped').sum() == 60, st2
assert st2['inserted'] == g2['order_id'].nunique() - 60 and st2['skipped'] == 15, st2
assert t2['order_id'].is_unique and len(t2) == len(t1) + st2['inserted']
assert list(t2['order_id']) == sorted(t2['order_id']) and list(t2.index) == list(range(len(t2)))
t3, s3, st3 = load_batch(t2, s2, g2)
assert st3['inserted'] == 0 and st3['updated'] == 0 and t3.equals(t2) and s3 == s2, 'a retried batch must change nothing'
late = t2.iloc[[0]].copy()
late['status'] = 'cancelled'
late['updated_at'] = s2['watermark'] - pd.Timedelta(days=1)
t4, s4, st4 = load_batch(t2, s2, late)
assert st4 == {'inserted': 0, 'updated': 0, 'skipped': 1} and t4.equals(t2) and s4 == s2
print('All tests passed!')
`,
    },
    { h: 'Step 5: run the job and write the report',
      md: `Now compose the pieces. Write **run_batch(batch_id, batch, target, state, now)** returning **(target, state, report)**:

1. Run check_schema(batch, CONTRACT). If it finds problems, return target and state unchanged with report keys **batch_id**, **rows_in**, **status** = "rejected", **schema_problems** and **watermark** (the unchanged one).
2. Otherwise validate the rows with CUSTOMERS, run dataset_checks on the good rows with REFERENCE and now, and load the good rows.
3. The report has **batch_id**, **rows_in**, **status** ("loaded" if every check passed, otherwise "loaded_with_warnings"), **warnings** (sorted names of failed checks), **quarantined** (row count), **quarantine_reasons** (dict reason -> count, where a row with "a;b" counts once under each), **checks**, **inserted**, **updated**, **skipped** and **watermark**.

Then start from **warehouse = BATCHES[0].iloc[0:0]** and **state = {'watermark': None}**, run the four batches in order with BATCH_NOW, and collect the reports in a list **reports**.

Notice the policy you are encoding. A schema break stops the load, because nothing downstream can trust the columns. Duplicates and drift load with a warning, because the merge already handles duplicates and a shift in amounts may be real (a sale, a price change) and needs a human decision, not a silent block.

**What a senior engineer checks:** the reconciliation. For every loaded batch, rows_in = quarantined + inserted + updated + skipped. If that equation ever fails, rows are leaking somewhere, and that alone should page someone.`,
      starter: `def run_batch(batch_id, batch, target, state, now):
    return target, state, {'batch_id': batch_id, 'status': 'loaded'}

warehouse = BATCHES[0].iloc[0:0]
state = {'watermark': None}
reports = []
`,
      tests: `assert len(reports) == 4, 'run all four batches'
assert [r['status'] for r in reports] == ['loaded', 'loaded_with_warnings', 'loaded_with_warnings', 'rejected'], [r['status'] for r in reports]
assert reports[1]['warnings'] == ['unique:order_id'] and reports[2]['warnings'] == ['psi:amount']
for r in reports[:3]:
    assert r['rows_in'] == r['quarantined'] + r['inserted'] + r['updated'] + r['skipped'], ('reconciliation', r['batch_id'])
    assert sum(r['quarantine_reasons'].values()) >= r['quarantined'] > 0
assert reports[1]['updated'] == 60 and reports[1]['skipped'] == 15
assert 'missing column: amount' in reports[3]['schema_problems']
assert reports[3]['watermark'] == reports[2]['watermark'] == state['watermark']
assert warehouse['order_id'].is_unique and len(warehouse) == sum(r['inserted'] for r in reports[:3])
assert not warehouse['order_id'].isin(BATCHES[3]['order_id']).any(), 'the rejected batch must not load'
_, _, again = run_batch(2, BATCHES[1], warehouse, state, BATCH_NOW[1])
assert again['inserted'] == 0 and again['updated'] == 0, 'replaying a batch must be a no-op'
for r in reports:
    print(r['batch_id'], r['status'], r.get('warnings', r.get('schema_problems')))
print('All tests passed!')
`,
    },
  ],
  rubric: [
    'Shows the contract as a single reviewed artifact and explains who owns it and how a change to it is announced.',
    'Reconciles every input row of every batch to exactly one outcome (quarantined, inserted, updated, skipped) and shows the totals add up.',
    'Explains each dataset check with its measured value, its threshold and why that threshold was chosen, including what PSI does and does not tell you.',
    'Demonstrates idempotency by replaying a batch, and discusses late-arriving updates and the lookback trade-off.',
    'States the blocking policy (what stops a load, what only warns) and argues for it from the cost of each kind of error.',
  ],
  stretch: [
    'Add a lookback parameter to load_batch and show that a late status update below the watermark is now applied while replays remain no-ops.',
    'Store each run report in a sqlite3 table and alert when a quarantine reason rate is more than three times its trailing seven-day median.',
    'Express the same contract as a pandera DataFrameSchema or a Great Expectations suite and compare what each tool reports for batch 2.',
    'At production scale: run the job as an Airflow task that writes to a Delta Lake staging table, validates it, and only then MERGEs into the main table, so consumers never see a half-validated batch.',
  ],
  tools: ['dbt tests', 'Great Expectations', 'pandera', 'Soda Core', 'Apache Airflow', 'Delta Lake MERGE', 'Apache Iceberg'],
};
