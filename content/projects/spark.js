// Apache Spark course project. See content/SPEC.md.
// PySpark does not run in the browser: each step is implemented in pandas, and the
// instructions show the equivalent PySpark for the cluster version of the pipeline.

export default {
  level: "Intermediate", roles: ["Data engineer", "Analytics engineer"], skills: ["Data cleaning at scale", "Deduplication and quarantine", "Broadcast joins", "Window functions", "Robust outlier detection", "Reconciliation reports"], trend: "Insurers and health payers process millions of claims; data engineers build these pipelines in Spark and must prove every row is accounted for.", tools: ["Apache Spark", "Delta Lake", "Databricks"],
  id: 'proj-spark',
  course: 'spark',
  title: 'Hospital claims analytics pipeline',
  domain: 'medicine',
  minutes: 150,
  brief: `You are the data engineer for a regional health plan. The payment integrity team reviews providers whose billing looks unusual compared with their peers, and today they work from spreadsheets that nobody fully trusts: totals change between runs, resubmitted claims are counted twice, and nobody can say how many records were thrown away or why.

Your stakeholder, the head of payment integrity, wants a pipeline that runs every month and produces three things:

1. **A clean, deduplicated claims table** joined to provider and patient reference data, with every rejected record kept in a quarantine table with a reason.
2. **Per-provider monthly metrics**: claim counts, total and distinct-patient counts, and a rolling three-month cost that respects the calendar (a month with no claims counts as zero, it is not skipped).
3. **A short list of outlier providers**: providers whose average cost per claim is far above that of other providers in the same specialty, using a robust score that a few extreme providers cannot distort.

The production version will run on Spark over hundreds of millions of claim lines. You will build and test the logic in pandas on a generated sample, and for every step you will see the PySpark that implements it on the cluster. The steps build on each other: each one uses the tables produced by the previous steps.

Your final write-up is for a non-technical reader. It must explain what was cleaned and why, reconcile every raw record to an outcome, and present the flagged providers as leads for review, not as findings of fraud.`,
  data: `The data is generated in code with a seeded random generator (np.random.default_rng(42)), so every run produces the same tables. Three tables are created by **make_data(42)** and loaded as **claims_raw**, **patients_raw** and **providers_raw**.

- **providers_raw**: 40 providers (PRV000 to PRV039) with specialty (cardiology, orthopedics, oncology, primary care, assigned in rotation) and state. Two providers appear twice, as an unsafe reference table would.
- **patients_raw**: 800 patients with birth_year and sex (25 missing). Thirty rows are exact duplicates.
- **claims_raw**: about 4,000 original claims for 2023 and 2024, plus 6 percent resubmissions, all stored as strings as if read from CSV without a schema. Cost per claim is lognormal around a specialty baseline. The defects are deliberate: about 10 percent of provider ids are lower-case and padded with spaces; 0.5 percent point to an unknown provider (PRV999); about 4 percent of service dates are "unknown", the impossible date 2024-02-30, or missing; 2 percent of amounts are missing and 0.5 percent are negative; 0.5 percent of claims have no claim_id. A resubmission repeats a claim with an ingested_at 10 days later and a corrected amount (90 percent of the original).
- One provider has been planted with costs three times the norm of its specialty. Your pipeline should find it without being told which one it is.`,
  steps: [
    { h: 'Step 1: standardise types and identifiers',
      md: `Raw claims arrive with every column as a string. Write **standardise_claims(df)** that returns a new DataFrame (do not modify the input) with:

- **provider_id** stripped of spaces and upper-cased, so " prv011 " becomes "PRV011".
- **service_date** parsed with format "%Y-%m-%d"; anything that does not parse becomes NaT.
- **amount** converted to a number; missing values become NaN. Keep negative values for now; validation comes after deduplication.
- **ingested_at** parsed with format "%Y-%m-%d %H:%M".

Then create **claims_std = standardise_claims(claims_raw)**. No rows are removed in this step.

The PySpark version keeps the same shape. try_to_timestamp returns null for unparseable strings whether or not ANSI mode is on:

~~~python
from pyspark.sql import functions as F

claims_std = (claims_raw
    .withColumn("provider_id", F.upper(F.trim("provider_id")))
    .withColumn("service_date", F.to_date(F.try_to_timestamp("service_date", F.lit("yyyy-MM-dd"))))
    .withColumn("amount", F.expr("try_cast(amount AS DOUBLE)"))
    .withColumn("ingested_at", F.to_timestamp("ingested_at", "yyyy-MM-dd HH:mm")))
~~~`,
      setup: `import numpy as np
import pandas as pd

def make_data(seed=2024):
    rng = np.random.default_rng(seed)
    n_prov, n_pat, n_claims = 40, 800, 4000
    specialties = np.array(['cardiology', 'orthopedics', 'oncology', 'primary care'])
    base_cost = {'cardiology': 900.0, 'orthopedics': 1200.0, 'oncology': 2500.0, 'primary care': 150.0}
    prov_ids = np.array(['PRV%03d' % i for i in range(n_prov)])
    providers = pd.DataFrame({'provider_id': prov_ids,
                              'specialty': specialties[np.arange(n_prov) % 4],
                              'state': rng.choice(['CA', 'NY', 'TX', 'FL'], n_prov)})
    providers = pd.concat([providers, providers.iloc[[3, 17]]], ignore_index=True)
    pat_ids = np.array(['PAT%04d' % i for i in range(n_pat)])
    patients = pd.DataFrame({'patient_id': pat_ids,
                             'birth_year': rng.integers(1935, 2010, n_pat),
                             'sex': rng.choice(['F', 'M'], n_pat)})
    patients.loc[rng.choice(n_pat, 25, replace=False), 'sex'] = None
    patients = pd.concat([patients, patients.sample(30, random_state=1)], ignore_index=True)
    prov = rng.choice(prov_ids, n_claims)
    spec = providers.drop_duplicates('provider_id').set_index('provider_id').loc[prov, 'specialty'].to_numpy()
    amount = np.array([base_cost[s] for s in spec]) * rng.lognormal(0.0, 0.35, n_claims)
    amount[prov == 'PRV011'] *= 3.0          # planted outlier: a primary care provider billing 3x
    days = rng.integers(0, 731, n_claims)
    service = pd.Timestamp('2023-01-01') + pd.to_timedelta(days, unit='D')
    claims = pd.DataFrame({'claim_id': ['C%05d' % i for i in range(n_claims)],
                           'patient_id': rng.choice(pat_ids, n_claims),
                           'provider_id': prov,
                           'service_date': service.strftime('%Y-%m-%d'),
                           'amount': amount.round(2).astype(str),
                           'ingested_at': (service + pd.to_timedelta(rng.integers(1, 30, n_claims), unit='D')).strftime('%Y-%m-%d %H:%M')})
    # dirty provider ids
    m = rng.random(n_claims) < 0.10
    claims.loc[m, 'provider_id'] = ' ' + claims.loc[m, 'provider_id'].str.lower() + ' '
    # orphan providers
    claims.loc[rng.random(n_claims) < 0.005, 'provider_id'] = 'PRV999'
    # bad dates
    r = rng.random(n_claims)
    claims.loc[r < 0.02, 'service_date'] = 'unknown'
    claims.loc[(r >= 0.02) & (r < 0.03), 'service_date'] = '2024-02-30'
    claims.loc[(r >= 0.03) & (r < 0.04), 'service_date'] = None
    # bad amounts
    r = rng.random(n_claims)
    claims.loc[r < 0.02, 'amount'] = None
    claims.loc[(r >= 0.02) & (r < 0.025), 'amount'] = '-' + claims.loc[(r >= 0.02) & (r < 0.025), 'amount']
    claims.loc[rng.random(n_claims) < 0.005, 'claim_id'] = None
    # resubmissions: later ingested_at, corrected amount
    dup = claims[claims['claim_id'].notna()].sample(frac=0.06, random_state=7).copy()
    dup['ingested_at'] = (pd.to_datetime(dup['ingested_at']) + pd.Timedelta(days=10)).dt.strftime('%Y-%m-%d %H:%M')
    amt = pd.to_numeric(dup['amount'], errors='coerce')
    dup['amount'] = np.where(amt.notna(), (amt.abs() * 0.9).round(2).astype(str), dup['amount'])
    claims = pd.concat([claims, dup], ignore_index=True).sample(frac=1.0, random_state=3).reset_index(drop=True)
    return claims, patients, providers

claims_raw, patients_raw, providers_raw = make_data(42)
`,
      starter: `def standardise_claims(df):
    d = df.copy()
    # strip + upper provider_id; parse service_date, amount, ingested_at
    return d

claims_std = standardise_claims(claims_raw)
`,
      tests: `from datetime import datetime
before = claims_raw.copy()
out = standardise_claims(claims_raw)
assert claims_raw.equals(before), 'do not modify the input'
assert len(out) == len(claims_raw), 'no rows are removed in step 1'
assert out['provider_id'].str.fullmatch('PRV[0-9]{3}').all(), 'normalise provider ids'
assert pd.api.types.is_datetime64_any_dtype(out['service_date'])
assert pd.api.types.is_datetime64_any_dtype(out['ingested_at'])
assert pd.api.types.is_float_dtype(out['amount'])
def parses(s):
    try:
        datetime.strptime(s, '%Y-%m-%d')
        return True
    except (TypeError, ValueError):
        return False
expected_nat = sum(not parses(s) for s in claims_raw['service_date'])
assert out['service_date'].isna().sum() == expected_nat, 'unparseable dates must become NaT'
assert out['amount'].isna().sum() == claims_raw['amount'].isna().sum()
assert (out['amount'] < 0).sum() > 0, 'keep negative amounts for now'
assert claims_std.shape == out.shape
print('All tests passed!')
`,
    },
    { h: 'Step 2: deduplicate resubmissions, then validate',
      md: `A resubmitted claim supersedes the earlier version, so the rule is **latest version wins, then validate**. Validating first would bring back a version the payer has already replaced.

Write **dedupe_and_validate(df)** returning a tuple **(clean, quarantine)**:

1. Drop rows with a missing claim_id (they cannot be deduplicated or paid).
2. Keep only the row with the latest ingested_at for each claim_id.
3. Give each remaining row a **reject_reason**: "bad_date" if service_date is NaT, otherwise "missing_amount" if amount is NaN, otherwise "negative_amount" if amount is below 0, otherwise no reason.
4. **clean** holds rows without a reason (drop the reject_reason column); **quarantine** holds the others with their reason. Reset both indexes.

Then create **claims_clean, quarantine = dedupe_and_validate(claims_std)**.

In PySpark the deduplication is the row_number pattern from lesson sp-2-2:

~~~python
from pyspark.sql import Window

w = Window.partitionBy("claim_id").orderBy(F.col("ingested_at").desc())
latest = (claims_std.filter(F.col("claim_id").isNotNull())
    .withColumn("rn", F.row_number().over(w)).filter("rn = 1").drop("rn"))

checked = latest.withColumn("reject_reason",
    F.when(F.col("service_date").isNull(), "bad_date")
     .when(F.col("amount").isNull(), "missing_amount")
     .when(F.col("amount") < 0, "negative_amount")).cache()
claims_clean = checked.filter(F.col("reject_reason").isNull()).drop("reject_reason")
quarantine = checked.filter(F.col("reject_reason").isNotNull())
~~~

In production you would add a tiebreak column (such as a file sequence number) to the window ordering in case two versions share an ingested_at.`,
      starter: `def dedupe_and_validate(df):
    # 1 drop missing claim_id, 2 latest ingested_at per claim_id,
    # 3 reject_reason, 4 split into clean and quarantine
    return df, df.iloc[0:0]

claims_clean, quarantine = dedupe_and_validate(claims_std)
`,
      tests: `clean, quar = dedupe_and_validate(claims_std)
assert clean['claim_id'].notna().all() and clean['claim_id'].is_unique, 'one row per claim_id'
assert 'reject_reason' not in clean.columns
assert clean['service_date'].notna().all() and clean['amount'].notna().all() and (clean['amount'] >= 0).all()
n_ids = claims_std['claim_id'].dropna().nunique()
assert len(clean) + len(quar) == n_ids, 'every claim_id ends in clean or quarantine exactly once'
latest_ts = claims_std.dropna(subset=['claim_id']).groupby('claim_id')['ingested_at'].max()
assert (clean.set_index('claim_id')['ingested_at'] == latest_ts.loc[clean['claim_id']].values).all(), 'keep the latest version'
assert set(quar['reject_reason']) <= {'bad_date', 'missing_amount', 'negative_amount'}
assert quar.loc[quar['reject_reason'] == 'bad_date', 'service_date'].isna().all()
assert (quar.loc[quar['reject_reason'] == 'negative_amount', 'amount'] < 0).all()
assert len(quar) > 0 and list(clean.index) == list(range(len(clean)))
assert len(claims_clean) == len(clean)
print('All tests passed!')
`,
    },
    { h: 'Step 3: join reference data without fan-out',
      md: `Both reference tables contain duplicate rows, so a naive join would count some claims twice. Write **enrich(claims, patients, providers)** that:

1. Deduplicates **patients** on patient_id and **providers** on provider_id.
2. Left-joins claims to providers on provider_id, then to patients on patient_id. Claims whose provider is unknown keep a missing specialty: they are orphans to report, not rows to drop silently.
3. Adds **age** = service year minus birth_year.

The result must have exactly as many rows as the claims you passed in. Then create **enriched = enrich(claims_clean, patients_raw, providers_raw)**.

On the cluster, both reference tables are small, so broadcast them and the large claims table is never shuffled for the join (lesson sp-2-1). Assert the row count, because a silent fan-out is the most common way such dashboards go wrong:

~~~python
providers = providers_raw.dropDuplicates(["provider_id"])
patients = patients_raw.dropDuplicates(["patient_id"])

enriched = (claims_clean
    .join(F.broadcast(providers), "provider_id", "left")
    .join(F.broadcast(patients), "patient_id", "left")
    .withColumn("age", F.year("service_date") - F.col("birth_year")))

assert enriched.count() == claims_clean.count()
orphans = claims_clean.join(providers, "provider_id", "left_anti").count()
~~~

Here the duplicates are exact copies, so dropDuplicates on the key is safe. If the copies could differ, you would use a row_number window with an update timestamp instead.`,
      starter: `def enrich(claims, patients, providers):
    # deduplicate both reference tables, left join, add age
    return claims.merge(providers, on='provider_id', how='left')

enriched = enrich(claims_clean, patients_raw, providers_raw)
`,
      tests: `out = enrich(claims_clean, patients_raw, providers_raw)
assert len(out) == len(claims_clean), f'fan-out: {len(out)} rows from {len(claims_clean)} claims'
for c in ['specialty', 'state', 'birth_year', 'sex', 'age']:
    assert c in out.columns, f'missing column {c}'
known = claims_clean['provider_id'].isin(providers_raw['provider_id'])
assert out['specialty'].isna().sum() == (~known).sum() > 0, 'orphan claims keep a missing specialty'
row = out.dropna(subset=['birth_year']).iloc[0]
assert row['age'] == row['service_date'].year - row['birth_year']
assert abs(out['amount'].sum() - claims_clean['amount'].sum()) < 1e-6
print('All tests passed!')
`,
    },
    { h: 'Step 4: monthly provider metrics with a calendar-aware rolling window',
      md: `Write **monthly_metrics(df)** that works on claims with a known specialty and returns one row per provider and month with columns **provider_id, month, n_claims, total_cost, n_patients, rolling_3m_cost, prev_month_cost**:

1. **month** is the first day of the service month (a Timestamp).
2. Aggregate per provider and month: n_claims (count), total_cost (sum of amount), n_patients (distinct patient_id).
3. Build the **complete calendar**: every provider that has claims, times every month from the earliest to the latest month in the data. Months with no claims get n_claims 0, total_cost 0.0 and n_patients 0 (as ints for the counts).
4. Sort by provider_id and month, reset the index, and add **rolling_3m_cost**, the sum of total_cost over the current and two previous calendar months for the provider, and **prev_month_cost**, the previous month's total_cost (NaN for each provider's first month).

Then create **monthly = monthly_metrics(enriched)**.

Because of step 3 the rows form a complete calendar, so a 3-row window equals a 3-month window. On the cluster you can skip the calendar and use a range frame over a month index instead, which is correct even with gaps (lesson sp-2-1):

~~~python
from pyspark.sql import Window

monthly = (enriched.filter(F.col("specialty").isNotNull())
    .withColumn("month", F.trunc("service_date", "month"))
    .groupBy("provider_id", "month")
    .agg(F.count("*").alias("n_claims"),
         F.sum("amount").alias("total_cost"),
         F.countDistinct("patient_id").alias("n_patients"))
    .withColumn("month_idx", F.year("month") * 12 + F.month("month")))

w = Window.partitionBy("provider_id").orderBy("month_idx")
monthly = (monthly
    .withColumn("rolling_3m_cost", F.sum("total_cost").over(w.rangeBetween(-2, 0)))
    .withColumn("prev_month_cost", F.lag("total_cost").over(w)))
~~~

Note that F.lag over the sparse table gives the previous month with claims, not the previous calendar month. If you need the calendar version on the cluster, build the calendar with a cross join of providers and a generated month range, exactly as you do here in pandas.`,
      starter: `def monthly_metrics(df):
    d = df[df['specialty'].notna()].copy()
    d['month'] = d['service_date'].dt.to_period('M').dt.to_timestamp()
    m = d.groupby(['provider_id', 'month'], as_index=False).agg(total_cost=('amount', 'sum'))
    # add counts, complete calendar, rolling_3m_cost, prev_month_cost
    return m

monthly = monthly_metrics(enriched)
`,
      tests: `out = monthly_metrics(enriched)
cols = ['provider_id', 'month', 'n_claims', 'total_cost', 'n_patients', 'rolling_3m_cost', 'prev_month_cost']
assert all(c in out.columns for c in cols), out.columns.tolist()
known = enriched[enriched['specialty'].notna()]
n_prov = known['provider_id'].nunique()
assert len(out) == n_prov * 24, f'expected a complete calendar of {n_prov} providers x 24 months, got {len(out)}'
assert out['month'].min() == pd.Timestamp('2023-01-01') and out['month'].max() == pd.Timestamp('2024-12-01')
assert (out['n_claims'] == 0).sum() > 0, 'months without claims must appear with zeros'
assert out['n_claims'].dtype.kind == 'i' and out['n_patients'].dtype.kind == 'i'
assert abs(out['total_cost'].sum() - known['amount'].sum()) < 1e-6
assert list(out.index) == list(range(len(out)))
for pid in ['PRV000', 'PRV011', 'PRV027']:
    p = out[out['provider_id'] == pid].set_index('month')
    for m in p.index:
        lo = m - pd.DateOffset(months=2)
        raw = known[(known['provider_id'] == pid) & (known['service_date'] >= lo) & (known['service_date'] < m + pd.DateOffset(months=1))]
        assert abs(p.loc[m, 'rolling_3m_cost'] - raw['amount'].sum()) < 1e-6, (pid, m)
    assert np.isnan(p['prev_month_cost'].iloc[0])
    assert np.allclose(p['prev_month_cost'].iloc[1:].values, p['total_cost'].iloc[:-1].values)
print('All tests passed!')
`,
    },
    { h: 'Step 5: flag outlier providers with a robust z-score',
      md: `A provider's average cost per claim only means something compared with its peers: an oncologist's average claim is many times a primary care physician's. Within each specialty you compare each provider with the specialty's **median**, scaled by the **median absolute deviation (MAD)**. Both statistics ignore a few extreme values, so the outlier you are looking for cannot hide by inflating the spread, as it would with a mean and standard deviation.

For provider i in a specialty, with average cost per claim x_i, peer median m and MAD = median of |x_j - m| over the specialty's providers j:

robust_z_i = 0.6745 (x_i - m) / MAD

The constant 0.6745 makes the score comparable with an ordinary z-score when the data is normal, and Iglewicz and Hoaglin suggest treating |robust_z| above 3.5 as a potential outlier. Here only high costs matter, so the flag is one-sided.

Write **flag_outliers(df, threshold=3.5)** that, on claims with a known specialty, returns one row per provider with **provider_id, specialty, n_claims, cost_per_claim, robust_z, flagged** (a boolean, robust_z > threshold), sorted by robust_z descending with the index reset. Then create **provider_scores = flag_outliers(enriched)**.

~~~python
per_provider = (enriched.filter(F.col("specialty").isNotNull())
    .groupBy("provider_id", "specialty")
    .agg(F.count("*").alias("n_claims"), F.avg("amount").alias("cost_per_claim")))

w = Window.partitionBy("specialty")
scored = (per_provider
    .withColumn("med", F.percentile_approx("cost_per_claim", 0.5).over(w))
    .withColumn("abs_dev", F.abs(F.col("cost_per_claim") - F.col("med")))
    .withColumn("mad", F.percentile_approx("abs_dev", 0.5).over(w))
    .withColumn("robust_z", 0.6745 * (F.col("cost_per_claim") - F.col("med")) / F.col("mad"))
    .withColumn("flagged", F.col("robust_z") > 3.5))
~~~

percentile_approx is approximate and, for an even number of values, returns one of the middle values rather than their average as pandas median does. With 10 providers per specialty, the cluster and the pandas scores can differ slightly; write down which definition the production job uses.`,
      starter: `def flag_outliers(df, threshold=3.5):
    d = df[df['specialty'].notna()]
    p = d.groupby(['provider_id', 'specialty'], as_index=False).agg(
        n_claims=('claim_id', 'count'), cost_per_claim=('amount', 'mean'))
    # median and MAD per specialty, robust_z, flagged, sort
    return p

provider_scores = flag_outliers(enriched)
`,
      tests: `out = flag_outliers(enriched)
for c in ['provider_id', 'specialty', 'n_claims', 'cost_per_claim', 'robust_z', 'flagged']:
    assert c in out.columns, f'missing column {c}'
assert out['provider_id'].is_unique and len(out) == enriched['provider_id'][enriched['specialty'].notna()].nunique()
assert out['robust_z'].is_monotonic_decreasing and list(out.index) == list(range(len(out)))
spec = out[out['specialty'] == 'cardiology']
x = spec['cost_per_claim'].to_numpy()
med = np.median(x)
mad = np.median(np.abs(x - med))
assert np.allclose(np.sort(spec['robust_z'].to_numpy()), np.sort(0.6745 * (x - med) / mad))
assert out['flagged'].dtype == bool
flagged = out.loc[out['flagged'], 'provider_id'].tolist()
assert 1 <= len(flagged) <= 2, flagged
assert out.loc[0, 'flagged'] and out.loc[0, 'robust_z'] > 10, 'the planted provider should stand far above its peers'
print('flagged:', flagged)
print('All tests passed!')
`,
    },
    { h: 'Step 6: reconcile and report',
      md: `The payment integrity team will only act on the list if they can trust the pipeline. Build a dict **report** with these keys:

- **raw_rows**: rows in claims_raw.
- **missing_claim_id**: raw rows without a claim_id.
- **superseded_versions**: rows removed by deduplication (non-null claim_id rows minus distinct claim_ids).
- **quarantined**: a dict reason -> count from the quarantine table.
- **clean_rows**: rows in claims_clean.
- **orphan_claims**: clean claims whose provider is not in the provider table.
- **flagged**: a list of flagged provider_ids, highest robust_z first.
- **flagged_peak_rolling_3m**: a dict provider_id -> the largest rolling_3m_cost for that provider in monthly.

The reconciliation must hold exactly: raw_rows = missing_claim_id + superseded_versions + sum of quarantined + clean_rows. The tests check it.

On the cluster each figure is one count or one small aggregate, and the reconciliation is an assertion at the end of the job that stops it, and alerts someone, if the numbers do not add up:

~~~python
report = {
    "raw_rows": claims_raw.count(),
    "missing_claim_id": claims_std.filter(F.col("claim_id").isNull()).count(),
    "quarantined": {r["reject_reason"]: r["count"]
                    for r in quarantine.groupBy("reject_reason").count().collect()},
    "clean_rows": claims_clean.count(),
}
~~~

Finish by writing, in plain language, what the numbers mean: how much of the raw feed was unusable and why, which providers were flagged, and what a reviewer should check first (coding level, case mix, a recent change in billing). A flag is a reason to look, not a conclusion.`,
      starter: `report = {}
`,
      tests: `r = report
for k in ['raw_rows', 'missing_claim_id', 'superseded_versions', 'quarantined', 'clean_rows', 'orphan_claims', 'flagged', 'flagged_peak_rolling_3m']:
    assert k in r, f'missing key {k}'
assert r['raw_rows'] == len(claims_raw)
assert r['missing_claim_id'] == claims_raw['claim_id'].isna().sum()
assert isinstance(r['quarantined'], dict) and set(r['quarantined']) <= {'bad_date', 'missing_amount', 'negative_amount'}
total = r['missing_claim_id'] + r['superseded_versions'] + sum(r['quarantined'].values()) + r['clean_rows']
assert total == r['raw_rows'], f'reconciliation fails: {total} != {r["raw_rows"]}'
assert r['superseded_versions'] > 0 and r['orphan_claims'] > 0
assert r['clean_rows'] == len(claims_clean)
assert r['flagged'] == provider_scores.loc[provider_scores['flagged'], 'provider_id'].tolist()
assert set(r['flagged_peak_rolling_3m']) == set(r['flagged'])
for pid, v in r['flagged_peak_rolling_3m'].items():
    assert abs(v - monthly.loc[monthly['provider_id'] == pid, 'rolling_3m_cost'].max()) < 1e-6
print(r)
print('All tests passed!')
`,
    },
  ],
  rubric: [
    'Reconciles every raw record to exactly one outcome (missing id, superseded, quarantined by reason, clean) and shows that the totals add up.',
    'Explains the order of operations, in particular why deduplication comes before validation and why reference tables are deduplicated before joining.',
    'Justifies the calendar-aware rolling window and shows one provider where a row-based window would have given a different answer.',
    'Presents flagged providers with their peer median, MAD, robust z-score and monthly trend, and frames them as leads for review with plausible innocent explanations (case mix, coding, small volume).',
    'Maps each pandas step to the PySpark that would run in production, including join strategy (broadcast of the reference tables) and where shuffles occur.',
    'States the limits: synthetic data, approximate medians on the cluster, sensitivity of the threshold, and providers with few claims.',
  ],
  stretch: [
    'Add a minimum-volume rule (for example at least 30 claims) and a per-month robust z-score, and flag providers whose cost rises sharply in the last three months rather than over the whole period.',
    'Compute age-adjusted expected cost per provider (the specialty mean cost per age band, weighted by the provider\'s own patient mix) and score observed against expected.',
    'Rewrite step 4 in PySpark with a generated month calendar (F.sequence and F.explode) cross-joined to providers, and compare the plan with the rangeBetween version.',
    'Add data quality monitoring: store each run\'s report and alert when a quarantine reason rate changes by more than a set factor from the previous month.',
  ],
};
