// Portfolio project (course 'ml'): predictive maintenance on run-to-failure sensor data.
export default {
  id: 'proj-predictive-maintenance',
  course: 'ml',
  title: 'Predictive maintenance: from sensor streams to a maintenance schedule',
  domain: 'manufacturing',
  level: 'Intermediate',
  minutes: 150,
  roles: ['Data scientist', 'Machine learning engineer', 'Reliability engineer'],
  skills: [
    'Framing remaining useful life as a "fails within N cycles" classification',
    'Rolling time-series features per machine without look-ahead leakage',
    'Group-aware train/test splits and group cross-validation',
    'Gradient boosting with HistGradientBoostingClassifier',
    'Choosing an alert threshold from maintenance and failure costs',
    'Comparing a model against fixed-interval and run-to-failure policies',
    'Turning risk scores into a capacity-limited work plan',
  ],
  trend: `Factories, airlines, rail operators and wind-farm owners collect sensor data from equipment and use it to plan maintenance before a breakdown, which is cheaper than both fixed-schedule servicing and repairing after failure. The modelling is usually gradient boosting on engineered time-series features; most of the effort goes into avoiding leakage and translating scores into decisions that a maintenance planner accepts.`,
  brief: `You are a data scientist at a packaging manufacturer that runs a fleet of identical filling machines. A machine that breaks during a shift stops the line, spoils product and needs an emergency call-out. A planned service takes a crew a few hours. Today the plant replaces a key bearing assembly on a fixed schedule, which wastes parts on healthy machines and still misses some early failures.

Lena Fischer, the maintenance manager, wants to know whether sensor data can do better. Each machine reports temperature, vibration and hydraulic pressure once per production cycle. She has run-to-failure histories from 60 machines and agreed these illustrative costs with finance:

| event | cost |
|---|---|
| unplanned failure | 40,000 |
| planned service | 5,000 |
| useful life thrown away by servicing early | 100 per remaining cycle |

A service also needs **at least 5 cycles' notice** to book a crew and parts; an alert later than that counts as a failure.

**Deliverable:** a leakage-safe model of "fails within 20 cycles", an alert threshold chosen from the costs, a comparison of expected cost against run-to-failure and the best fixed interval, and a ranked maintenance plan for the machines currently in service, limited to two crews per day.

*The data are synthetic and all costs are illustrative.*`,
  data: `The step 1 setup defines make_fleet(n_machines=60, seed=3). Each machine's life is a random integer between 120 and 320 cycles. A hidden wear level rises from 0 to 1 as (cycle / life)^k, where k is drawn between 2 and 6, so some machines degrade gradually and others give little warning until the end. Each machine also has its own normal operating level for each sensor. Temperature and vibration rise with wear and pressure falls, all with measurement noise. The column rul (remaining useful life, life − cycle) is the ground truth; it is known only because these histories ran until failure, and it must never be used as a feature. The result has 13,353 rows.`,
  steps: [
    { h: 'Step 1: Define the label and profile the fleet', md: `The setup provides **make_fleet()** and **SENSORS**. Remaining useful life is a regression target, but the planner's decision is binary: service soon or not. So you predict whether a machine will fail within a horizon.

Write **add_label(df, horizon=20)** that returns a copy with an integer column fail_soon = 1 where rul ≤ horizon. Then write **fleet_summary(df)** returning 'n_machines', 'n_rows', 'life_min', 'life_median' and 'life_max' (a machine's life is its last cycle), and 'positive_rate' (the share of rows with fail_soon = 1).

About 9% of rows are positive. That imbalance is why you will use average precision rather than accuracy: a model that always says "healthy" is 91% accurate and useless.

Choosing the horizon is a business decision, not a modelling one. It must be longer than the 5-cycle booking lead time, and short enough that an alert means something. A senior reviewer asks who chose 20 and why.`,
      setup: `import numpy as np
import pandas as pd

SENSORS = ['temperature', 'vibration', 'pressure']

def make_fleet(n_machines=60, seed=3):
    # Run-to-failure histories: each machine runs from cycle 1 until it fails after its last cycle.
    rng = np.random.default_rng(seed)
    parts = []
    for m in range(n_machines):
        life = int(rng.integers(120, 321))
        k = rng.uniform(2, 6)                      # how late the degradation shows
        cycle = np.arange(1, life + 1)
        wear = (cycle / life) ** k                 # 0 when new, 1 at failure
        base = rng.normal([70, 0.30, 100], [2, 0.03, 3])   # each machine has its own normal level
        temp = base[0] + 6 * wear + rng.normal(0, 1.5, life)
        vib = base[1] + 0.15 * wear + rng.normal(0, 0.05, life)
        pres = base[2] - 5 * wear + rng.normal(0, 2.0, life)
        parts.append(pd.DataFrame({'machine_id': f'M{m:03d}', 'cycle': cycle, 'temperature': temp.round(2),
                                   'vibration': vib.round(4), 'pressure': pres.round(2), 'rul': life - cycle}))
    return pd.concat(parts, ignore_index=True)
`,
      starter: `def add_label(df, horizon=20):
    return df

def fleet_summary(df):
    return {}
`,
      tests: `df = add_label(make_fleet())
assert 'fail_soon' in df.columns and df['fail_soon'].dtype.kind == 'i'
assert df.loc[df.rul == 20, 'fail_soon'].eq(1).all() and df.loc[df.rul == 21, 'fail_soon'].eq(0).all()
assert add_label(make_fleet(), horizon=5)['fail_soon'].sum() == 6 * 60
s = fleet_summary(df)
assert s['n_machines'] == 60 and s['n_rows'] == 13353
assert 120 <= s['life_min'] < s['life_median'] < s['life_max'] <= 320
assert abs(s['positive_rate'] - 21 * 60 / 13353) < 1e-12
print('All tests passed!')
`,
    },
    { h: 'Step 2: Rolling features without looking ahead', md: `A single noisy reading says little. A trend does. Write **add_features(df, window=10, baseline=20)** that sorts by machine_id and cycle, resets the index, and adds for each sensor s:

- s_mean: rolling mean over the last window cycles of the **same machine** (min_periods=1)
- s_std: rolling standard deviation over the same window (min_periods=2, missing values filled with 0)
- s_drift: s_mean minus the machine's own baseline, where the baseline is the expanding mean of its first baseline cycles, held constant after that

Then define **FEATURES = ['cycle'] + [f'{s}_{k}' for s in SENSORS for k in ('mean', 'std', 'drift')]**.

Two leaks to avoid. Rolling across machines would mix the end of one machine's life into the start of the next, so always group by machine. And any centred window, a baseline over the whole history, or a scaler fitted on all rows uses the future. The baseline here is the subtle one: at cycle 5 you only know cycles 1 to 5, so the baseline must be the mean of those five, not of the first twenty.

The drift feature matters because machines differ: 72 degrees is normal for one and a warning for another. The tests check the leakage directly. They change a machine's late readings and assert that its earlier features do not move.`,
      starter: `def add_features(df, window=10, baseline=20):
    return df

FEATURES = []
`,
      tests: `import numpy as np
df = add_label(make_fleet())
F = add_features(df)
assert len(F) == len(df) and all(c in F.columns for c in FEATURES) and len(FEATURES) == 10
assert 'rul' not in FEATURES and 'fail_soon' not in FEATURES
m0 = F[F.machine_id == 'M000']
assert abs(m0['temperature_mean'].iloc[9] - m0['temperature'].iloc[:10].mean()) < 1e-9
assert abs(m0['temperature_mean'].iloc[0] - m0['temperature'].iloc[0]) < 1e-9 and m0['vibration_std'].iloc[0] == 0
m1 = F[F.machine_id == 'M001']
assert abs(m1['pressure_mean'].iloc[0] - m1['pressure'].iloc[0]) < 1e-9, 'do not roll across machines'
assert abs(m0['temperature_drift'].iloc[4] - (m0['temperature_mean'].iloc[4] - m0['temperature'].iloc[:5].mean())) < 1e-9
assert abs(m0['temperature_drift'].iloc[60] - (m0['temperature_mean'].iloc[60] - m0['temperature'].iloc[:20].mean())) < 1e-9
d2 = df.copy(); late = (d2.machine_id == 'M000') & (d2.cycle > 100)
d2.loc[late, SENSORS] = d2.loc[late, SENSORS] + 50
F2 = add_features(d2)
early = (F.machine_id == 'M000') & (F.cycle <= 100)
assert np.allclose(F.loc[early, FEATURES].values, F2.loc[early, FEATURES].values), 'features use future readings'
print('All tests passed!')
`,
    },
    { h: 'Step 3: Split by machine, then train gradient boosting', md: `Consecutive cycles of one machine are almost identical. If a random row split puts cycle 200 in training and cycle 201 in test, the model is tested on something it has effectively seen. In production it will score **new machines**, so the test set must be made of machines it has never seen.

Write:

- **make_model()**: HistGradientBoostingClassifier(max_iter=80, learning_rate=0.1, max_leaf_nodes=15, random_state=0). Gradient-boosted trees are the default for tabular sensor features: they handle different scales, nonlinear thresholds and interactions without preprocessing.
- **group_split(df, test_frac=0.25, seed=0)**: sort the unique machine IDs, permute them with np.random.default_rng(seed), take the first round(n · test_frac) as test machines, and return (train, test) frames with reset indexes.
- **split_comparison(F)**: return {'row_split_ap', 'group_split_ap'}: the test average precision of make_model() trained on FEATURES with (a) train_test_split(F, test_size=0.25, random_state=0) and (b) group_split(F).

Expect the row split to look clearly better, about 0.98 against 0.91. That gap is pure optimism, and it is one of the most common errors in maintenance and patient-level models. In code review, the first question about any time-series or per-entity model is "what is the unit of the split?".`,
      starter: `from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score

def make_model():
    pass

def group_split(df, test_frac=0.25, seed=0):
    pass

def split_comparison(F):
    return {}
`,
      tests: `F = add_features(add_label(make_fleet()))
tr, te = group_split(F)
assert tr['machine_id'].nunique() == 45 and te['machine_id'].nunique() == 15
assert not set(tr['machine_id']) & set(te['machine_id'])
assert len(tr) + len(te) == len(F)
r = split_comparison(F)
assert r['group_split_ap'] > 0.8, r
assert r['row_split_ap'] > r['group_split_ap'] + 0.03, r
print('All tests passed!')
`,
    },
    { h: 'Step 4: Cost of an alerting rule', md: `A risk score becomes a decision with a rule: alert the first time a machine's risk is at least t, and service it then. For each machine, using its rul at that first alert:

- no alert, or an alert with rul < LEAD (5 cycles): the machine fails, cost C_FAIL = 40,000
- otherwise: C_PM + C_WASTE × rul = 5,000 + 100 per cycle of life thrown away

Write, with those four constants defined at module level:

- **oof_risk(tr, n_splits=3)**: out-of-fold risk for every training row using GroupKFold(n_splits) with machine_id as the group, so no machine is scored by a model that saw it
- **machine_costs(df, risk, t)**: a dict from machine_id to its cost under threshold t
- **fleet_cost(df, risk, t)**: the sum of machine_costs
- **best_threshold(df, risk)**: the t in np.round(np.arange(0.05, 0.951, 0.05), 2) with the lowest fleet cost, as (t, cost), ties to the smaller t
- **fixed_interval_cost(df, T)**: the cost of servicing every machine at cycle T: a service plus waste for (life − T) when T ≤ life − LEAD, otherwise a failure

Notice that cost here is per machine, not per row. Row-level precision and recall do not price the decision; the first alert does. The fixed-interval policy is the plant's current practice and the baseline you must beat.`,
      starter: `from sklearn.model_selection import GroupKFold

C_FAIL, C_PM, C_WASTE, LEAD = 40000, 5000, 100, 5

def oof_risk(tr, n_splits=3):
    pass

def machine_costs(df, risk, t):
    return {}

def fleet_cost(df, risk, t):
    return 0.0

def best_threshold(df, risk):
    return 0.5, 0.0

def fixed_interval_cost(df, T):
    return 0.0
`,
      tests: `import numpy as np, pandas as pd
toy = pd.DataFrame({'machine_id': ['A'] * 4 + ['B'] * 4 + ['C'] * 4, 'cycle': [1, 2, 3, 4] * 3,
                    'rul': [30, 20, 10, 3] * 3})
risk = np.array([0.1, 0.6, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.7])
c = machine_costs(toy, risk, 0.5)
assert c == {'A': 5000 + 100 * 20, 'B': 40000, 'C': 40000}, c
assert fleet_cost(toy, risk, 0.05) == 3 * (5000 + 3000)
assert best_threshold(toy, risk)[0] == 0.05
assert fixed_interval_cost(toy, 2) == 40000 * 3
F = add_features(add_label(make_fleet()))
tr, te = group_split(F)
r = oof_risk(tr)
assert r.shape == (len(tr),) and 0 <= r.min() and r.max() <= 1
from sklearn.metrics import average_precision_score
assert 0.7 < average_precision_score(tr['fail_soon'], r) < 0.97
t, cost = best_threshold(tr, r)
ts = np.round(np.arange(0.05, 0.951, 0.05), 2)
assert cost == min(fleet_cost(tr, r, x) for x in ts) and cost < 0.7 * 40000 * 45
print('All tests passed!')
`,
    },
    { h: 'Step 5: Compare the policies on unseen machines', md: `Write **policy_comparison(tr, te)** that:

1. chooses t with best_threshold on oof_risk(tr);
2. chooses the best fixed interval T on the training machines by trying range(50, 321, 5) with fixed_interval_cost, ties to the smaller T;
3. fits make_model() on all training rows and scores the test machines;
4. returns 'threshold', 'fixed_interval', 'model_cost', 'fixed_cost' and 'run_to_failure_cost' (C_FAIL × number of test machines), all for the **test** machines.

Expect both planned policies to cost about a third of run-to-failure, with the model somewhat cheaper than the fixed interval. Read the gap honestly. The best fixed interval sits just below the shortest life in the fleet, so it never fails but throws away much of the life of long-lived machines. The model saves that waste, but it misses a few machines that degrade late and gives them no usable warning. That is where Lena's money goes, so your write-up should say how many failures each policy has, not only the totals.

Fifteen test machines is a small sample. A senior reviewer would ask for the spread over several group splits before anyone signs a contract based on the saving.`,
      starter: `def policy_comparison(tr, te):
    return {}
`,
      tests: `F = add_features(add_label(make_fleet()))
tr, te = group_split(F)
r = policy_comparison(tr, te)
for k in ['threshold', 'fixed_interval', 'model_cost', 'fixed_cost', 'run_to_failure_cost']:
    assert k in r, k
assert r['run_to_failure_cost'] == 40000 * 15
assert 100 <= r['fixed_interval'] <= 125, r['fixed_interval']
assert r['fixed_cost'] == fixed_interval_cost(te, r['fixed_interval'])
assert r['model_cost'] < 0.5 * r['run_to_failure_cost'] and r['model_cost'] <= 1.1 * r['fixed_cost'], r
print('All tests passed!')
`,
    },
    { h: 'Step 6: A maintenance plan for the fleet in service', md: `Lena does not want probabilities; she wants a list for Monday.

Write **snapshot(F, seed=1)**: for each test machine in sorted order, draw today = rng.integers(len(history) // 2, len(history) + 1) and keep the row at that cycle (position today − 1). This simulates machines that are part-way through their life. The rul column stays only so you can check the plan afterwards; in production it is unknown.

Write **maintenance_schedule(model, snap, t, inspect_at=0.2, crews_per_day=2)** returning a DataFrame with machine_id, cycle, risk, action and day, sorted by risk from highest (ties by machine_id):

- action 'service' where risk ≥ t, 'inspect' where risk ≥ inspect_at, otherwise 'monitor'
- day 1, 1, 2, 2, 3... for service rows in risk order (crews_per_day per day), and 0 for the rest

Check the plan against the hidden rul: the machines sent for service should be much closer to failure than the rest. Then look at the misses, machines with a low score and a short rul. They are the late degraders from step 5, and the honest answer is that these sensors do not warn about them in time. Recommending an extra signal, such as oil analysis, is a better outcome than tuning a threshold until the test looks good.`,
      starter: `def snapshot(F, seed=1):
    pass

def maintenance_schedule(model, snap, t, inspect_at=0.2, crews_per_day=2):
    pass
`,
      tests: `import numpy as np
F = add_features(add_label(make_fleet()))
tr, te = group_split(F)
snap = snapshot(te)
assert len(snap) == 15 and snap['machine_id'].is_unique
assert list(snap['machine_id']) == sorted(te['machine_id'].unique())
assert snapshot(te).equals(snap)
model = make_model().fit(tr[FEATURES], tr['fail_soon'])
s = maintenance_schedule(model, snap, t=0.75)
assert list(s.columns[:5]) == ['machine_id', 'cycle', 'risk', 'action', 'day']
assert s['risk'].is_monotonic_decreasing
sv = s[s.action == 'service']
assert len(sv) >= 1 and (sv['risk'] >= 0.75).all() and list(sv['day']) == [i // 2 + 1 for i in range(len(sv))]
assert (s.loc[s.action != 'service', 'day'] == 0).all()
assert set(s.loc[(s.risk >= 0.2) & (s.risk < 0.75), 'action']) <= {'inspect'}
m = s.merge(snap[['machine_id', 'rul']], on='machine_id')
assert m.loc[m.action == 'service', 'rul'].mean() < 0.5 * m.loc[m.action == 'monitor', 'rul'].mean()
assert maintenance_schedule(model, snap, t=0.75, crews_per_day=1)['day'].max() == len(sv)
print('All tests passed!')
`,
    },
  ],
  rubric: [
    'Explains the horizon and the 5-cycle lead time as business choices, and states the cost table as illustrative.',
    'Demonstrates that the rolling features use no future readings, with the perturbation test, and explains the per-machine baseline.',
    'Shows the optimistic row-split score next to the group-split score and explains why the machine is the unit of the split.',
    'Compares the model with run-to-failure and the best fixed interval in money and in number of failures, on unseen machines.',
    'Presents the maintenance plan with its misses and proposes a concrete next step for late-degrading machines.',
  ],
  stretch: [
    'Repeat the group split with five seeds and report the mean and range of the saving over the fixed interval.',
    'Model remaining useful life directly with HistGradientBoostingRegressor and compare its alerts with the classifier at the same lead time.',
    'Add a survival-analysis view: fit a Kaplan-Meier curve to machine lives and explain what it says about the fixed interval.',
    'At production scale, compute the rolling features in a streaming job (for example Spark Structured Streaming or Kafka Streams), store them in a feature store, retrain weekly with MLflow tracking, and monitor the alert rate per machine type.',
  ],
  tools: ['scikit-learn', 'LightGBM', 'XGBoost', 'Apache Kafka', 'Spark Structured Streaming', 'MLflow', 'Feast'],
};
